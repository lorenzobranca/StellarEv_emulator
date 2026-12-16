"""The v2 emulator in the layout of the first submission (official, decided 2026-12-15): one pure-JAX function

    (M, [Fe/H], a, b, m, age)  ->  log Teff, log Prot, log Bcor, log Patm, log tau_cz, log Mdot, log L

built from two networks:

    time model      age <-> pseudo-time u. One monotone network with inputs (M, [Fe/H]), the fusion of
                    the two time models of the first submission (agemap_v2); the map is inverted on
                    the grid.
    output model    one DeepONet for all seven outputs (arch_single_don.SingleDeepONet). Branch: the
                    star parameters (M, [Fe/H], a, b, m) and c = 4mb + a - 2ma, 1/c computed from
                    them. Trunk: a learned table over the pseudo-time grid, read linearly between
                    nodes, as in the first submission.

There are no structure tables and no closed-form wind relations here; emulator_v2.EmulatorV2 is the
version that has them (kept as a comparison).

The two networks are evaluated at the two grid metallicities that bracket the star and blended
linearly (feh_mode="grid"): the grid has three [Fe/H] values, too few for a network to interpolate
on its own. In mass the networks are used directly.

`predict` takes scalars and works under jit, vmap and grad. `native_track` returns a whole track on
the pseudo-time grid. Outputs are log10 and in the channel order of the first submission (CHANNELS).

Nothing is extrapolated silently. A mass or metallicity outside the grid is clipped to its edge, an
age past the end age to the end of the track, and each wind parameter to the range of the training
grid; `in_range` (mass, metallicity, age) and `in_range_wind` (a, b, m) flag such queries.

Two ways to build one:

    emu = EmulatorSingleV2.from_bundle("release_v2/stellarev_v2_mid_single")   # self-contained
    emu = load_emulator("random")                                              # from a training run + the dataset

    y = jax.jit(jax.vmap(emu.predict))(M, feh, a, b, m, age)        # (n, 7)
    dy = jax.jacfwd(emu.predict, argnums=(2, 3, 4))(1.0, 0.0, 1.5, 2.0, 0.22, 4.57)

make_inferences_v2.CombinedPredictor wraps this with the call style of the first release.
"""

import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

from agemap_v2 import LearnedAgeMap, fold_age_map, fold_struct_ids, time_params_template
from emulator_v2 import BUNDLE_FORMAT, CHANNELS, UNITS, DEFAULT_WIND_BOX
from emulator_v2 import DEFAULT_BUNDLE as HYBRID_BUNDLE

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUNDLE = os.path.join(HERE, "release_v2", "stellarev_v2_mid_single")
BRANCH_INPUTS = ["M", "FeH", "a", "b", "m", "c", "1/c"]


def _build_network(model_cfg):
    import flax.linen as nn
    from arch_single_don import SingleDeepONet

    act = dict(silu=nn.silu, gelu=nn.gelu, tanh=nn.tanh)[model_cfg["activation"]]
    return SingleDeepONet(latent_dim=int(model_cfg["latent_dim"]),
                          branch_layers=(int(model_cfg["branch_width"]),) * int(model_cfg["branch_depth"]),
                          trunk_layers=(int(model_cfg["trunk_width"]),) * int(model_cfg["trunk_depth"]),
                          activation=act, n_out=len(CHANNELS), trunk=model_cfg["trunk"], coord=model_cfg["coord"],
                          n_table=int(model_cfg.get("n_table", 0)), q_max=float(model_cfg.get("q_max", 1.0)))


class GridRegion:
    """The masses and metallicities the networks were trained on, and the number of pseudo-time nodes."""

    def __init__(self, masses, fehs, n):
        masses, fehs = np.asarray(masses, np.float64), np.asarray(fehs, np.float64)
        self.masses, self.fehs, self.n = jnp.asarray(masses), jnp.asarray(fehs), int(n)
        self.masses_np, self.fehs_np = masses, fehs                      # double precision, for the bundle
        self.mass_range = (float(masses[0]), float(masses[-1]))
        self.feh_range = (float(fehs[0]), float(fehs[-1]))

    def in_grid(self, M, feh):
        return ((M >= self.mass_range[0]) & (M <= self.mass_range[1])
                & (feh >= self.feh_range[0]) & (feh <= self.feh_range[1]))


class EmulatorSingleV2:
    design = "single"

    def __init__(self, grid, agemap, model, params, scaler, feh_mode="grid", model_cfg=None, info=None, wind_box=None):
        if feh_mode not in ("grid", "network"):
            raise ValueError("feh_mode must be 'grid' or 'network'")
        self.wind_box = {k: tuple(float(x) for x in v) for k, v in (wind_box or DEFAULT_WIND_BOX).items()}
        self.grid: GridRegion = grid
        self.agemap = agemap
        self.coordinate = agemap.coordinate
        self.n, self.t_start, self.t_launch = grid.n, agemap.t_start, agemap.t_launch
        self.mass_range, self.feh_range = grid.mass_range, grid.feh_range
        self.feh_mode = feh_mode
        self.model, self.params, self.model_cfg = model, params, model_cfg
        self.launch_aligned = bool(model_cfg and model_cfg.get("coord") == "launch")
        self.scaler = dict(scaler)
        self.info = dict(info or {})
        self.x_mean, self.x_std = jnp.asarray(scaler["x_mean"]), jnp.asarray(scaler["x_std"])
        self.y_mean, self.y_std = jnp.asarray(scaler["y_mean"]), jnp.asarray(scaler["y_std"])

    # ---- construction ---------------------------------------------------
    @classmethod
    def from_dataset(cls, ds, model, params, scaler, split="random", feh_mode="grid", model_cfg=None, info=None):
        """Emulator for a training run on `split`, with the age map that split may use (its time model)
        and the masses and metallicities that have a track in its train or validation part."""
        tr = ds["tracks"]
        par = ds["structure"]["params"][fold_struct_ids(ds, split)]
        grid = GridRegion(np.unique(par[:, 0]), np.unique(par[:, 1]), len(ds["u"]))
        box = {k: (float(tr[k].min()), float(tr[k].max())) for k in ("a", "b", "m")}
        return cls(grid, fold_age_map(ds, grid, split, feh_mode), model, params, scaler, feh_mode, model_cfg, info, box)

    @classmethod
    def from_bundle(cls, directory=DEFAULT_BUNDLE):
        """Load a self-contained model bundle written by `export_bundle` (no dataset needed)."""
        from flax import serialization

        with open(os.path.join(directory, "bundle.json")) as f:
            meta = json.load(f)
        if meta["format"] != BUNDLE_FORMAT or meta.get("design") != "single":
            raise ValueError(f"{directory} is not a one-output-model bundle of format {BUNDLE_FORMAT}")
        ptm = meta["pseudotime"]
        tm = ptm["time_model"]
        grid = GridRegion(meta["masses"], meta["fehs"], ptm["n"])
        with open(os.path.join(directory, "time_params.msgpack"), "rb") as f:
            tparams = serialization.from_bytes(time_params_template(tm["cfg"]), f.read())
        agemap = LearnedAgeMap(tm["cfg"], tparams, tm, ptm["n"], ptm["t_launch"], grid.mass_range, np.asarray(meta["fehs"]),
                               meta["feh_mode"])
        model = _build_network(meta["model"])
        template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, len(meta["scaler"]["x_mean"])), jnp.float32),
                              jnp.zeros((2,), jnp.float32))
        with open(os.path.join(directory, "output_params.msgpack"), "rb") as f:
            params = serialization.from_bytes(template, f.read())
        return cls(grid, agemap, model, params, meta["scaler"], meta["feh_mode"], meta["model"], meta, meta["wind_box"])

    def export_bundle(self, directory, extra=None):
        """Write everything `from_bundle` needs: bundle.json, output_params.msgpack (the output model)
        and time_params.msgpack (the time model)."""
        from flax import serialization

        if self.model_cfg is None:
            raise ValueError("the network configuration is unknown; build the emulator with model_cfg")
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "output_params.msgpack"), "wb") as f:
            f.write(serialization.to_bytes(self.params))
        with open(os.path.join(directory, "time_params.msgpack"), "wb") as f:
            f.write(serialization.to_bytes(self.agemap.params))
        meta = dict(
            format=BUNDLE_FORMAT, design="single", created=time.strftime("%Y-%m-%d"),
            description="StellarEV emulator v2: a time model and one output model for all seven outputs, constants",
            inputs=["M [Msun]", "[Fe/H]", "PMMA (a)", "PMMB (b)", "PMMM (m)", "age [Gyr]"],
            channels=CHANNELS, units=UNITS, coordinate=self.coordinate, pseudotime=self.agemap.bundle_meta(),
            feh_mode=self.feh_mode, masses=self.grid.masses_np.tolist(), fehs=self.grid.fehs_np.tolist(),
            mass_range=list(self.mass_range), feh_range=list(self.feh_range),
            model=self.model_cfg, scaler=self.scaler, branch_inputs=BRANCH_INPUTS,
            wind_box={k: list(v) for k, v in self.wind_box.items()},
        )
        meta.update(extra or {})
        with open(os.path.join(directory, "bundle.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return directory

    # ---- inputs -----------------------------------------------------------
    def wind_inputs(self, a, b, m):
        """(a, b, m) as the network sees them: each clipped to the range of the training grid."""
        return tuple(jnp.clip(v, *self.wind_box[k]) for k, v in (("a", a), ("b", b), ("m", m)))

    def in_range_wind(self, a, b, m):
        """True where a, b and m all lie inside the ranges of the training grid."""
        tol = 1e-6
        ok = True
        for k, v in (("a", a), ("b", b), ("m", m)):
            ok = ok & (v >= self.wind_box[k][0] - tol) & (v <= self.wind_box[k][1] + tol)
        return ok

    def _branch_inputs(self, M, feh, a, b, m):
        """Standardised network inputs, (k, 7), and blending weights (k,): one row per grid metallicity used."""
        M = jnp.clip(M, *self.mass_range)
        if self.feh_mode == "network":
            fe, w = jnp.stack([jnp.clip(feh, *self.feh_range)]), jnp.ones((1,), jnp.result_type(feh))
        else:
            fehs = self.grid.fehs
            j = jnp.clip(jnp.searchsorted(fehs, feh, side="right") - 1, 0, fehs.shape[0] - 2)
            t = jnp.clip((feh - fehs[j]) / (fehs[j + 1] - fehs[j]), 0.0, 1.0)
            fe, w = jnp.stack([fehs[j], fehs[j + 1]]), jnp.stack([1.0 - t, t])
        one = jnp.ones_like(fe)
        c = 4.0 * m * b + a - 2.0 * m * a
        x = jnp.stack([M * one, fe, a * one, b * one, m * one, c * one, one / c], axis=-1)
        return (x - self.x_mean) / self.x_std, w

    def _trunk_coordinate(self, u, ul):
        if not self.launch_aligned:
            return u
        return jnp.where(u <= ul, u / ul, 1.0 + (u - ul) / (1.0 - ul))

    # ---- the emulator -------------------------------------------------------
    def query(self, M, feh, a, b, m, age):
        """Scalars in. Returns the outputs (7,) in the order of CHANNELS (all log10), the pseudo-time of
        the age, and whether mass, metallicity and age lie inside the grid and the track."""
        M, feh, a, b, m, age = (jnp.asarray(v) for v in (M, feh, a, b, m, age))
        u, ul, lte = self.agemap.locate(M, feh, age)
        y = self.at_pseudotime(M, feh, a, b, m, u, ul)
        ok = self.grid.in_grid(M, feh) & (age >= self.t_start) & (age <= 10.0 ** lte)
        return y, u, ok

    def at_pseudotime(self, M, feh, a, b, m, u, u_launch=None):
        """The output model alone: the outputs (7,) at pseudo-time `u` (a scalar), with no call of the
        time model. `predict` is `pseudotime` followed by this. When the star and its age are fixed and
        only the wind parameters change (a fit of a, b, m to a cluster of known masses and age), get
        `u` once with `pseudotime` and call this inside the likelihood."""
        M, feh, a, b, m, u = (jnp.asarray(v) for v in (M, feh, a, b, m, u))
        if self.launch_aligned and u_launch is None:
            u_launch = self.agemap.locate(M, feh, self.t_launch)[1]
        x, w = self._branch_inputs(M, feh, *self.wind_inputs(a, b, m))
        q = jnp.reshape(self._trunk_coordinate(u, u_launch), (1,))
        out = self.model.apply(self.params, x, q)[:, 0, :]                        # (k, 7)
        return jnp.sum(w[:, None] * out, axis=0) * self.y_std + self.y_mean

    def pseudotime(self, M, feh, age):
        """The time model alone: the pseudo-time of `age` (Gyr) for a star of mass M and metallicity feh."""
        return self.agemap.locate(jnp.asarray(M), jnp.asarray(feh), jnp.asarray(age))[0]

    def predict(self, M, feh, a, b, m, age):
        """Scalars in, (7,) out, in the order of CHANNELS (all log10)."""
        return self.query(M, feh, a, b, m, age)[0]

    def native_track(self, M, feh, a, b, m):
        """The whole track of one star on the pseudo-time grid: ages (N,) in Gyr and outputs (N, 7).
        Same values as `predict` at those ages, but the networks run once for the whole track."""
        M, feh, a, b, m = (jnp.asarray(v) for v in (M, feh, a, b, m))
        age, ul, _ = self.agemap.track(M, feh)
        x, w = self._branch_inputs(M, feh, *self.wind_inputs(a, b, m))
        q = self._trunk_coordinate(self.agemap.u.astype(age.dtype), ul)
        out = self.model.apply(self.params, x, q)                                 # (k, N, 7)
        return age, jnp.einsum("k,knc->nc", w, out) * self.y_std + self.y_mean

    def end_age(self, M, feh):
        """Age (Gyr) at which the emulated track of this star ends."""
        return 10.0 ** self.agemap.track(jnp.asarray(M), jnp.asarray(feh))[2]

    def in_range(self, M, feh, age):
        """True where mass and metallicity lie inside the grid and the age inside the track."""
        M, feh, age = (jnp.asarray(v) for v in (M, feh, age))
        return self.grid.in_grid(M, feh) & (age >= self.t_start) & (age <= 10.0 ** self.agemap.locate(M, feh, age)[2])


def load_emulator(split="random", launch=None, feh_mode="grid", coord="u", trunk="table", tag=None):
    """Emulator from the output model that train_single_v2.py saved for `split`, with the age map of that
    split. A held-out mass or metallicity is therefore really interpolated, age map included."""
    import dataset_v2
    from train_single_v2 import load_model, model_dir

    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR, launch)
    model, params, cfg = load_model(model_dir(split, ds["launch"], coord, trunk, tag))
    info = dict(launch=ds["launch"], trained_on_split=split, val_rms_dex=cfg.get("val_rms_dex"), best_epoch=cfg.get("best_epoch"),
                dataset=dict(created=ds["meta"]["created"], raw_table=ds["meta"]["raw_table"], config=ds["meta"]["config"]))
    return EmulatorSingleV2.from_dataset(ds, model, params, cfg["scaler"], split, feh_mode, cfg["model"], info)


def pack_bundle(directory=DEFAULT_BUNDLE):
    """Zip the three files of a bundle into <directory>.zip, the archive that is uploaded to Zenodo. File times are
    fixed, so the archive and its MD5 sum depend on the contents of the bundle only. Returns (path, md5)."""
    import hashlib
    import zipfile

    archive = os.path.normpath(directory) + ".zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in ("bundle.json", "output_params.msgpack", "time_params.msgpack"):
            with open(os.path.join(directory, name), "rb") as f:
                z.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), f.read(), zipfile.ZIP_DEFLATED, 9)
    with open(archive, "rb") as f:
        return archive, hashlib.md5(f.read()).hexdigest()


def load_bundle(directory=DEFAULT_BUNDLE):
    """Emulator from a bundle of either design: one output model (this file) or tables, Prot network and
    wind relations (emulator_v2.EmulatorV2)."""
    with open(os.path.join(directory, "bundle.json")) as f:
        design = json.load(f).get("design", "hybrid")
    if design == "single":
        return EmulatorSingleV2.from_bundle(directory)
    from emulator_v2 import EmulatorV2
    return EmulatorV2.from_bundle(directory)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export the self-contained model bundle from a training run, or pack one for upload.")
    ap.add_argument("--split", default="random", help="training run to export (default: the random split)")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--coord", choices=["u", "launch"], default="u")
    ap.add_argument("--trunk", choices=["table", "mlp"], default="table")
    ap.add_argument("--tag", default=None, help="suffix of the training run's folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pack", default=None, metavar="BUNDLE_DIR", help="only zip an existing bundle for upload and print the MD5 sum")
    args = ap.parse_args()
    if args.pack:
        print("wrote %s, MD5 %s" % pack_bundle(args.pack))
        raise SystemExit
    emu = load_emulator(args.split, args.launch, coord=args.coord, trunk=args.trunk, tag=args.tag)
    out = args.out or os.path.join(HERE, "release_v2", f"stellarev_v2_{emu.info['launch']}_single")
    emu.export_bundle(out, emu.info)
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6
    print(f"wrote {out} ({size:.1f} MB): " + ", ".join(sorted(os.listdir(out))))
