"""The v2 emulator: one pure-JAX function

    (M, [Fe/H], a, b, m, age)  ->  log Teff, log Prot, log Bcor, log Patm, log tau_cz, log Mdot, log L

built from four pieces:

    age -> pseudo-time        the age map (agemap_v2). Official: the data-driven (KDE) pseudo-time with
                              one monotone time model, the fusion of the two time models of the first
                              submission; the map is inverted on the grid. Comparison: the closed-form
                              (anchored) coordinate, where the map is a formula.
    Teff, L, Patm, tau_cz     interpolation of the structure tracks at fixed pseudo-time
                              (structure_v2.StructureTables), no network
    Prot                      launch period up to the launch age, then the Prot operator
                              (arch_prot_don.ProtDeepONet) with inputs (M, [Fe/H], m, c), c = 4mb + a - 2ma,
                              as a function of s = (u - u_launch) / (1 - u_launch)
    Bcor, Mdot                closed form from Prot, tau_cz, Patm, L, a, b (wind_relations_v2)

The two networks (time model and Prot operator) are evaluated at the two grid metallicities that
bracket the star and blended linearly (feh_mode="grid"), as the tables are: the grid has three
[Fe/H] values, too few for a network to interpolate on its own. In mass the networks are used
directly.

`predict` takes scalars and works under jit, vmap and grad. `native_track` returns a whole track
on the pseudo-time grid. Outputs are log10 and in the channel order of the first submission
(CHANNELS).

Nothing is extrapolated silently. A mass or metallicity outside the grid is clipped to its edge, an
age past the end age to the end of the track, and the network's wind inputs (m, c) to the region the
grid covers; `in_range` (mass, metallicity, age) and `in_range_wind` (a, b, m) flag such queries.
The wind check is on (m, c), not on a and b separately: Prot depends on them only through c, so an
a or b outside the grid values is fine as long as c stays inside. Bcor and Mdot always use the a and
b that were asked for, since their relations are exact.

Two ways to build one:

    emu = EmulatorV2.from_bundle("release_v2/stellarev_v2_mid")     # self-contained, about 10 MB
    emu = load_emulator("random")                                   # from a training run + the dataset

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

import wind_relations_v2 as wind
from agemap_v2 import ClosedFormAgeMap, LearnedAgeMap, fold_age_map, time_params_template
from pseudotime import PseudoTime
from structure_v2 import StructureTables

CHANNELS = ["logTeff", "logProt", "logBcor", "logPatm", "logtau_cz", "logMdot", "logL"]
UNITS = dict(logTeff="K", logProt="d", logBcor="Bsun", logPatm="cgs", logtau_cz="s", logMdot="raw table units", logL="Lsun")
BUNDLE_FORMAT = 2
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUNDLE = os.path.join(HERE, "release_v2", "stellarev_v2_mid")                 # official: KDE pseudo-time
ANCHORED_BUNDLE = os.path.join(HERE, "release_v2", "stellarev_v2_mid_anchored")      # closed-form comparison
DEFAULT_WIND_BOX = dict(a=(1.0, 2.0), b=(0.5, 5.0), m=(0.1, 0.5))


def _build_network(model_cfg):
    import flax.linen as nn
    from arch_prot_don import ProtDeepONet

    act = dict(silu=nn.silu, gelu=nn.gelu, tanh=nn.tanh)[model_cfg["activation"]]
    return ProtDeepONet(latent_dim=int(model_cfg["latent_dim"]),
                        branch_layers=(int(model_cfg["branch_width"]),) * int(model_cfg["branch_depth"]),
                        trunk_layers=(int(model_cfg["trunk_width"]),) * int(model_cfg["trunk_depth"]),
                        activation=act)


class EmulatorV2:
    def __init__(self, tab, agemap, model, params, scaler, feh_mode="grid", model_cfg=None, info=None, wind_box=None):
        if feh_mode not in ("grid", "network"):
            raise ValueError("feh_mode must be 'grid' or 'network'")
        # ranges of a, b, m in the training grid; they bound the region of (m, c) the network has seen
        self.wind_box = {k: tuple(float(x) for x in v) for k, v in (wind_box or DEFAULT_WIND_BOX).items()}
        self.tab: StructureTables = tab
        self.agemap = agemap
        self.coordinate = agemap.coordinate
        self.n, self.t_start, self.t_launch = tab.n, agemap.t_start, agemap.t_launch
        self.feh_mode = feh_mode
        self.model, self.params, self.model_cfg = model, params, model_cfg
        self.scaler = dict(scaler)
        self.info = dict(info or {})
        self.x_mean, self.x_std = jnp.asarray(scaler["x_mean"]), jnp.asarray(scaler["x_std"])
        self.y_mean, self.y_std = float(scaler["y_mean"]), float(scaler["y_std"])
        # grid nodes below this index are before the launch for every star, so `native_track` does not
        # run the Prot network there
        self._k0 = int(agemap.first_possible_post_launch_node())

    # ---- construction ---------------------------------------------------
    @classmethod
    def from_dataset(cls, ds, model, params, scaler, split="random", struct_ids=None, mass_interp="pchip",
                     feh_mode="grid", model_cfg=None, info=None):
        """Emulator for a training run on `split`: tables from the structure tracks in struct_ids (default
        all) and the age map that split may use (its time model on the KDE coordinate)."""
        tr = ds["tracks"]
        box = {k: (float(tr[k].min()), float(tr[k].max())) for k in ("a", "b", "m")}
        tab = StructureTables.from_dataset(ds, struct_ids, mass_interp)
        return cls(tab, fold_age_map(ds, tab, split, feh_mode), model, params, scaler, feh_mode, model_cfg, info, box)

    @classmethod
    def from_bundle(cls, directory=DEFAULT_BUNDLE):
        """Load a self-contained model bundle written by `export_bundle` (no dataset needed)."""
        from flax import serialization

        with open(os.path.join(directory, "bundle.json")) as f:
            meta = json.load(f)
        if meta["format"] != BUNDLE_FORMAT:
            raise ValueError(f"bundle format {meta['format']} is not supported (expected {BUNDLE_FORMAT})")
        relations = dict(C_B=wind.C_B, C_MDOT=wind.C_MDOT, X_SAT=wind.X_SAT, X_SUN=wind.X_SUN)
        if any(abs(meta["wind_relations"][k] - v) > 1e-12 for k, v in relations.items()):
            raise ValueError("the bundle was made with different Bcor / Mdot constants than wind_relations_v2.py")
        ptm = meta["pseudotime"]
        with np.load(os.path.join(directory, "tables.npz")) as z:
            pt = PseudoTime.from_dict(ptm) if ptm["kind"] == "anchored" else None
            tab = StructureTables(z["masses"], z["fehs"], z["y"], z["scal"], pt, meta["struct_channels"], meta["mass_interp"])
            fehs = z["fehs"]
        if ptm["kind"] == "anchored":
            agemap = ClosedFormAgeMap(pt, tab)
        else:
            tm = ptm["time_model"]
            with open(os.path.join(directory, "time_params.msgpack"), "rb") as f:
                tparams = serialization.from_bytes(time_params_template(tm["cfg"]), f.read())
            agemap = LearnedAgeMap(tm["cfg"], tparams, tm, ptm["n"], ptm["t_launch"], tab.mass_range, fehs, meta["feh_mode"])
        model = _build_network(meta["model"])
        template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, len(meta["scaler"]["x_mean"])), jnp.float32),
                              jnp.zeros((2,), jnp.float32))
        with open(os.path.join(directory, "prot_params.msgpack"), "rb") as f:
            params = serialization.from_bytes(template, f.read())
        return cls(tab, agemap, model, params, meta["scaler"], meta["feh_mode"], meta["model"], meta, meta["wind_box"])

    def export_bundle(self, directory, extra=None):
        """Write everything `from_bundle` needs: tables.npz, prot_params.msgpack, bundle.json and, on the
        KDE coordinate, time_params.msgpack (the time model)."""
        from flax import serialization

        if self.model_cfg is None:
            raise ValueError("the network configuration is unknown; build the emulator with model_cfg")
        os.makedirs(directory, exist_ok=True)
        np.savez_compressed(os.path.join(directory, "tables.npz"), **self.tab.arrays())
        with open(os.path.join(directory, "prot_params.msgpack"), "wb") as f:
            f.write(serialization.to_bytes(self.params))
        if self.coordinate == "kde":
            with open(os.path.join(directory, "time_params.msgpack"), "wb") as f:
                f.write(serialization.to_bytes(self.agemap.params))
            what = "data-driven (KDE) pseudo-time: structure tables, time model, Prot network, constants"
        else:
            what = "closed-form pseudo-time: structure tables, Prot network, constants"
        meta = dict(
            format=BUNDLE_FORMAT, created=time.strftime("%Y-%m-%d"),
            description="StellarEV emulator v2, " + what,
            inputs=["M [Msun]", "[Fe/H]", "PMMA (a)", "PMMB (b)", "PMMM (m)", "age [Gyr]"],
            channels=CHANNELS, units=UNITS, struct_channels=self.tab.channels,
            coordinate=self.coordinate, pseudotime=self.agemap.bundle_meta(),
            mass_interp=self.tab.mass_interp, feh_mode=self.feh_mode,
            mass_range=list(self.tab.mass_range), feh_range=list(self.tab.feh_range),
            model=self.model_cfg, scaler=self.scaler, branch_inputs=["M", "FeH", "m", "c", "1/c"],
            wind_relations=dict(C_B=wind.C_B, C_MDOT=wind.C_MDOT, X_SAT=wind.X_SAT, X_SUN=wind.X_SUN),
            wind_box={k: list(v) for k, v in self.wind_box.items()},
        )
        meta.update(extra or {})
        with open(os.path.join(directory, "bundle.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return directory

    # ---- Prot after launch ------------------------------------------------
    def _c_bounds(self, m):
        (a0, a1), (b0, b1) = self.wind_box["a"], self.wind_box["b"]
        return 4.0 * m * b0 + a0 * (1.0 - 2.0 * m), 4.0 * m * b1 + a1 * (1.0 - 2.0 * m)

    def wind_inputs(self, a, b, m):
        """(m, c) as the network sees them: c = 4mb + a - 2ma, both clipped to the region the grid covers."""
        m = jnp.clip(m, *self.wind_box["m"])
        lo, hi = self._c_bounds(m)
        return m, jnp.clip(4.0 * m * b + a - 2.0 * m * a, lo, hi)

    def in_range_wind(self, a, b, m):
        """True where (m, c) lies inside the region of the training grid."""
        lo, hi = self._c_bounds(m)
        c = 4.0 * m * b + a - 2.0 * m * a
        tol = 1e-6
        return (m >= self.wind_box["m"][0] - tol) & (m <= self.wind_box["m"][1] + tol) & (c >= lo - tol) & (c <= hi + tol)

    def _branch_inputs(self, M, feh, m, c):
        """Standardised network inputs, (k, 5), and blending weights (k,): one row per grid metallicity used."""
        M = jnp.clip(M, *self.tab.mass_range)
        if self.feh_mode == "network":
            fe, w = jnp.stack([jnp.clip(feh, *self.tab.feh_range)]), jnp.ones((1,), jnp.result_type(feh))
        else:
            fehs = self.tab.fehs
            j = jnp.clip(jnp.searchsorted(fehs, feh, side="right") - 1, 0, fehs.shape[0] - 2)
            t = jnp.clip((feh - fehs[j]) / (fehs[j + 1] - fehs[j]), 0.0, 1.0)
            fe, w = jnp.stack([fehs[j], fehs[j + 1]]), jnp.stack([1.0 - t, t])
        one = jnp.ones_like(fe)
        x = jnp.stack([M * one, fe, m * one, c * one, one / c], axis=-1)
        return (x - self.x_mean) / self.x_std, w

    def log_prot_after_launch(self, M, feh, m, c, s):
        """log10 Prot at post-launch pseudo-time s in (0, 1] for network inputs (m, c) (scalar s -> scalar)."""
        x, w = self._branch_inputs(M, feh, m, c)
        out = self.model.apply(self.params, x, s * jnp.ones((x.shape[0],), x.dtype), method="pointwise")
        return jnp.sum(w * out) * self.y_std + self.y_mean

    # ---- the emulator -------------------------------------------------------
    def query(self, M, feh, a, b, m, age):
        """Scalars in. Returns the outputs (7,) in the order of CHANNELS (all log10), the pseudo-time of
        the age, and whether mass, metallicity and age lie inside the grid and the track."""
        M, feh, a, b, m, age = (jnp.asarray(v) for v in (M, feh, a, b, m, age))
        u, ul, lte = self.agemap.locate(M, feh, age)
        log_teff, log_l, log_patm, log_tau = self.tab.at_u(M, feh, u)
        m_net, c_net = self.wind_inputs(a, b, m)
        before = age <= self.t_launch
        # before launch the network is not used; it is fed a harmless s there so that its (unused)
        # branch has finite derivatives and reverse-mode gradients stay finite
        s = jnp.where(before, 0.5, jnp.clip((u - ul) / (1.0 - ul), 0.0, 1.0))
        log_prot = jnp.where(before, self.tab.log_p_launch(M, feh),
                             self.log_prot_after_launch(M, feh, m_net, c_net, s))
        y = jnp.stack([log_teff, log_prot,
                       wind.log_bcor(log_prot, log_tau, log_patm, b, xp=jnp), log_patm, log_tau,
                       wind.log_mdot(log_prot, log_tau, log_l, a, xp=jnp), log_l])
        ok = self.tab.in_grid(M, feh) & (age >= self.t_start) & (age <= 10.0 ** lte)
        return y, u, ok

    def predict(self, M, feh, a, b, m, age):
        """Scalars in, (7,) out, in the order of CHANNELS (all log10)."""
        return self.query(M, feh, a, b, m, age)[0]

    def native_track(self, M, feh, a, b, m):
        """The whole track of one star on the pseudo-time grid: ages (N,) in Gyr and outputs (N, 7).
        Same values as `predict` at those ages, but the networks run once for the whole track."""
        M, feh, a, b, m = (jnp.asarray(v) for v in (M, feh, a, b, m))
        age, ul, _ = self.agemap.track(M, feh)
        u = self.agemap.u.astype(age.dtype)
        st = jax.vmap(lambda uu: self.tab.at_u(M, feh, uu))(u)                    # (N, 4)
        log_teff, log_l, log_patm, log_tau = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
        m_net, c_net = self.wind_inputs(a, b, m)
        x, w = self._branch_inputs(M, feh, m_net, c_net)
        k0, lpl = self._k0, self.tab.log_p_launch(M, feh)
        un = u[k0:]                                           # nodes that can lie after the launch
        before = un <= ul
        s = jnp.where(before, 0.5, jnp.clip((un - ul) / (1.0 - ul), 0.0, 1.0)).astype(x.dtype)
        post = jnp.sum(w[:, None] * self.model.apply(self.params, x, s), axis=0) * self.y_std + self.y_mean
        # nodes below k0 are before the launch by construction; NaN would expose a violation
        head = jnp.where(u[:k0] <= ul, lpl, jnp.nan)
        log_prot = jnp.concatenate([head, jnp.where(before, lpl, post)])
        out = jnp.stack([log_teff, log_prot,
                         wind.log_bcor(log_prot, log_tau, log_patm, b, xp=jnp), log_patm, log_tau,
                         wind.log_mdot(log_prot, log_tau, log_l, a, xp=jnp), log_l], axis=-1)
        return age, out

    def end_age(self, M, feh):
        """Age (Gyr) at which the emulated track of this star ends."""
        return 10.0 ** self.agemap.track(jnp.asarray(M), jnp.asarray(feh))[2]

    def in_range(self, M, feh, age):
        """True where mass and metallicity lie inside the grid and the age inside the track."""
        M, feh, age = (jnp.asarray(v) for v in (M, feh, age))
        return self.tab.in_grid(M, feh) & (age >= self.t_start) & (age <= 10.0 ** self.agemap.locate(M, feh, age)[2])


def load_emulator(split="random", launch=None, coordinate="kde", struct_ids="fold", mass_interp="pchip", feh_mode="grid",
                  tag=None):
    """Emulator from the Prot model that train_prot_v2.py saved for `split`, with tables from the dataset
    and the age map of that split. struct_ids="fold" (default) keeps the structure tracks the split may
    use, so that a held-out mass or metallicity is really interpolated; None keeps all of them."""
    import dataset_v2
    from agemap_v2 import fold_struct_ids
    from train_prot_v2 import load_model, model_dir

    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR if coordinate == "kde" else dataset_v2.ANCHORED_DIR, launch)
    directory = model_dir(split, ds["launch"], coordinate) + (f"_{tag}" if tag else "")
    model, params, cfg = load_model(directory)
    if isinstance(struct_ids, str):
        struct_ids = fold_struct_ids(ds, split)
    info = dict(launch=ds["launch"], trained_on_split=split, val_rms_dex=cfg.get("val_rms_dex"),
                best_epoch=cfg.get("best_epoch"), test_report=cfg.get("reports", {}).get("test"),
                dataset=dict(created=ds["meta"]["created"], raw_table=ds["meta"]["raw_table"], config=ds["meta"]["config"]))
    return EmulatorV2.from_dataset(ds, model, params, cfg["scaler"], split, struct_ids, mass_interp, feh_mode, cfg["model"], info)


def truth_at_nodes(ds, idx):
    """Grid values of the tracks `idx` in the order of CHANNELS, (n, n_grid, 7), and their ages (n, n_grid)."""
    tr, s = ds["tracks"], ds["structure"]
    sid = tr["struct_id"][idx]
    y, r = s["y"][sid], np.asarray(ds["rot"][np.sort(idx)])[np.argsort(np.argsort(idx))]
    out = np.stack([y[..., 0], r[..., 0], r[..., 1], y[..., 2], y[..., 3], r[..., 2], y[..., 1]], axis=-1)
    return out, 10.0 ** s["log_age"][sid]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export the self-contained model bundle from a training run.")
    ap.add_argument("--split", default="random", help="training run to export (default: the random split)")
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--tag", default=None, help="suffix of the training run's folder")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    emu = load_emulator(args.split, args.launch, args.coordinate, tag=args.tag)
    out = args.out or os.path.join(HERE, "release_v2", f"stellarev_v2_{emu.info['launch']}" + ("" if args.coordinate == "kde" else "_anchored"))
    emu.export_bundle(out, emu.info)
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6
    print(f"wrote {out} ({size:.1f} MB): " + ", ".join(sorted(os.listdir(out))))
