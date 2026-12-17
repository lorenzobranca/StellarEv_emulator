#!/usr/bin/env python
"""Mock inference with the emulator: recover the wind parameters of a cluster with NUTS.

A mock cluster is a set of stars of one age and one metallicity. Their rotation periods come from
Rotevol (the rows of the raw table, read at the cluster age) and get Gaussian noise in log Prot.
The wind parameters are then sampled with NUTS (NumPyro), with the emulator as the model of the
periods, for many noise realisations, and the script counts how often the true values fall inside
the credible intervals.

Prot depends on (a, b) only through c = 4mb + a - 2ma (exactly, at fixed m). Periods therefore
constrain c and m, and a and b only through c. Three kinds of fit; the first two with a known
(default) or with a free as well (--free-a):

    wind     masses, [Fe/H] and age of the stars are known; free: b and m       (2 parameters, 3 with a)
    joint    the mass of every star and the cluster age are free as well; each star also has an
             observed Teff, and the age a Gaussian prior                       (n + 3 parameters, n + 4 with a)
    full     every input of the emulator is free: the mass of every star, [Fe/H], a, b, m and the
             age (uniform in log age). Every output is observed for every star: Teff, Prot, Bcor,
             Patm, tau_cz, Mdot and L. It shows what the outputs other than the period add to
             the fit. An idealised case: coronal field, pressure, turnover time and mass-loss
             rate are not measured to 5% for real stars                         (n + 5 parameters)

With a free the posterior is a thin sheet along the line of constant c, which costs NUTS about ten
times more gradient evaluations and says nothing new about c and m; it is there to show the
degeneracy. The summaries report c next to b and m.

The model that makes the predictions is one of

    emulator        the output model of a training run (--model-split). With a held-out fold, for
                    example lovo/b/2, the emulator has never seen a track with the true b = 2, so the
                    truth lies between the grid values it was trained on.
    interpolation   no network: the grid tracks of the same split, interpolated linearly in (m, 1/c)
                    (the baseline of prot_baseline_v2.py, written in JAX). Fit "wind" only.

The emulator error can enter the likelihood as an extra variance, a table in (mass, age) (--error):

    none       no error term
    val        r.m.s. residual of the emulator on the validation tracks of its own training run
    heldout    r.m.s. residual on the test tracks of the other held-out folds of the same parameter
               (b or m), each predicted by its own fold model: the error at a wind value between grid
               values, estimated without the fold being tested
    heldout-cov  the same residuals, with their correlation between the stars: the emulator is wrong in
               the same direction for stars of similar mass, so its error does not average out over the
               cluster as independent errors would. The likelihood gets the full covariance matrix of the
               residuals between the cluster masses (fit "wind" only)

    python mock_inference_v2.py run --model-split lovo/b/2 --a 1 --b 2 --m 0.3 --age 0.6
    python mock_inference_v2.py sweep --set heldout_b                 # every configuration of a set
    python mock_inference_v2.py sweep --set corner                    # longer chains of the eight fits that are drawn one by one
    python mock_inference_v2.py report                                # tables and figures from saved runs

Without --cpu the script waits for a completely free GPU (autocvd, default mode). In the wind fit the
sampler evaluates only the period, at the pseudo-times of the stars computed once (see
`emulator_prot`), and is compiled once for all clusters of a process.
Needs NumPyro. Results go to inference_v2/.
"""

import argparse
import functools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inference_v2")
PYDEPS = os.environ.get("STELLAREV_PYDEPS", os.path.join(HERE, "..", "..", ".pydeps_inference"))
MASSES = np.round(np.arange(0.40, 1.1001, 0.05), 2)          # the grid masses of the mock cluster
SIGMA_PROT = 0.05 / np.log(10.0)                               # 5 per cent in Prot, in dex
SIGMA_TEFF = 0.007                                             # about 80 K at 5000 K, in dex
OUTPUTS = ("Teff", "Prot", "Bcor", "Patm", "tau_cz", "Mdot", "L")              # the seven outputs, in the order of the emulator
SIGMA_ALL = np.array([SIGMA_TEFF] + [SIGMA_PROT] * 6)          # fit "full": noise of every output in dex (5%, Teff as above)
AGE_RANGE = (0.1, 5.0)                                         # fit "full": the age is uniform in log age over this range, Gyr
ERROR_AGES = np.logspace(np.log10(0.06), np.log10(13.8), 40)   # ages of the error table, Gyr
QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)


def import_numpyro():
    try:
        import numpyro
    except ImportError:
        sys.path.append(os.path.abspath(PYDEPS))
        import numpyro
    return numpyro


def c_of(a, b, m):
    return 4.0 * m * b + a - 2.0 * m * a


def tag_of(split):
    return split.replace("/", "_")


# --------------------------------------------------------------------------
# truth: the raw Rotevol rows
# --------------------------------------------------------------------------
class Rotevol:
    """The rows of the raw Rotevol table for the grid tracks of the dataset."""

    def __init__(self, ds, raw=None, cache=None):
        import data_maker_v2 as dm

        names, self.data = dm.read_raw(raw or dm.DEFAULT_RAW, cache)
        self.col, launch_cols = dm.column_map(names)
        keys, start, stop = dm.find_tracks(self.data, self.col)
        self.lookup = {tuple(k): (i, j) for k, i, j in zip(map(tuple, keys), start, stop)}
        self.rc, self.tr = launch_cols[ds["launch"]], ds["tracks"]

    def at_age(self, t, age):
        """log10 of the seven outputs of grid track `t` at `age` (Gyr), read linearly in log age between
        the two raw rows that bracket it."""
        i, j = self.lookup[tuple(np.round([self.tr[k][t] for k in ("M", "FeH", "a", "b", "m")], 9))]
        blk, col, rc = np.asarray(self.data[i:j]), self.col, self.rc
        blk = blk[blk[:, col["age"]] > 0.0]
        la = np.log10(blk[:, col["age"]])
        if not la[0] <= np.log10(age) <= la[-1]:
            raise ValueError(f"age {age} Gyr is outside the raw track {t}")
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.column_stack([blk[:, col["logTeff"]], np.log10(blk[:, rc[0]]), np.log10(blk[:, rc[1]]),
                                 np.log10(blk[:, col["Patm"]]), np.log10(blk[:, col["tau"]]), np.log10(blk[:, rc[2]]),
                                 np.log10(blk[:, col["L"]])])
        return np.array([np.interp(np.log10(age), la, y[:, k]) for k in range(7)])


def track_index(tr, M, feh, a, b, m):
    hit = np.flatnonzero(np.isclose(tr["M"], M) & np.isclose(tr["FeH"], feh) & np.isclose(tr["a"], a)
                         & np.isclose(tr["b"], b) & np.isclose(tr["m"], m))
    if len(hit) != 1:
        raise ValueError(f"no single grid track at M={M}, [Fe/H]={feh}, a={a}, b={b}, m={m}")
    return int(hit[0])


def make_cluster(ds, rot, a, b, m, feh, age, masses=MASSES):
    """The stars of a mock cluster and their true Rotevol values at the cluster age."""
    tr = ds["tracks"]
    idx = np.array([track_index(tr, M, feh, a, b, m) for M in masses])
    if tr["anomalous"][idx].any():
        raise ValueError("this wind combination is one of the anomalous ones left out of the dataset splits")
    truth = np.stack([rot.at_age(t, age) for t in idx])                     # (n, 7)
    return dict(idx=idx, M=np.asarray(masses, float), feh=float(feh), age=float(age), a=float(a), b=float(b), m=float(m),
                c=float(c_of(a, b, m)), truth=truth, fc_transition=tr["fc_transition"][idx])


# --------------------------------------------------------------------------
# predictors of log Prot for the stars of a cluster
# --------------------------------------------------------------------------
def emulator_prot(emu, cluster):
    """log Prot of the cluster stars from the output model, as (f, data) with f(a, b, m, data) -> (n,).

    Masses, metallicity and age of the stars are fixed, so everything that does not depend on the wind
    parameters is done once, here: the time model (the pseudo-time of every star), the trunk at these
    pseudo-times, and the choice of grid metallicities. Inside the sampler only the branch network
    runs, for the period alone (the other six outputs are not computed) and for the grid metallicities
    that carry weight (one, when the cluster sits at a grid metallicity). The numbers are those of
    `emu.at_pseudotime`, which is checked below. `data` holds every array, so one compiled sampler
    serves all clusters and all training runs with the same network size."""
    import jax
    import jax.numpy as jnp
    import flax.linen as nn

    f32 = lambda x: jnp.asarray(x, jnp.float32)
    M = f32(cluster["M"])
    feh = jnp.full(M.shape, cluster["feh"], jnp.float32)
    u = jax.jit(jax.vmap(emu.pseudotime))(M, feh, jnp.full(M.shape, cluster["age"], jnp.float32))
    cfg, P = emu.model_cfg, (emu.params["params"] if "params" in emu.params else emu.params)
    if cfg["trunk"] != "table" or cfg["coord"] != "u":
        raise ValueError("the fast evaluation of the period is written for the official design (table trunk in u)")
    p, depth, k_prot = int(cfg["latent_dim"]), int(cfg["branch_depth"]), 1                     # channel 1 is log Prot
    x, w = jax.vmap(lambda Mi, fi: emu._branch_inputs(Mi, fi, 1.5, 2.0, 0.3))(M, feh)           # (n, k, 7), (n, k)
    keep = np.flatnonzero(np.asarray(w).max(axis=0) > 0.0)                                      # metallicity rows with weight
    trunk = emu.model.apply(emu.params, u, method=lambda mdl, q: mdl.trunk_out(q))              # (n, p + 7)
    last = P["branch"][f"Dense_{depth}"]
    data = dict(M=(x[:, keep, 0] * emu.x_std[0] + emu.x_mean[0]).reshape(-1), feh=(x[:, keep, 1] * emu.x_std[1] + emu.x_mean[1]).reshape(-1),
                w=w[:, keep], trunk=jnp.repeat(trunk[:, :p], len(keep), axis=0), mean=trunk[:, p + k_prot],
                W=tuple(f32(P["branch"][f"Dense_{i}"]["kernel"]) for i in range(depth)),
                B=tuple(f32(P["branch"][f"Dense_{i}"]["bias"]) for i in range(depth)),
                Wl=f32(last["kernel"])[:, k_prot * p:(k_prot + 1) * p], bl=f32(last["bias"])[k_prot * p:(k_prot + 1) * p],
                x_mean=f32(emu.x_mean), x_std=f32(emu.x_std), y_mean=f32(emu.y_mean[k_prot]), y_std=f32(emu.y_std[k_prot]),
                box=f32([emu.wind_box[k] for k in ("a", "b", "m")]))
    data = {k: (v if isinstance(v, tuple) else f32(v)) for k, v in data.items()}
    mu = functools.partial(branch_prot, act=dict(silu=nn.silu, gelu=nn.gelu, tanh=nn.tanh)[cfg["activation"]])
    for a, b, m in ((1.3, 2.2, 0.27), (1.9, 0.7, 0.45), (cluster["a"], cluster["b"], cluster["m"])):
        ref = jax.vmap(lambda Mi, fi, ui: emu.at_pseudotime(Mi, fi, a, b, m, ui)[k_prot])(M, feh, u)
        if not np.allclose(np.asarray(mu(f32(a), f32(b), f32(m), data)), np.asarray(ref), atol=2e-5):
            raise RuntimeError("the fast evaluation of the period does not reproduce the emulator")
    return mu, data


def branch_prot(a, b, m, d, act):
    """log Prot (n,) of the stars described by `d` (see `emulator_prot`) at the wind parameters (a, b, m)."""
    import jax.numpy as jnp

    a, b, m = (jnp.clip(v, d["box"][i, 0], d["box"][i, 1]) for i, v in enumerate((a, b, m)))
    c, one = c_of(a, b, m), jnp.ones_like(d["M"])
    h = (jnp.stack([d["M"], d["feh"], a * one, b * one, m * one, c * one, one / c], axis=-1) - d["x_mean"]) / d["x_std"]
    for W, B in zip(d["W"], d["B"]):
        h = act(h @ W + B)
    lat = h @ d["Wl"] + d["bl"]                                                                 # (n k, p)
    out = jnp.sum(lat * d["trunk"], axis=-1).reshape(d["w"].shape) / jnp.sqrt(lat.shape[-1])
    return (jnp.sum(d["w"] * out, axis=-1) + d["mean"]) * d["y_std"] + d["y_mean"]


def interpolation_prot(ds, rot, table_idx, cluster):
    """The interpolation baseline in JAX, as (f, data) with f(a, b, m, data) -> log Prot of the cluster stars (n,).

    For every star, the grid tracks of its (M, [Fe/H]) that the split may use are read at the cluster
    age and interpolated linearly in (m / 0.4, 1 / c) on a Delaunay triangulation; outside the hull of
    the nodes the nearest node is taken (as prot_baseline_v2.py does). Piecewise linear, so the gradient
    exists almost everywhere and is constant inside a triangle."""
    import jax.numpy as jnp
    from scipy.spatial import Delaunay
    from train_prot_v2 import one_per_class

    tr = ds["tracks"]
    nodes_all = one_per_class(tr, np.asarray(table_idx))
    per_star = []
    for t in cluster["idx"]:
        nodes = nodes_all[tr["struct_id"][nodes_all] == tr["struct_id"][t]]
        pts = np.column_stack([tr["m"][nodes] / 0.4, 1.0 / tr["c"][nodes]])
        vals = np.array([rot.at_age(k, cluster["age"])[1] for k in nodes])
        tri = Delaunay(pts)
        per_star.append((pts, vals, tri.transform[:, :2, :], tri.transform[:, 2, :], vals[tri.simplices]))
    K, T = max(len(p[0]) for p in per_star), max(len(p[2]) for p in per_star)
    P, V = np.full((len(per_star), K, 2), 1e6), np.zeros((len(per_star), K))
    TI, R, TV = np.zeros((len(per_star), T, 2, 2)), np.full((len(per_star), T, 2), 1e6), np.zeros((len(per_star), T, 3))
    for i, (pts, vals, tinv, r, tv) in enumerate(per_star):
        P[i, :len(pts)], V[i, :len(pts)] = pts, vals
        TI[i, :len(tinv)], R[i, :len(r)], TV[i, :len(tv)] = tinv, r, tv
    return interp_prot, {k: jnp.asarray(v, jnp.float32) for k, v in dict(P=P, V=V, TI=TI, R=R, TV=TV).items()}


def interp_prot(a, b, m, d):
    """log Prot (n,) from the triangulated grid tracks in `d` (see `interpolation_prot`)."""
    import jax
    import jax.numpy as jnp

    def one(q, pts, vals, tinv, r, tv):
        lam2 = jnp.einsum("tij,tj->ti", tinv, q[None, :] - r)                # padded triangles: all zero
        lam = jnp.concatenate([lam2, 1.0 - lam2.sum(-1, keepdims=True)], axis=-1)
        score = jnp.where(jnp.all(tinv == 0.0, axis=(1, 2)), -jnp.inf, lam.min(-1))
        k = jnp.argmax(score)
        near = vals[jnp.argmin(jnp.sum((pts - q[None, :]) ** 2, axis=-1))]
        return jnp.where(score[k] >= -1e-6, jnp.sum(lam[k] * tv[k]), near)

    q = jnp.stack([m / 0.4, 1.0 / c_of(a, b, m)])
    return jax.vmap(one, in_axes=(None, 0, 0, 0, 0, 0))(q, d["P"], d["V"], d["TI"], d["R"], d["TV"])


# --------------------------------------------------------------------------
# emulator error as a function of mass and age
# --------------------------------------------------------------------------
def prot_residuals(split, part, ages=ERROR_AGES):
    """Emulator of `split` minus the dataset, log Prot, for the tracks of `part` (val or test) at `ages`.
    Returns the track indices and the residuals (n, len(ages)), NaN where a track has ended. Cached."""
    import jax
    import jax.numpy as jnp
    import dataset_v2
    from emulator_single_v2 import load_emulator

    path = os.path.join(OUT, "cache", f"resid_{tag_of(split)}_{part}.npz")
    if os.path.isfile(path):
        with np.load(path) as z:
            if len(z["ages"]) == len(ages) and np.allclose(z["ages"], ages):
                return z["idx"], z["resid"]
    ds = dataset_v2.load()
    tr, s = ds["tracks"], ds["structure"]
    idx = dataset_v2.get_split(dataset_v2.load_splits(), split)[part]
    emu = load_emulator(split)
    f = jax.jit(jax.vmap(jax.vmap(lambda M, fe, a, b, m, t: emu.predict(M, fe, a, b, m, t)[1], in_axes=(None,) * 5 + (0,))))
    end = np.asarray(jax.jit(jax.vmap(emu.end_age))(jnp.asarray(tr["M"][idx]), jnp.asarray(tr["FeH"][idx])), np.float64)
    resid = np.full((len(idx), len(ages)), np.nan)
    for i in range(0, len(idx), 256):
        ch = idx[i:i + 256]
        par = [jnp.asarray(tr[k][ch], jnp.float32) for k in ("M", "FeH", "a", "b", "m")]
        pred = np.asarray(f(*par, jnp.asarray(np.tile(ages, (len(ch), 1)), jnp.float32)), np.float64)
        rot = np.asarray(ds["rot"][np.sort(ch)])[np.argsort(np.argsort(ch))][:, :, 0]
        for k, t in enumerate(ch):
            sid = tr["struct_id"][t]
            ok = (ages <= s["t_end"][sid]) & (ages <= end[i + k])
            truth = np.interp(np.log10(ages), s["log_age"][sid], rot[k])
            resid[i + k, ok] = (pred[k] - truth)[ok]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, idx=idx, resid=resid, ages=ages)
    return idx, resid


def all_residuals(split, part, ages=ERROR_AGES):
    """As `prot_residuals`, for all seven outputs: the track indices and the residuals (n, len(ages), 7) in log10,
    in the order of the emulator. Cached."""
    import jax
    import jax.numpy as jnp
    import dataset_v2
    from emulator_single_v2 import load_emulator

    path = os.path.join(OUT, "cache", f"resid7_{tag_of(split)}_{part}.npz")
    if os.path.isfile(path):
        with np.load(path) as z:
            if len(z["ages"]) == len(ages) and np.allclose(z["ages"], ages):
                return z["idx"], z["resid"]
    ds = dataset_v2.load()
    tr, s = ds["tracks"], ds["structure"]
    idx = dataset_v2.get_split(dataset_v2.load_splits(), split)[part]
    emu = load_emulator(split)
    f = jax.jit(jax.vmap(jax.vmap(lambda M, fe, a, b, m, t: emu.predict(M, fe, a, b, m, t), in_axes=(None,) * 5 + (0,))))
    end = np.asarray(jax.jit(jax.vmap(emu.end_age))(jnp.asarray(tr["M"][idx]), jnp.asarray(tr["FeH"][idx])), np.float64)
    resid = np.full((len(idx), len(ages), 7), np.nan)
    for i in range(0, len(idx), 256):
        ch = idx[i:i + 256]
        par = [jnp.asarray(tr[k][ch], jnp.float32) for k in ("M", "FeH", "a", "b", "m")]
        pred = np.asarray(f(*par, jnp.asarray(np.tile(ages, (len(ch), 1)), jnp.float32)), np.float64)        # (tracks, ages, 7)
        out = dataset_v2.legacy_arrays(ds, ch)[2]                                                            # (tracks, grid, 7)
        for k, t in enumerate(ch):
            sid = tr["struct_id"][t]
            ok = (ages <= s["t_end"][sid]) & (ages <= end[i + k])
            truth = np.stack([np.interp(np.log10(ages), s["log_age"][sid], out[k][:, c]) for c in range(7)], axis=-1)
            resid[i + k, ok] = (pred[k] - truth)[ok]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, idx=idx, resid=resid, ages=ages)
    return idx, resid


def reference_folds(split, kind):
    """The (split, part) pairs whose residuals make the error table of an emulator trained on `split`."""
    import dataset_v2

    if kind == "val":
        return [(split, "val")]
    lovo = dataset_v2.load_splits()["lovo"]
    if split.startswith("lovo/b/") or split.startswith("lovo/m/"):
        dim = split.split("/")[1]
        return [(f"lovo/{dim}/{v}", "test") for v in lovo[dim] if f"lovo/{dim}/{v}" != split]
    return [(f"lovo/{dim}/{v}", "test") for dim in ("b", "m") for v in lovo[dim]]


def error_table(split, kind, all_outputs=False):
    """R.m.s. residual of log Prot in dex on the grid masses and ERROR_AGES: (masses, table (n_mass, n_age)).
    With `all_outputs`, of all seven outputs: table (n_mass, n_age, 7)."""
    import dataset_v2

    ds = dataset_v2.load()
    tr = ds["tracks"]
    masses = np.unique(tr["M"])
    shape = (len(masses), len(ERROR_AGES)) + ((7,) if all_outputs else ())
    if kind == "none":
        return masses, np.zeros(shape)
    idx, resid = zip(*[(all_residuals if all_outputs else prot_residuals)(s, p) for s, p in reference_folds(split, kind)])
    idx, resid = np.concatenate(idx), np.concatenate(resid)
    table = np.full(shape, np.nan).reshape(len(masses), len(ERROR_AGES), -1)
    for i, M in enumerate(masses):
        r = resid[np.isclose(tr["M"][idx], M)].reshape(-1, len(ERROR_AGES), table.shape[-1])
        for c in range(table.shape[-1]):
            with np.errstate(invalid="ignore"):
                n = np.sum(np.isfinite(r[:, :, c]), axis=0)
                table[i, :, c] = np.where(n >= 5, np.sqrt(np.nansum(r[:, :, c] ** 2, axis=0) / np.maximum(n, 1)), np.nan)
            good = np.flatnonzero(np.isfinite(table[i, :, c]))               # past the end of the track: last value
            if len(good) == 0:
                raise ValueError(f"no residuals at M = {M} for the error table of {split} ({kind})")
            table[i, :, c] = np.interp(np.arange(len(ERROR_AGES)), good, table[i, good, c])
    return masses, table.reshape(shape)


def error_covariance(ds, split, cluster, shrink=0.2):
    """Second-moment matrix (n, n), in dex^2, of the emulator residuals in log Prot between the cluster stars.

    Every reference fold (see `reference_folds`, held-out kind) gives, for each of its test combinations of
    ([Fe/H], a, b, m), the residuals of the stars of the cluster masses at the cluster age: one vector per
    combination. The matrix is the mean outer product of these vectors, shrunk towards its diagonal by
    `shrink` because it is estimated from about a hundred vectors."""
    tr = ds["tracks"]
    idx, resid = zip(*[prot_residuals(s, p) for s, p in reference_folds(split, "heldout")])
    idx, resid = np.concatenate(idx), np.concatenate(resid)
    la, x = np.log10(ERROR_AGES), np.log10(cluster["age"])
    vectors = {}
    for t, row in zip(idx, resid):
        ok = np.isfinite(row)
        if ok.sum() < 2 or not la[ok][0] <= x <= la[ok][-1]:
            continue
        key = tuple(np.round([tr[k][t] for k in ("FeH", "a", "b", "m")], 6))
        vectors.setdefault(key, {})[round(float(tr["M"][t]), 3)] = np.interp(x, la[ok], row[ok])
    V = np.array([[v.get(round(float(M), 3), np.nan) for M in cluster["M"]] for v in vectors.values()])
    V = V[np.isfinite(V).all(axis=1)]
    if len(V) < 3 * len(cluster["M"]):
        raise ValueError(f"only {len(V)} residual vectors for the error covariance of {split}")
    C = V.T @ V / len(V)
    return (1.0 - shrink) * C + shrink * np.diag(np.diag(C)), len(V)


def error_function(masses, table):
    """sigma(M, age) in dex, bilinear in (M, log age), in JAX. One value, or (7,) for a table of all outputs."""
    import jax.numpy as jnp

    mg, lag, tab = jnp.asarray(masses, jnp.float32), jnp.asarray(np.log10(ERROR_AGES), jnp.float32), jnp.asarray(table, jnp.float32)

    def sigma(M, age):
        i = jnp.clip(jnp.searchsorted(mg, M, side="right") - 1, 0, mg.shape[0] - 2)
        j = jnp.clip(jnp.searchsorted(lag, jnp.log10(age), side="right") - 1, 0, lag.shape[0] - 2)
        s = jnp.clip((M - mg[i]) / (mg[i + 1] - mg[i]), 0.0, 1.0)
        t = jnp.clip((jnp.log10(age) - lag[j]) / (lag[j + 1] - lag[j]), 0.0, 1.0)
        return ((1 - s) * (1 - t) * tab[i, j] + s * (1 - t) * tab[i + 1, j] + (1 - s) * t * tab[i, j + 1] + s * t * tab[i + 1, j + 1])
    return sigma


# --------------------------------------------------------------------------
# the two fits
# --------------------------------------------------------------------------
def wind_model(data, sigma, a_known, y=None, *, mu_fn, box, free_a, full_cov=False):
    """Known masses, metallicity and age. Free: b and m, uniform over the ranges of the training grid;
    a as well when `free_a`, otherwise it is fixed at `a_known`.
    `mu_fn(a, b, m, data)` gives log Prot of the stars. `sigma` is the total error in dex: one value per
    star (n,), or with `full_cov` the Cholesky factor (n, n) of the covariance matrix between the stars."""
    numpyro = import_numpyro()
    import numpyro.distributions as dist

    a = numpyro.sample("a", dist.Uniform(*box["a"])) if free_a else a_known
    b = numpyro.sample("b", dist.Uniform(*box["b"]))
    m = numpyro.sample("m", dist.Uniform(*box["m"]))
    numpyro.deterministic("c", c_of(a, b, m))
    mu = mu_fn(a, b, m, data)
    numpyro.sample("y", dist.MultivariateNormal(mu, scale_tril=sigma) if full_cov else dist.Normal(mu, sigma), obs=y)


def joint_model(log_age_mean, a_known, y=None, *, emu, feh, n, sigma_prot, sigma_teff, sigma_emu, log_age_sd, free_a):
    """Free: b, m (and a when `free_a`), the cluster age (Gaussian prior on log age) and the mass of every
    star (uniform over the grid). Observed: log Prot and log Teff of every star, y (n, 2) = [log Teff, log Prot].
    `sigma_emu(M, age)` is the emulator error in log Prot, added in quadrature to the observational one."""
    numpyro = import_numpyro()
    import numpyro.distributions as dist
    import jax
    import jax.numpy as jnp

    box = emu.wind_box
    a = numpyro.sample("a", dist.Uniform(*box["a"])) if free_a else a_known
    b = numpyro.sample("b", dist.Uniform(*box["b"]))
    m = numpyro.sample("m", dist.Uniform(*box["m"]))
    numpyro.deterministic("c", c_of(a, b, m))
    log_age = numpyro.sample("log_age", dist.Normal(log_age_mean, log_age_sd))
    with numpyro.plate("stars", n):
        M = numpyro.sample("M", dist.Uniform(*emu.mass_range))
    age = 10.0 ** log_age
    out = jax.vmap(lambda Mi: emu.predict(Mi, feh, a, b, m, age))(M)        # (n, 7)
    s_prot = jnp.sqrt(sigma_prot ** 2 + jax.vmap(lambda Mi: sigma_emu(Mi, age))(M) ** 2)
    numpyro.sample("y", dist.Normal(out[:, :2], jnp.stack([jnp.full((n,), sigma_teff), s_prot], axis=-1)).to_event(1), obs=y)


def full_model(y=None, *, emu, n, sigma_obs, sigma_emu, log_age_range):
    """Every input free: a, b, m and [Fe/H] (uniform over the ranges of the training grid), the cluster age (uniform
    in log age over `log_age_range`) and the mass of every star (uniform over the grid). Observed: all seven outputs
    of every star, y (n, 7) in the order of the emulator, all log10. `sigma_obs` (7,) is the noise in dex and
    `sigma_emu(M, age)` -> (7,) the emulator error, added in quadrature."""
    numpyro = import_numpyro()
    import numpyro.distributions as dist
    import jax
    import jax.numpy as jnp

    box = emu.wind_box
    a = numpyro.sample("a", dist.Uniform(*box["a"]))
    b = numpyro.sample("b", dist.Uniform(*box["b"]))
    m = numpyro.sample("m", dist.Uniform(*box["m"]))
    numpyro.deterministic("c", c_of(a, b, m))
    feh = numpyro.sample("feh", dist.Uniform(*emu.feh_range))
    log_age = numpyro.sample("log_age", dist.Uniform(*log_age_range))
    with numpyro.plate("stars", n):
        M = numpyro.sample("M", dist.Uniform(*emu.mass_range))
    age = 10.0 ** log_age
    out = jax.vmap(lambda Mi: emu.predict(Mi, feh, a, b, m, age))(M)        # (n, 7)
    s = jnp.sqrt(sigma_obs ** 2 + jax.vmap(lambda Mi: sigma_emu(Mi, age))(M) ** 2)
    numpyro.sample("y", dist.Normal(out, s).to_event(2), obs=y)


def full_start(emu, Y, sigma, log_age_range):
    """Starting point of the chains of the fit of all outputs, per realisation: on a coarse grid of ages, the mass of
    each star from its Teff and L (which hardly depend on the wind), then the best (a, b, m, age) on a coarse grid for
    all outputs. [Fe/H] starts at the middle of its range. Y (R, n, 7), sigma (7,) in dex."""
    import jax
    import jax.numpy as jnp

    feh0 = 0.5 * (emu.feh_range[0] + emu.feh_range[1])
    la = np.linspace(log_age_range[0] + 0.05, log_age_range[1] - 0.05, 12)
    mg = np.linspace(*emu.mass_range, 221)
    edge = lambda lo, hi, k: np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), k)
    A, B, Mw = (jnp.asarray(g.ravel(), jnp.float32) for g in np.meshgrid(edge(*emu.wind_box["a"], 3), edge(*emu.wind_box["b"], 14),
                                                                         edge(*emu.wind_box["m"], 9), indexing="ij"))
    struct = np.asarray(jax.jit(jax.vmap(jax.vmap(lambda M, t: emu.predict(M, feh0, 1.5, 2.0, 0.3, t), in_axes=(0, None)), in_axes=(None, 0)))(
        jnp.asarray(mg, jnp.float32), jnp.asarray(10.0 ** la, jnp.float32)))[..., [0, 6]]                     # (ages, masses, 2): Teff and L
    wind = jax.jit(jax.vmap(jax.vmap(jax.vmap(lambda M, t, a, b, m: emu.predict(M, feh0, a, b, m, t), in_axes=(0, None, None, None, None)),
                                     in_axes=(None, None, 0, 0, 0)), in_axes=(0, 0, None, None, None)))
    Y = np.asarray(Y, np.float64)
    start = dict(M=[], log_age=[], a=[], b=[], m=[])
    for y in Y:
        d = (struct[:, None, :, :] - y[None, :, None, [0, 6]]) / sigma[[0, 6]]                                # (ages, n, masses, 2)
        M_age = np.clip(mg[np.argmin(np.sum(d ** 2, axis=-1), axis=-1)], emu.mass_range[0] + 0.01, emu.mass_range[1] - 0.01)   # (ages, n)
        pred = np.asarray(wind(jnp.asarray(M_age, jnp.float32), jnp.asarray(10.0 ** la, jnp.float32), A, B, Mw))  # (ages, grid, n, 7)
        chi2 = np.sum(((pred - y) / sigma) ** 2, axis=(-1, -2))
        i, j = np.unravel_index(np.argmin(chi2), chi2.shape)
        for k, v in (("M", M_age[i]), ("log_age", la[i]), ("a", float(A[j])), ("b", float(B[j])), ("m", float(Mw[j]))):
            start[k].append(v)
    start = {k: jnp.asarray(np.array(v), jnp.float32) for k, v in start.items()}
    start["feh"] = jnp.full((len(Y),), feh0, jnp.float32)
    return start


_COMPILED = {}


def run_nuts(model, keys, Y, args=(), n_warmup=500, n_samples=500, n_chains=4, target_accept=0.9, max_tree_depth=8,
             init_values=None, batch=None, cache_key=None):
    """NUTS for every data set in Y (R, ...): all realisations and chains in one compiled, vectorised call.
    The model is called as model(*args, y=...); `args` are the same for all data sets. With `cache_key`
    the compiled sampler is kept and used again by later calls with the same key and array shapes; the
    model must then get everything that changes between calls through `args`.
    Returns the samples {name: (R, chains, samples, ...)}, the sampler statistics and the seconds spent
    in the sampler (compilation included when it was compiled in this call)."""
    numpyro = import_numpyro()
    import jax
    from numpyro.infer import MCMC, NUTS, init_to_uniform, init_to_value

    def one(key, y, args, init):
        strategy = init_to_uniform() if init is None else init_to_value(values=init)
        kernel = NUTS(model, target_accept_prob=target_accept, dense_mass=True, max_tree_depth=max_tree_depth,
                      init_strategy=strategy)
        mcmc = MCMC(kernel, num_warmup=n_warmup, num_samples=n_samples, num_chains=n_chains, chain_method="vectorized",
                    progress_bar=False)
        mcmc.run(key, *args, y=y, extra_fields=("diverging", "num_steps", "accept_prob"))
        return mcmc.get_samples(group_by_chain=True), mcmc.get_extra_fields(group_by_chain=True)

    key = None if cache_key is None else (cache_key, n_warmup, n_samples, n_chains, target_accept, max_tree_depth, init_values is None)
    fresh = key not in _COMPILED
    f = _COMPILED.get(key) if not fresh else jax.jit(jax.vmap(one, in_axes=(0, 0, None, 0)))
    if key is not None:
        _COMPILED[key] = f
    batch = batch or len(Y)
    S, E, t0 = [], [], time.time()
    for i in range(0, len(Y), batch):
        sl = slice(i, i + batch)
        s, e = f(keys[sl], Y[sl], args, None if init_values is None else {k: v[sl] for k, v in init_values.items()})
        S.append({k: np.asarray(v) for k, v in s.items()})
        E.append({k: np.asarray(v) for k, v in e.items()})
    cat = lambda L: {k: np.concatenate([d[k] for d in L]) for k in L[0]}
    return cat(S), cat(E), dict(seconds=time.time() - t0, compiled=bool(fresh), calls=len(S))


def summarise(samples, extra, truth):
    """Per realisation and per scalar parameter: posterior mean, sd, quantiles, rank of the truth, r_hat, n_eff."""
    import_numpyro()
    from numpyro.diagnostics import effective_sample_size, gelman_rubin

    out = {}
    for name, true in truth.items():
        x = samples[name]                                                    # (R, chains, samples)
        flat = x.reshape(x.shape[0], -1)
        q = np.quantile(flat, QUANTILES, axis=1).T                           # (R, 5)
        out[name] = dict(truth=float(true), mean=flat.mean(1), sd=flat.std(1), q=q, rank=(flat < true).mean(1),
                         r_hat=np.array([gelman_rubin(xi) for xi in x]), n_eff=np.array([effective_sample_size(xi) for xi in x]))
    out["_sampler"] = dict(divergences=extra["diverging"].reshape(len(extra["diverging"]), -1).sum(1),
                           steps=extra["num_steps"].reshape(len(extra["num_steps"]), -1).mean(1),
                           accept=extra["accept_prob"].reshape(len(extra["accept_prob"]), -1).mean(1))
    return out


def coverage_line(summary, name):
    s = summary[name]
    q, t = s["q"], s["truth"]
    z = (s["mean"] - t) / s["sd"]
    return dict(truth=t, bias=float(np.mean(s["q"][:, 2] - t)), sd=float(np.median(s["sd"])), z_mean=float(z.mean()), z_rms=float(np.sqrt(np.mean(z ** 2))),
                cover68=float(np.mean((q[:, 1] <= t) & (t <= q[:, 3]))), cover95=float(np.mean((q[:, 0] <= t) & (t <= q[:, 4]))),
                r_hat_max=float(np.max(s["r_hat"])), n_eff_min=float(np.min(s["n_eff"])))


# --------------------------------------------------------------------------
# one configuration
# --------------------------------------------------------------------------
class Context:
    """Dataset, raw table and loaded emulators, shared by the configurations of one process."""

    def __init__(self, cache=None):
        import dataset_v2

        self.ds = dataset_v2.load()
        self.rot = Rotevol(self.ds, cache=cache)
        self.splits = dataset_v2.load_splits()
        self._emu, self._err = {}, {}

    def emulator(self, split):
        if split not in self._emu:
            from emulator_single_v2 import load_emulator
            self._emu[split] = load_emulator(split)
        return self._emu[split]

    def error(self, split, kind, all_outputs=False):
        if (split, kind, all_outputs) not in self._err:
            self._err[(split, kind, all_outputs)] = error_table(split, kind, all_outputs)
        return self._err[(split, kind, all_outputs)]


def run_name(cfg):
    return (f"{cfg['fit']}{'-afree' if cfg['free_a'] else ''}_{cfg['predictor']}_{tag_of(cfg['model_split'])}_err-{cfg['error']}"
            f"_a{cfg['a']:g}_b{cfg['b']:g}_m{cfg['m']:g}_feh{cfg['feh']:g}_age{cfg['age']:g}" + (f"_{cfg['tag']}" if cfg.get("tag") else ""))


def run_config(ctx, cfg, verbose=True):
    """Run one configuration (a dict, see `default_config`) and save it. Returns the summary."""
    import jax
    import jax.numpy as jnp
    import dataset_v2

    if cfg["fit"] == "full":                                                 # every input is free in this fit, a included
        cfg = dict(cfg, free_a=True)
    path = os.path.join(OUT, "runs", run_name(cfg) + ".npz")
    if os.path.isfile(path) and not cfg.get("overwrite"):
        if verbose:
            print(f"[skip] {os.path.basename(path)} exists", flush=True)
        return None
    t0 = time.time()
    ds, split = ctx.ds, cfg["model_split"]
    cl = make_cluster(ds, ctx.rot, cfg["a"], cfg["b"], cfg["m"], cfg["feh"], cfg["age"])
    emu = ctx.emulator(split)
    n, R = len(cl["M"]), int(cfg["realisations"])
    full_cov = cfg["error"] == "heldout-cov"
    if full_cov and cfg["fit"] != "wind":
        raise ValueError("the correlated error term is implemented for the fit of the wind parameters only")
    masses, table = ctx.error(split, cfg["error"])
    sig_fn = error_function(masses, table)
    sig_emu = np.asarray(jax.vmap(lambda M: sig_fn(M, cl["age"]))(jnp.asarray(cl["M"], jnp.float32)), np.float64)
    rng = np.random.default_rng(int(cfg["seed"]))
    noise = rng.standard_normal((R, n, 2))
    keys = jax.random.split(jax.random.PRNGKey(int(cfg["seed"])), R)
    free_a = bool(cfg["free_a"])
    truth = dict(a=cl["a"], b=cl["b"], m=cl["m"], c=cl["c"])
    if not free_a:
        del truth["a"]
    kw = dict(n_warmup=int(cfg["warmup"]), n_samples=int(cfg["samples"]), n_chains=int(cfg["chains"]),
              target_accept=float(cfg["target_accept"]), max_tree_depth=int(cfg["max_tree_depth"]), batch=cfg.get("batch"))

    if cfg["fit"] == "wind":
        if cfg["predictor"] == "emulator":
            mu_fn, data = emulator_prot(emu, cl)
            cache_key = ("wind", "emulator", emu.model_cfg["activation"])
        else:
            sp = dataset_v2.get_split(ctx.splits, split)
            mu_fn, data = interpolation_prot(ds, ctx.rot, np.concatenate([sp["train"], sp["val"]]), cl)
            cache_key = ("wind", "interpolation")
        box = {k: tuple(emu.wind_box[k]) for k in ("a", "b", "m")}
        sigma = jnp.asarray(np.sqrt(SIGMA_PROT ** 2 + sig_emu ** 2), jnp.float32)
        if full_cov:
            cov, n_vec = error_covariance(ds, split, cl)
            sig_emu = np.sqrt(np.diag(cov))                                  # what the summary reports
            sigma = jnp.asarray(np.linalg.cholesky(cov + SIGMA_PROT ** 2 * np.eye(n)), jnp.float32)
        Y = jnp.asarray(cl["truth"][None, :, 1] + SIGMA_PROT * noise[:, :, 1], jnp.float32)
        model_at_truth = np.asarray(jax.jit(mu_fn)(*(jnp.float32(cl[k]) for k in ("a", "b", "m")), data), np.float64)
        model = functools.partial(wind_model, mu_fn=mu_fn, box=box, free_a=free_a, full_cov=full_cov)
        samples, extra, timing = run_nuts(model, keys, Y, args=(data, sigma, jnp.float32(cl["a"])),
                                          cache_key=cache_key + (free_a, full_cov) + tuple(sorted(box.items())), **kw)
    elif cfg["fit"] == "full":
        if cfg["predictor"] != "emulator":
            raise ValueError("the fit of all outputs is implemented for the emulator only")
        truth.update(feh=cl["feh"], log_age=float(np.log10(cl["age"])))
        sig_all = error_function(*ctx.error(split, cfg["error"], all_outputs=True))
        sig_emu = np.asarray(jax.vmap(lambda M: sig_all(M, cl["age"]))(jnp.asarray(cl["M"], jnp.float32)), np.float64)      # (n, 7)
        noise = np.concatenate([noise, rng.standard_normal((R, n, 5))], axis=-1)       # Teff and Prot keep the noise of the other fits
        Y = jnp.asarray(cl["truth"][None] + SIGMA_ALL * noise, jnp.float32)            # (R, n, 7), in the order of the emulator
        log_age_range = tuple(float(v) for v in np.log10(AGE_RANGE))
        model_all = np.asarray(jax.jit(jax.vmap(lambda M: emu.predict(M, cl["feh"], cl["a"], cl["b"], cl["m"], cl["age"])))(
            jnp.asarray(cl["M"], jnp.float32)), np.float64)                            # (n, 7)
        model_at_truth = model_all[:, 1]
        full_meta = dict(outputs=list(OUTPUTS), truth_all=cl["truth"].tolist(), model_all_at_truth=model_all.tolist(),
                         sigma_obs_all_dex=SIGMA_ALL.tolist(), age_range_gyr=list(AGE_RANGE), feh_range=list(emu.feh_range))
        init = full_start(emu, Y, SIGMA_ALL, log_age_range)
        model = functools.partial(full_model, emu=emu, n=n, sigma_obs=jnp.asarray(SIGMA_ALL, jnp.float32), sigma_emu=sig_all,
                                  log_age_range=log_age_range)
        samples, extra, timing = run_nuts(model, keys, Y, init_values=init, cache_key=("full", split, cfg["error"], n), **kw)
    else:
        if cfg["predictor"] != "emulator":
            raise ValueError("the joint fit is implemented for the emulator only")
        truth.update(log_age=float(np.log10(cl["age"])))
        Y = jnp.asarray(cl["truth"][None, :, :2] + np.array([SIGMA_TEFF, SIGMA_PROT]) * noise, jnp.float32)
        prior = (float(np.log10(cl["age"]) + cfg["age_prior_sd"] * rng.standard_normal()) if cfg.get("shift_age_prior") else float(np.log10(cl["age"])),
                 float(cfg["age_prior_sd"]))
        model_at_truth = np.asarray(jax.jit(jax.vmap(lambda M: emu.predict(M, cl["feh"], cl["a"], cl["b"], cl["m"], cl["age"])))(
            jnp.asarray(cl["M"], jnp.float32)), np.float64)[:, 1]
        # start every star at the mass whose emulated Teff at the prior age matches the observed one
        mg = jnp.linspace(*emu.mass_range, 441)
        teff = np.asarray(jax.jit(jax.vmap(lambda M: emu.predict(M, cl["feh"], 1.5, 2.0, 0.3, 10.0 ** prior[0])[0]))(mg))
        M0 = np.asarray(mg)[np.argmin(np.abs(teff[None, None, :] - np.asarray(Y)[:, :, 0, None]), axis=-1)]
        M0 = jnp.asarray(np.clip(M0, emu.mass_range[0] + 0.01, emu.mass_range[1] - 0.01), jnp.float32)
        # and b and m at the best point of a coarse grid, for these masses and the prior age. Started far from the
        # data (with b = 2.5 for every cluster) single chains got stuck during the warm-up, some at the launch age.
        a0 = 1.5 if free_a else cl["a"]
        bg, mg2 = (np.linspace(lo + 0.03 * (hi - lo), hi - 0.03 * (hi - lo), k) for (lo, hi), k in ((emu.wind_box["b"], 28), (emu.wind_box["m"], 17)))
        bg, mg2 = (jnp.asarray(g.ravel(), jnp.float32) for g in np.meshgrid(bg, mg2, indexing="ij"))
        prot = jax.jit(jax.vmap(jax.vmap(jax.vmap(lambda M, b, m: emu.predict(M, cl["feh"], a0, b, m, 10.0 ** prior[0])[1], in_axes=(0, None, None)),
                                         in_axes=(None, 0, 0)), in_axes=(0, None, None)))(M0, bg, mg2)                     # (R, grid, n)
        best = np.argmin(np.sum((np.asarray(prot) - np.asarray(Y)[:, None, :, 1]) ** 2, axis=-1), axis=-1)
        init = dict(M=M0, log_age=jnp.full((R,), prior[0], jnp.float32), b=bg[best], m=mg2[best])
        if free_a:
            init["a"] = jnp.full((R,), 1.5)
        model = functools.partial(joint_model, emu=emu, feh=cl["feh"], n=n, sigma_prot=SIGMA_PROT, sigma_teff=SIGMA_TEFF, sigma_emu=sig_fn,
                                  log_age_sd=prior[1], free_a=free_a)
        # the emulator and the error table are fixed for a training run and an error treatment, so the sampler is compiled once for both
        samples, extra, timing = run_nuts(model, keys, Y, args=(jnp.float32(prior[0]), jnp.float32(cl["a"])), init_values=init,
                                          cache_key=("joint", split, cfg["error"], cl["feh"], n, prior[1], free_a), **kw)

    seconds = time.time() - t0
    summ = summarise(samples, extra, {k: truth[k] for k in truth})
    lines = {k: coverage_line(summ, k) for k in truth}
    stars = None
    if cfg["fit"] in ("joint", "full"):
        M = samples["M"].reshape(R, -1, n)                                   # (R, draws, n)
        zM = (M.mean(1) - cl["M"][None, :]) / M.std(1)
        qM = np.quantile(M, [0.16, 0.84, 0.025, 0.975], axis=1)
        stars = dict(z_rms=float(np.sqrt(np.mean(zM ** 2))), bias=float(np.mean(M.mean(1) - cl["M"][None, :])), sd=float(np.median(M.std(1))),
                     cover68=float(np.mean((qM[0] <= cl["M"]) & (cl["M"] <= qM[1]))), cover95=float(np.mean((qM[2] <= cl["M"]) & (cl["M"] <= qM[3]))))
    meta = dict(cfg=cfg, cluster={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cl.items() if k != "truth"},
                truth_logProt=cl["truth"][:, 1].tolist(), model_logProt_at_truth=model_at_truth.tolist(),
                model_error_at_truth_dex=(model_at_truth - cl["truth"][:, 1]).tolist(), sigma_emu_dex=sig_emu.tolist(),
                sigma_obs_dex=float(SIGMA_PROT), seconds=seconds, sampler_seconds=timing["seconds"], sampler_compiled_in_this_run=timing["compiled"],
                coverage=lines, masses=stars,
                divergences_per_run=float(np.mean(summ["_sampler"]["divergences"])),
                runs_with_divergences=float(np.mean(summ["_sampler"]["divergences"] > 0)),
                gradient_evaluations_per_draw=float(np.mean(summ["_sampler"]["steps"])), device=jax.devices()[0].platform)
    if cfg["fit"] == "full":
        meta.update(full_meta)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keep = min(R, int(cfg.get("keep", 4)))                                   # full chains of the first few realisations
    arrays = {f"{k}__{f}": v for k, d in summ.items() for f, v in d.items() if isinstance(v, np.ndarray)}
    arrays.update({f"samples__{k}": samples[k][:keep].astype(np.float32) for k in samples})
    np.savez_compressed(path, meta=json.dumps(meta), Y=np.asarray(Y), **arrays)
    if verbose:
        e = np.abs(meta["model_error_at_truth_dex"])
        print(f"[{run_name(cfg)}] {R} realisations, {seconds:.0f} s ({timing['seconds']:.0f} s in the sampler{', compiled' if timing['compiled'] else ''}) on {meta['device']}; "
              f"model error at the truth: median {np.median(e):.4f}, max {e.max():.4f} dex; "
              f"sigma_emu median {np.median(sig_emu):.4f} dex; divergent runs {meta['runs_with_divergences']:.0%}; "
              f"{meta['gradient_evaluations_per_draw']:.1f} gradient evaluations per draw", flush=True)
        for k, s in lines.items():
            print(f"     {k:8s} truth {s['truth']:7.3f}  bias {s['bias']:+.4f}  sd {s['sd']:.4f}  z {s['z_mean']:+.2f} (rms {s['z_rms']:.2f})  "
                  f"68%: {s['cover68']:.2f}  95%: {s['cover95']:.2f}  r_hat <= {s['r_hat_max']:.3f}  n_eff >= {s['n_eff_min']:.0f}", flush=True)
        if stars:
            print(f"     masses   bias {stars['bias']:+.4f}  sd {stars['sd']:.4f}  z rms {stars['z_rms']:.2f}  68%: {stars['cover68']:.2f}  95%: {stars['cover95']:.2f}", flush=True)
    return meta


def default_config(**over):
    cfg = dict(fit="wind", free_a=False, predictor="emulator", model_split="lovo/b/2", error="none", a=1.0, b=2.0, m=0.3, feh=0.0, age=0.6,
               realisations=20, warmup=500, samples=500, chains=4, target_accept=0.9, max_tree_depth=8, seed=0, age_prior_sd=0.04, tag=None)
    cfg.update({k: v for k, v in over.items() if v is not None})
    return cfg


# --------------------------------------------------------------------------
# sets of configurations
# --------------------------------------------------------------------------
def config_set(name, ages=(0.6, 2.5), fehs=(0.0,)):
    """Named sets. Truths avoid m = 0.1 and 0.5 at the edges of the grid, where the prior cuts the posterior."""
    out = []
    if name == "heldout_b":            # the emulator has never seen the true b
        for b in (1.0, 2.0, 3.0, 4.0):
            for a in (1.0, 2.0):
                for m in (0.2, 0.3, 0.4):
                    out += [dict(model_split=f"lovo/b/{b:g}", a=a, b=b, m=m, feh=f, age=t) for f in fehs for t in ages]
    elif name == "heldout_m":          # the emulator has never seen the true m
        for m in (0.2, 0.3, 0.4):
            for a in (1.0, 2.0):
                for b in (1.0, 2.0, 3.0, 4.0):
                    out += [dict(model_split=f"lovo/m/{m:g}", a=a, b=b, m=m, feh=f, age=t) for f in fehs for t in ages]
    elif name == "grid":               # the released emulator at grid values (most of these tracks were in its training set)
        for b in (1.0, 2.0, 3.0, 4.0):
            for a in (1.0, 2.0):
                for m in (0.2, 0.3, 0.4):
                    out += [dict(model_split="random", a=a, b=b, m=m, feh=f, age=t) for f in fehs for t in ages]
    elif name == "corner":             # the fits that are drawn one by one, with a corner plot of the free inputs (mock_figures_v2.fig_fits), with longer chains
        star = dict(feh=0.0, age=0.6, m=0.3, realisations=1, warmup=1000, samples=2500, max_tree_depth=8, tag="corner")
        out = [dict(star, model_split="random", error="val", a=1.0, b=2.0),
               dict(star, model_split="lovo/b/2", error="none", a=1.0, b=2.0), dict(star, model_split="lovo/b/2", error="heldout", a=1.0, b=2.0),
               dict(star, model_split="lovo/b/3", error="none", a=2.0, b=3.0), dict(star, model_split="lovo/b/3", error="heldout", a=2.0, b=3.0),
               dict(star, model_split="random", error="val", a=1.0, b=2.0, free_a=True),
               dict(star, model_split="random", error="val", a=1.0, b=2.0, fit="joint"),
               dict(star, model_split="random", error="val", a=1.0, b=2.0, fit="full", free_a=True, feh=0.1)]     # [Fe/H] free: truth inside its range
    else:
        raise ValueError(f"unknown set {name}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cpu", action="store_true")
    common.add_argument("--cache", default=os.path.join(HERE, ".cache_v2", "master_Prot0.npy"), help=".npy cache of the raw table")
    common.add_argument("--fit", choices=["wind", "joint", "full"], default=None)
    common.add_argument("--free-a", action="store_true", help="sample a as well (default: a is known and fixed at its true value)")
    common.add_argument("--predictor", choices=["emulator", "interpolation"], default=None)
    common.add_argument("--error", choices=["none", "val", "heldout", "heldout-cov"], default=None)
    common.add_argument("--realisations", type=int, default=None)
    common.add_argument("--warmup", type=int, default=None)
    common.add_argument("--samples", type=int, default=None)
    common.add_argument("--chains", type=int, default=None)
    common.add_argument("--target-accept", type=float, default=None)
    common.add_argument("--max-tree-depth", type=int, default=None)
    common.add_argument("--seed", type=int, default=None)
    common.add_argument("--batch", type=int, default=None, help="realisations per compiled call (default: all)")
    common.add_argument("--tag", default=None)
    common.add_argument("--overwrite", action="store_true")
    r = sub.add_parser("run", parents=[common], help="one configuration")
    r.add_argument("--model-split", default=None)
    for k in ("a", "b", "m", "feh", "age"):
        r.add_argument(f"--{k}", type=float, default=None)
    s = sub.add_parser("sweep", parents=[common], help="every configuration of a named set")
    s.add_argument("--set", required=True, choices=["heldout_b", "heldout_m", "grid", "corner"],
                   help="corner: the eight fits that are drawn one by one (fit_*.png), with longer chains, saved with the tag 'corner'")
    s.add_argument("--ages", type=float, nargs="*", default=[0.6, 2.5])
    s.add_argument("--fehs", type=float, nargs="*", default=[0.0])
    s.add_argument("--part", default=None, help="i/n: run the i-th of n slices of the set (for several processes)")
    for k in ("a", "b", "m"):
        s.add_argument(f"--true-{k}", type=float, nargs="*", default=None, help=f"keep only the clusters of the set with these true values of {k}")
    s.add_argument("--variants", nargs="*", default=None, metavar="PREDICTOR:ERROR",
                   help="several combinations in one process, for example emulator:none emulator:heldout interpolation:none "
                        "(default: the one given by --predictor and --error)")
    p = sub.add_parser("report", help="tables and figures from the saved runs (mock_report_v2.py; no sampling, no GPU)")
    p.add_argument("--tag", default=None)
    p.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    if args.cmd == "report":
        import mock_report_v2
        mock_report_v2.run(args.tag, not args.no_figures)
        return
    import train_prot_v2 as tp
    tp.select_device(args.cpu)
    over = {k: getattr(args, k) for k in ("fit", "predictor", "error", "realisations", "warmup", "samples", "chains", "target_accept",
                                          "max_tree_depth", "seed", "batch", "tag")}
    over["overwrite"] = args.overwrite or None
    over["free_a"] = args.free_a or None
    ctx = Context(args.cache)
    if args.cmd == "run":
        over.update({k: getattr(args, k) for k in ("model_split", "a", "b", "m", "feh", "age")})
        run_config(ctx, default_config(**over))
        return
    todo = config_set(args.set, tuple(args.ages), tuple(args.fehs))
    for k in ("a", "b", "m"):
        if getattr(args, f"true_{k}"):
            todo = [c for c in todo if any(np.isclose(c[k], v) for v in getattr(args, f"true_{k}"))]
    if args.part:
        i, n = (int(x) for x in args.part.split("/"))
        todo = todo[i - 1::n]
    variants = [v.split(":") for v in args.variants] if args.variants else [(None, None)]
    done = 0
    for predictor, error in variants:
        for c in todo:
            done += 1
            print(f"--- {done}/{len(todo) * len(variants)}", flush=True)
            given = {k: v for k, v in over.items() if v is not None}             # the command line wins over the set
            cfg = default_config(**{**c, **given, **({"predictor": predictor, "error": error} if predictor else {})})
            try:
                run_config(ctx, cfg)
            except Exception as err:                      # one failed cluster must not stop the sweep
                print(f"[failed] {run_name(cfg)}: {type(err).__name__}: {err}", flush=True)


if __name__ == "__main__":
    main()
