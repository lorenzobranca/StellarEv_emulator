#!/usr/bin/env python
"""Gradients of the emulator: automatic differentiation against finite differences of the emulator
and against the Rotevol tracks.

1. Against the emulator itself. The Jacobian of the seven outputs with respect to the six inputs
   (M, [Fe/H], a, b, m, age) from jax.jacfwd and jax.jacrev, against central finite differences of
   the emulator, at random stars and ages, in double precision.

2. Against Rotevol, for log Prot. Rotevol was run at grid values of the wind parameters only, so its
   derivative is not known directly. Three comparisons are possible:

   direction   Prot depends on (a, b) only through c = 4mb + a - 2ma. In Rotevol therefore
               (dlogProt/da) / (1 - 2m) = (dlogProt/db) / (4m) = dlogProt/dc at fixed m, exactly.
               The two sides are compared for the emulator.
   size in c   At fixed star, age and m the grid has up to 12 values of c. A spline through the
               Rotevol log Prot at these values gives dlogProt/dc at the interior ones. Two
               splines are used (monotone cubic and not-a-knot cubic, both in ln c); their
               difference says how well the reference itself is known.
   b and m     Difference quotient of Rotevol between two neighbouring grid values of b (or m),
               everything else fixed, against the same quotient of the emulator and against the
               emulator's derivative at the midpoint, which is a value of b (or m) between grid
               values.

    python check_gradients_v2.py --cpu                       # the released emulator (random split)
    python check_gradients_v2.py --cpu --split lovo/b/2      # an emulator that never saw b = 2

Ages after the launch only (before it Prot is the constant launch period). Tracks at the fully
convective transition and the anomalous ones are left out. Results go to inference_v2/: a text
report, the same numbers as .json, and the compared values as .npz (mock_figures_v2.py draws them).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inference_v2")
AGES = np.array([0.1, 0.3, 0.6, 1.0, 2.5, 4.5, 8.0])          # Gyr
INPUTS = ("M", "FeH", "a", "b", "m", "age")


def rotevol_logprot(rot, t, ages):
    """log10 Prot of grid track `t` at `ages` (Gyr) from the raw rows, linear in log age; NaN outside the track."""
    key = tuple(np.round([rot.tr[k][t] for k in ("M", "FeH", "a", "b", "m")], 9))
    i, j = rot.lookup[key]
    blk = np.asarray(rot.data[i:j])
    blk = blk[blk[:, rot.col["age"]] > 0.0]
    la, lp = np.log10(blk[:, rot.col["age"]]), np.log10(blk[:, rot.rc[0]])
    x = np.log10(ages)
    return np.where((x >= la[0]) & (x <= la[-1]), np.interp(x, la, lp), np.nan)


def stats(x):
    x = np.abs(np.asarray(x, float))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0, median=None, q90=None, q99=None, max=None)
    return dict(n=int(len(x)), median=float(np.median(x)), q90=float(np.quantile(x, 0.9)), q99=float(np.quantile(x, 0.99)),
                max=float(x.max()))


def fmt(s, scale=1.0):
    if not s["n"]:
        return "no points"
    return f"{s['median'] * scale:.4f} / {s['q90'] * scale:.4f} / {s['q99'] * scale:.4f}   (n = {s['n']})"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="random", help="training run of the emulator (default: the released one)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache_v2", "master_Prot0.npy"), help=".npy cache of the raw table")
    ap.add_argument("--n-fd", type=int, default=300, help="random points of the finite-difference check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    import train_prot_v2 as tp
    tp.select_device(args.cpu)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.interpolate import CubicSpline, PchipInterpolator
    import dataset_v2
    from emulator_single_v2 import load_emulator
    from mock_inference_v2 import Rotevol

    ds = dataset_v2.load()
    tr = ds["tracks"]
    emu = load_emulator(args.split)
    split = dataset_v2.get_split(dataset_v2.load_splits(), args.split)
    seen = np.zeros(len(tr["M"]), bool)
    seen[np.concatenate([split["train"], split["val"]])] = True
    lines, res = [], dict(split=args.split, ages=AGES.tolist())

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Gradient check of the emulator trained on the split '{args.split}' (double precision, {jax.devices()[0].platform})")

    # ---- 1. automatic differentiation against finite differences of the emulator -------------------------
    rng = np.random.default_rng(args.seed)
    n = args.n_fd
    q = np.column_stack([rng.uniform(*emu.mass_range, n), rng.uniform(*emu.feh_range, n), rng.uniform(*emu.wind_box["a"], n),
                         rng.uniform(*emu.wind_box["b"], n), rng.uniform(*emu.wind_box["m"], n), np.zeros(n)])
    end = np.asarray(jax.jit(jax.vmap(emu.end_age))(jnp.asarray(q[:, 0]), jnp.asarray(q[:, 1])))
    q[:, 5] = 10.0 ** rng.uniform(np.log10(0.06), np.log10(0.98 * np.minimum(end, 13.8)))
    f = jax.jit(jax.vmap(lambda v: emu.predict(*v)))
    jf = np.asarray(jax.jit(jax.vmap(jax.jacfwd(lambda v: emu.predict(*v))))(jnp.asarray(q)))          # (n, 7, 6)
    jr = np.asarray(jax.jit(jax.vmap(jax.jacrev(lambda v: emu.predict(*v))))(jnp.asarray(q)))
    fd = np.zeros_like(jf)
    for k in range(6):
        h = 1e-6 * np.maximum(np.abs(q[:, k]), 1e-2)
        qp, qm = q.copy(), q.copy()
        qp[:, k] += h
        qm[:, k] -= h
        fd[:, :, k] = (np.asarray(f(jnp.asarray(qp))) - np.asarray(f(jnp.asarray(qm)))) / (2 * h)[:, None]
    scale = np.maximum(1.0, np.abs(jf).max(axis=(1, 2)))                                                # per point
    rel = np.abs(jf - fd).max(axis=(1, 2)) / scale
    res["finite_differences"] = dict(n=n, forward_vs_reverse_max=float(np.abs(jf - jr).max()), rel=stats(rel),
                                     rel_by_input={k: float((np.abs(jf - fd)[:, :, i].max(axis=1) / scale).max()) for i, k in enumerate(INPUTS)},
                                     largest_derivative=float(np.abs(jf).max()))
    say()
    say(f"1. jax against central finite differences of the emulator, {n} random stars and ages (0.06 Gyr to the end of the track),")
    say("   all 7 outputs with respect to all 6 inputs. Difference relative to the largest derivative of the point (or 1):")
    say(f"   median {np.median(rel):.1e}, 99th percentile {np.quantile(rel, 0.99):.1e}, maximum {rel.max():.1e}")
    say("   maximum by input: " + ", ".join(f"{k} {v:.1e}" for k, v in res["finite_differences"]["rel_by_input"].items()))
    say(f"   forward mode against reverse mode: largest difference {np.abs(jf - jr).max():.1e}")

    # ---- 2. against Rotevol --------------------------------------------------------------------------------
    rot = Rotevol(ds, cache=args.cache)
    regular = np.flatnonzero(~tr["anomalous"] & ~tr["fc_transition"])
    truth = np.full((len(tr["M"]), len(AGES)), np.nan)
    for t in regular:
        truth[t] = rotevol_logprot(rot, t, AGES)
    logp = lambda M, fe, a, b, m, age: emu.predict(M, fe, a, b, m, age)[1]
    val_grad = jax.jit(jax.vmap(jax.vmap(jax.value_and_grad(lambda w, M, fe, age: logp(M, fe, w[0], w[1], w[2], age)),
                                         in_axes=(None, None, None, 0)), in_axes=(0, 0, 0, None)))

    def emulate(M, fe, a, b, m):
        """log Prot (n, n_age) and its derivatives with respect to (a, b, m), (n, n_age, 3)."""
        w = jnp.asarray(np.column_stack([a, b, m]))
        v, g = val_grad(w, jnp.asarray(M), jnp.asarray(fe), jnp.asarray(AGES))
        return np.asarray(v), np.asarray(g)

    E, G = emulate(*(tr[k] for k in ("M", "FeH", "a", "b", "m")))                                       # all grid tracks
    ok = np.isfinite(truth)
    m_all = tr["m"][:, None] * np.ones_like(truth)

    # direction
    with np.errstate(divide="ignore", invalid="ignore"):
        via_b = G[:, :, 1] / (4.0 * m_all)
        via_a = np.where(np.isclose(m_all, 0.5), np.nan, G[:, :, 0] / (1.0 - 2.0 * m_all))
    d = np.where(ok, via_a - via_b, np.nan)
    # derivative in a along the line of constant c and m, on which b changes by -(1 - 2m) / (4m) per unit a
    along = np.where(ok, G[:, :, 0] - G[:, :, 1] * (1.0 - 2.0 * m_all) / (4.0 * m_all), np.nan)
    res["direction"] = dict(abs=stats(d), size=stats(np.where(ok, via_b, np.nan)),
                            rel=stats(d / np.where(np.abs(via_b) > 1e-3, via_b, np.nan)),
                            da_at_m05=stats(np.where(ok & np.isclose(m_all, 0.5), G[:, :, 0], np.nan)),
                            along_constant_c=stats(along),
                            along_constant_c_by_age={f"{a:g}": stats(along[:, j]) for j, a in enumerate(AGES)})
    say()
    say("2. Against Rotevol, log Prot, regular grid tracks at " + ", ".join(f"{a:g}" for a in AGES) + " Gyr. Median / 90th / 99th percentile.")
    say()
    say("   Direction: dlogProt/dc computed from the derivative in a and from the derivative in b (equal in Rotevol)")
    say(f"     |dlogProt/dc| itself                 {fmt(res['direction']['size'])}   dex per unit c")
    say(f"     difference of the two                {fmt(res['direction']['abs'])}   dex per unit c")
    say(f"     relative difference                  {fmt(res['direction']['rel'])}")
    say(f"     |dlogProt/da| at m = 0.5 (0 in Rotevol)  {fmt(res['direction']['da_at_m05'])}   dex per unit a")
    say(f"     |dlogProt/da| at constant c and m (0 in Rotevol)  {fmt(res['direction']['along_constant_c'])}   dex per unit a")
    say("       by age: " + ";  ".join(f"{a} Gyr {s['median']:.4f} / {s['q90']:.4f}" for a, s in res['direction']['along_constant_c_by_age'].items()))

    # size in c: splines through the Rotevol values at fixed star, age and m
    ref_p, ref_c = np.full_like(truth, np.nan), np.full_like(truth, np.nan)
    groups = {}
    for t in regular:
        groups.setdefault((int(tr["struct_id"][t]), round(float(tr["m"][t]), 6)), []).append(t)
    for members in groups.values():
        members = np.array(members)
        for j in range(len(AGES)):
            use = members[ok[members, j]]
            c, first = np.unique(np.round(tr["c"][use], 6), return_index=True)
            if len(c) < 6:
                continue
            use, x, y = use[first], np.log(c), truth[use[first], j]
            dp, dc = PchipInterpolator(x, y).derivative()(x) / c, CubicSpline(x, y).derivative()(x) / c
            for k in range(1, len(c) - 1):                                                              # interior values of c
                twins = members[np.isclose(tr["c"][members], c[k]) & ok[members, j]]
                ref_p[twins, j], ref_c[twins, j] = dp[k], dc[k]
    ref = 0.5 * (ref_p + ref_c)
    unseen = ~seen[:, None] & np.isfinite(ref)
    res["size_in_c"] = dict(reference=stats(ref), reference_uncertainty=stats(ref_p - ref_c), error=stats(via_b - ref),
                            error_unseen_tracks=stats(np.where(unseen, via_b - ref, np.nan)),
                            rel_error=stats((via_b - ref) / np.where(np.abs(ref) > 1e-3, ref, np.nan)),
                            rel_error_unseen_tracks=stats(np.where(unseen, (via_b - ref) / np.where(np.abs(ref) > 1e-3, ref, np.nan), np.nan)),
                            rel_reference_uncertainty=stats((ref_p - ref_c) / np.where(np.abs(ref) > 1e-3, ref, np.nan)))
    by_age = {}
    for j, age in enumerate(AGES):
        by_age[f"{age:g}"] = dict(reference=stats(ref[:, j]), reference_uncertainty=stats((ref_p - ref_c)[:, j]), error=stats((via_b - ref)[:, j]),
                                  error_unseen_tracks=stats(np.where(unseen[:, j], (via_b - ref)[:, j], np.nan)))
    res["size_in_c"]["by_age"] = by_age
    say()
    say("   Size: dlogProt/dc of the emulator against the derivative of a spline through the Rotevol values (interior values of c)")
    say(f"     |dlogProt/dc| of Rotevol             {fmt(res['size_in_c']['reference'])}   dex per unit c")
    say(f"     difference between the two splines   {fmt(res['size_in_c']['reference_uncertainty'])}")
    say(f"     emulator minus Rotevol               {fmt(res['size_in_c']['error'])}")
    say(f"     the same, tracks not used in training {fmt(res['size_in_c']['error_unseen_tracks'])}")
    say(f"     relative: splines                    {fmt(res['size_in_c']['rel_reference_uncertainty'])}")
    say(f"     relative: emulator minus Rotevol     {fmt(res['size_in_c']['rel_error'])}")
    say(f"     relative, tracks not used in training {fmt(res['size_in_c']['rel_error_unseen_tracks'])}")
    say("     by age (emulator minus Rotevol | the two splines | tracks not used in training), dex per unit c:")
    for age, s in by_age.items():
        say(f"       {age:>4s} Gyr   {fmt(s['error'])} | {fmt(s['reference_uncertainty'])} | {fmt(s['error_unseen_tracks'])}")

    # difference quotients between neighbouring grid values of b and of m
    res["quotients"] = {}
    points = dict(ages=AGES, along_constant_c=along[np.isfinite(along)], dc_emulator=via_b[np.isfinite(ref)], dc_rotevol=ref[np.isfinite(ref)],
                  dc_spline_difference=(ref_p - ref_c)[np.isfinite(ref)])
    index = {tuple(np.round([tr[k][t] for k in ("struct_id", "a", "b", "m")], 6)): t for t in regular}
    for par, pos in (("b", 2), ("m", 3)):
        values = np.unique(tr[par])
        lo, hi = [], []
        for key, t in index.items():
            k = np.searchsorted(values, key[pos])
            if k + 1 < len(values):
                other = list(key)
                other[pos] = round(float(values[k + 1]), 6)
                if tuple(other) in index:
                    lo.append(t)
                    hi.append(index[tuple(other)])
        lo, hi = np.array(lo), np.array(hi)
        step = (tr[par][hi] - tr[par][lo])[:, None]
        q_rot, q_emu = (truth[hi] - truth[lo]) / step, (E[hi] - E[lo]) / step
        mid = {k: tr[k][lo].copy() for k in ("M", "FeH", "a", "b", "m")}
        mid[par] = 0.5 * (tr[par][lo] + tr[par][hi])
        g_mid = emulate(*(mid[k] for k in ("M", "FeH", "a", "b", "m")))[1][:, :, 1 if par == "b" else 2]
        res["quotients"][par] = dict(pairs=int(len(lo)), size=stats(q_rot), quotient_error=stats(q_emu - q_rot), midpoint_error=stats(g_mid - q_rot),
                                     midpoint_minus_own_quotient=stats(np.where(np.isfinite(q_rot), g_mid - q_emu, np.nan)),
                                     by_interval={f"{values[k]:g}-{values[k + 1]:g}": dict(
                                         size=stats(q_rot[np.isclose(tr[par][lo], values[k])]),
                                         quotient_error=stats((q_emu - q_rot)[np.isclose(tr[par][lo], values[k])]),
                                         midpoint_error=stats((g_mid - q_rot)[np.isclose(tr[par][lo], values[k])]))
                                         for k in range(len(values) - 1)})
        r = res["quotients"][par]
        keep = np.isfinite(q_rot)
        points[f"quotient_{par}_rotevol"], points[f"quotient_{par}_emulator"], points[f"midpoint_{par}_emulator"] = q_rot[keep], q_emu[keep], g_mid[keep]
        say()
        say(f"   Difference quotient of log Prot between neighbouring grid values of {par} ({len(lo)} pairs of tracks), dex per unit {par}")
        say(f"     |quotient| of Rotevol                          {fmt(r['size'])}")
        say(f"     emulator quotient minus Rotevol quotient       {fmt(r['quotient_error'])}")
        say(f"     emulator derivative at the midpoint minus Rotevol quotient   {fmt(r['midpoint_error'])}")
        say(f"     emulator derivative at the midpoint minus its own quotient   {fmt(r['midpoint_minus_own_quotient'])}")
        for name, s in r["by_interval"].items():
            say(f"       {par} = {name:8s} |quotient| {fmt(s['size'])};  derivative at the midpoint minus quotient {fmt(s['midpoint_error'])}")

    os.makedirs(OUT, exist_ok=True)
    tag = args.split.replace("/", "_")
    with open(os.path.join(OUT, f"gradient_check_{tag}.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, f"gradient_check_{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    np.savez_compressed(os.path.join(OUT, f"gradient_check_{tag}.npz"), **{k: np.asarray(v, np.float32) for k, v in points.items()})   # for the figure
    print(f"\nwritten: inference_v2/gradient_check_{tag}.txt, .json and .npz")


if __name__ == "__main__":
    main()
