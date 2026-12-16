#!/usr/bin/env python
"""Exact test of an emulator at values of a that are not in the grid.

The grid has two values of a (1 and 2). Rotevol itself tells what a star with an a in between
does, without a new run: Prot depends on (a, b, m) only through c = 4mb + a - 2ma, so a star
(a', b', m) with the c of a grid track has that track's Prot, and its four structure outputs do
not depend on the wind parameters at all. Bcor and Mdot follow from the wind relations of
wind_relations_v2.py, in which b and a enter linearly.

For every test track of the random split and each a' asked for, the emulator is evaluated at
(a', b') with b' = (c - a'(1 - 2m)) / (4m) (tracks whose b' leaves the grid range are skipped)
and compared with that truth at the track's grid ages, for ages >= 0.1 Gyr, regular tracks.

    python check_offgrid_a_v2.py                              # official emulator (one output model)
    python check_offgrid_a_v2.py --tag auga                   # a training run with another suffix
    python check_offgrid_a_v2.py --design hybrid              # tables, Prot network, wind relations
    python check_offgrid_a_v2.py --design submitted           # first submission, on its own test tracks

Runs on the CPU. Output: offgrid_a[_<tag>].txt and .json in the evaluation folder of the design.
"""

import argparse
import json
import os
import sys
import warnings

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["Teff", "Prot", "Bcor", "Patm", "tau_cz", "Mdot", "L"]
PAR = ("M", "FeH", "a", "b", "m")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", choices=["single", "hybrid", "submitted"], default="single")
    ap.add_argument("--tag", default=None, help="suffix of the training run's folder (design single)")
    ap.add_argument("--a", nargs="*", type=float, default=[1.25, 1.5, 1.75])
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache_v2", "master_Prot0.npy"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.chdir(HERE)
    sys.path.insert(0, HERE)
    warnings.filterwarnings("ignore")
    import jax
    import jax.numpy as jnp
    import dataset_v2
    import wind_relations_v2 as wind
    from emulator_v2 import truth_at_nodes

    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR, mmap=False)
    tr, s = ds["tracks"], ds["structure"]
    B = 16
    if args.design == "submitted":
        import importlib
        import compare_final_v2 as cf
        test = cf.submitted_test_tracks(cf.RawRows(ds, None, args.cache if os.path.isfile(args.cache) else None))[0]
        P = importlib.import_module("make_inferences_log").CombinedPredictor(output_mode="physical")
        predict = lambda par, ages: np.asarray(P.predict(np.column_stack(par).astype(np.float32), target_time=ages)["query_output"])
        what = "first submission (log-time model), test tracks of its own split"
    else:
        if args.design == "single":
            from emulator_single_v2 import load_emulator
            emu = load_emulator("random", tag=args.tag)
            what = "one output model" + (f" (run '{args.tag}')" if args.tag else "") + ", test tracks of the random split"
        else:
            from emulator_v2 import load_emulator
            emu = load_emulator("random")
            what = "tables, Prot network and wind relations, test tracks of the random split"
        test = dataset_v2.get_split(dataset_v2.load_splits(ds["directory"]), "random")["test"]
        f = jax.jit(jax.vmap(jax.vmap(emu.predict, in_axes=(None,) * 5 + (0,))))
        predict = lambda par, ages: np.asarray(f(*[jnp.asarray(v) for v in par], jnp.asarray(ages)), np.float64)
    test = np.sort(test[~tr["fc_transition"][test]])
    truth, age = truth_at_nodes(ds, test)
    nodes = np.arange(0, age.shape[1], 7)
    b_lo, b_hi = float(tr["b"].min()), float(tr["b"].max())

    lines = [f"Exact test at off-grid a: {what}", "|error| in dex, ages >= 0.1 Gyr, regular tracks; median / 90th / 99th percentile", ""]
    J = dict(design=args.design, tag=args.tag, results={})
    for a_new in [None] + list(args.a):
        E, n_used = [], 0
        for i in range(0, len(test), B):
            t = test[i:i + B]
            n = len(t)
            M, feh, a, b, m, c = (tr[k][t] for k in (*PAR, "c"))
            a2 = a if a_new is None else np.full(n, a_new)
            b2 = b if a_new is None else (c - a2 * (1.0 - 2.0 * m)) / (4.0 * m)
            ok = (b2 >= b_lo) & (b2 <= b_hi)
            ages, y = age[i:i + B][:, nodes], truth[i:i + B][:, nodes].copy()
            g = np.minimum(y[..., 4] - y[..., 1], wind.X_SAT) - wind.X_SUN
            y[..., 2] += (b2 - b)[:, None] * g                      # log Bcor is linear in b
            y[..., 5] += (a2 - a)[:, None] * g                      # log Mdot is linear in a
            par, ages_in = [M, feh, a2, b2, m], ages
            if n < B:                                               # fixed batch shape: one compilation
                par = [np.concatenate([v, np.repeat(v[-1:], B - n)]) for v in par]
                ages_in = np.concatenate([ages, np.repeat(ages[-1:], B - n, axis=0)])
            pred = predict(par, ages_in)[:n]
            sel = (ages >= 0.1) & ((ages - ds["t_launch"]) >= s["first_raw_tau"][tr["struct_id"][t]][:, None]) & ok[:, None]
            E.append(np.abs(pred - y)[sel])
            n_used += int(ok.sum())
        e = np.concatenate(E)
        label = "grid value (1 or 2)" if a_new is None else f"{a_new:g}"
        q = np.quantile(e, [.5, .9, .99], axis=0)                   # (3, 7)
        J["results"][label] = dict(n_tracks=n_used, **{name: dict(q50=float(q[0, k]), q90=float(q[1, k]), q99=float(q[2, k]))
                                                         for k, name in enumerate(NAMES)})
        lines.append(f"a = {label} ({n_used} tracks)")
        lines += [f"   {name:7s} {q[0, k]:.4f} / {q[1, k]:.4f} / {q[2, k]:.4f}" for k, name in enumerate(NAMES)]
        lines.append("")
        print("\n".join(lines[-9:]), flush=True)
    out = args.out or os.path.join(HERE, "evaluation_v2" + ("_single" if args.design == "single" else ""))
    os.makedirs(out, exist_ok=True)
    name = "offgrid_a" + ("_submitted" if args.design == "submitted" else "") + (f"_{args.tag}" if args.tag else "")
    with open(os.path.join(out, name + ".txt"), "w") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(out, name + ".json"), "w") as fh:
        json.dump(J, fh, indent=1)
    print("saved", os.path.join(out, name + ".txt"))


if __name__ == "__main__":
    main()
