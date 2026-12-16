#!/usr/bin/env python
"""The emulator against the raw Rotevol table, with no resampled grid in between.

evaluate_v2.py compares the emulator with the dataset, that is, with the Rotevol tracks after
they have been resampled on the pseudo-time grid. This script goes back to the source: every
test track of a split is predicted at the ages of its own rows in master_Prot0.dat and
compared with the values in those rows, for all seven outputs. The emulator of a split only
uses what the split allows (as in evaluate_v2.py).

    python evaluate_raw_v2.py --cpu --cache .cache_v2/master_Prot0.npy                 # every split
    python evaluate_raw_v2.py --cpu --cache .cache_v2/master_Prot0.npy --splits random
    python evaluate_raw_v2.py --cpu --cache .cache_v2/master_Prot0.npy --design hybrid    # comparison version

--design single (default, official) is the time model with one output model for all seven outputs
and writes to evaluation_v2_single/; --design hybrid is the version with structure tables, a Prot
network and closed-form wind relations and writes to evaluation_v2/.

Every raw row between the common start age and the end of the track counts, including the
first rows after the launch. Rows past the end of the emulated track are left out and counted.
Output: raw_report.txt and raw_report.json in the folder of the design.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHANNELS = ["logTeff", "logProt", "logBcor", "logPatm", "logtau_cz", "logMdot", "logL"]
NAMES = ["Teff", "Prot", "Bcor", "Patm", "tau_cz", "Mdot", "L"]
GROUPS = [("Random split", lambda s: s == "random"), ("Held-out mass", lambda s: s.startswith("lovo/M/")),
          ("Held-out [Fe/H]", lambda s: s.startswith("lovo/FeH/")), ("Held-out b", lambda s: s.startswith("lovo/b/")),
          ("Held-out m", lambda s: s.startswith("lovo/m/"))]


def qs(e):
    if len(e) == 0:
        return None
    q = np.quantile(e, [.5, .9, .99])
    return dict(n=int(len(e)), q50=float(q[0]), q90=float(q[1]), q99=float(q[2]), max=float(e.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--raw", default=None, help="raw master table (default: as data_maker_v2.py)")
    ap.add_argument("--cache", default=None, help=".npy cache of the raw table")
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--design", choices=["single", "hybrid"], default="single")
    args = ap.parse_args()
    if args.design == "single" and args.coordinate != "kde":
        raise SystemExit("the one-output-model design exists on the KDE pseudo-time only")

    sys.path.insert(0, HERE)
    import train_prot_v2 as tp
    tp.select_device(args.cpu)
    import jax
    import jax.numpy as jnp
    import data_maker_v2 as dm
    import dataset_v2
    from run_folds_v2 import all_splits
    if args.design == "single":
        from emulator_single_v2 import load_emulator as load_single
        load_emulator = lambda split, launch, coordinate: load_single(split, launch)
    else:
        from emulator_v2 import load_emulator

    directory = dataset_v2.DEFAULT_DIR if args.coordinate == "kde" else dataset_v2.ANCHORED_DIR
    ds = dataset_v2.load(directory)
    tr, s = ds["tracks"], ds["structure"]
    t_start, t_launch = ds["meta"]["pseudotime"]["t_start"], ds["t_launch"]
    names, data = dm.read_raw(args.raw or dm.DEFAULT_RAW, args.cache)
    col, launch_cols = dm.column_map(names)
    keys, start, stop = dm.find_tracks(data, col)
    lookup = {tuple(k): (a, b) for k, a, b in zip(map(tuple, keys), start, stop)}
    rc = launch_cols[ds["launch"]]
    splits_json = dataset_v2.load_splits(directory)
    splits = args.splits or all_splits(directory)
    B, R = 16, 1024                                    # fixed batch shape: tracks per call, rows per track

    acc = {}                                           # split -> dict of arrays
    for split in splits:
        emu = load_emulator(split, None, args.coordinate)
        f = jax.jit(jax.vmap(jax.vmap(emu.predict, in_axes=(None, None, None, None, None, 0))))
        end_age = jax.jit(emu.end_age)
        idx = dataset_v2.get_split(splits_json, split)["test"]
        by_struct = {}
        for t in idx:
            by_struct.setdefault(int(tr["struct_id"][t]), []).append(int(t))
        E, A, FC, MS, n_past, n_rows = [], [], [], [], 0, 0
        for sid, ts in by_struct.items():
            r0, r1 = lookup[tuple(np.round([tr[k][ts[0]] for k in ("M", "FeH", "a", "b", "m")], 9))]
            age = np.asarray(data[r0:r1, col["age"]])
            sel = (age >= t_start) & (age <= s["t_end"][sid])
            age = age[sel]
            if len(age) > R:
                raise ValueError(f"track with {len(age)} rows; raise R")
            te = float(end_age(jnp.asarray(tr["M"][ts[0]]), jnp.asarray(tr["FeH"][ts[0]])))
            reach = age <= te
            n_past += int((~reach).sum()) * len(ts)
            n_rows += len(age) * len(ts)
            pad = np.concatenate([age, np.full(R - len(age), age[-1])])
            truth = []
            for t in ts:
                a0, a1 = lookup[tuple(np.round([tr[k][t] for k in ("M", "FeH", "a", "b", "m")], 9))]
                blk = np.asarray(data[a0:a1])[sel]
                truth.append(np.column_stack([blk[:, col["logTeff"]], np.log10(blk[:, rc[0]]), np.log10(blk[:, rc[1]]),
                                              np.log10(blk[:, col["Patm"]]), np.log10(blk[:, col["tau"]]),
                                              np.log10(blk[:, rc[2]]), np.log10(blk[:, col["L"]])]))
            truth = np.stack(truth)                                              # (k, rows, 7)
            pred = []
            for i in range(0, len(ts), B):
                chunk = ts[i:i + B] + [ts[-1]] * (B - len(ts[i:i + B]))
                par = [jnp.asarray(tr[k][chunk]) for k in ("M", "FeH", "a", "b", "m")]
                pred.append(np.asarray(f(*par, jnp.asarray(np.tile(pad, (B, 1)))))[:len(ts[i:i + B]), :len(age)])
            err = np.abs(np.concatenate(pred) - truth)[:, reach]                # (k, rows reached, 7)
            E.append(err.reshape(-1, 7))
            A.append(np.tile(age[reach], len(ts)))
            FC.append(np.repeat(tr["fc_transition"][ts], reach.sum()))
            MS.append(np.repeat(tr["M"][ts], reach.sum()))
        acc[split] = dict(err=np.concatenate(E), age=np.concatenate(A), fc=np.concatenate(FC), M=np.concatenate(MS),
                          frac_past=n_past / max(n_rows, 1), n_tracks=len(idx))
        d = acc[split]
        m = (d["age"] >= 0.1) & ~d["fc"] if (~d["fc"]).any() else d["age"] >= 0.1
        st = qs(d["err"][m, 1])
        print(f"[raw] {split:14s} {len(idx):5d} test tracks, {len(d['age']):8d} raw rows | log Prot, ages >= 0.1 Gyr: "
              f"q50 {st['q50']:.4f} q90 {st['q90']:.4f} q99 {st['q99']:.4f} max {st['max']:.3f} | rows past the emulated end {d['frac_past']:.2%}", flush=True)

    lines, J = [], dict(coordinate=args.coordinate, launch=ds["launch"], per_split={}, groups={})
    say = lines.append
    what = "one output model" if args.design == "single" else "tables, Prot network and wind relations"
    say(f"Emulator ({what}) against the raw Rotevol rows ({os.path.basename(args.raw or dm.DEFAULT_RAW)}), coordinate '{args.coordinate}', launch column set '{ds['launch']}'")
    say("|error| in dex at the ages of the raw rows; regular tracks unless a line says otherwise; q50 / q90 / q99 / max")
    selections = [("before launch (age <= 50 Myr)", lambda d: (d["age"] <= t_launch) & ~d["fc"]),
                  ("50 Myr - 0.1 Gyr", lambda d: (d["age"] > t_launch) & (d["age"] < 0.1) & ~d["fc"]),
                  ("ages >= 0.1 Gyr", lambda d: (d["age"] >= 0.1) & ~d["fc"]),
                  ("ages >= 0.1 Gyr, fully convective transition", lambda d: (d["age"] >= 0.1) & d["fc"])]
    for g, pick in GROUPS:
        members = [acc[n] for n in splits if n in acc and pick(n)]
        if not members:
            continue
        J["groups"][g] = {}
        say(f"\n{g} ({len(members)} split{'s' if len(members) > 1 else ''}, {sum(d['n_tracks'] for d in members)} test tracks)")
        for label, selfn in selections:
            e = np.concatenate([d["err"][selfn(d)] for d in members])
            if len(e) == 0:
                continue
            J["groups"][g][label] = {}
            say(f"   {label} ({len(e)} rows)")
            for k, name in enumerate(NAMES):
                st = qs(e[:, k])
                J["groups"][g][label][CHANNELS[k]] = st
                say(f"      {name:7s} {st['q50']:.4f} / {st['q90']:.4f} / {st['q99']:.4f} / {st['max']:.3f}")
    for n, d in acc.items():
        m = (d["age"] >= 0.1) & (~d["fc"] if (~d["fc"]).any() else True)
        J["per_split"][n] = dict(n_tracks=d["n_tracks"], frac_past_end=d["frac_past"], logProt_ge_0p1Gyr=qs(d["err"][m, 1]))
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    out = args.out or os.path.join(HERE, "evaluation_v2" + ("_single" if args.design == "single" else "" if args.coordinate == "kde" else "_anchored"))
    os.makedirs(out, exist_ok=True)
    tag = "" if args.splits is None else "_" + "_".join(tp.split_tag(x) for x in splits)[:60]
    with open(os.path.join(out, f"raw_report{tag}.txt"), "w") as fh:
        fh.write(text)
    with open(os.path.join(out, f"raw_report{tag}.json"), "w") as fh:
        json.dump(J, fh, indent=1)
    print("saved", os.path.join(out, f"raw_report{tag}.txt"))


if __name__ == "__main__":
    main()
