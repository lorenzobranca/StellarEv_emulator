#!/usr/bin/env python
"""End-to-end test of the v2 emulator on one split.

--design single (default, official): the time model and one output model for all seven outputs
(emulator_single_v2.py, trained by train_single_v2.py). --design hybrid: the comparison version
with structure tables, a Prot network and closed-form wind relations (emulator_v2.py); the
description below was written for it, and the lines on the closed forms apply to it only.

Every test track of the split is predicted with emulator_v2.EmulatorV2 at its own grid ages,
for all seven channels, and compared with the grid values. The emulator only sees what the
split allows: the Prot network trained on that split, the structure tracks that have a track
in its train or validation part, and (KDE coordinate) the time model fitted to those tracks
only. A held-out mass or metallicity is therefore really interpolated, age map included.

    python evaluate_v2.py --split random --cpu
    python evaluate_v2.py --split lovo/M/0.95 --cpu
    python evaluate_v2.py --split random --cpu --coordinate anchored      # closed-form comparison

Reported, per channel, as |error| in dex:
    before launch            ages below 50 Myr (Prot is the launch period there)
    after launch             ages from the first raw row after launch to the end of the track
    ages >= 0.1 Gyr          the range the accuracy target refers to
Bcor and Mdot come from the closed forms, so their error is b (or a) times the error in
log(tau_cz / Prot); the line "closed form on true inputs" is the floor set by resampling.

Written to the folder of the training run:
    end_to_end.json     the report above
    eval_points.npz     the predictions themselves from the first post-launch grid node on
                        (idx, k0, pred, end_age), single precision; report_v2.py builds the
                        binned tables and the figures of the paper from these files
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def stats(e):
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return None
    return dict(n=int(len(e)), q50=float(np.quantile(e, .5)), q90=float(np.quantile(e, .9)),
                q99=float(np.quantile(e, .99)), max=float(e.max()))


def first_post_launch_node(ds):
    """Index of the first grid node that lies after the launch on any structure track."""
    return int((ds["structure"]["log_age"] <= np.log10(ds["t_launch"])).sum(1).min())


def evaluate_split(split, coordinate="kde", launch=None, tag=None, chunk=16, save_points=True, verbose=True, design="hybrid"):
    """Run the test above for one split (jax must already be set up). Returns the report dict."""
    import jax
    import jax.numpy as jnp
    import dataset_v2
    import wind_relations_v2 as wind
    from emulator_v2 import CHANNELS, load_emulator, truth_at_nodes
    from train_prot_v2 import model_dir

    say = print if verbose else (lambda *a, **k: None)
    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR if coordinate == "kde" else dataset_v2.ANCHORED_DIR, launch, mmap=False)
    sp = dataset_v2.get_split(dataset_v2.load_splits(ds["directory"]), split)
    tr, s = ds["tracks"], ds["structure"]
    if design == "single":
        import emulator_single_v2
        import train_single_v2
        out_dir = train_single_v2.model_dir(split, ds["launch"], "u", "table", tag)
        emu = emulator_single_v2.load_emulator(split, launch, tag=tag)          # age map of the split only
        seen = len(emu.grid.masses) * len(emu.grid.fehs)
    else:
        out_dir = model_dir(split, ds["launch"], coordinate) + (f"_{tag}" if tag else "")
        emu = load_emulator(split, launch, coordinate, tag=tag)     # tables and age map of the split only
        seen = len(emu.tab.masses) * len(emu.tab.fehs)

    idx = sp["test"]
    truth, age = truth_at_nodes(ds, idx)                                    # (n, N, 7), (n, N)
    f = jax.jit(jax.vmap(jax.vmap(emu.predict, in_axes=(None, None, None, None, None, 0))))
    par = [jnp.asarray(tr[k][idx]) for k in ("M", "FeH", "a", "b", "m")]
    pred = np.concatenate([np.asarray(f(*[p[i:i + chunk] for p in par], jnp.asarray(age[i:i + chunk])))
                           for i in range(0, len(idx), chunk)])
    err = np.abs(pred - truth)

    sid = tr["struct_id"][idx]
    end_age = np.asarray(jax.jit(jax.vmap(emu.end_age))(par[0], par[1]), np.float64)
    reach = age <= end_age[:, None]                                         # ages the emulated track reaches
    tau = age - ds["t_launch"]
    before = reach & (age <= ds["t_launch"])
    after = reach & (tau >= s["first_raw_tau"][sid][:, None])
    late = after & (age >= 0.1)
    regular = ~tr["fc_transition"][idx][:, None]

    # floor of the closed forms: apply them to the true grid values
    floor = np.abs(np.stack([
        wind.log_bcor(truth[..., 1], truth[..., 4], truth[..., 3], tr["b"][idx][:, None]) - truth[..., 2],
        wind.log_mdot(truth[..., 1], truth[..., 4], truth[..., 6], tr["a"][idx][:, None]) - truth[..., 5]], -1))

    say(f"Coordinate '{coordinate}', split {split}, launch '{ds['launch']}': {len(idx)} test tracks, "
        f"{seen} of {len(s['t_end'])} structure tracks available")
    say(f"ages past the emulated end of the track: {1 - reach.mean():.2%} of nodes (left out)")
    report = {}
    for label, mask in (("before launch", before), ("after launch", after), ("ages >= 0.1 Gyr", late),
                        ("ages >= 0.1 Gyr, regular tracks", late & regular), ("ages >= 0.1 Gyr, fully-convective transition", late & ~regular)):
        if not mask.any():
            continue
        say(f"\n{label} ({int(mask.sum())} points)      q50      q90      q99      max")
        report[label] = {}
        for k, name in enumerate(CHANNELS):
            st = stats(err[..., k][mask])
            report[label][name] = st
            say(f"   {name:10s}                 {st['q50']:7.4f}  {st['q90']:7.4f}  {st['q99']:7.4f}  {st['max']:7.3f}")
        for k, name in enumerate(("logBcor", "logMdot") if design == "hybrid" else ()):
            st = stats(floor[..., k][mask])
            report[label][name + "_closed_form_on_true_inputs"] = st
            say(f"   {name:10s} closed form on true inputs: {st['q50']:.4f}  {st['q90']:.4f}  {st['q99']:.4f}  {st['max']:.3f}")
    with open(os.path.join(out_dir, "end_to_end.json"), "w") as fjson:
        json.dump(dict(split=split, coordinate=coordinate, design=design, channels=CHANNELS, n_test=int(len(idx)),
                       frac_past_end=float(1 - reach.mean()), report=report), fjson, indent=1)
    say(f"\nsaved {os.path.join(out_dir, 'end_to_end.json')}")
    if save_points:
        k0 = first_post_launch_node(ds)
        np.savez_compressed(os.path.join(out_dir, "eval_points.npz"), idx=idx, k0=k0, pred=pred[:, k0:].astype(np.float32),
                            end_age=end_age, channels=np.array(CHANNELS))
        say(f"saved {os.path.join(out_dir, 'eval_points.npz')}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="random")
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--tag", default=None, help="suffix of the training run's folder")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--chunk", type=int, default=16, help="tracks per batch")
    ap.add_argument("--no-points", action="store_true", help="do not write eval_points.npz")
    ap.add_argument("--design", choices=["single", "hybrid"], default="single")
    ap.add_argument("--all", action="store_true", help="every split that has a trained model")
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    from train_prot_v2 import select_device
    select_device(args.cpu)
    if args.design == "single" and args.coordinate != "kde":
        raise SystemExit("the one-output-model design exists on the KDE pseudo-time only")
    if not args.all:
        evaluate_split(args.split, args.coordinate, args.launch, args.tag, args.chunk, not args.no_points, design=args.design)
        return
    import dataset_v2
    import train_prot_v2
    import train_single_v2
    from run_folds_v2 import all_splits
    directory = dataset_v2.DEFAULT_DIR if args.coordinate == "kde" else dataset_v2.ANCHORED_DIR
    launch = args.launch or dataset_v2.load(directory)["launch"]
    for split in all_splits(directory):
        d = (train_single_v2.model_dir(split, launch, "u", "table", args.tag) if args.design == "single"
             else train_prot_v2.model_dir(split, launch, args.coordinate) + (f"_{args.tag}" if args.tag else ""))
        if not os.path.isfile(os.path.join(d, "params.msgpack")):
            print(f"[eval] {split:14s} no trained model, skipped", flush=True)
            continue
        rep = evaluate_split(split, args.coordinate, args.launch, args.tag, args.chunk, not args.no_points, verbose=False, design=args.design)
        r = rep.get("ages >= 0.1 Gyr, regular tracks", rep.get("ages >= 0.1 Gyr", {})).get("logProt") or {}
        print(f"[eval] {split:14s} ages >= 0.1 Gyr, log Prot q50 {r.get('q50', float('nan')):.4f} q90 {r.get('q90', float('nan')):.4f}", flush=True)


if __name__ == "__main__":
    main()
