#!/usr/bin/env python
"""Train and evaluate the Prot operator on many splits with one configuration.

This is the driver of the full evaluation: the random split and every
leave-one-value-out fold, each trained from scratch with the same configuration and then
tested end to end (evaluate_v2.evaluate_split, which also saves the predictions).

    python run_folds_v2.py --config models_v2_kde/config_final.json --cpu
    python run_folds_v2.py --config models_v2_kde/config_final.json            # waits for a free GPU

Several copies can run side by side (for instance five on CPU cores and one on a GPU): each
claims a split by creating a folder in models_v2_<coordinate>/.claims_<label>/ before working
on it, and skips splits that are already claimed. A copy on a GPU keeps the GPU for all its
splits (one process, one GPU, selected by autocvd in its default mode).

The time model of a fold is fitted first when it is missing (KDE coordinate).
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def all_splits(directory):
    with open(os.path.join(directory, "splits.json")) as f:
        sp = json.load(f)
    return ["random"] + [f"lovo/{d}/{v}" for d, folds in sp["lovo"].items() for v in folds]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="JSON file with 'model' and 'train' entries (the final configuration)")
    ap.add_argument("--label", default="final", help="name of this campaign; claims are kept per label")
    ap.add_argument("--splits", nargs="*", default=None, help="splits to run (default: random and every fold)")
    ap.add_argument("--reverse", action="store_true", help="go through the list from the end")
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    import train_prot_v2 as tp
    tp.select_device(args.cpu)
    import jax
    import dataset_v2
    from evaluate_v2 import evaluate_split

    device = str(jax.devices()[0])
    with open(args.config) as f:
        c = json.load(f)
    model_cfg, train_cfg = dict(tp.DEFAULT_MODEL), dict(tp.DEFAULT_TRAIN)
    model_cfg.update(c.get("model", {}))
    train_cfg.update(c.get("train", {}))
    if args.epochs:
        train_cfg["num_epochs"] = args.epochs
    directory = dataset_v2.DEFAULT_DIR if args.coordinate == "kde" else dataset_v2.ANCHORED_DIR
    splits = args.splits or all_splits(directory)
    if args.reverse:
        splits = splits[::-1]
    claims = os.path.join(tp.model_root(args.coordinate), f".claims_{args.label}")
    os.makedirs(claims, exist_ok=True)
    print(f"[folds] device {device}, {len(splits)} splits, configuration {args.config}: {model_cfg} {train_cfg}", flush=True)

    for split in splits:
        claim = os.path.join(claims, tp.split_tag(split))
        try:
            os.mkdir(claim)                      # atomic: only one worker gets the split
        except FileExistsError:
            continue
        t0 = time.time()
        ds, parts, scaler, ctx = tp.load_data(split, args.launch, args.coordinate)
        params, val, hist = tp.train(parts, scaler, model_cfg, train_cfg, ctx["s_grid"], verbose=False)
        model = tp.build_model(model_cfg)
        reports = tp.report_all(ds, parts, scaler, model, params, ctx, verbose=False)
        out_dir = tp.model_dir(split, ds["launch"], args.coordinate)
        tp.save_model(out_dir, params, model_cfg, train_cfg, scaler,
                      dict(split=split, launch=ds["launch"], coordinate=args.coordinate, branch_inputs=["M", "FeH", "m", "c", "1/c"],
                           n_s=int(len(ctx["s_grid"])), best_epoch=hist["best_epoch"], val_rms_dex=val, seconds=hist["seconds"],
                           device=device, source=f"{args.config} (campaign '{args.label}')", reports=reports, curve=hist["curve"]))
        rep = evaluate_split(split, args.coordinate, args.launch, verbose=False)
        r = rep.get("ages >= 0.1 Gyr, regular tracks", rep.get("ages >= 0.1 Gyr", {})).get("logProt") or {}
        with open(os.path.join(claim, "done"), "w") as f:
            f.write(f"{device} {time.time() - t0:.0f} s\n")
        print(f"[folds] {split:14s} val rms {val:.5f} (epoch {hist['best_epoch']}) | end to end, ages >= 0.1 Gyr, log Prot "
              f"q50 {r.get('q50', float('nan')):.4f} q90 {r.get('q90', float('nan')):.4f} | {time.time() - t0:.0f} s on {device}", flush=True)


if __name__ == "__main__":
    main()
