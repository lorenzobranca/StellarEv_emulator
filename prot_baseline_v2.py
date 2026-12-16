#!/usr/bin/env python
"""Interpolation baseline for log Prot: no network at all, on either coordinate.

The grid tracks available to a split are used as a table and interpolated at fixed
pseudo-time:

    wind      scattered linear interpolation in (m, 1/c) over the tracks of one structure
              (Delaunay triangulation; nearest node outside the hull), c = 4mb + a - 2ma
    mass      PCHIP (default) or linear across the mass nodes
    [Fe/H]    linear between the metallicity nodes
    age       KDE coordinate: the stored age curves of the grid tracks, interpolated the same way at
              fixed pseudo-time and inverted (no time model). Closed-form coordinate: the formula,
              with the end age interpolated in (M, [Fe/H]).

This is the bar the Prot network has to clear. It runs on the
same splits, the same test curves and the same ages as train_prot_v2.py and prints the same
report. It needs no training and no GPU.

    python prot_baseline_v2.py                    # random split and every leave-one-value-out fold
    python prot_baseline_v2.py --split lovo/M/0.95
    python prot_baseline_v2.py --coordinate anchored
"""

import argparse
import json
import os

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, PchipInterpolator

import dataset_v2
from train_prot_v2 import error_report, load_data, model_root, one_per_class, print_report


def _wind_xy(m, c, wind_var):
    return np.column_stack([np.asarray(m) / 0.4, 1.0 / np.asarray(c) if wind_var == "inv_c" else np.asarray(c) / 9.0])


class ProtBaseline:
    def __init__(self, ds, table_idx, mass_interp="pchip", wind_var="inv_c"):
        tr, s, pt = ds["tracks"], ds["structure"], ds["pt"]
        self.ds, self.pt, self.mass_interp, self.wind_var = ds, pt, mass_interp, wind_var
        self.idx = one_per_class(tr, np.asarray(table_idx))
        sids = np.unique(tr["struct_id"][self.idx])
        params = s["params"][sids]
        self.masses, self.fehs = np.unique(params[:, 0]), np.unique(params[:, 1])
        if len(sids) != len(self.masses) * len(self.fehs):
            raise ValueError("the table's structure tracks do not form a full (M, [Fe/H]) rectangle")
        self.sid = {(round(float(m), 9), round(float(f), 9)): int(i) for i, (m, f) in zip(sids, params)}
        self.lte = np.array([[np.log10(s["t_end"][self.sid[(round(float(m), 9), round(float(f), 9))]]) for f in self.fehs]
                             for m in self.masses])
        self.u_grid = np.asarray(ds["u"], np.float64)
        self._cache = {}

    # ---- wind interpolation at one structure node ------------------------
    def _wind(self, sid, m, c):
        if sid not in self._cache:
            tr = self.ds["tracks"]
            nodes = self.idx[tr["struct_id"][self.idx] == sid]
            pts = _wind_xy(tr["m"][nodes], tr["c"][nodes], self.wind_var)
            vals = np.asarray(self.ds["rot"][nodes, :, 0])
            self._cache[sid] = (LinearNDInterpolator(pts, vals), NearestNDInterpolator(pts, vals))
        lin, near = self._cache[sid]
        q = _wind_xy(m, c, self.wind_var)
        out = lin(q)
        bad = np.isnan(out[:, 0])
        if bad.any():
            out[bad] = near(q[bad])
        return out

    def _along_mass(self, values, M):
        on_node = np.flatnonzero(np.isclose(self.masses, M))
        if len(on_node):
            return values(on_node[0])
        if self.mass_interp == "linear":
            i = int(np.clip(np.searchsorted(self.masses, M) - 1, 0, len(self.masses) - 2))
            t = float(np.clip((M - self.masses[i]) / (self.masses[i + 1] - self.masses[i]), 0, 1))
            return (1 - t) * values(i) + t * values(i + 1)
        stack = np.stack([values(i) for i in range(len(self.masses))])
        return PchipInterpolator(self.masses, stack, axis=0)(float(np.clip(M, self.masses[0], self.masses[-1])))

    def _along_feh(self, at_feh, feh):
        on_node = np.flatnonzero(np.isclose(self.fehs, feh))
        if len(on_node):
            return at_feh(on_node[0])
        j = int(np.clip(np.searchsorted(self.fehs, feh) - 1, 0, len(self.fehs) - 2))
        t = float(np.clip((feh - self.fehs[j]) / (self.fehs[j + 1] - self.fehs[j]), 0, 1))
        return (1 - t) * at_feh(j) + t * at_feh(j + 1)

    def curves(self, M, feh, m, c):
        """log Prot on the pseudo-time grid for winds (m, c) (arrays) at one (M, feh). Shape (n, N)."""
        node = lambda i, j: self._wind(self.sid[(round(float(self.masses[i]), 9), round(float(self.fehs[j]), 9))], m, c)
        return self._along_feh(lambda j: self._along_mass(lambda i: node(i, j), M), feh)

    def log_t_end(self, M, feh):
        return float(self._along_feh(lambda j: self._along_mass(lambda i: self.lte[i, j], M), feh))

    def log_age_nodes(self, M, feh):
        """log10 age at the grid nodes for a star at (M, feh): the stored curves interpolated at fixed pseudo-time."""
        la = self.ds["structure"]["log_age"]
        node = lambda i, j: la[self.sid[(round(float(self.masses[i]), 9), round(float(self.fehs[j]), 9))]]
        return self._along_feh(lambda j: self._along_mass(lambda i: node(i, j), M), feh)

    def u_of_age(self, M, feh, age):
        """Pseudo-time of each age (clipped to [0, 1]) and the end age of the interpolated track."""
        if self.pt is not None:
            t_end = 10.0 ** self.log_t_end(M, feh)
            return np.clip(self.pt.u_from_age(age, t_end), 0.0, 1.0), t_end
        la = self.log_age_nodes(M, feh)
        return np.interp(np.log10(age), la, self.u_grid), 10.0 ** la[-1]

    def predict(self, part):
        """Same contract as train_prot_v2.predict_tracks: (log Prot at the true ages, valid mask)."""
        tr = self.ds["tracks"]
        idx = part["idx"]
        pred = np.zeros_like(part["Y"])
        valid = np.zeros(part["Y"].shape, bool)
        groups = {}
        for k, t in enumerate(idx):
            groups.setdefault((float(tr["M"][t]), float(tr["FeH"][t])), []).append(k)
        for (M, feh), ks in groups.items():
            ks = np.asarray(ks)
            cur = self.curves(M, feh, tr["m"][idx[ks]], tr["c"][idx[ks]])
            u, t_end = self.u_of_age(M, feh, part["age"][ks[0]])           # tracks of one structure share their ages
            valid[ks] = part["W"][ks] & (part["age"][ks] <= t_end)
            for row, k in enumerate(ks):
                pred[k] = np.interp(u, self.u_grid, cur[row])
        return pred, valid


def run_split(split, launch, mass_interp, wind_var, table="train+val", verbose=True, coordinate="kde", save=True):
    ds, parts, _, _ = load_data(split, launch, coordinate, age_map=False)
    table_idx = parts["train"]["idx"] if table == "train" else np.concatenate([parts["train"]["idx"], parts["val"]["idx"]])
    base = ProtBaseline(ds, table_idx, mass_interp, wind_var)
    pred, valid = base.predict(parts["test"])
    rep = error_report(ds, parts["test"], pred, valid)
    if save and (mass_interp, wind_var, table) == ("pchip", "inv_c", "train+val"):
        # predictions at the post-launch grid points of the test curves, for report_v2.py
        out = os.path.join(model_root(coordinate), "baselines")
        os.makedirs(out, exist_ok=True)
        np.savez_compressed(os.path.join(out, f"interp_{split.replace('/', '_')}.npz"), idx=parts["test"]["idx"],
                            pred=pred.astype(np.float32), valid=valid)
    if verbose:
        print_report(f"[baseline, split {split}, table = {table}, mass {mass_interp}, wind {wind_var}] |error| of log10 Prot at fixed age, dex", rep)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default=None, help='one split; default: "random" and every leave-one-value-out fold')
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--mass-interp", choices=["pchip", "linear"], default="pchip")
    ap.add_argument("--wind-var", choices=["inv_c", "c"], default="inv_c")
    ap.add_argument("--table", choices=["train+val", "train"], default="train+val")
    args = ap.parse_args()

    if args.split:
        run_split(args.split, args.launch, args.mass_interp, args.wind_var, args.table, coordinate=args.coordinate)
        return
    sp = dataset_v2.load_splits(dataset_v2.DEFAULT_DIR if args.coordinate == "kde" else dataset_v2.ANCHORED_DIR)
    names = ["random"] + [f"lovo/{d}/{v}" for d, folds in sp["lovo"].items() for v in folds]
    out = {}
    print(f"Interpolation baseline, coordinate '{args.coordinate}' (mass {args.mass_interp}, wind {args.wind_var}, table = {args.table}); "
          "|error| of log10 Prot at fixed age, ages >= 0.1 Gyr, dex")
    print("   split             q50      q90      q99      max   |  regular tracks only: q50   q90")
    for name in names:
        rep = run_split(name, args.launch, args.mass_interp, args.wind_var, args.table, verbose=False, coordinate=args.coordinate)
        out[name] = rep
        a, r = rep["ge_0p1Gyr"], rep["ge_0p1Gyr_regular"]
        reg = f"{r['q50']:7.4f}  {r['q90']:7.4f}" if r.get("n") else "      -        -"
        print(f"   {name:14s}  {a['q50']:7.4f}  {a['q90']:7.4f}  {a['q99']:7.4f}  {a['max']:7.3f}   |  {reg}", flush=True)
    os.makedirs(model_root(args.coordinate), exist_ok=True)
    path = os.path.join(model_root(args.coordinate), f"baseline_prot_{args.mass_interp}_{args.wind_var}_{args.table.replace('+', '_')}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
