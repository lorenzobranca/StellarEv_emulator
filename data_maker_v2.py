#!/usr/bin/env python
"""Build the dataset of emulator v2 from the raw Rotevol master table.

This replaces data_maker.py for the revised paper. data_maker.py and its output
(preprocessing_new_log15/) are left as they are, so the submitted results stay
reproducible.

What changes with respect to data_maker.py
------------------------------------------
* Structure and rotation are stored separately. Teff, L, Patm, tau_cz, Xcen and
  the age grid are identical for the 60 wind-parameter combinations of one
  (M, [Fe/H]); they are stored once per (M, [Fe/H]).
* Pseudo-time, two choices (--coordinate):
    kde       (default, official) the data-driven pseudo-time of the first submission,
              with the CDF normalised so that no grid node repeats. The age of each
              node is stored per structure track (structure.npz: log_age) and is the
              training target of the time model.
    anchored  closed-form alternative of pseudotime.PseudoTime (start, 50 Myr launch,
              end of track); written to preprocessing_v2_anchored/ for comparison.
  Age is strictly increasing on every track in both.
* Rotation is resampled with the launch as a break, as the emulator treats it
  (rot_resampling="launch"): grid nodes up to the launch age carry the launch period exactly,
  and nodes after it are interpolated through the rows after it only. The generic resampling
  of the first submission (one PCHIP through all rows, --rot-resampling generic) lets the
  spin-down start at the last raw row before the launch, up to 1 Myr early, so nodes just
  before 50 Myr sit up to 1.8 dex above the launch period. Structure, ages and splits are the
  same in both.
* Every track ends at the same kind of point: min(t_max, post_tams_factor * TAMS),
  with TAMS defined by Xcen < x_tams. Values at the end age are interpolated, so
  age-limited tracks end at exactly t_max. All tracks start at a common age.
* All three launch column sets of the raw table are kept (one file each).
* Each track gets a class id for the exact degeneracy of the torque law: Prot
  depends on the wind parameters only through m and c = 4mb + a - 2ma.
* Fixed train / validation / test splits and leave-one-value-out folds are
  written to disk. Tracks in one degeneracy class never straddle a split.
* Deterministic: no randomness except the seeded splits.

Output (default ./preprocessing_v2/ for kde, ./preprocessing_v2_anchored/ for anchored)
------------------------------------
structure.npz        per (M, [Fe/H]): params, t_end, t_tams, log_age (the age map), y, xcen, ...
rotation_<launch>.npy  (n_tracks, n_grid, 3): log10 Prot [d], log10 Bcor [Bsun],
                     log10 Mdot [raw units], one file per launch column set
tracks.csv           one row per rotation track: parameters, ids and flags
splits.json          fixed splits and leave-one-value-out folds (track indices)
meta.json            configuration, coordinate constants, provenance, summary

Run `python check_data_v2.py` afterwards for the acceptance checks.
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import scipy
from scipy.interpolate import PchipInterpolator

from pseudotime import PseudoTime, kde_node_log_ages

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW = os.environ.get("STELLAREV_DATA", os.path.join(HERE, "..", "master_Prot0.dat"))

OUTPUT_DIRS = dict(kde=os.path.join(HERE, "preprocessing_v2"),
                   anchored=os.path.join(HERE, "preprocessing_v2_anchored"))

CONFIG = dict(
    coordinate="kde",       # "kde": data-driven pseudo-time with a learned age map (official); "anchored": closed form
    n_grid=3001,            # grid nodes for the kde coordinate (the anchored grid is set by PseudoTime)
    # kde coordinate, rotation columns around the launch: "launch" treats it as a break (launch period up
    # to t_launch, rows after it interpolated on their own); "generic" is one PCHIP through all rows.
    rot_resampling="launch",
    # Mass range kept. The 1.4 Msun tracks stop at 48 Myr ([Fe/H]=0) and 117 Myr (0.1);
    # only [Fe/H]=0.2 is complete. Raise the upper limit once they are rerun.
    mass_range=(0.20, 1.30),
    t_max=13.8,             # Gyr
    x_tams=1.0e-4,          # central hydrogen mass fraction that defines the TAMS
    post_tams_factor=1.0,   # end tracks at this multiple of the TAMS age (raw tracks allow up to ~1.14)
    # Wind combinations (a, b, m) flagged as anomalous and left out of every split.
    # (1, 0.5, 0.1) gives Prot = 20.6 d at 1 Msun and 4.57 Gyr; the trend in c says ~1.6 d,
    # and even its slow-launch column misses the common 25.4 d. To be confirmed with the grid's authors.
    exclude_wind=[(1.0, 0.5, 0.1)],
    # A structure track is flagged `fc_transition` when log10 tau_cz jumps by more than this
    # between two consecutive raw rows after launch (flips between fully convective and not).
    tau_step_flag=0.2,      # dex
    seed=0,
    frac_val=0.10,
    frac_test=0.10,
)

STRUCT_CHANNELS = ["logTeff", "logL", "logPatm", "logtau_cz"]   # log10; K, Lsun, cgs, s
ROT_CHANNELS = ["logProt", "logBcor", "logMdot"]               # log10; d, Bsun, raw units

# Launch column sets, named after the labels in the raw header. The labels do not match the
# launch speeds: "(mid)" holds the shortest initial periods (0.24-1.0 d), "(fast)" the longest
# (6-25 d), and the set named after the FK_CALIBRATED file sits in between (1.2-5.0 d) and is the
# one that matches the older griddat_midlaunch.dat. "mid" is what the submitted paper trained on.
LAUNCHES = ("mid", "fkcal", "fast")
DEFAULT_LAUNCH = "mid"


# --------------------------------------------------------------------------
# raw table
# --------------------------------------------------------------------------
def read_raw(path, cache=None):
    """Return (column names, float64 array). `cache` is an optional .npy copy of the table."""
    with open(path) as f:
        header = f.readline()
    names = [c.strip() for c in header.lstrip("#").split(",")]
    if cache and os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        print(f"[raw] using cache {cache}")
        data = np.load(cache, mmap_mode="r")
    else:
        t0 = time.time()
        data = None
        try:
            import pandas as pd
            data = pd.read_csv(path, sep=" ", header=None, skiprows=1, dtype=np.float64,
                               float_precision="round_trip", engine="c").to_numpy()
            if data.shape[1] != len(names) or np.isnan(data).any():
                data = None
        except ImportError:
            pass
        if data is None:
            data = np.loadtxt(path)
        print(f"[raw] parsed {path} in {time.time() - t0:.0f} s")
        if cache:
            np.save(cache, data)
            print(f"[raw] wrote cache {cache}")
    if data.shape[1] != len(names):
        raise ValueError(f"{data.shape[1]} data columns but {len(names)} header names")
    return names, data


def column_map(names):
    """Locate the columns by name, so a reordered table fails loudly instead of silently."""
    norm = [n.replace(" ", "").replace("/", "") for n in names]

    def one(pred, what):
        hits = [i for i, n in enumerate(norm) if pred(n)]
        if len(hits) != 1:
            raise ValueError(f"expected exactly one column for {what}, found {[names[i] for i in hits]}")
        return hits[0]

    col = dict(
        M=one(lambda n: n == "Mstar", "Mstar"), age=one(lambda n: n == "Age(Gyr)", "Age"),
        xcen=one(lambda n: n == "Xcen", "Xcen"), feh=one(lambda n: n == "[FeH]", "[Fe/H]"),
        a=one(lambda n: n == "PMMA", "PMMA"), b=one(lambda n: n == "PMMB", "PMMB"),
        m=one(lambda n: n == "PMMM", "PMMM"), logTeff=one(lambda n: n == "log(Teff)", "log(Teff)"),
        Patm=one(lambda n: n == "Patm", "Patm"), tau=one(lambda n: n == "tau_cz", "tau_cz"),
        L=one(lambda n: n == "luminosity", "luminosity"),
    )
    tests = {
        "mid": lambda n: n.endswith("(mid)"),
        "fast": lambda n: n.endswith("(fast)"),
        "fkcal": lambda n: "FK_CALIBRATED" in n,
    }
    launch = {}
    for tag, test in tests.items():
        launch[tag] = [one(lambda n, q=q: n.startswith(q) and test(n), f"{q} {tag}")
                       for q in ("Prot", "Bcoronal", "dMdt")]
    return col, launch


def find_tracks(data, col):
    """Contiguous blocks of rows that share (M, [Fe/H], a, b, m)."""
    key = np.column_stack([np.asarray(data[:, col[k]]) for k in ("M", "feh", "a", "b", "m")])
    change = np.any(key[1:] != key[:-1], axis=1)
    start = np.concatenate([[0], np.flatnonzero(change) + 1])
    stop = np.concatenate([start[1:], [len(key)]])
    keys = np.round(key[start], 9)
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("a parameter combination appears in more than one block of rows")
    return keys, start, stop


def tams_age(age, xcen, threshold):
    """Age at which Xcen first drops below `threshold` (linear in Xcen between rows); inf if never."""
    below = np.flatnonzero(xcen < threshold)
    if len(below) == 0:
        return np.inf
    i = below[0]
    if i == 0:
        return float(age[0])
    x0, x1 = xcen[i - 1], xcen[i]
    return float(age[i - 1] + (threshold - x0) / (x1 - x0) * (age[i] - age[i - 1]))


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def _fmt(v):
    return f"{v:g}"


def make_splits(tr, cfg):
    """Fixed splits. The unit is the degeneracy class (structure, m, c): its tracks share one
    Prot curve, so they always land in the same part."""
    n = len(tr["idx"])
    ok = ~tr["anomalous"]
    cls = tr["mc_id"]
    idx = np.arange(n)
    counter = [0]

    def rng():
        counter[0] += 1
        return np.random.default_rng(np.random.SeedSequence(cfg["seed"], spawn_key=(counter[0],)))

    def part(mask, with_test):
        classes = rng().permutation(np.unique(cls[mask]))
        n_val = int(round(cfg["frac_val"] * len(classes)))
        n_test = int(round(cfg["frac_test"] * len(classes))) if with_test else 0
        sel = lambda c: np.sort(idx[mask & np.isin(cls, c)]).tolist()
        out = dict(train=sel(classes[n_val + n_test:]), val=sel(classes[n_test:n_test + n_val]))
        if with_test:
            out["test"] = sel(classes[:n_test])
        return out

    splits = dict(
        description=(
            "Track indices into rotation_<launch>.npy / tracks.csv. `excluded` tracks (anomalous wind "
            "combinations) are in no split. Random split: degeneracy classes (structure, m, c) drawn "
            "at random. Leave-one-value-out folds: test = every track at the held-out value; "
            "`dropped` = tracks elsewhere that share a Prot curve with a test track (same m and c), "
            "removed from training to avoid leakage; the rest is split into train and val. Only "
            "interior grid values are held out, so every fold tests interpolation. PMMA has two "
            "values and cannot be held out; its effect on Prot is covered through c by the b folds."
        ),
        seed=cfg["seed"], frac_val=cfg["frac_val"], frac_test=cfg["frac_test"],
        excluded=idx[~ok].tolist(),
        random=part(ok, with_test=True),
        lovo={},
        structure={},
    )
    for dim in ("M", "FeH", "b", "m"):
        values = np.unique(tr[dim])
        folds = {}
        for v in values[1:-1]:
            test = ok & (tr[dim] == v)
            dropped = ok & ~test & np.isin(cls, np.unique(cls[test]))
            fold = part(ok & ~test & ~dropped, with_test=False)
            fold["test"] = idx[test].tolist()
            fold["dropped"] = idx[dropped].tolist()
            folds[_fmt(v)] = fold
        splits["lovo"][dim] = folds
    # the same folds at the level of structure tracks (for the structure / age-map interpolation)
    for dim in ("M", "FeH"):
        values = np.unique(tr[dim])
        splits["structure"][dim] = {
            _fmt(v): np.unique(tr["struct_id"][tr[dim] == v]).tolist() for v in values[1:-1]
        }
    return splits


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def build(cfg, raw_path, cache, pt):
    t_begin = time.time()
    names, data = read_raw(raw_path, cache)
    col, launch_cols = column_map(names)
    keys, start, stop = find_tracks(data, col)
    print(f"[raw] {data.shape[0]} rows, {len(keys)} tracks, masses {keys[:, 0].min():g}-{keys[:, 0].max():g}")

    # canonical order: M, [Fe/H], a, b, m
    order = np.lexsort((keys[:, 4], keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
    keys, start, stop = keys[order], start[order], stop[order]
    keep = (keys[:, 0] >= cfg["mass_range"][0] - 1e-9) & (keys[:, 0] <= cfg["mass_range"][1] + 1e-9)
    n_dropped_mass = int((~keep).sum())
    keys, start, stop = keys[keep], start[keep], stop[keep]

    struct_keys, struct_id = np.unique(keys[:, :2], axis=0, return_inverse=True)
    struct_id = struct_id.ravel()
    winds, wind_id = np.unique(keys[:, 2:], axis=0, return_inverse=True)
    wind_id = wind_id.ravel()
    n_s, n_w, n_t = len(struct_keys), len(winds), len(keys)
    if n_t != n_s * n_w or not np.array_equal(wind_id, np.tile(np.arange(n_w), n_s)):
        raise ValueError("the grid is not a full factorial of (M, [Fe/H]) x (a, b, m)")
    print(f"[grid] {n_s} structure tracks x {n_w} wind combinations = {n_t} rotation tracks "
          f"({n_dropped_mass} tracks outside the mass range dropped)")

    coordinate = cfg["coordinate"]
    if coordinate not in OUTPUT_DIRS:
        raise ValueError(f"coordinate must be one of {list(OUTPUT_DIRS)}")
    n = pt.n if coordinate == "anchored" else int(cfg["n_grid"])
    u_grid = np.arange(n) / (n - 1)
    print(f"[grid] coordinate: {coordinate}, {n} nodes")
    rot_cols = [c for tag in LAUNCHES for c in launch_cols[tag]]          # 9 columns
    p_cols = [3 * k for k in range(len(LAUNCHES))]                        # Prot position in each triple
    lt_launch = np.log10(pt.t_launch)
    n_generic = 0           # kde: structure tracks whose rotation was resampled generically

    S = dict(
        params=struct_keys, t_end=np.zeros(n_s), t_tams=np.zeros(n_s), end_is_tams=np.zeros(n_s, bool),
        log_age=np.zeros((n_s, n)), y=np.zeros((n_s, n, len(STRUCT_CHANNELS))), xcen=np.zeros((n_s, n)),
        x_init=np.zeros(n_s), p_launch=np.zeros((n_s, len(LAUNCHES))),
        n_raw_pre=np.zeros(n_s, int), n_raw_post=np.zeros(n_s, int),
        first_raw_tau=np.zeros(n_s), tau_step_post=np.zeros(n_s), fc_transition=np.zeros(n_s, bool),
    )
    rot = np.zeros((n_t, n, len(rot_cols)))

    for s in range(n_s):
        tr = np.flatnonzero(struct_id == s)
        r0, r1 = start[tr[0]], stop[tr[0]]
        block = np.asarray(data[r0:r1])
        age, xcen = block[:, col["age"]], block[:, col["xcen"]]
        ystruct = np.column_stack([block[:, col["logTeff"]], np.log10(block[:, col["L"]]),
                                   np.log10(block[:, col["Patm"]]), np.log10(block[:, col["tau"]])])
        label = f"M={struct_keys[s, 0]:g} [Fe/H]={struct_keys[s, 1]:g}"
        if np.any(np.diff(age) <= 0):
            raise ValueError(f"{label}: age is not strictly increasing in the raw table")
        if age[0] > pt.t_start:
            raise ValueError(f"{label}: first age {age[0]:.3e} Gyr is later than t_start {pt.t_start:.3e}")

        t_tams = tams_age(age, xcen, cfg["x_tams"])
        t_end = min(cfg["t_max"], cfg["post_tams_factor"] * t_tams)
        if age[-1] < t_end:
            raise ValueError(f"{label}: the track stops at {age[-1]:.4g} Gyr, before its end point "
                             f"{t_end:.4g} Gyr (incomplete track; narrow mass_range or post_tams_factor)")
        i_stop = min(len(age), int(np.searchsorted(age, t_end, side="left")) + 3)   # keep 2 rows past the end
        age, xcen, ystruct = age[:i_stop], xcen[:i_stop], ystruct[:i_stop]
        la = np.log10(age)

        if coordinate == "anchored":
            node_la = np.log10(pt.node_ages(t_end))
        else:
            inner = age[(age > pt.t_start) & (age < t_end)]
            node_la = kde_node_log_ages(np.log10(np.concatenate([[pt.t_start], inner, [t_end]])), n)
        vals = PchipInterpolator(la, np.column_stack([ystruct, xcen]))(node_la)
        S["t_end"][s], S["t_tams"][s], S["end_is_tams"][s] = t_end, t_tams, t_end < cfg["t_max"]
        S["log_age"][s], S["y"][s], S["xcen"][s], S["x_init"][s] = node_la, vals[:, :-1], vals[:, -1], xcen[0]

        pre = age <= pt.t_launch
        post = ~pre
        in_post = post & (age <= t_end)
        S["n_raw_pre"][s], S["n_raw_post"][s] = pre.sum(), in_post.sum()
        S["first_raw_tau"][s] = age[post][0] - pt.t_launch
        dtau = np.abs(np.diff(ystruct[:, 3]))[in_post[1:]]
        S["tau_step_post"][s] = dtau.max() if len(dtau) else 0.0
        S["fc_transition"][s] = S["tau_step_post"][s] > cfg["tau_step_flag"]

        # rotation columns of the 60 wind combinations: (rows, winds, 9)
        R = np.empty((i_stop, n_w, len(rot_cols)))
        for j, t in enumerate(tr):
            if stop[t] - start[t] != r1 - r0:
                raise ValueError(f"{label}: wind combinations have different numbers of rows")
            b = np.asarray(data[start[t]:start[t] + i_stop])
            same = (np.array_equal(b[:, col["age"]], age) and np.array_equal(b[:, col["xcen"]], xcen)
                    and all(np.array_equal(b[:, col[k]], block[:i_stop, col[k]]) for k in ("logTeff", "L", "Patm", "tau")))
            if not same:
                raise ValueError(f"{label}: structure columns differ between wind combinations")
            R[:, j] = b[:, rot_cols]
        if np.any(R <= 0):
            raise ValueError(f"{label}: non-positive rotation values")
        R = np.log10(R)
        p0 = R[0][:, p_cols]                                          # (winds, launches)
        constant_pre = bool(np.all(R[pre][:, :, p_cols] == p0[None]))
        same_launch = bool(np.ptp(p0, axis=0).max() == 0)
        S["p_launch"][s] = 10.0 ** p0[0] if (constant_pre and same_launch) else np.nan

        clean_launch = constant_pre and same_launch and not np.all(R[post][0][:, p_cols] == p0)
        if coordinate == "kde":
            if cfg["rot_resampling"] == "generic" or not clean_launch:
                # generic resampling, as in the first submission: PCHIP in log10(age) through all rows
                rot[tr] = PchipInterpolator(la, R, axis=0)(node_la).transpose(1, 0, 2)
                n_generic += 1
                continue
            # launch-aware: the launch is a break. Nodes up to the launch age follow the rows before it,
            # with Prot exactly at the launch period; nodes after it follow a PCHIP through the rows after
            # it only, so the unresolved spin-down between the launch and the first row does not set its
            # slopes. Nodes in that gap carry the first row's values: the table holds no information
            # there (first_raw_tau), and they are left out of every loss and metric.
            f_pre = PchipInterpolator(la[pre], R[pre], axis=0, extrapolate=True)
            node_pre = node_la <= lt_launch
            pre_vals = f_pre(node_la[node_pre])
            pre_vals[:, :, p_cols] = p0[None]
            post_vals = PchipInterpolator(la[post], R[post], axis=0)(np.maximum(node_la[~node_pre], la[post][0]))
            rot[tr] = np.concatenate([pre_vals, post_vals]).transpose(1, 0, 2)
            continue

        # anchored: the launch is an anchor, so the table has to launch where the coordinate says
        if not constant_pre:
            raise ValueError(f"{label}: Prot is not constant before t_launch = {pt.t_launch} Gyr "
                             f"(this table launches earlier; set PseudoTime.t_launch to its launch age)")
        if np.all(R[post][0][:, p_cols] == p0):
            raise ValueError(f"{label}: Prot is still at its launch value in the first row after t_launch = "
                             f"{pt.t_launch} Gyr (this table launches later; set PseudoTime.t_launch to its launch age)")
        if not same_launch:
            raise ValueError(f"{label}: the launch period differs between wind combinations")
        # pre-launch: PCHIP in log10(age); Prot is exactly the launch period. The launch node itself
        # lies at most one raw row past the last pre-launch row (short extrapolation of Bcor, Mdot).
        pre_vals = PchipInterpolator(la[pre], R[pre], axis=0, extrapolate=True)(node_la[:pt.n_pre])
        pre_vals[:, :, p_cols] = p0[None]
        # post-launch: PCHIP in the time-since-launch clock, anchored at the launch node
        w_rows = np.log10(1.0 + (age[post] - pt.t_launch) / pt.delta)
        f_post = PchipInterpolator(np.concatenate([[0.0], w_rows]),
                                   np.concatenate([pre_vals[-1:], R[post]]), axis=0)
        post_vals = f_post(pt.node_w(t_end)[1:])
        rot[tr] = np.concatenate([pre_vals, post_vals]).transpose(1, 0, 2)

    # ---- track table -----------------------------------------------------
    M, feh, a, b, m = keys.T
    c = np.round(4 * m * b + a - 2 * m * a, 9)
    _, mc_id = np.unique(np.column_stack([struct_id, m, c]), axis=0, return_inverse=True)
    mc_id = mc_id.ravel()
    anomalous = np.zeros(n_t, bool)
    for w in cfg["exclude_wind"]:
        anomalous |= np.all(np.isclose(keys[:, 2:], np.asarray(w)[None]), axis=1)
    tracks = dict(idx=np.arange(n_t), struct_id=struct_id, wind_id=wind_id, mc_id=mc_id,
                  M=M, FeH=feh, a=a, b=b, m=m, c=c, class_size=np.bincount(mc_id)[mc_id],
                  anomalous=anomalous, fc_transition=S["fc_transition"][struct_id])

    # exact degeneracy: Prot identical inside each class, for every launch
    degeneracy = {}
    multi = np.flatnonzero(np.bincount(mc_id) > 1)
    for k, tag in enumerate(LAUNCHES):
        worst = 0.0
        for cl in multi:
            g = np.flatnonzero(mc_id == cl)
            worst = max(worst, float(np.abs(rot[g[1:], :, 3 * k] - rot[g[0], :, 3 * k]).max()))
        degeneracy[tag] = worst

    # ---- write -----------------------------------------------------------
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "structure.npz"), u=u_grid, **S)
    for k, tag in enumerate(LAUNCHES):
        np.save(os.path.join(out, f"rotation_{tag}.npy"), rot[:, :, 3 * k:3 * k + 3])
    header = ",".join(tracks)
    table = np.column_stack([np.asarray(v, dtype=float) for v in tracks.values()])
    fmt = ["%d"] * 4 + ["%.10g"] * 6 + ["%d"] * 3
    np.savetxt(os.path.join(out, "tracks.csv"), table, delimiter=",", header=header, comments="", fmt=fmt)
    splits = make_splits(tracks, cfg)
    with open(os.path.join(out, "splits.json"), "w") as f:
        json.dump(splits, f, separators=(",", ":"))

    d_age = np.diff(S["log_age"], axis=1)
    i1 = np.flatnonzero(np.isclose(struct_keys[:, 0], 1.0) & np.isclose(struct_keys[:, 1], 0.0))
    summary = dict(
        n_structure=n_s, n_wind=n_w, n_tracks=n_t, n_grid=n,
        n_tracks_outside_mass_range=n_dropped_mass,
        n_distinct_prot_curves=int(mc_id.max() + 1),
        n_distinct_wind_classes=int(len(np.unique(np.column_stack([m, c]), axis=0))),
        n_anomalous_tracks=int(anomalous.sum()),
        n_end_tams=int(S["end_is_tams"].sum()), n_end_age=int((~S["end_is_tams"]).sum()),
        n_structure_generic_rotation_resampling=int(n_generic),
        min_log_age_step_dex=float(d_age.min()), max_log_age_step_dex=float(d_age.max()),
        max_prot_difference_inside_class_dex=degeneracy,
        fc_transition_tracks=[[float(x) for x in struct_keys[s]] for s in np.flatnonzero(S["fc_transition"])],
        launch_period_days_1Msun_solar={tag: float(S["p_launch"][i1[0], k]) for k, tag in enumerate(LAUNCHES)} if len(i1) else {},
        launch_period_days_range={tag: [float(S["p_launch"][:, k].min()), float(S["p_launch"][:, k].max())]
                                  for k, tag in enumerate(LAUNCHES)},
        split_sizes=dict(random={k: len(v) for k, v in splits["random"].items()},
                         excluded=len(splits["excluded"]),
                         lovo={d: len(f) for d, f in splits["lovo"].items()}),
    )
    meta = dict(
        version=2, created=time.strftime("%Y-%m-%d"),
        config={k: v for k, v in cfg.items() if k != "output_dir"},
        coordinate=coordinate,
        pseudotime=(dict(kind="anchored", **pt.to_dict()) if coordinate == "anchored" else
                    dict(kind="kde", n=n, t_start=pt.t_start, bandwidth="scott", t_launch=pt.t_launch,
                         note=("the grid does not depend on t_launch; with rot_resampling='launch' the rotation "
                               "columns are resampled separately before and after it, and nodes between the "
                               "launch and the first raw row after it carry that row's values"))),
        struct_channels=STRUCT_CHANNELS, rot_channels=ROT_CHANNELS,
        launches=list(LAUNCHES), default_launch=DEFAULT_LAUNCH,
        launch_raw_columns={tag: [names[i] for i in launch_cols[tag]] for tag in LAUNCHES},
        units=dict(age="Gyr (log_age is log10)", Teff="K", L="Lsun", Patm="cgs", tau_cz="s",
                   Prot="d", Bcor="Bsun", Mdot="as in the raw table"),
        raw_table=dict(file=os.path.basename(raw_path), bytes=os.path.getsize(raw_path), rows=int(data.shape[0]),
                       modified=time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(raw_path)))),
        software=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
        summary=summary,
    )
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    print(f"[done] wrote {out} in {time.time() - t_begin:.0f} s")
    print(json.dumps(summary, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=DEFAULT_RAW, help="raw master table (default: ../master_Prot0.dat or $STELLAREV_DATA)")
    ap.add_argument("--cache", default=None, help="optional .npy copy of the raw table (created if missing; ~1.4 GB)")
    ap.add_argument("--coordinate", choices=sorted(OUTPUT_DIRS), default=CONFIG["coordinate"],
                    help="kde: data-driven pseudo-time, age map learned (official); anchored: closed form")
    ap.add_argument("--out", default=None, help="output directory (default depends on --coordinate)")
    ap.add_argument("--n-grid", type=int, default=CONFIG["n_grid"], help="grid nodes for --coordinate kde")
    ap.add_argument("--rot-resampling", choices=["launch", "generic"], default=CONFIG["rot_resampling"],
                    help="kde only: how the rotation columns are resampled around the launch (generic = first submission)")
    ap.add_argument("--mass-max", type=float, default=CONFIG["mass_range"][1])
    ap.add_argument("--post-tams-factor", type=float, default=CONFIG["post_tams_factor"])
    ap.add_argument("--n-pre", type=int, default=PseudoTime.n_pre, help="anchored only")
    ap.add_argument("--n-post", type=int, default=PseudoTime.n_post, help="anchored only")
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    args = ap.parse_args()
    cfg = dict(CONFIG, coordinate=args.coordinate, n_grid=args.n_grid, rot_resampling=args.rot_resampling,
               output_dir=args.out or OUTPUT_DIRS[args.coordinate], mass_range=(CONFIG["mass_range"][0], args.mass_max),
               post_tams_factor=args.post_tams_factor, seed=args.seed)
    build(cfg, args.raw, args.cache, PseudoTime(n_pre=args.n_pre, n_post=args.n_post))


if __name__ == "__main__":
    main()
