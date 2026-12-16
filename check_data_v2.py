#!/usr/bin/env python
"""Acceptance checks for a v2 dataset (run after data_maker_v2.py). Works for both coordinates.

Without options (dataset only, about a minute):
  1. integrity        finite values, age strictly increasing, common start, end at TAMS or t_max
  2. degeneracy       Prot identical inside every (structure, m, c) class; scan for anomalous wind combinations
  3. splits           parts disjoint, no class split across parts, held-out values absent from training
  4. structure        leave-one-mass-out and leave-one-[Fe/H]-out interpolation at fixed pseudo-time,
                      including the age map (what the time model has to get right between grid masses)
  5. Prot             the same leave-one-mass-out interpolation for log Prot (first look at the baseline)

With --raw (needs the raw table or its .npy cache, a few minutes):
  6. fidelity         raw rows rebuilt from the grid by linear interpolation in pseudo-time
  7. coordinates      the leave-one-mass-out test for the KDE pseudo-time, arc length in the HR diagram
                      and the anchored closed form, on the same tracks and end points

The interpolation tests hold out one grid value and interpolate linearly between its two neighbours,
so they run at twice the real grid spacing: a stress test, not the accuracy of the final emulator.
The report is printed and saved to <dataset>/qa_report.txt.
"""

import argparse
import os

import numpy as np

import dataset_v2
from pseudotime import PseudoTime, kde_node_log_ages

THRESHOLD = 0.1     # dex, pass mark for the interpolation tests
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def interp_uniform(u, y):
    """Linear interpolation along the last axis of y (sampled on a uniform grid over [0, 1]) at u."""
    n = y.shape[-1]
    x = np.clip(u, 0.0, 1.0) * (n - 1)
    i = np.clip(np.floor(x).astype(int), 0, n - 2)
    f = x - i
    return y[..., i] * (1.0 - f) + y[..., i + 1] * f


def _key(m, f):
    return (round(float(m), 9), round(float(f), 9))


def _neighbour_triples(values):
    return [(values[i - 1], values[i], values[i + 1]) for i in range(1, len(values) - 1)]


# --------------------------------------------------------------------------
def check_integrity(ds):
    say("1. Integrity")
    s, rot, u = ds["structure"], np.asarray(ds["rot"]), ds["u"]
    la = s["log_age"]
    d = np.diff(la, axis=1)
    t_start = ds["meta"]["pseudotime"]["t_start"]
    checks = [
        ("all values finite", bool(np.isfinite(s["y"]).all() and np.isfinite(la).all() and np.isfinite(rot).all())),
        ("age strictly increasing on every track, no repeated node", bool(d.min() > 0)),
        ("first node at the common start age", bool(np.allclose(10 ** la[:, 0], t_start, rtol=1e-12))),
        ("last node at t_end", bool(np.allclose(10 ** la[:, -1], s["t_end"], rtol=1e-12))),
        ("tracks end at t_max or at the TAMS", bool(np.all(s["end_is_tams"] | np.isclose(s["t_end"], ds["meta"]["config"]["t_max"])))),
    ]
    if ds["coordinate"] == "anchored":
        pt = ds["pt"]
        il = pt.i_launch
        checks += [
            ("launch node at t_launch", bool(np.allclose(10 ** la[:, il], pt.t_launch, rtol=1e-12))),
            ("closed-form age map reproduces the stored nodes",
             bool(max(np.abs(np.log10(pt.age_from_u(u, te)) - x).max() for te, x in zip(s["t_end"], la)) < 1e-9)),
            ("u_from_age inverts age_from_u",
             bool(max(np.abs(pt.u_from_age(10 ** x, te) - u).max() for te, x in zip(s["t_end"], la)) < 1e-9)),
            ("Prot constant up to the launch node", bool(np.all(rot[:, :il + 1, 0] == rot[:, :1, 0]))),
        ]
    for name, ok in checks:
        say(f"   [{'ok' if ok else 'FAIL'}] {name}")
    say(f"   coordinate: {ds['coordinate']}; {len(u)} nodes; log-age step between nodes {d.min():.2e} to {d.max():.2e} dex")
    pre = (la < np.log10(ds["t_launch"])).sum(1)
    say(f"   nodes before the {ds['t_launch'] * 1e3:g} Myr launch: {pre.min()} to {pre.max()} per track (of {len(u)})")
    say(f"   end point: {int(s['end_is_tams'].sum())} structure tracks end at the TAMS, {int((~s['end_is_tams']).sum())} at t_max")
    say(f"   raw rows per structure track after launch: {s['n_raw_post'].min()} to {s['n_raw_post'].max()} (median {int(np.median(s['n_raw_post']))})")
    return all(ok for _, ok in checks)


def check_degeneracy(ds):
    say("\n2. Wind-parameter degeneracy and anomalies")
    tr, s, rot = ds["tracks"], ds["structure"], np.asarray(ds["rot"])
    worst, n_multi = 0.0, 0
    for cl in np.flatnonzero(np.bincount(tr["mc_id"]) > 1):
        g = np.flatnonzero(tr["mc_id"] == cl)
        n_multi += 1
        worst = max(worst, float(np.abs(rot[g[1:], :, 0] - rot[g[0], :, 0]).max()))
    n_wind_classes = len(np.unique(np.column_stack([tr["m"], tr["c"]]), axis=0))
    say(f"   {len(np.unique(tr['wind_id']))} wind combinations (a, b, m) form {n_wind_classes} distinct (m, c) classes, c = 4mb + a - 2ma")
    say(f"   {n_multi} classes hold two tracks; largest |d log Prot| inside a class: {worst:.1e} dex "
        f"[{'ok' if worst == 0 else 'FAIL'}: Prot depends on (a, b) only through c]")
    # anomaly scan: at fixed (structure, m), Prot at fixed age should not drop by much as c increases
    viol = {}
    for sid in range(len(s["t_end"])):
        for age in (0.3, 1.0, 3.0, 6.0):
            if age > s["t_end"][sid]:
                continue
            uu = np.atleast_1d(dataset_v2.u_from_age(ds, sid, age))
            for mm in np.unique(tr["m"]):
                g = np.flatnonzero((tr["struct_id"] == sid) & (tr["m"] == mm))
                g = g[np.argsort(tr["c"][g], kind="stable")]
                lp = interp_uniform(uu, rot[g, :, 0])[:, 0]
                for k in np.flatnonzero(np.diff(lp) < -0.05):
                    key = (tr["a"][g[k]], tr["b"][g[k]], tr["m"][g[k]])
                    viol[key] = viol.get(key, 0) + 1
    excluded = {tuple(w) for w in ds["meta"]["config"]["exclude_wind"]}
    if viol:
        say("   wind combinations whose Prot exceeds the next-higher-c neighbour by > 0.05 dex (count over structures and ages):")
        for key, cnt in sorted(viol.items(), key=lambda kv: -kv[1]):
            tag = "excluded from all splits" if tuple(float(x) for x in key) in excluded else "NOT excluded"
            say(f"      a={key[0]:g} b={key[1]:g} m={key[2]:g}: {cnt} cases  ({tag})")
    else:
        say("   no wind combination breaks the monotonic trend of Prot with c")
    say(f"   flagged tracks: {int(tr['anomalous'].sum())} anomalous (excluded), {int(tr['fc_transition'].sum())} at the "
        f"fully convective transition (kept, flagged): " + ", ".join(f"M={a:g} [Fe/H]={b:g}" for a, b in ds["meta"]["summary"]["fc_transition_tracks"]))
    return worst == 0


def check_splits(ds):
    say("\n3. Splits")
    tr, sp = ds["tracks"], dataset_v2.load_splits(ds["directory"])
    cls, ok_all = tr["mc_id"], True

    def audit(fold, held=None):
        nonlocal ok_all
        parts = {k: np.asarray(v, dtype=int) for k, v in fold.items()}
        allidx = np.concatenate(list(parts.values()))
        disjoint = len(allidx) == len(np.unique(allidx))
        owner, clean = {}, True
        for k in ("train", "val", "test"):
            for c in np.unique(cls[parts[k]]):
                clean &= owner.setdefault(c, k) == k
        no_anom = not tr["anomalous"][allidx].any()
        complete = len(allidx) + len(sp["excluded"]) == len(cls)
        unseen = True
        if held:
            dim, v = held
            seen = np.concatenate([parts["train"], parts["val"]])
            unseen = not np.any(np.isclose(tr[dim][seen], v)) and bool(np.all(np.isclose(tr[dim][parts["test"]], v)))
        good = disjoint and clean and no_anom and complete and unseen
        ok_all &= good
        return good, parts

    good, parts = audit(sp["random"])
    say(f"   [{'ok' if good else 'FAIL'}] random: train {len(parts['train'])}, val {len(parts['val'])}, test {len(parts['test'])}, "
        f"excluded {len(sp['excluded'])}")
    for dim, folds in sp["lovo"].items():
        res = [audit(f, (dim, float(v))) for v, f in folds.items()]
        sizes = [len(p["test"]) for _, p in res]
        dropped = [len(p["dropped"]) for _, p in res]
        say(f"   [{'ok' if all(g for g, _ in res) else 'FAIL'}] leave-one-{dim}-out: {len(folds)} folds ({', '.join(folds)}), "
            f"test {min(sizes)}-{max(sizes)} tracks, dropped for degeneracy {min(dropped)}-{max(dropped)}")
    say("   checked: parts disjoint, every non-excluded track used once, no degeneracy class split across "
        "train/val/test, held-out value absent from train and val")
    return ok_all


# --------------------------------------------------------------------------
def structure_interpolation(ds):
    say("\n4. Structure and age map: leave-one-out linear interpolation at fixed pseudo-time")
    s, u = ds["structure"], ds["u"]
    names = ds["meta"]["struct_channels"]
    la, y = s["log_age"], s["y"]
    l_launch = np.log10(ds["t_launch"])
    sid = {_key(m, f): i for i, (m, f) in enumerate(s["params"])}
    masses, fehs = np.unique(s["params"][:, 0]), np.unique(s["params"][:, 1])

    def one(i0, i1, i2, w):
        """Hold out track i1; outputs and age map are interpolated at fixed u between i0 and i2."""
        yi = (1 - w) * y[i0] + w * y[i2]
        lai = (1 - w) * la[i0] + w * la[i2]
        valid = la[i1] <= lai[-1]                       # true ages the interpolated track reaches
        us = np.interp(la[i1], lai, u)
        err = np.abs(interp_uniform(us, yi.T).T - y[i1])
        err[~valid] = np.nan
        pre = la[i1] < l_launch
        return dict(pre=np.nanmax(err[pre], axis=0), post=np.nanmax(err[~pre], axis=0), err_post=err[~pre],
                    age_map=float(np.abs(lai - la[i1]).max()), end_age=float(abs(lai[-1] - la[i1][-1])))

    say("   Error at fixed age (age map and outputs both interpolated), |dex|, worst case over [Fe/H].")
    say("   Columns: " + ", ".join(names) + "; then the age-map error at fixed pseudo-time and the end-age error.")
    say(f"     M     before launch (< {ds['t_launch'] * 1e3:g} Myr)           after launch                     age map  end age   flags")
    fails_post, fails_pre, pooled, worst_map = {n: [] for n in names}, {n: [] for n in names}, [], 0.0
    for m0, m1, m2 in _neighbour_triples(masses):
        w = (m1 - m0) / (m2 - m0)
        res = [one(sid[_key(m0, f)], sid[_key(m1, f)], sid[_key(m2, f)], w) for f in fehs]
        pre, post = np.max([r["pre"] for r in res], 0), np.max([r["post"] for r in res], 0)
        amap, eend = max(r["age_map"] for r in res), max(r["end_age"] for r in res)
        worst_map = max(worst_map, amap)
        pooled.append(np.concatenate([r["err_post"] for r in res]))
        flags = [f"{n} after" for n, v in zip(names, post) if v > THRESHOLD] + [f"{n} before" for n, v in zip(names, pre) if v > THRESHOLD]
        for n, a, b in zip(names, pre, post):
            if a > THRESHOLD: fails_pre[n].append(m1)
            if b > THRESHOLD: fails_post[n].append(m1)
        say(f"    {m1:.2f}   " + " ".join(f"{v:7.4f}" for v in pre) + "   " + " ".join(f"{v:7.4f}" for v in post)
            + f"   {amap:7.4f}  {eend:7.4f}   " + ("; ".join(flags) if flags else "-"))
    pooled = np.concatenate(pooled)
    say("   Pooled error after launch over all held-out masses: " + "; ".join(
        f"{n} q50 {np.nanquantile(pooled[:, k], .5):.4f} q90 {np.nanquantile(pooled[:, k], .9):.4f} max {np.nanmax(pooled[:, k]):.3f}"
        for k, n in enumerate(names)))
    say(f"   Age map at fixed pseudo-time: worst error over all held-out masses {worst_map:.3f} dex")
    for n in names:
        post_txt = "none" if not fails_post[n] else ", ".join(f"{v:g}" for v in fails_post[n])
        pre_txt = "none" if not fails_pre[n] else ", ".join(f"{v:g}" for v in fails_pre[n])
        say(f"   {n}: held-out masses above {THRESHOLD} dex after launch: {post_txt}; before launch: {pre_txt}")

    for f0, f1, f2 in _neighbour_triples(fehs):
        w = (f1 - f0) / (f2 - f0)
        res = [one(sid[_key(m, f0)], sid[_key(m, f1)], sid[_key(m, f2)], w) for m in masses]
        say(f"   Leave-one-[Fe/H]-out ({f1:g} from {f0:g} and {f2:g}), worst mass: before launch "
            + " ".join(f"{v:.4f}" for v in np.max([r['pre'] for r in res], 0)) + " | after launch "
            + " ".join(f"{v:.4f}" for v in np.max([r['post'] for r in res], 0))
            + f" | age map {max(r['age_map'] for r in res):.3f}")
    ok = all(not fails_post[n] for n in names if n != "logtau_cz")
    return ok, fails_post, worst_map


def prot_interpolation(ds):
    say("\n5. log Prot: leave-one-mass-out linear interpolation at fixed pseudo-time (same wind parameters)")
    s, tr, u, rot = ds["structure"], ds["tracks"], ds["u"], np.asarray(ds["rot"][:, :, 0])
    la = s["log_age"]
    masses, fehs = np.unique(s["params"][:, 0]), np.unique(s["params"][:, 1])
    sid = {_key(m, f): i for i, (m, f) in enumerate(s["params"])}
    keep_w = ~tr["anomalous"][tr["struct_id"] == 0]
    say(f"   Error at fixed age, |dex|, ages >= 0.1 Gyr, {int(keep_w.sum())} wind combinations x {len(fehs)} [Fe/H] ({ds['launch']} launch).")
    say("     M      q50      q90      q99      max")
    pooled = []
    for m0, m1, m2 in _neighbour_triples(masses):
        w = (m1 - m0) / (m2 - m0)
        errs = []
        for f in fehs:
            i0, i1, i2 = (sid[_key(m, f)] for m in (m0, m1, m2))
            g0, g1, g2 = (np.flatnonzero(tr["struct_id"] == i)[keep_w] for i in (i0, i1, i2))
            pi = (1 - w) * rot[g0] + w * rot[g2]
            lai = (1 - w) * la[i0] + w * la[i2]
            sel = (la[i1] <= lai[-1]) & (la[i1] >= -1.0)
            us = np.interp(la[i1][sel], lai, u)
            errs.append(np.abs(interp_uniform(us, pi) - rot[g1][:, sel]).ravel())
        e = np.concatenate(errs)
        pooled.append(e)
        say(f"    {m1:.2f}  " + "  ".join(f"{np.quantile(e, q):7.4f}" for q in (.5, .9, .99)) + f"  {e.max():7.3f}")
    e = np.concatenate(pooled)
    say("    all   " + "  ".join(f"{np.quantile(e, q):7.4f}" for q in (.5, .9, .99)) + f"  {e.max():7.3f}")


# --------------------------------------------------------------------------
def raw_checks(ds, raw_path, cache):
    import data_maker_v2 as dm
    from scipy.interpolate import PchipInterpolator

    names, data = dm.read_raw(raw_path, cache)
    col, launch_cols = dm.column_map(names)
    keys, start, stop = dm.find_tracks(data, col)
    s, tr, u, rot = ds["structure"], ds["tracks"], ds["u"], np.asarray(ds["rot"])
    lookup = {tuple(k): (a, b) for k, a, b in zip(map(tuple, keys), start, stop)}
    rcols = launch_cols[ds["launch"]]
    t_start, t_launch = ds["meta"]["pseudotime"]["t_start"], ds["t_launch"]

    def raw_block(t):
        r0, r1 = lookup[tuple(np.round([tr[k][t] for k in ("M", "FeH", "a", "b", "m")], 9))]
        return np.asarray(data[r0:r1])

    say("\n6. Resampling fidelity: raw rows rebuilt from the grid by linear interpolation in pseudo-time, |dex|")
    # KDE grid built with the launch as a break: no node sits on the launch, so the rotation columns of a
    # row are read from the nodes on its own side of the launch (as the emulator does for Prot)
    launch_break = ds["coordinate"] == "kde" and ds["meta"]["config"].get("rot_resampling", "generic") == "launch"
    if launch_break:
        say("   rotation columns: rows up to the launch are read from the nodes before it, rows after it from the nodes after it")
    acc = {"pre": [], "post": [], "post_fc": []}
    for t in range(len(tr["idx"])):
        sidx = tr["struct_id"][t]
        te = s["t_end"][sidx]
        block = raw_block(t)
        age = block[:, col["age"]]
        sel = (age >= t_start) & (age <= te)
        age = age[sel]
        truth = np.column_stack([np.log10(block[sel][:, rcols]), block[sel][:, col["logTeff"]],
                                 np.log10(block[sel][:, [col["L"], col["Patm"], col["tau"]]])])
        grid = np.concatenate([rot[t].T, s["y"][sidx].T])            # (7, n)
        uq = dataset_v2.u_from_age(ds, sidx, age)
        val = interp_uniform(uq, grid).T
        post = age > t_launch
        if launch_break:
            k = int((s["log_age"][sidx] <= np.log10(t_launch)).sum()) - 1            # last node before the launch
            val[:, :3] = interp_uniform(np.where(post, np.maximum(uq, u[k + 1]), np.minimum(uq, u[k])), grid[:3]).T
        err = np.abs(val - truth)
        acc["pre"].append(err[~post].max(0))
        acc["post_fc" if tr["fc_transition"][t] else "post"].append(err[post].max(0))
    cols = ds["meta"]["rot_channels"] + ds["meta"]["struct_channels"]
    say("   per-track maximum error; columns: " + ", ".join(cols))
    for key, label in (("pre", "before launch, all tracks           "), ("post", "after launch, regular tracks        "),
                       ("post_fc", "after launch, fully-conv. transition")):
        a = np.array(acc[key])
        say(f"   {label}: q50 " + " ".join(f"{v:.4f}" for v in np.quantile(a, .5, axis=0)))
        say(f"   {' ' * len(label)}  q99 " + " ".join(f"{v:.4f}" for v in np.quantile(a, .99, axis=0)))
        say(f"   {' ' * len(label)}  max " + " ".join(f"{v:.4f}" for v in a.max(0)))

    say("\n7. Coordinate comparison: leave-one-mass-out interpolation of the structure tracks, |dex|")
    say("   Same tracks, same end point (TAMS or t_max), same number of nodes; only the coordinate changes.")
    masses, fehs = np.unique(s["params"][:, 0]), np.unique(s["params"][:, 1])
    n = len(u)
    pt = ds["pt"] or PseudoTime()
    P = {}
    for sidx, (m, f) in enumerate(s["params"]):
        block = raw_block(np.flatnonzero(tr["struct_id"] == sidx)[0])
        age = block[:, col["age"]]
        yy = np.column_stack([block[:, col["logTeff"]], np.log10(block[:, [col["L"], col["Patm"], col["tau"]]])])
        fz = PchipInterpolator(np.log10(age), yy)
        te = s["t_end"][sidx]
        knots = np.log10(np.concatenate([[t_start], age[(age > t_start) & (age < te)], [te]]))
        P[_key(m, f)] = dict(lk=knots, y=fz(knots), f=fz, te=te)

    def node_log_ages(p, kind):
        lk, yy = p["lk"], p["y"]
        if kind == "kde":           # data-driven pseudo-time (density of the track's rows), as in the dataset maker
            return kde_node_log_ages(lk, n)
        if kind == "anchored":      # closed form
            return np.interp(np.linspace(0, 1, n), pt.u_grid(), np.log10(pt.node_ages(p["te"])))
        if kind == "hr_arc":        # arc length in (log Teff, log L); a small time term keeps it increasing
            d = np.sqrt((np.diff(yy[:, 0]) / 0.05) ** 2 + (np.diff(yy[:, 1]) / 0.5) ** 2 + (np.diff(lk) * 1e-3) ** 2)
        else:                       # hr_arc+age: arc length in (log age, log Teff, log L)
            d = np.sqrt((np.diff(yy[:, 0]) / 0.05) ** 2 + (np.diff(yy[:, 1]) / 0.5) ** 2 + np.diff(lk) ** 2)
        cum = np.concatenate([[0.0], np.cumsum(d)])
        return np.interp(np.linspace(0, 1, n), cum / cum[-1], lk)

    ug = np.linspace(0, 1, n)
    say("   coordinate     error at fixed age after launch, q90 / max: logTeff  logL  logPatm  logtau_cz     age map at fixed u (max)   masses > 0.1 dex in logL")
    for kind, label in (("kde", "KDE        "), ("hr_arc", "HR arc     "), ("hr_arc+age", "HR arc+age "), ("anchored", "anchored   ")):
        G = {}
        for k, p in P.items():
            lt = node_log_ages(p, kind)
            G[k] = (lt, p["f"](lt))
        errs, age_err, bad = [], 0.0, set()
        for m0, m1, m2 in _neighbour_triples(masses):
            w = (m1 - m0) / (m2 - m0)
            for f in fehs:
                (t0, y0), (t1, y1), (t2, y2) = (G[_key(m, f)] for m in (m0, m1, m2))
                ti, yi = (1 - w) * t0 + w * t2, (1 - w) * y0 + w * y2
                age_err = max(age_err, float(np.abs(ti - t1).max()))
                lq = np.linspace(np.log10(t_launch), min(t1[-1], ti[-1]), 1500)
                us = np.interp(lq, ti, ug)
                e = np.abs(np.stack([np.interp(us, ug, yi[:, c]) for c in range(4)], 1) - P[_key(m1, f)]["f"](lq))
                errs.append(e)
                if e[:, 1].max() > THRESHOLD:
                    bad.add(m1)
        e = np.concatenate(errs)
        say(f"   {label}   " + "  ".join(f"{np.quantile(e[:, c], .9):.4f}/{e[:, c].max():.3f}" for c in range(4))
            + f"      {age_err:.3f}                      {len(bad)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=dataset_v2.DEFAULT_DIR)
    ap.add_argument("--launch", default=None)
    ap.add_argument("--raw", nargs="?", const=None, default=False,
                    help="also run the checks that need the raw table (optional path; default as in data_maker_v2)")
    ap.add_argument("--cache", default=None, help=".npy cache of the raw table")
    args = ap.parse_args()

    ds = dataset_v2.load(args.dir, args.launch, mmap=False)
    m = ds["meta"]
    say(f"Dataset {os.path.basename(os.path.normpath(args.dir))} (created {m['created']}), coordinate '{ds['coordinate']}', "
        f"launch column set '{ds['launch']}': {m['summary']['n_structure']} structure tracks, "
        f"{m['summary']['n_tracks']} rotation tracks, {m['summary']['n_grid']} nodes\n")
    ok1 = check_integrity(ds)
    ok2 = check_degeneracy(ds)
    ok3 = check_splits(ds)
    ok4, fails, worst_map = structure_interpolation(ds)
    prot_interpolation(ds)
    if args.raw is not False:
        import data_maker_v2 as dm
        raw_checks(ds, args.raw or dm.DEFAULT_RAW, args.cache)

    say("\nSummary")
    say(f"   integrity {'ok' if ok1 else 'FAIL'}; degeneracy {'ok' if ok2 else 'FAIL'}; splits {'ok' if ok3 else 'FAIL'}")
    say(f"   structure interpolation after launch, logTeff / logL / logPatm within {THRESHOLD} dex at every held-out mass: {'yes' if ok4 else 'NO'}")
    tau = fails["logtau_cz"]
    say("   logtau_cz within the same mark: " + ("yes" if not tau else "no, at held-out masses " + ", ".join(f"{v:g}" for v in tau)))
    say(f"   age map at fixed pseudo-time, worst leave-one-mass-out error: {worst_map:.3f} dex")
    with open(os.path.join(args.dir, "qa_report.txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"\nreport saved to {os.path.join(args.dir, 'qa_report.txt')}")


if __name__ == "__main__":
    main()
