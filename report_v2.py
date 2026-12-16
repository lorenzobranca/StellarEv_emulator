#!/usr/bin/env python
"""Tables and figures of the full evaluation, from saved predictions.

Reads, for every split that has them,

    models_v2_<c>/prot_don_<launch>_<split>/eval_points.npz   the emulator, all seven outputs (evaluate_v2.py)
    models_v2_<c>/baselines/interp_<split>.npz                interpolation baseline, log Prot (prot_baseline_v2.py)
    models_v2_<c>/baselines/mlp_<split>.npz                   plain MLP baseline, log Prot (mlp_baseline_v2.py)

and the dataset for the truth. Nothing is trained or predicted here, and no GPU is used.

    python report_v2.py                 # official design: writes evaluation_v2_single/report.txt, report.json and the figures
    python report_v2.py --design hybrid # comparison version: writes to evaluation_v2/

--design single (default) reads the predictions of the one-output-model emulator from
models_v2_kde/single_don_<launch>_<split>_u_table/eval_points.npz (train_single_v2.py, evaluate_v2.py);
--design hybrid reads those of the version with structure tables, a Prot network and closed-form
wind relations from the prot_don_* folders listed above. The baselines are the same for both.

Conventions (as in evaluate_v2.py): errors are |predicted - true| in dex at the test tracks' own grid
ages. Grid points between the launch and the first raw row after it are left out, and so are ages past
the end of the emulated track. "Regular tracks" leaves out the tracks at the fully convective
transition, which are listed on their own. The method comparison for log Prot uses one track per
degeneracy class and only points that every method reaches.

"Uniform in age" is a summary that weights every test point by the span of age it stands for between
0.1 and 10 Gyr, each track counting the same. The grid has most of its points at young ages, so the
plain pooled numbers are dominated by them; this one is closer to what a field star sample sees.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataset_v2                                         # noqa: E402
from train_prot_v2 import model_dir, model_root, one_per_class, split_tag      # noqa: E402

CHANNELS = ["logTeff", "logProt", "logBcor", "logPatm", "logtau_cz", "logMdot", "logL"]
DESIGN = "hybrid"          # set by main(): "single" (one output model, official) or "hybrid"
LABELS = dict(logTeff="Teff", logProt="Prot", logBcor="Bcor", logPatm="Patm", logtau_cz="tau_cz", logMdot="Mdot", logL="L")
METHODS = [("emulator", "Emulator"), ("interp", "Interpolation, no network"), ("mlp", "Plain MLP")]
GROUPS = [("Random split", lambda s: s == "random"),
          ("Held-out mass", lambda s: s.startswith("lovo/M/")),
          ("Held-out [Fe/H]", lambda s: s.startswith("lovo/FeH/")),
          ("Held-out b", lambda s: s.startswith("lovo/b/")),
          ("Held-out m", lambda s: s.startswith("lovo/m/"))]
AGE_BINS = [(0.05, 0.1), (0.1, 1.0), (1.0, 14.0)]
MASS_BINS = [(0.2, 0.45), (0.5, 0.95), (1.0, 1.3)]
FINE_AGE = np.geomspace(0.05, 13.8, 25)
AGE_MIN, W_LO, W_HI = 0.1, 0.1, 10.0
TARGET = dict(q50=0.01, q90=0.03)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def qstats(e):
    e = np.asarray(e)
    if e.size == 0:
        return None
    q = np.quantile(e, [.5, .9, .99])
    return dict(n=int(e.size), q50=float(q[0]), q90=float(q[1]), q99=float(q[2]), max=float(e.max()))


def wquantile(e, w, qs=(.5, .9)):
    """Weighted quantiles of e with weights w >= 0."""
    keep = w > 0
    e, w = np.asarray(e)[keep], np.asarray(w)[keep]
    if e.size == 0:
        return [float("nan")] * len(qs)
    o = np.argsort(e)
    c = np.cumsum(w[o])
    return [float(e[o][min(np.searchsorted(c, q * c[-1]), e.size - 1)]) for q in qs]


def age_weights(age):
    """Span of age (Gyr) between 0.1 and 10 Gyr that each grid point of a track stands for. (n, T)."""
    mid = 0.5 * (age[:, 1:] + age[:, :-1])
    lo = np.concatenate([age[:, :1], mid], axis=1)
    hi = np.concatenate([mid, age[:, -1:]], axis=1)
    return np.clip(np.minimum(hi, W_HI) - np.maximum(lo, W_LO), 0.0, None)


def per_track_unit(w, ok):
    w = w * ok
    tot = w.sum(1, keepdims=True)
    return np.where(tot > 0, w / np.maximum(tot, 1e-300), 0.0)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_split(ds, rot, splits, split, coordinate):
    """Errors and masks of one split, or None when the emulator has not been evaluated on it."""
    tr, s = ds["tracks"], ds["structure"]
    if DESIGN == "single":
        import train_single_v2
        directory = train_single_v2.model_dir(split, ds["launch"], "u", "table")
    else:
        directory = model_dir(split, ds["launch"], coordinate)
    path = os.path.join(directory, "eval_points.npz")
    if not os.path.isfile(path):
        return None
    with np.load(path) as z:
        idx, k0, pred, end_age = z["idx"], int(z["k0"]), z["pred"], z["end_age"]
    sid = tr["struct_id"][idx]
    age = 10.0 ** s["log_age"][sid][:, k0:]
    y, r = s["y"][sid][:, k0:], rot[idx][:, k0:]
    truth = np.stack([y[..., 0], r[..., 0], r[..., 1], y[..., 2], y[..., 3], r[..., 2], y[..., 1]], axis=-1)
    err = np.abs(pred - truth).astype(np.float32)
    reach = age <= end_age[:, None]
    con = (age - ds["t_launch"]) >= s["first_raw_tau"][sid][:, None]
    ok = reach & con
    out = dict(split=split, idx=idx, sid=sid, age=age, err=err, ok=ok, fc=tr["fc_transition"][idx], M=tr["M"][idx],
               pred_struct=pred[..., [0, 3, 4, 6]], frac_past_end=float(1.0 - reach[con].mean()))
    out["w"] = per_track_unit(age_weights(age), ok)
    with open(os.path.join(directory, "config.json")) as f:
        c = json.load(f)
    val = c.get("val_rms_dex")
    out["val_rms"] = val["logProt"] if isinstance(val, dict) else val          # the one-output model stores one value per output
    out["source"] = c.get("source") or (f"{c['model']} {c['train']}" if DESIGN == "single" else None)
    with open(os.path.join(directory, "end_to_end.json")) as f:
        out["before_launch"] = json.load(f)["report"].get("before launch")
    # one track per degeneracy class, and the baselines on those tracks
    cls = one_per_class(tr, dataset_v2.get_split(splits, split)["test"])
    pos = {int(t): i for i, t in enumerate(idx)}
    rows = np.array([pos[int(t)] for t in cls])
    out["rows"] = rows
    comp = dict(emulator=dict(err=err[rows, :, 1], ok=ok[rows]))
    for name in ("interp", "mlp"):
        p = os.path.join(model_root(coordinate), "baselines", f"{name}_{split_tag(split)}.npz")
        if os.path.isfile(p):
            with np.load(p) as z:
                if not np.array_equal(z["idx"], cls):
                    raise ValueError(f"{p}: test curves differ from the split's")
                comp[name] = dict(err=np.abs(z["pred"] - truth[rows, :, 1]).astype(np.float32), ok=z["valid"] & con[rows])
    common = np.logical_and.reduce([c_["ok"] for c_ in comp.values()])
    out["comp"], out["common"] = comp, common
    out["dropped_by_common"] = float(1.0 - common.sum() / max(ok[rows].sum(), 1))
    return out


# --------------------------------------------------------------------------
# selections over a list of loaded splits
# --------------------------------------------------------------------------
def pool_emulator(sds, channel, regular=True, age=(AGE_MIN, np.inf), mass=None, only_fc=False):
    """(errors, weights) of one channel, pooled over the splits in sds, all test tracks."""
    k = CHANNELS.index(channel)
    es, ws = [], []
    for d in sds:
        m = d["ok"] & (d["age"] >= age[0]) & (d["age"] < age[1])
        if only_fc:
            m &= d["fc"][:, None]
        elif regular:
            m &= ~d["fc"][:, None]
        if mass is not None:
            m &= ((d["M"] >= mass[0] - 1e-9) & (d["M"] <= mass[1] + 1e-9))[:, None]
        es.append(d["err"][..., k][m])
        ws.append(d["w"][m])
    return (np.concatenate(es), np.concatenate(ws)) if es else (np.zeros(0), np.zeros(0))


def pool_method(sds, method, regular=True, age=(AGE_MIN, np.inf), keep_fold_without_regular=False):
    """(errors, weights) of log Prot for one method on the points every method reaches, one track per class.
    regular=True leaves out the tracks at the fully convective transition; a fold made only of such
    tracks (held-out mass 0.35) is then left out too, unless keep_fold_without_regular is set."""
    es, ws = [], []
    for d in sds:
        if method not in d["comp"]:
            return None
        rows = d["rows"]
        a = d["age"][rows]
        m = d["common"] & (a >= age[0]) & (a < age[1])
        if regular and not (keep_fold_without_regular and d["fc"][rows].all()):
            m &= ~d["fc"][rows][:, None]
        es.append(d["comp"][method]["err"][m])
        ws.append(per_track_unit(age_weights(a), d["common"])[m])
    return (np.concatenate(es), np.concatenate(ws)) if es else None


def summary(e, w):
    st = qstats(e)
    if st is None:
        return None
    st["age_uniform_q50"], st["age_uniform_q90"] = wquantile(e, w)
    return st


def fine_curve(e, a, qs=(.5, .9)):
    """Quantiles of e in the fine age bins. Returns (len(qs), n_bins) with NaN where a bin has < 50 points."""
    out = np.full((len(qs), len(FINE_AGE) - 1), np.nan)
    which = np.digitize(a, FINE_AGE) - 1
    for b in range(len(FINE_AGE) - 1):
        v = e[which == b]
        if v.size >= 50:
            out[:, b] = np.quantile(v, qs)
    return out


def fmt(st, keys=("q50", "q90", "q99", "max")):
    if st is None:
        return "      -" * len(keys)
    return " ".join(f"{st[k]:7.4f}" if k != "max" else f"{st[k]:7.3f}" for k in keys)


# --------------------------------------------------------------------------
def build(coordinate, launch):
    directory = dataset_v2.DEFAULT_DIR if coordinate == "kde" else dataset_v2.ANCHORED_DIR
    ds = dataset_v2.load(directory, launch, mmap=False)
    rot = np.asarray(ds["rot"])
    splits = dataset_v2.load_splits(directory)
    names = ["random"] + [f"lovo/{d}/{v}" for d, folds in splits["lovo"].items() for v in folds]
    loaded = {}
    for n in names:
        d = load_split(ds, rot, splits, n, coordinate)
        if d is not None:
            loaded[n] = d
    return ds, names, loaded


def make_report(ds, names, loaded, coordinate):
    lines, J = [], dict(coordinate=coordinate, launch=ds["launch"], channels=CHANNELS, splits_evaluated=list(loaded),
                        splits_missing=[n for n in names if n not in loaded])
    say = lines.append
    groups = [(g, [loaded[n] for n in names if n in loaded and sel(n)]) for g, sel in GROUPS]
    groups = [(g, sds) for g, sds in groups if sds]
    n_all = {g: sum(1 for n in names if sel(n)) for g, sel in GROUPS}

    what = "time model and one output model" if DESIGN == "single" else "structure tables, Prot network, closed-form wind relations"
    say(f"Full evaluation of the v2 emulator ({what}), coordinate '{coordinate}', launch column set '{ds['launch']}'")
    say(f"{len(loaded)} of {len(names)} splits evaluated" + (f"; missing: {', '.join(J['splits_missing'])}" if J["splits_missing"] else ""))
    src = sorted({str(d["source"]) for d in loaded.values()})
    say(("configuration of the output model: " if DESIGN == "single" else "configuration of the Prot network: ") + "; ".join(src))
    say("|error| in dex. Unless a table says otherwise: ages >= 0.1 Gyr, regular tracks (no fully convective transition).")
    say(f"Accuracy target of the plan for log Prot: median <= {TARGET['q50']} and 90th percentile <= {TARGET['q90']} dex.")

    # ---- 1. methods --------------------------------------------------------
    say("\n1. log Prot: emulator against the baselines (one track per degeneracy class, points every method reaches)")
    say("   test (folds)                 method                        q50     q90     q99     max   | uniform in age 0.1-10 Gyr: q50   q90")
    J["methods"] = {}
    for g, sds in groups:
        J["methods"][g] = {}
        for key, label in METHODS:
            p = pool_method(sds, key)
            st = summary(*p) if p is not None else None
            J["methods"][g][key] = st
            tag = f"{g} ({len(sds)}/{n_all[g]})"
            extra = f"   |  {st['age_uniform_q50']:7.4f} {st['age_uniform_q90']:7.4f}" if st else ""
            say(f"   {tag:28s} {label:26s} {fmt(st)}{extra}")

    # ---- 2. per fold -----------------------------------------------------------
    say("\n2. log Prot, every split: q50 / q90 per method (same points as table 1; all tracks of a fold when none is regular)")
    say("   split            val rms   emulator          interpolation     MLP               points past the emulated end")
    J["per_split"] = {}
    for n in names:
        if n not in loaded:
            continue
        d = loaded[n]
        row = {}
        cells = []
        for key, _ in METHODS:
            p = pool_method([d], key, keep_fold_without_regular=True)
            st = summary(*p) if p is not None else None
            row[key] = st
            cells.append(f"{st['q50']:.4f} / {st['q90']:.4f}" if st else "       -        ")
        row.update(val_rms=d["val_rms"], frac_past_end=d["frac_past_end"])
        J["per_split"][n] = row
        say(f"   {n:14s}  {d['val_rms']:.5f}   " + "   ".join(cells) + f"   {d['frac_past_end']:.2%}")

    # ---- 3. all outputs ----------------------------------------------------------
    say("\n3. Emulator, all seven outputs (all test tracks)")
    say("   test               output      q50     q90     q99     max   | uniform in age 0.1-10 Gyr: q50   q90")
    J["outputs"] = {}
    for g, sds in groups:
        J["outputs"][g] = {}
        for ch in CHANNELS:
            st = summary(*pool_emulator(sds, ch))
            J["outputs"][g][ch] = st
            extra = f"   |  {st['age_uniform_q50']:7.4f} {st['age_uniform_q90']:7.4f}" if st else ""
            say(f"   {g:18s} {LABELS[ch]:8s} {fmt(st)}{extra}")

    # ---- 4. by age ---------------------------------------------------------------------
    say("\n4. Emulator by age bin, q50 / q90 (ages after launch; all test tracks, regular)")
    say("   test               age [Gyr]    " + "  ".join(f"{LABELS[c]:>15s}" for c in CHANNELS))
    J["by_age"] = {}
    for g, sds in groups:
        J["by_age"][g] = {}
        for lo, hi in AGE_BINS:
            cells, J["by_age"][g][f"{lo:g}-{hi:g}"] = [], {}
            for ch in CHANNELS:
                st = qstats(pool_emulator(sds, ch, age=(lo, hi))[0])
                J["by_age"][g][f"{lo:g}-{hi:g}"][ch] = st
                cells.append(f"{st['q50']:.4f} / {st['q90']:.4f}" if st else "-")
            say(f"   {g:18s} {lo:5.2f}-{hi:<5g}  " + "  ".join(f"{c:>15s}" for c in cells))

    # ---- 5. by mass ----------------------------------------------------------------------
    say("\n5. Emulator by mass bin, q50 / q90 (ages >= 0.1 Gyr; all test tracks, regular)")
    say("   test               mass [Msun]  " + "  ".join(f"{LABELS[c]:>15s}" for c in CHANNELS))
    J["by_mass"] = {}
    for g, sds in groups:
        J["by_mass"][g] = {}
        for lo, hi in MASS_BINS:
            cells, J["by_mass"][g][f"{lo:g}-{hi:g}"] = [], {}
            for ch in CHANNELS:
                st = qstats(pool_emulator(sds, ch, mass=(lo, hi))[0])
                J["by_mass"][g][f"{lo:g}-{hi:g}"][ch] = st
                cells.append(f"{st['q50']:.4f} / {st['q90']:.4f}" if st else "-")
            say(f"   {g:18s} {lo:4.2f}-{hi:<4.2f}    " + "  ".join(f"{c:>15s}" for c in cells))

    # ---- 6. fully convective transition ---------------------------------------------------
    say("\n6. Tracks at the fully convective transition (0.35 Msun; 0.40 Msun at [Fe/H] = 0.2), ages >= 0.1 Gyr, q50 / q90 / max")
    J["fc_transition"] = {}
    for g, sds in groups:
        J["fc_transition"][g] = {}
        cells = []
        for ch in ("logProt", "logtau_cz", "logBcor", "logMdot", "logL"):
            st = qstats(pool_emulator(sds, ch, only_fc=True)[0])
            J["fc_transition"][g][ch] = st
            cells.append(f"{LABELS[ch]} {st['q50']:.4f} / {st['q90']:.4f} / {st['max']:.2f}" if st else f"{LABELS[ch]} -")
        say(f"   {g:18s} " + "   ".join(cells))

    # ---- 7. before launch, flatness ------------------------------------------------------------
    say("\n7. Before launch (ages below 50 Myr): worst split, q90 and maximum per output")
    J["before_launch"] = {}
    cells = []
    for ch in CHANNELS:
        v = [d["before_launch"][ch] for d in loaded.values() if d["before_launch"] and d["before_launch"].get(ch)]
        if v:
            J["before_launch"][ch] = dict(q90=max(x["q90"] for x in v), max=max(x["max"] for x in v))
            cells.append(f"{LABELS[ch]} {J['before_launch'][ch]['q90']:.4f} / {J['before_launch'][ch]['max']:.3f}")
    say("   " + "   ".join(cells))

    spread = 0.0
    for d in loaded.values():
        for sidv in np.unique(d["sid"]):
            rows = np.flatnonzero(d["sid"] == sidv)
            if len(rows) > 1:
                spread = max(spread, float(np.ptp(d["pred_struct"][rows], axis=0).max()))
    J["structure_spread_across_wind_parameters_dex"] = spread
    say(f"\n8. Structure outputs across wind parameters: largest difference between test tracks that share (M, [Fe/H]) "
        f"at the same grid age: {spread:.1e} dex "
        + ("(the output model takes a, b, m as inputs for every output, so this is not zero)" if DESIGN == "single"
           else "(they do not take a, b, m as inputs)"))
    worst = max((d["dropped_by_common"] for d in loaded.values()), default=0.0)
    say(f"\nPoints left out of table 1 because another method does not reach them: at most {worst:.2%} of a split.")

    # ---- curves for the figures ---------------------------------------------------------------
    J["fine_age_bins_gyr"] = FINE_AGE.tolist()
    curves = dict(methods={}, outputs={})
    for g, sds in groups:
        curves["methods"][g] = {}
        for key, _ in METHODS:
            es, ags = [], []
            ok_method = all(key in d["comp"] for d in sds)
            if not ok_method:
                continue
            for d in sds:
                rows = d["rows"]
                a = d["age"][rows]
                m = d["common"] & ~d["fc"][rows][:, None]
                es.append(d["comp"][key]["err"][m])
                ags.append(a[m])
            curves["methods"][g][key] = fine_curve(np.concatenate(es), np.concatenate(ags))
        curves["outputs"][g] = {}
        for ch in CHANNELS:
            k = CHANNELS.index(ch)
            es, ags = [], []
            for d in sds:
                m = d["ok"] & ~d["fc"][:, None]
                es.append(d["err"][..., k][m])
                ags.append(d["age"][m])
            curves["outputs"][g][ch] = fine_curve(np.concatenate(es), np.concatenate(ags))
    J["curves"] = {a: {g: {k: v.tolist() for k, v in gv.items()} for g, gv in av.items()} for a, av in curves.items()}
    return "\n".join(lines) + "\n", J, curves


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
# Reference categorical palette of the charting guide, in its fixed order (slots 1-4); the first three
# are the method colours, the same in every figure that compares methods.
C_SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
C_METHOD = dict(emulator=C_SLOTS[0], interp=C_SLOTS[1], mlp=C_SLOTS[2])
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.titlesize": 8.5, "axes.titleweight": "normal",
        "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.grid": True, "axes.grid.which": "major", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 200, "pdf.fonttype": 42,
    })


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    return os.path.join(out, f"{name}.png")


def _logy(ax, fine=True):
    """Log y-axis with plain decimal labels: at 1, 2 and 5 per decade (fine) or on the decades only."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0) if fine else (1.0,), numticks=20))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if v >= 1e-3 else f"$10^{{{int(round(np.log10(v)))}}}$"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _target(ax, value, label=True):
    ax.axhline(value, color=INK2, lw=0.8, zorder=2)
    if label:
        ax.annotate("target", xy=(1.0, value), xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6.5, color=INK2)


def figures(J, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style()
    made = []
    x = np.sqrt(FINE_AGE[1:] * FINE_AGE[:-1])
    rows = [("Median error [dex]", 0, "q50"), ("90th-percentile error [dex]", 1, "q90")]

    # ---- A. log Prot error against age, by test and method --------------------------------------
    gs = [g for g, _ in GROUPS if g in curves["methods"] and curves["methods"][g]]
    if gs:
        fig, axes = plt.subplots(2, len(gs), figsize=(1.75 * len(gs) + 0.6, 4.2), sharex=True, sharey="row", squeeze=False)
        for r, (rname, qi, key) in enumerate(rows):
            for c, g in enumerate(gs):
                ax = axes[r, c]
                for mkey, _ in METHODS:
                    if mkey in curves["methods"][g]:
                        ax.plot(x, curves["methods"][g][mkey][qi], color=C_METHOD[mkey], zorder=3)
                _target(ax, TARGET[key], label=c == 0)
                ax.set_xscale("log"); _logy(ax)
                ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
                if r == 0:
                    ax.set_title(g, color=INK)
                if r == 1:
                    ax.set_xlabel("Age [Gyr]")
                if c == 0:
                    ax.set_ylabel(rname)
        present = [m for m in METHODS if any(m[0] in curves["methods"][g] for g in gs)]
        fig.legend([Line2D([0], [0], color=C_METHOD[k], lw=2) for k, _ in present], [lab for _, lab in present],
                   loc="upper center", ncol=len(present), bbox_to_anchor=(0.5, 1.03), title="log Prot", title_fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        made.append(_save(fig, out, "fig_prot_error_vs_age"))
        plt.close(fig)

    # ---- B. log Prot error of every fold ----------------------------------------------------------
    per = J["per_split"]
    dims = [("M", "Held-out mass [Msun]"), ("FeH", "Held-out [Fe/H]"), ("b", "Held-out b"), ("m", "Held-out m")]
    folds = {d: sorted([(float(n.split("/")[2]), n) for n in per if n.startswith(f"lovo/{d}/")]) for d, _ in dims}
    dims = [(d, lab) for d, lab in dims if folds[d]]
    if dims:
        widths = [max(1.2, 0.36 * len(folds[d]) + 0.6) for d, _ in dims]
        fig, axes = plt.subplots(2, len(dims), figsize=(sum(widths) + 0.8, 4.2), sharey="row", squeeze=False,
                                 gridspec_kw=dict(width_ratios=widths))
        for r, (rname, qi, key) in enumerate(rows):
            for c, (d, lab) in enumerate(dims):
                ax = axes[r, c]
                vals = [v for v, _ in folds[d]]
                pos = np.arange(len(vals))
                for off, (mkey, _) in zip((-0.16, 0.0, 0.16), METHODS):          # side by side, so no marker hides another
                    yv = [per[n][mkey][key] if per[n].get(mkey) else np.nan for _, n in folds[d]]
                    if np.all(np.isnan(yv)):
                        continue
                    ax.plot(pos + off, yv, color=C_METHOD[mkey], lw=1.2 if len(vals) > 1 else 0, marker="o", ms=5.5,
                            mec=SURFACE, mew=1.2, zorder=3)
                _target(ax, TARGET[key], label=c == 0)
                _logy(ax)
                ax.set_xlim(-0.6, len(vals) - 0.4)
                step = 2 if len(vals) > 12 else 1
                ax.set_xticks(pos[::step]); ax.set_xticklabels([f"{v:g}" for v in vals[::step]])
                ax.grid(axis="x", visible=False)
                if r == 1:
                    ax.set_xlabel(lab)
                else:
                    ax.tick_params(labelbottom=False)
                if c == 0:
                    ax.set_ylabel(rname)
        present = [m for m in METHODS if any(per[n].get(m[0]) for n in per)]
        fig.legend([Line2D([0], [0], color=C_METHOD[k], lw=0, marker="o", ms=6, mec=SURFACE, mew=1.2) for k, _ in present],
                   [lab for _, lab in present], loc="upper center", ncol=len(present), bbox_to_anchor=(0.5, 1.03),
                   title="log Prot, one point per held-out value", title_fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        made.append(_save(fig, out, "fig_prot_error_by_fold"))
        plt.close(fig)

    # ---- C. all outputs against age, emulator only -----------------------------------------------------
    tests = [("Random split", "Random split"), ("Held-out mass", "Held-out mass"), ("Held-out [Fe/H]", "Held-out [Fe/H]"),
             ("Held-out b", "Held-out b")]
    tests = [(g, lab) for g, lab in tests if g in curves["outputs"]]
    if tests:
        order = ["logProt", "logBcor", "logMdot", "logtau_cz", "logL", "logPatm", "logTeff"]
        fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0), sharex=True, sharey=True)
        for ax, ch in zip(axes.flat, order):
            for (g, _), col in zip(tests, C_SLOTS):
                ax.plot(x, curves["outputs"][g][ch][1], color=col, zorder=3)
            ax.set_xscale("log"); _logy(ax, fine=False)
            ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
            ax.set_title(LABELS[ch].replace("tau_cz", "τcz"), color=INK)
        for ax in axes[1]:
            ax.set_xlabel("Age [Gyr]")
        for ax in axes[:, 0]:
            ax.set_ylabel("90th-percentile error [dex]")
        lax = axes.flat[-1]
        lax.axis("off")
        lax.legend([Line2D([0], [0], color=col, lw=2) for _, col in zip(tests, C_SLOTS)], [lab for _, lab in tests],
                   loc="center", title="Emulator, test", title_fontsize=8)
        axes[0, 3].tick_params(labelbottom=True)
        fig.tight_layout()
        made.append(_save(fig, out, "fig_outputs_error_vs_age"))
        plt.close(fig)
    return made


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--out", default=None, help="output folder (default: evaluation_v2, or evaluation_v2_anchored)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--design", choices=["single", "hybrid"], default="single")
    args = ap.parse_args()
    if args.design == "single" and args.coordinate != "kde":
        raise SystemExit("the one-output-model design exists on the KDE pseudo-time only")
    global DESIGN
    DESIGN = args.design

    out = args.out or os.path.join(HERE, "evaluation_v2" + ("_single" if args.design == "single" else "" if args.coordinate == "kde" else "_anchored"))
    os.makedirs(out, exist_ok=True)
    ds, names, loaded = build(args.coordinate, args.launch)
    if not loaded:
        raise SystemExit("no split has eval_points.npz yet; run run_folds_v2.py or evaluate_v2.py first")
    text, J, curves = make_report(ds, names, loaded, args.coordinate)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(J, f, indent=1)
    print(text)
    if not args.no_figures:
        for p in figures(J, curves, out):
            print("figure:", p)
    print("saved", os.path.join(out, "report.txt"))


if __name__ == "__main__":
    main()
