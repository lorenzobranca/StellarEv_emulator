"""Figures of the mock inference (called by mock_report_v2.py; reads saved results only, no sampling, no GPU).

    recovery           for every mock cluster, how far the posterior mean of c and of m lies from the truth,
                       in posterior standard deviations, by test and by treatment of the emulator error
    coverage           how often the 68% and 95% intervals of c and m contain the truth, same rows
    offset_vs_width    offset of c against its posterior width, one point per cluster
    posterior_example  the posterior of one cluster: (b, m) with a known, without and with the error term,
                       and (a, c) with a free, where c stays put and a takes any value of its prior range
    cluster_periods    the periods of one mock cluster: Rotevol, the mock observations and the emulator at the
                       true parameters, for the released emulator and for one that never saw the true b
    error_term         the emulator error that goes into the likelihood, as a map in mass and age
    gradient_check     the emulator against Rotevol: change of log Prot between neighbouring grid values of b
                       and of m, and the derivative along the direction in which Rotevol's periods do not change
                       (needs gradient_check_random.npz from check_gradients_v2.py)
    joint_example      one fit with masses and age free: recovered masses, age against c, and (b, m)
    corner_*           corner plots of single fits (68% and 95% contours of the posterior draws, truth marked):
                       grid_values (b, m, c; released emulator), heldout_b2 and heldout_b3 (the same for an emulator
                       that never saw the true b, without and with the held-out error term), a_free (a, b, m, c)
                       and joint (b, m, c, age and three of the masses)

The corner plots use the draws kept in the saved runs: 4 chains of 500 for the first realisations of a cluster.
Runs saved with the tag 'corner' are used instead when they exist and have converged; they are the same clusters and
the same noise realisation with longer chains (4 chains of 2500), which gives smoother contours:

    python mock_inference_v2.py sweep --set corner
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inference_v2")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # first three slots of the categorical palette
BLUE_LIGHT, BLUE_DARK = "#84b9f3", "#1757ac"                  # two steps of the blue ramp, for an ordered pair
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]     # sequential, light to dark
TESTS = ("grid values", "held-out b", "held-out m")
SIGMA_OBS = 0.05 / np.log(10.0)                               # the 5% noise in dex
INK, INK2, GRID, BAND = "#191919", "#666666", "#e4e4e4", "#f1f1f1"
ERROR_NAMES = {"none": "no error term", "val": "validation residuals", "heldout": "held-out residuals", "heldout-cov": "held-out, correlated"}
Z_LIMIT = 12.0


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 0, "axes.spines.top": False,
        "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 220,
        "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def _known(rows, **kw):
    return [r for r in rows if r["fit"] == "wind" and not r["free_a"] and all(r[k] == v for k, v in kw.items())]


def fig_recovery(rows, suffix=""):
    plt = _style()
    groups = []
    for test in ("grid values", "held-out b", "held-out m"):
        for predictor in ("emulator", "interpolation"):
            for error in ("none", "val", "heldout", "heldout-cov"):
                sel = _known(rows, test=test, predictor=predictor, error=error)
                if sel:
                    groups.append((test, predictor, error, sel))
    if not groups:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.36 * len(groups) + 1.5), sharey=True)
    y, yticks, labels, last = 0.0, [], [], None
    rng = np.random.default_rng(0)
    for test, predictor, error, sel in groups:
        y -= 1.0 if test == last else 1.6
        last = test
        yticks.append(y)
        labels.append(f"{test}:  " + (ERROR_NAMES[error] if predictor == "emulator" else "interpolation, no network"))
        for ax, p in zip(axes, ("c", "m")):
            z = np.array([np.mean(r["par"][p]["z"][r["conv"]]) for r in sel if r["conv"].any()])       # converged fits only
            inside = np.abs(z) <= Z_LIMIT
            jitter = rng.uniform(-0.28, 0.28, len(z))
            ax.scatter(z[inside], y + jitter[inside], s=11, color=BLUE, alpha=0.75, linewidths=0.4, edgecolors="white", zorder=3)
            for side in (-1, 1):
                n_out = int(np.sum(~inside & (np.sign(z) == side)))
                if n_out:
                    ax.scatter([side * Z_LIMIT * 0.985], [y], s=26, marker=">" if side > 0 else "<", color=BLUE, zorder=3, clip_on=False)
                    ax.text(side * Z_LIMIT * 0.93, y + 0.3, f"{n_out} beyond", ha="right" if side > 0 else "left", va="center", fontsize=6.5, color=INK2)
    for ax, p in zip(axes, ("c", "m")):
        ax.axvspan(-2, 2, color=BAND, zorder=0)
        ax.axvline(0, color="#bdbdbd", lw=0.6, zorder=1)
        ax.set_xlim(-Z_LIMIT, Z_LIMIT)
        ax.set_ylim(y - 0.9, -0.7)
        ax.set_xticks([-10, -5, -2, 0, 2, 5, 10])
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(f"{p}", loc="left", fontweight="bold")
        ax.set_xlabel("(posterior mean $-$ truth) / posterior s.d.")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels(labels, color=INK)
    n_real = int(groups[0][3][0]["cfg"]["realisations"])
    fig.suptitle("Recovered wind parameters against the truth, one dot per mock cluster", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, f"Each dot is the mean over {n_real} noise realisations of one cluster (15 stars, 5% noise in Prot, a known; converged fits only).\n"
                       "Shaded: within 2 s.d. Rows: where the true wind parameters lie for the emulator, and the emulator error put in the likelihood.",
             fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 0.965))
    path = os.path.join(OUT, f"recovery{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _samples(row, names, realisation=0):
    with np.load(row["path"]) as z:
        return {k: z[f"samples__{k}"][realisation].reshape(-1) for k in names}


def fig_posterior_example(rows, suffix=""):
    """One held-out b cluster that was fitted with a known (without and with the held-out error term) and with a free:
    among those with the middle value of the true m, the one whose offset in c, with the error term, is the median."""
    plt = _style()
    get = lambda free, error: {r["cluster"]: r for r in rows if r["fit"] == "wind" and r["predictor"] == "emulator" and r["test"] == "held-out b"
                               and r["free_a"] == free and r["error"] == error}
    k_none, k_held, f_held = get(False, "none"), get(False, "heldout"), get(True, "heldout")
    common = sorted(set(k_none) & set(k_held) & set(f_held))
    if not common:
        return None
    common = [c for c in common if k_none[c]["conv"][0] and k_held[c]["conv"][0] and f_held[c]["conv"][0]]     # realisation 0 is the one drawn
    if not common:
        return None
    m_mid = float(np.median(sorted({c[3] for c in common})))
    common = [c for c in common if np.isclose(c[3], m_mid)] or common
    zc = np.array([abs(np.mean(k_held[c]["par"]["c"]["z"])) for c in common])
    cl = common[int(np.argsort(zc)[len(zc) // 2])]
    cfg = k_held[cl]["cfg"]
    a0, b0, m0 = cfg["a"], cfg["b"], cfg["m"]
    c0 = 4 * m0 * b0 + a0 - 2 * m0 * a0

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0))
    ax = axes[0]
    for row, color, name, zorder in ((k_held[cl], BLUE, "with held-out residuals", 2), (k_none[cl], ORANGE, "no error term", 3)):   # the narrower one on top
        s = _samples(row, ("b", "m"))
        ax.scatter(s["b"], s["m"], s=3, color=color, alpha=0.25, linewidths=0, zorder=zorder, rasterized=True)
        ax.scatter([], [], s=14, color=color, label=name)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    bb, mm = np.meshgrid(np.linspace(*xl, 200), np.linspace(*yl, 200))
    ax.contour(bb, mm, 4 * mm * bb + a0 - 2 * mm * a0, levels=[c0], colors=[INK2], linewidths=0.9, zorder=1)
    ax.plot([], [], color=INK2, lw=0.9, label="constant c through the truth")
    ax.scatter([b0], [m0], marker="+", s=110, color=INK, linewidths=1.4, zorder=4, label="truth")
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.set_xlabel("b")
    ax.set_ylabel("m")
    ax.set_title("a known: posterior of (b, m)", loc="left", fontweight="bold")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5, handletextpad=0.4, columnspacing=1.2)

    ax = axes[1]
    s = _samples(f_held[cl], ("a", "c"))
    ax.scatter(s["a"], s["c"], s=3, color=BLUE, alpha=0.25, linewidths=0, zorder=2, rasterized=True)
    ax.scatter([], [], s=14, color=BLUE, label="with held-out residuals")
    ax.axhline(c0, color=INK2, lw=0.9, zorder=1, label="true c")
    ax.scatter([a0], [c0], marker="+", s=110, color=INK, linewidths=1.4, zorder=4, label="truth", clip_on=False)
    ax.set_xlim(1.0, 2.0)
    half = max(1.15 * np.abs(s["c"] - c0).max(), 0.02 * c0)
    ax.set_ylim(c0 - half, c0 + half)
    ax.set_xlabel("a")
    ax.set_ylabel("c = 4mb + a $-$ 2ma")
    ax.set_title("a free: posterior of (a, c)", loc="left", fontweight="bold")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5, handletextpad=0.4, columnspacing=1.2)

    fig.suptitle(f"Posterior of one mock cluster: truth a = {a0:g}, b = {b0:g}, m = {m0:g} (c = {c0:g}), {cfg['age']:g} Gyr",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, f"Emulator trained without any track at b = {b0:g}. One noise realisation; 15 stars, 5% noise in Prot.\n"
                       "Periods constrain c: b and m move along the line of constant c, and with a free a takes any value of its prior range.",
             fontsize=7.5, color=INK2, ha="left", va="bottom",
             linespacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    path = os.path.join(OUT, f"posterior_example{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _groups(rows):
    """(test, predictor, error, runs) for the fits with a known, in the order of the rows of the figures."""
    out = []
    for test in TESTS:
        for predictor in ("emulator", "interpolation"):
            for error in ("none", "val", "heldout", "heldout-cov"):
                sel = _known(rows, test=test, predictor=predictor, error=error)
                if sel:
                    out.append((test, predictor, error, sel))
    return out


def fig_coverage(rows, suffix=""):
    plt = _style()
    groups = _groups(rows)
    if not groups:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.3 * len(groups) + 1.9), sharey=True)
    y, yticks, labels, last = 0.0, [], [], None
    for test, predictor, error, sel in groups:
        y -= 1.0 if test == last else 1.6
        last = test
        yticks.append(y)
        labels.append(f"{test}:  " + (ERROR_NAMES[error] if predictor == "emulator" else "interpolation, no network"))
        for ax, p in zip(axes, ("c", "m")):
            v68, v95 = (100.0 * np.mean(np.concatenate([r["par"][p][k][r["conv"]] for r in sel])) for k in ("in68", "in95"))
            ax.plot([v68, v95], [y, y], color="#c9c9c9", lw=1.4, zorder=2, solid_capstyle="round")
            ax.scatter([v68], [y], s=34, marker="o", color=BLUE_LIGHT, edgecolors="white", linewidths=0.8, zorder=3)
            ax.scatter([v95], [y], s=30, marker="s", color=BLUE_DARK, edgecolors="white", linewidths=0.8, zorder=3)
    for ax, p in zip(axes, ("c", "m")):
        for v in (68, 95):
            ax.axvline(v, color=INK2, lw=0.7, zorder=1)
            ax.text(v, -0.35, f"{v}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xlim(0, 101)
        ax.set_ylim(y - 0.8, -0.3)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(p, loc="left", fontweight="bold", pad=12)
        ax.set_xlabel("fits with the truth inside the interval (%)")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels(labels, color=INK)
    axes[1].scatter([], [], s=34, marker="o", color=BLUE_LIGHT, label="68% interval")
    axes[1].scatter([], [], s=30, marker="s", color=BLUE_DARK, label="95% interval")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=2, fontsize=8, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("How often the posterior intervals contain the true value", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, "Share of the converged fits whose central 68% and 95% posterior intervals contain the truth; the vertical lines are 68 and 95.\n"
                       "15 stars, 5% noise in Prot, a known. Rows as in recovery.png.", fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 0.955))
    path = os.path.join(OUT, f"coverage{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_offset_width(rows, suffix=""):
    plt = _style()
    panels = [e for e in ("none", "heldout") if _known(rows, predictor="emulator", error=e)]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 3.9), sharex=True, sharey=True, squeeze=False)
    look = {"grid values": (BLUE, "o"), "held-out b": (ORANGE, "s"), "held-out m": (AQUA, "^")}
    lo, hi = 0.02, 20.0
    line_labels = []
    for ax, error in zip(axes[0], panels):
        xx = np.array([lo, hi])
        for k, name in ((1.0, "offset = width"), (2.0, "offset = 2 × width")):
            ax.plot(xx, k * xx, color=INK2, lw=0.8, zorder=1)
            line_labels.append((ax, ax.text(hi / k * 0.93, hi * 0.93, name, rotation_mode="anchor", ha="right", va="bottom" if k == 2 else "top",
                                            fontsize=7, color=INK2)))
        for test in TESTS:
            sel = [r for r in _known(rows, test=test, predictor="emulator", error=error) if r["conv"].any()]
            if not sel:
                continue
            width = np.array([100.0 * np.median(r["par"]["c"]["sd"][r["conv"]]) / r["par"]["c"]["truth"] for r in sel])
            offset = np.array([100.0 * abs(np.mean(r["par"]["c"]["offset"][r["conv"]])) / r["par"]["c"]["truth"] for r in sel])
            color, marker = look[test]
            ax.scatter(width, np.maximum(offset, lo * 1.15), s=22, marker=marker, color=color, alpha=0.85, edgecolors="white", linewidths=0.5, zorder=3, label=test)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.2, hi)
        ax.set_ylim(lo, hi)
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
        ax.set_title(ERROR_NAMES[error], loc="left", fontweight="bold")
        ax.set_xlabel("posterior width of c (% of the truth)")
    axes[0][0].set_ylabel("|posterior median − truth| of c (%)")
    for ax in axes[0]:
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
        ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=3, fontsize=8, handletextpad=0.2, columnspacing=1.0)
    fig.suptitle("Offset of c against its posterior width", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, "One point per mock cluster (mean over its converged noise realisations; b and m free, a known). A cluster above the upper line\n"
                       "is on average more than two posterior standard deviations from the truth.", fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    for ax, text in line_labels:                                             # turn the labels along the lines as drawn
        (x0, y0), (x1, y1) = ax.transData.transform([(1.0, 1.0), (10.0, 10.0)])
        text.set_rotation(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    path = os.path.join(OUT, f"offset_vs_width{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_cluster_periods(rows, suffix="", truth=(1.0, 2.0, 0.3, 0.0, 0.6)):
    """The cluster with the given (a, b, m, [Fe/H], age), as the released emulator and the held-out-b emulator see it."""
    plt = _style()
    cols = []
    for test, title in (("grid values", "Released emulator"), ("held-out b", f"Emulator trained without any track at b = {truth[1]:g}")):
        hit = [r for r in _known(rows, test=test, predictor="emulator", error="none")
               if np.allclose([r["cfg"][k] for k in ("a", "b", "m", "feh", "age")], truth)]
        if hit:
            cols.append((title, hit[0]))
    if not cols:
        return None
    fig, axes = plt.subplots(2, len(cols), figsize=(3.7 * len(cols), 4.6), sharex=True, sharey="row", squeeze=False,
                             gridspec_kw=dict(height_ratios=[2.1, 1.0], hspace=0.12))
    for j, (title, r) in enumerate(cols):
        M, rot, emu = (np.array(r["meta"][k] if k != "M" else r["meta"]["cluster"]["M"]) for k in ("M", "truth_logProt", "model_logProt_at_truth"))
        with np.load(r["path"]) as z:
            obs = z["Y"][0]
        ax = axes[0][j]
        ax.plot(M, 10.0 ** rot, color=INK2, lw=1.6, zorder=2, label="Rotevol")
        ax.plot(M, 10.0 ** emu, color=BLUE, lw=1.3, marker="o", ms=3.2, zorder=3, label="emulator at the true parameters")
        ax.errorbar(M, 10.0 ** obs, yerr=[10.0 ** obs * (1 - 10.0 ** -SIGMA_OBS), 10.0 ** obs * (10.0 ** SIGMA_OBS - 1)], fmt="none", ecolor=ORANGE, elinewidth=1.0, zorder=4)
        ax.scatter(M, 10.0 ** obs, s=13, marker="D", color=ORANGE, edgecolors="white", linewidths=0.4, zorder=5, label="mock observations (5% noise)")
        ax.set_yscale("log")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.8)
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
        ax = axes[1][j]
        ax.axhspan(-SIGMA_OBS, SIGMA_OBS, color=BAND, zorder=0)
        ax.axhline(0, color="#bdbdbd", lw=0.6, zorder=1)
        ax.plot(M, emu - rot, color=BLUE, lw=1.0, marker="o", ms=3.2, zorder=3)
        ax.set_xlabel(r"mass (M$_\odot$)")
        ax.grid(True)
        ax.set_axisbelow(True)
        if j == 0:
            ax.text(M[-1], SIGMA_OBS, "5% noise", ha="right", va="bottom", fontsize=7, color=INK2)
    axes[0][0].set_ylabel("rotation period (d)")
    axes[1][0].set_ylabel("emulator − Rotevol\nin log Prot (dex)")
    span = max(0.05, 1.15 * max(np.abs(np.array(r["meta"]["model_logProt_at_truth"]) - np.array(r["meta"]["truth_logProt"])).max() for _, r in cols))
    axes[1][0].set_ylim(-span, span)
    ticks = [0.5, 1, 2, 5, 10, 20, 50]
    lo, hi = axes[0][0].get_ylim()
    axes[0][0].set_yticks([t for t in ticks if lo <= t <= hi])
    axes[0][0].set_yticklabels([f"{t:g}" for t in ticks if lo <= t <= hi])
    axes[0][0].minorticks_off()
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3, fontsize=7.8, handletextpad=0.4, columnspacing=1.2)
    a, b, m, feh, age = truth
    fig.suptitle(f"Periods of one mock cluster: a = {a:g}, b = {b:g}, m = {m:g}, {age:g} Gyr", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, "15 stars at grid masses. Lower panels: error of the emulator at the true wind parameters; shaded: the 5% noise of the mock observations.",
             fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.12, right=0.985, top=0.83, bottom=0.14, wspace=0.06)
    path = os.path.join(OUT, f"cluster_periods{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _residual_table(files, track_mass):
    """R.m.s. residual of log Prot by grid mass and age from cached residuals (see mock_inference_v2.prot_residuals).
    NaN where fewer than five tracks reach the age."""
    idx, resid, ages = [], [], None
    for f in files:
        with np.load(os.path.join(OUT, "cache", f)) as z:
            idx.append(z["idx"])
            resid.append(z["resid"])
            ages = z["ages"]
    idx, resid = np.concatenate(idx), np.concatenate(resid)
    masses = np.unique(track_mass)
    table = np.full((len(masses), len(ages)), np.nan)
    for i, M in enumerate(masses):
        r = resid[np.isclose(track_mass[idx], M)]
        n = np.sum(np.isfinite(r), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            table[i] = np.where(n >= 5, np.sqrt(np.nansum(r ** 2, axis=0) / np.maximum(n, 1)), np.nan)
    return masses, ages, table


def fig_error_term(suffix=""):
    """The error tables of the released emulator: validation residuals and held-out residuals (all b and m folds)."""
    import glob
    cache = os.path.join(OUT, "cache")
    held = sorted(os.path.basename(f) for f in glob.glob(os.path.join(cache, "resid_lovo_[bm]_*_test.npz")))
    if not os.path.isfile(os.path.join(cache, "resid_random_val.npz")) or not held:
        return None
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    import dataset_v2

    track_mass = dataset_v2.load()["tracks"]["M"]
    tables = [("Validation residuals", _residual_table(["resid_random_val.npz"], track_mass)),
              (f"Held-out residuals ({len(held)} folds in b and m)", _residual_table(held, track_mass))]
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    cmap.set_bad("white")
    norm = LogNorm(vmin=0.002, vmax=0.2)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    for ax, (title, (masses, ages, table)) in zip(axes, tables):
        la = np.log10(ages)
        xe = np.concatenate([[la[0] - 0.5 * (la[1] - la[0])], 0.5 * (la[1:] + la[:-1]), [la[-1] + 0.5 * (la[-1] - la[-2])]])
        ye = np.concatenate([[masses[0] - 0.025], 0.5 * (masses[1:] + masses[:-1]), [masses[-1] + 0.025]])
        mesh = ax.pcolormesh(10.0 ** xe, ye, np.ma.masked_invalid(table), cmap=cmap, norm=norm, rasterized=True)
        ax.set_xscale("log")
        ax.plot([10.0 ** xe[0], 10.0 ** xe[-1], 10.0 ** xe[-1], 10.0 ** xe[0], 10.0 ** xe[0]], [0.375, 0.375, 1.125, 1.125, 0.375], color=INK, lw=0.8)
        for age in (0.6, 2.5):
            ax.plot([age, age], [0.375, 1.125], color=INK, lw=0.8)
            ax.text(age, 1.14, f"{age:g} Gyr", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("age (Gyr)")
        ax.set_xticks([0.1, 0.3, 1, 3, 10])
        ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
        ax.minorticks_off()
        ax.tick_params(axis="y", length=3)
        in_box = table[(masses > 0.375) & (masses < 1.125)]
        ax.text(0.02, 0.03, f"median inside the box: {np.nanmedian(in_box):.3f} dex", transform=ax.transAxes, fontsize=7.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    axes[0].set_ylabel(r"mass (M$_\odot$)")
    cb = fig.colorbar(mesh, ax=axes, fraction=0.035, pad=0.02, ticks=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    cb.ax.set_yticklabels(["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"])
    cb.set_label("r.m.s. residual in log Prot (dex)")
    cb.outline.set_visible(False)
    fig.suptitle("Emulator error that goes into the likelihood, by mass and age (released emulator)", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, "Box: masses of the mock clusters; lines: their two ages. White: fewer than five tracks reach the age. The 5% noise of the mock\n"
                       "observations is 0.022 dex.", fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.08, right=0.88, top=0.84, bottom=0.2, wspace=0.06)
    cb.ax.set_position([0.9, 0.2, 0.018, 0.64])
    path = os.path.join(OUT, f"error_term{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_gradient_check(suffix="", split="random"):
    src = os.path.join(OUT, f"gradient_check_{split.replace('/', '_')}.npz")
    if not os.path.isfile(src):
        return None
    plt = _style()
    with np.load(src) as z:
        g = {k: z[k] for k in z.files}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.5))
    for ax, par in zip(axes[:2], ("b", "m")):
        x, y = g[f"quotient_{par}_rotevol"], g[f"quotient_{par}_emulator"]
        lo, hi = np.quantile(x, [0.003, 0.997])
        pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=0.8, zorder=1)
        ax.scatter(x, y, s=2.5, color=BLUE, alpha=0.2, linewidths=0, zorder=2, rasterized=True)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(f"Between grid values of {par}", loc="left", fontweight="bold", fontsize=8.8)
        ax.set_xlabel(f"Rotevol (dex per unit {par})")
        d = np.abs(y - x)
        ax.text(0.04, 0.96, f"|difference|: median {np.median(d):.3f},\n90th percentile {np.quantile(d, 0.9):.3f}", transform=ax.transAxes, ha="left", va="top",
                fontsize=7, color=INK, linespacing=1.3)
    axes[0].set_ylabel("emulator: change of log Prot per unit")
    ax = axes[2]
    v = np.abs(g["along_constant_c"])
    v = v[v > 0]
    ax.hist(np.log10(v), bins=np.linspace(-4.5, 0.5, 51), color=BLUE, edgecolor="white", linewidth=0.3, zorder=2)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.22)
    for q, name, ha in ((0.5, "median", "right"), (0.9, "90th percentile", "left")):
        val = np.quantile(v, q)
        ax.axvline(np.log10(val), color=INK2, lw=0.8, zorder=3)
        ax.text(np.log10(val) + (-0.12 if ha == "right" else 0.12), top * 1.2, f"{name}\n{val:.3f}", ha=ha, va="top", fontsize=7, color=INK, linespacing=1.3)
    ax.set_xticks([-4, -3, -2, -1, 0])
    ax.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", "0.01", "0.1", "1"])
    ax.set_xlabel("|d log Prot / da| at constant c, m (dex)")
    ax.set_ylabel("grid tracks × ages")
    ax.set_title("Where Rotevol gives exactly 0", loc="left", fontweight="bold", fontsize=8.8)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.suptitle("Emulator against Rotevol: how log Prot changes with the wind parameters", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, "Left and middle: difference of log Prot between two neighbouring grid values, divided by the step, for every pair of\n"
                       "regular grid tracks at seven ages from 0.1 to 8 Gyr; the line is equality. Right: the emulator's derivative along the\n"
                       "direction in which Rotevol's periods do not change.", fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    path = os.path.join(OUT, f"gradient_check{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_joint_example(rows, suffix="", truth=(1.0, 2.0, 0.3, 0.0, 0.6)):
    """One fit with masses and age free, with the released emulator: the cluster of `truth` when it was run."""
    joint = [r for r in rows if r["fit"] == "joint" and r["test"] == "grid values" and not r["free_a"]]
    if not joint:
        return None
    hit = [r for r in joint if np.allclose([r["cfg"][k] for k in ("a", "b", "m", "feh", "age")], truth)] or joint
    r = hit[0]
    with np.load(r["path"]) as z:
        kept = z["samples__b"].shape[0]
        k = next((i for i in range(kept) if r["conv"][i]), None)
        if k is None:
            return None
        smp = {name: z[f"samples__{name}"][k] for name in ("b", "m", "c", "log_age", "M")}
    plt = _style()
    cfg, cl = r["cfg"], r["meta"]["cluster"]
    a0, b0, m0, age0 = cfg["a"], cfg["b"], cfg["m"], cfg["age"]
    c0 = 4 * m0 * b0 + a0 - 2 * m0 * a0
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.5))
    ax = axes[0]
    M_true, M = np.array(cl["M"]), smp["M"].reshape(-1, len(cl["M"]))
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.errorbar(M_true, M.mean(0) - M_true, yerr=M.std(0), fmt="o", ms=3.5, color=BLUE, ecolor=BLUE, elinewidth=1.0, zorder=3)
    ax.set_xlabel(r"true mass (M$_\odot$)")
    ax.set_ylabel(r"posterior mass − true mass (M$_\odot$)")
    ax.set_title("Masses", loc="left", fontweight="bold", fontsize=8.8)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax = axes[1]
    la, c = smp["log_age"].ravel(), smp["c"].ravel()
    ax.axvspan(np.log10(age0) - cfg["age_prior_sd"], np.log10(age0) + cfg["age_prior_sd"], color=BAND, zorder=0)
    ax.scatter(la, c, s=3, color=BLUE, alpha=0.25, linewidths=0, zorder=2, rasterized=True)
    ax.scatter([np.log10(age0)], [c0], marker="+", s=110, color=INK, linewidths=1.4, zorder=4)
    ax.text(0.03, 0.97, "shaded: age prior ± 1 s.d.", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK2)
    ax.set_xlabel("log age (Gyr)")
    ax.set_ylabel("c")
    ax.set_title("Age and c", loc="left", fontweight="bold", fontsize=8.8)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax = axes[2]
    ax.scatter(smp["b"].ravel(), smp["m"].ravel(), s=3, color=BLUE, alpha=0.25, linewidths=0, zorder=2, rasterized=True)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    bb, mm = np.meshgrid(np.linspace(*xl, 200), np.linspace(*yl, 200))
    ax.contour(bb, mm, 4 * mm * bb + a0 - 2 * mm * a0, levels=[c0], colors=[INK2], linewidths=0.9, zorder=1)
    ax.scatter([b0], [m0], marker="+", s=110, color=INK, linewidths=1.4, zorder=4)
    ax.text(0.97, 0.97, "line: constant c\nthrough the truth", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2, linespacing=1.3)
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.set_xlabel("b")
    ax.set_ylabel("m")
    ax.set_title("b and m", loc="left", fontweight="bold", fontsize=8.8)
    ax.grid(True)
    ax.set_axisbelow(True)
    fig.suptitle(f"One fit with masses and age free: truth a = {a0:g}, b = {b0:g}, m = {m0:g} (c = {c0:g}), {age0:g} Gyr", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, "Released emulator, one noise realisation: 15 stars with Teff (0.007 dex) and Prot (5%). Free: b, m, the 15 masses and the age.\n"
                       "Crosses: the truth. Points: posterior draws; bars on the masses: posterior mean ± 1 s.d.", fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    path = os.path.join(OUT, f"joint_example{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _mass_levels(H, fractions=(0.68, 0.95)):
    """Heights of the 2-D histogram H above which the given fractions of its mass lie."""
    v = np.sort(H.ravel())[::-1]
    cs = np.cumsum(v) / v.sum()
    return [float(v[min(int(np.searchsorted(cs, f)), len(v) - 1)]) for f in fractions]


def _number(x, err):
    d = int(np.clip(1 - np.floor(np.log10(max(err, 1e-12))), 0, 5))
    return f"{x:.{d}f}"


def _corner(sets, params, truth, title, caption, path, bins=30, smooth=1.1):
    """Corner plot. sets: [(name, colour, {key: draws})]; params: [(key, axis label, short name)]; truth: {key: value}."""
    plt = _style()
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from scipy.ndimage import gaussian_filter

    import textwrap

    n = len(params)
    cell = 1.75 if n <= 4 else 1.42
    width = cell * n + 1.0
    title = "\n".join(textwrap.wrap(title, int(10.0 * width)))
    caption = "\n".join(line for part in caption.split("\n") for line in textwrap.wrap(part, int(17.0 * width)))
    top, bottom = 0.22 + 0.2 * (title.count("\n") + 1), 0.98 + 0.14 * (caption.count("\n") + 1)       # inches
    height = cell * n + top + bottom
    fig, axes = plt.subplots(n, n, figsize=(width, height), squeeze=False)
    lim = {}
    for key, _, _ in params:
        v = np.concatenate([d[key] for _, _, d in sets])
        lo, hi = np.quantile(v, [0.001, 0.999])
        if key in truth:
            lo, hi = min(lo, truth[key]), max(hi, truth[key])
        lim[key] = (lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    for i, (ky, label_y, _) in enumerate(params):
        for j, (kx, label_x, _) in enumerate(params):
            ax = axes[i][j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                for _, color, d in sets:
                    h, e = np.histogram(d[kx], bins=bins, range=lim[kx], density=True)
                    ax.stairs(h, e, color=color, lw=1.2, zorder=3)
                    ax.stairs(h, e, color=color, fill=True, alpha=0.14, lw=0, zorder=2)
                if kx in truth:
                    ax.axvline(truth[kx], color=INK, lw=0.9, zorder=4)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                ax.set_ylim(bottom=0)
            else:
                for _, color, d in sets:
                    H, xe, ye = np.histogram2d(d[kx], d[ky], bins=bins, range=[lim[kx], lim[ky]])
                    H = gaussian_filter(H, smooth)
                    l68, l95 = _mass_levels(H)
                    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                    if l95 < l68 < H.max():
                        ax.contourf(xc, yc, H.T, levels=[l95, l68, H.max() * 1.001], colors=[to_rgba(color, 0.13), to_rgba(color, 0.32)], zorder=2)
                        ax.contour(xc, yc, H.T, levels=[l95, l68], colors=[color], linewidths=[0.8, 1.3], zorder=3)
                if kx in truth and ky in truth:
                    ax.axvline(truth[kx], color=INK, lw=0.7, zorder=4)
                    ax.axhline(truth[ky], color=INK, lw=0.7, zorder=4)
                    ax.scatter([truth[kx]], [truth[ky]], s=14, marker="s", color=INK, zorder=5)
                ax.set_ylim(lim[ky])
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
                ax.tick_params(axis="y", length=3)
            ax.set_xlim(lim[kx])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.tick_params(labelsize=7.5)
            if i == n - 1:
                ax.set_xlabel(label_x)
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(label_y)
            elif i != j:
                ax.set_yticklabels([])
    # legend and numbers in the empty corner
    handles = [Patch(facecolor=to_rgba(c, 0.32), edgecolor=c, label=name) for name, c, _ in sets]
    handles.append(Line2D([], [], color=INK, lw=0.9, marker="s", ms=3.5, label="truth"))
    y_top = 1 - (top + 0.05) / height
    legend_rows = 1 if len(sets) > 1 else len(handles)                       # two fits: one row, so that the numbers fit under it
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, y_top), fontsize=8.5, handlelength=1.4, ncol=len(handles) // legend_rows,
               columnspacing=1.2, borderaxespad=0.0)
    lines = []
    for key, _, short in params:
        parts = []
        for name, _, d in sets:
            lo, med, hi = np.quantile(d[key], [0.16, 0.5, 0.84])
            err = max(min(hi - med, med - lo), 1e-12)
            parts.append(f"{_number(med, err)} (+{_number(hi - med, err)} −{_number(med - lo, err)})")
        true = f"   truth {float(_number(truth[key], err)):g}" if key in truth else ""
        lines.append(f"{short} = " + "  |  ".join(parts) + true)
    order = "" if len(sets) == 1 else "\n(" + "  |  ".join(name for name, _, _ in sets) + ")"
    fig.text(0.985, y_top - (0.24 * legend_rows + 0.16) / height, "median and 68% interval" + order + "\n" + "\n".join(lines), ha="right", va="top",
             fontsize=7.6 if len(sets) == 1 or n > 4 else 6.9, color=INK, linespacing=1.55)
    fig.text(0.02, 1 - 0.1 / height, title, ha="left", va="top", fontsize=10.5, fontweight="bold", linespacing=1.3)
    fig.text(0.02, 0.06 / height, caption, fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.78 / width, right=0.985, top=1 - top / height, bottom=bottom / height, wspace=0.07, hspace=0.07)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_corners(rows, suffix=""):
    """Corner plots of single fits; see the module docstring. `rows` are the runs of the report; runs saved with
    the tag 'corner' (longer chains) replace them when they exist."""
    if suffix:
        return []
    import mock_report_v2

    long_runs = mock_report_v2.load_runs("corner")

    def kept(r):
        with np.load(r["path"]) as z:
            return z["samples__b"].shape[0]

    def find(fit, free_a, split, error, truth):
        """The run of this fit: the one with longer chains when its first realisation converged, otherwise the one of the report."""
        for pool in (long_runs, rows):
            hit = [r for r in pool if r["fit"] == fit and r["free_a"] == free_a and r["predictor"] == "emulator" and r["cfg"]["model_split"] == split
                   and r["error"] == error and np.allclose([r["cfg"][k] for k in ("a", "b", "m", "feh", "age")], truth)]
            if hit and (pool is rows or hit[0]["conv"][0]):
                return hit[0]
        return None

    def draws(r, k, names):
        with np.load(r["path"]) as z:
            out = {name: z[f"samples__{name}"][k] for name in names}
        return {name: v.reshape(-1, *v.shape[2:]) for name, v in out.items()}

    def first_converged(runs):
        """First noise realisation that every run kept and converged on (the realisations are the same data in every run)."""
        return next((k for k in range(min(kept(r) for r in runs)) if all(r["conv"][k] for r in runs)), None)

    def truth_of(r):
        c = r["cfg"]
        return dict(a=c["a"], b=c["b"], m=c["m"], c=4 * c["m"] * c["b"] + c["a"] - 2 * c["m"] * c["a"], log_age=float(np.log10(c["age"])))

    def note(runs):
        n = sorted({int(r["cfg"]["chains"]) * int(r["cfg"]["samples"]) for r in runs})
        return (f"Contours enclose 68% and 95% of the {' and '.join(str(v) for v in n)} posterior draws of one fit "
                f"(NUTS, {int(runs[0]['cfg']['chains'])} chains; one noise realisation of the cluster).")

    P = dict(a=("a", "a", "a"), b=("b", "b", "b"), m=("m", "m", "m"), c=("c", "c = 4mb + a − 2ma", "c"), log_age=("log_age", "log age (Gyr)", "log age"))
    setup = "15 stars of 0.40 to 1.10 M$_\\odot$, 5% noise in Prot"
    out = []

    # released emulator, truth at a grid value: b, m, c
    r = find("wind", False, "random", "val", (1.0, 2.0, 0.3, 0.0, 0.6))
    if r is not None and first_converged([r]) is not None:
        k, names = first_converged([r]), ("b", "m", "c")
        out.append(_corner([("released emulator, validation residuals", BLUE, draws(r, k, names))], [P[x] for x in names], truth_of(r),
                           "Posterior of b, m and c: truth at a grid value (a = 1, b = 2, m = 0.3, 0.6 Gyr)",
                           note([r]) + f"\n{setup}; masses, metallicity and age known, a known.", os.path.join(OUT, "corner_grid_values.png")))

    # an emulator that never saw the true b: without and with the held-out error term
    for b_true, truth in ((2.0, (1.0, 2.0, 0.3, 0.0, 0.6)), (3.0, (2.0, 3.0, 0.3, 0.0, 0.6))):
        pair = [(name, color, find("wind", False, f"lovo/b/{b_true:g}", error, truth)) for name, color, error in
                (("held-out residuals", BLUE, "heldout"), ("no error term", ORANGE, "none"))]
        pair = [x for x in pair if x[2] is not None]
        if not pair:
            continue
        k = first_converged([x[2] for x in pair])
        if k is None:                                     # show the fits that converged on their own first realisation
            pair = [x for x in pair if first_converged([x[2]]) == 0]
            k = 0
        if not pair:
            continue
        names = ("b", "m", "c")
        a, b, m, _, age = truth
        out.append(_corner([(name, color, draws(r, k, names)) for name, color, r in pair], [P[x] for x in names], truth_of(pair[0][2]),
                           f"Posterior of b, m and c: emulator trained without b = {b:g} (truth a = {a:g}, b = {b:g}, m = {m:g}, {age:g} Gyr)",
                           note([x[2] for x in pair]) + f"\n{setup}; masses, metallicity and age known, a known. The truth lies between the values of b "
                           "the emulator was trained on.", os.path.join(OUT, f"corner_heldout_b{b:g}.png")))

    # a free
    r = find("wind", True, "random", "val", (1.0, 2.0, 0.3, 0.0, 0.6))
    if r is not None and first_converged([r]) is not None:
        k, names = first_converged([r]), ("a", "b", "m", "c")
        out.append(_corner([("released emulator, validation residuals", BLUE, draws(r, k, names))], [P[x] for x in names], truth_of(r),
                           "Posterior with a free as well: truth a = 1, b = 2, m = 0.3 (c = 2.8), 0.6 Gyr",
                           note([r]) + f"\n{setup}; masses, metallicity and age known. The prior of a is uniform on [1, 2]: periods do not narrow it.",
                           os.path.join(OUT, "corner_a_free.png")))

    # masses and age free
    r = find("joint", False, "random", "val", (1.0, 2.0, 0.3, 0.0, 0.6))
    if r is not None and first_converged([r]) is not None:
        k = first_converged([r])
        d = draws(r, k, ("b", "m", "c", "log_age", "M"))
        M_true = np.array(r["meta"]["cluster"]["M"])
        stars = [int(np.argmin(np.abs(M_true - v))) for v in (0.40, 0.75, 1.10)]
        truth = truth_of(r)
        params = [P[x] for x in ("b", "m", "c", "log_age")]
        for i in stars:
            d[f"M{i}"] = d["M"][:, i]
            truth[f"M{i}"] = float(M_true[i])
            params.append((f"M{i}", f"M$_{{{M_true[i]:.2f}}}$ (M$_\\odot$)", f"M({M_true[i]:.2f})"))
        del d["M"]
        out.append(_corner([("released emulator, validation residuals", BLUE, d)], params, truth,
                           "Posterior with masses and age free: truth a = 1, b = 2, m = 0.3 (c = 2.8), 0.6 Gyr",
                           note([r]) + "\n15 stars with Teff (0.007 dex) and Prot (5%); free: b, m, the age (Gaussian prior of 0.04 dex) and the 15 masses, "
                           "of which three are shown: M with a subscript is the mass of the star whose true mass is the subscript.", os.path.join(OUT, "corner_joint.png")))
    return [p for p in out if p]


def make_all(rows, suffix=""):
    figures = [fig_recovery(rows, suffix), fig_coverage(rows, suffix), fig_offset_width(rows, suffix), fig_posterior_example(rows, suffix),
               fig_cluster_periods(rows, suffix), fig_error_term(suffix), fig_gradient_check(suffix), fig_joint_example(rows, suffix)]
    return [p for p in figures + fig_corners(rows, suffix) if p]
