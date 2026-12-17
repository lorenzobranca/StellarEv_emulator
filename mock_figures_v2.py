"""Figures of the mock inference (called by mock_report_v2.py; reads the saved fits, samples nothing, uses no GPU).

The inference goes from observables to the inputs of the emulator. The emulator takes six inputs, the mass and
metallicity of a star, the wind parameters a, b and m, and the age, and returns seven outputs, of which the
rotation period and the effective temperature are the ones observed here. A fit is given the observables of the
15 stars of a mock cluster and returns the posterior of the inputs that were left free; the other inputs are
known. Every figure of a fit says which is which.

Summaries over all mock clusters
    inputs_recovered   every input that was fitted, recovered against its true value (released emulator, true
                       wind parameters at grid values). Top row: from rotation periods alone, b and m, and a when
                       it is left free as well. Bottom row: from Teff and rotation periods with the masses and the
                       age free as well: the masses, the age, b and m
    recovery           b and m recovered against their true values, and the combination 4mb + a - 2ma relative to
                       its true value, when the true wind parameters are at grid values, between the grid values of
                       b, and between the grid values of m; without and with the emulator error in the likelihood
    coverage           how often the 68% and 95% posterior intervals of b, m and 4mb + a - 2ma contain the truth,
                       by test and by treatment of the emulator error

Single fits, each drawn as: the observables with the emulator at the posterior draws (left), the posterior of the
free inputs (right), and a table of the six inputs with what was known, what was free, the truth and the result
    fit_grid_values    rotation periods to b and m, released emulator
    fit_heldout_b2     the same with an emulator that never saw the true b = 2, without and with the error term
    fit_heldout_b3     the same for b = 3
    fit_a_free         rotation periods to a, b and m
    fit_joint          Teff and rotation periods to the 15 masses, the age, b and m
    fit_all_outputs    all seven outputs to all six inputs: the 15 masses, [Fe/H], a, b, m and the age (an idealised
                       case; the left side shows the six outputs other than Teff against Teff)
    corner_all_inputs  the corner plot of all 20 free parameters of that fit, the 15 masses included
Where the masses are free, three of them are in the corner of the figure (the lightest, a middle and the heaviest
star) and a panel shows all of them.

The other direction and the ingredients
    cluster_periods    from the inputs to the observable: the periods the emulator gives at the true inputs of one
                       mock cluster, against Rotevol and the mock observations, for the released emulator and for
                       one that never saw the true b
    error_term         the emulator error that goes into the likelihood, as a map in mass and age
    gradient_check     the emulator against Rotevol: change of log Prot between neighbouring grid values of b
                       and of m, and the derivative along the direction in which Rotevol's periods do not change
                       (needs gradient_check_random.npz from check_gradients_v2.py)

The figures of single fits use the draws kept in the saved runs: 4 chains of 500 for the first realisations of
a cluster. Runs saved with the tag 'corner' are used instead when they exist and have converged; they are the same
clusters and the same noise realisation with longer chains (4 chains of 2500), which gives smoother contours:

    python mock_inference_v2.py sweep --set corner

For these figures the emulator is evaluated at the posterior draws, on the CPU (a few seconds per fit).
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inference_v2")
BLUE, ORANGE = "#257de0", "#f47230"                           # first two slots of the categorical palette
BLUE_LIGHT, BLUE_DARK, ORANGE_DARK = "#84b9f3", "#1757ac", "#b3470f"     # lighter and darker steps of the two hues
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]     # sequential, light to dark
TESTS = ("grid values", "held-out b", "held-out m")
SIGMA_OBS = 0.05 / np.log(10.0)                               # the 5% noise in Prot, in dex
SIGMA_TEFF = 0.007                                            # the noise in Teff, in dex
INK, INK2, GRID, BAND, PRIOR_GREY = "#191919", "#666666", "#e4e4e4", "#f1f1f1", "#9a9a9a"
ERROR_NAMES = {"none": "no error term", "val": "validation residuals", "heldout": "held-out residuals", "heldout-cov": "held-out, correlated"}
PRIOR = dict(a=(1.0, 2.0), b=(0.5, 5.0), m=(0.1, 0.5), M=(0.2, 1.3))     # uniform priors of the fits: the ranges of the training grid
COMBO = "4mb + a − 2ma"                                       # a and b enter the periods only through this combination
MSUN = "M$_\\odot$"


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


def _fits_of(runs, p):
    """The converged fits of `runs` for parameter p: 16%, 50% and 84% posterior quantiles (n_fits, 3) and the truths (n_fits,)."""
    q, t = [], []
    for r in runs:
        if p in r["par"] and r["conv"].any():
            q.append(r["par"][p]["q"][r["conv"]][:, 1:4])
            t.append(np.full(int(r["conv"].sum()), r["par"][p]["truth"]))
    return (np.concatenate(q), np.concatenate(t)) if q else (np.zeros((0, 3)), np.zeros(0))


def _mass_fits(runs):
    """The same for the mass of every star of the fits with free masses, from the kept draws: (n_fits * n_stars, 3) and the true masses."""
    q, t = [], []
    for r in runs:
        with np.load(r["path"]) as z:
            M = z["samples__M"]                                              # (kept realisations, chains, draws, stars)
        for k in range(M.shape[0]):
            if r["conv"][k]:
                q.append(np.quantile(M[k].reshape(-1, M.shape[-1]), [0.16, 0.5, 0.84], axis=0).T)
                t.append(np.array(r["meta"]["cluster"]["M"], float))
    return (np.concatenate(q), np.concatenate(t)) if q else (np.zeros((0, 3)), np.zeros(0))


def _strip(ax, x, q, color, dark, half, rng, logx=False):
    """One group of fits drawn at x: a dot per fit at its posterior median, spread sideways over +-half, and a bar
    from the mean 16% to the mean 84% quantile with a marker at the mean median."""
    if not len(q):
        return
    j = rng.uniform(-half, half, len(q))
    ax.scatter(x * 10.0 ** j if logx else x + j, q[:, 1], s=4.5, color=color, alpha=0.3, linewidths=0, zorder=3, rasterized=True)
    lo, mid, hi = q.mean(0)
    ax.plot([x, x], [lo, hi], color=dark, lw=2.2, solid_capstyle="butt", zorder=4)
    ax.scatter([x], [mid], s=24, color=dark, edgecolors="white", linewidths=0.8, zorder=5)


def _truth_tick(ax, x, y, half, logx=False):
    ax.plot([x * 10.0 ** -half, x * 10.0 ** half] if logx else [x - half, x + half], [y, y], color=INK, lw=1.1, zorder=2, solid_capstyle="butt")


def _strip_legend(fig, anchor, series, prior=True, ncol=1, loc="upper left"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = []
    for name, color, dark in series:
        handles.append(Line2D([], [], ls="none", marker="o", ms=3.2, color=color, alpha=0.6, label=f"one fit: posterior median{name}"))
        handles.append(Line2D([], [], color=dark, lw=2.2, marker="o", ms=4.5, mec="white", mew=0.8, label=f"68% posterior interval,\nmean over the fits{name}"))
    handles.append(Line2D([], [], color=INK, lw=1.1, label="true value"))
    if prior:
        handles.append(Patch(facecolor=BAND, edgecolor="#d5d5d5", label="central 68% of the prior"))
    return fig.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, fontsize=7.8, handlelength=1.6, ncol=ncol, columnspacing=1.6, labelspacing=0.55,
                      borderaxespad=0.0)


def fig_inputs_recovered(rows, suffix=""):
    """Every fitted input of the emulator against its true value, for the released emulator and true wind parameters at
    grid values. Top row: fits of the rotation periods alone. Bottom row: fits of Teff and periods with masses and age free."""
    pick = lambda fit, free_a: [r for r in rows if r["fit"] == fit and r["free_a"] == free_a and r["predictor"] == "emulator"
                                and r["test"] == "grid values" and r["error"] == "val"]
    wind, free, joint = pick("wind", False), pick("wind", True), pick("joint", False)
    if not wind:
        return None
    plt = _style()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 7.5))
    uniform68 = lambda key: tuple(PRIOR[key][0] + f * (PRIOR[key][1] - PRIOR[key][0]) for f in (0.16, 0.84))

    def panel(ax, title, q, t, xlim, half, note, ylim=None, mode="value", band=None, logx=False, ticks=None, unit="", ylabel="recovered value"):
        """Fits with posterior quantiles q (n, 3) and true values t (n,). mode: recovered value, recovered - true ('difference')
        or recovered / true ('ratio') on the y axis."""
        if band:
            ax.axhspan(*band, color=BAND, zorder=0, lw=0)
        for v in np.unique(t):
            qq = q[np.isclose(t, v)]
            qq, y_true = (qq - v, 0.0) if mode == "difference" else (qq / v, 1.0) if mode == "ratio" else (qq, v)
            _truth_tick(ax, v, y_true, 1.45 * half, logx)
            _strip(ax, v, qq, BLUE, BLUE_DARK, half, rng, logx)
        if logx:
            ax.set_xscale("log")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim or xlim)
        if ticks is not None:
            for axis in (ax.xaxis,) + (() if ylim else (ax.yaxis,)):
                axis.set_ticks(ticks)
                axis.set_ticklabels([f"{v:g}" for v in ticks])
            ax.minorticks_off()
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=3)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.2, pad=30)
        ax.set_xlabel(f"true value{unit}")
        ax.set_ylabel(ylabel)
        ax.text(0.0, 1.035, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4, color=INK2, linespacing=1.35)

    half_width = lambda q: 0.5 * np.mean(q[:, 2] - q[:, 0])
    b_ticks, m_ticks = [1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.4, 0.5]
    q, t = _fits_of(wind, "b")
    panel(axes[0][0], "Input b", q, t, (0.3, 5.2), 0.2, f"68% interval: ±{half_width(q):.2f}\n{len(q)} fits", band=uniform68("b"), ticks=b_ticks)
    q, t = _fits_of(wind, "m")
    panel(axes[0][1], "Input m", q, t, (0.08, 0.52), 0.02, f"68% interval: ±{half_width(q):.3f}\n{len(q)} fits", band=uniform68("m"), ticks=m_ticks)
    if free:
        q, t = _fits_of(free, "a")
        panel(axes[0][2], "Input a, when free as well", q, t, (0.85, 2.15), 0.12,
              f"68% interval: ±{half_width(q):.2f}, as wide as the prior (±0.34)\n{len(q)} fits", band=uniform68("a"),
              ticks=[1.0, 1.25, 1.5, 1.75, 2.0])
    else:
        axes[0][2].axis("off")
    axes[0][3].axis("off")
    if joint:
        q, t = _mass_fits(joint)
        panel(axes[1][0], "Input M, the stellar mass", q, t, (0.36, 1.14), 0.014,
              f"68% interval: ±{half_width(q):.3f} {MSUN}\n{len(q) // 15} fits of 15 stars each", ylim=(-0.075, 0.075),
              mode="difference", ticks=[0.4, 0.6, 0.8, 1.0], unit=f" ({MSUN})", ylabel=f"recovered − true ({MSUN})")
        axes[1][0].set_yticks([-0.05, 0.0, 0.05])
        axes[1][0].set_yticklabels(["−0.05", "0", "0.05"])
        q, t = _fits_of(joint, "log_age")
        sd = float(joint[0]["cfg"]["age_prior_sd"])
        panel(axes[1][1], "Input age", 10.0 ** q, 10.0 ** t, (0.42, 3.6), 0.07,
              f"68% interval: ±{0.5 * np.mean(q[:, 2] - q[:, 0]):.3f} dex,\nas wide as the prior (±{sd:g} dex); {len(q)} fits", ylim=(0.78, 1.28),
              mode="ratio", band=(10.0 ** -sd, 10.0 ** sd), logx=True, ticks=[0.6, 2.5], unit=" (Gyr)", ylabel="recovered / true")
        q, t = _fits_of(joint, "b")
        panel(axes[1][2], "Input b", q, t, (0.3, 5.2), 0.2, f"68% interval: ±{half_width(q):.2f}\n{len(q)} fits", band=uniform68("b"), ticks=b_ticks)
        q, t = _fits_of(joint, "m")
        panel(axes[1][3], "Input m", q, t, (0.08, 0.52), 0.02, f"68% interval: ±{half_width(q):.3f}\n{len(q)} fits", band=uniform68("m"), ticks=m_ticks)
    else:
        for ax in axes[1]:
            ax.axis("off")
    fig.suptitle("From the observables back to the inputs of the emulator: recovered against true values", x=0.012, y=0.985, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.795, bottom=0.14, wspace=0.42, hspace=0.98)
    heads = [("Observed: rotation periods of 15 stars (5% noise)", "Known inputs: masses, [Fe/H], age, and a except in the third panel.  Free inputs: b and m (and a in the third panel)."),
             ("Observed: Teff (0.007 dex) and rotation periods (5%) of 15 stars",
              f"Known inputs: [Fe/H] and a.  Free inputs: the 15 masses (uniform prior, 0.2 to 1.3 {MSUN}), the age (Gaussian prior on its logarithm), b and m.")]
    for i, (bold, rest) in enumerate(heads):
        y = axes[i][0].get_position().y1 + 0.71 / fig.get_figheight()
        fig.text(0.012, y + 0.23 / fig.get_figheight(), bold, ha="left", va="bottom", fontsize=9.6, fontweight="bold", color=INK)
        fig.text(0.012, y + 0.03 / fig.get_figheight(), rest, ha="left", va="bottom", fontsize=8.2, color=INK2)
    box = axes[0][3].get_position()
    _strip_legend(fig, (box.x0 - 0.035, box.y1), [("", BLUE, BLUE_DARK)])
    n_real = int(wind[0]["cfg"]["realisations"])
    fig.text(0.012, 0.012, f"Released emulator; mock clusters of 15 stars (0.40 to 1.10 {MSUN}, [Fe/H] = 0, 0.6 or 2.5 Gyr) with true wind parameters at grid values, "
                           f"up to {n_real} noise realisations each;\nconverged fits only. The emulator error (validation residuals) is in the likelihood. "
                           "[Fe/H] is an input too; it is 0 in every mock cluster and was not fitted.\n"
                           "A short bar on the true value means the observables fix the input; a bar as long as the prior means they do not.",
             fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    path = os.path.join(OUT, f"inputs_recovered{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_recovery(rows, suffix=""):
    """b, m and the combination 4mb + a - 2ma recovered from the rotation periods (a known), by where the true wind
    parameters lie for the emulator, without and with the emulator error in the likelihood."""
    plt = _style()
    tests = [("grid values", "True wind parameters at grid values of the released emulator", "val", "b"),
             ("held-out b", "True b between the grid values: emulator trained without any track at the true b", "heldout", "b"),
             ("held-out m", "True m between the grid values: emulator trained without any track at the true m", "heldout", "m")]
    tests = [t for t in tests if _known(rows, test=t[0], predictor="emulator", error="none")]
    if not tests:
        return None
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(tests), 3, figsize=(10.0, 2.75 * len(tests) + 1.7), squeeze=False)
    step = dict(b=1.0, m=0.1)
    c_span = 0.0
    for i, (test, head, with_error, dim) in enumerate(tests):
        series = [("none", ORANGE, ORANGE_DARK, -0.21), (with_error, BLUE, BLUE_DARK, 0.21)]
        for j, (p, group) in enumerate((("b", "b"), ("m", "m"), ("c", dim))):
            ax = axes[i][j]
            for error, color, dark, shift in series:
                sel = _known(rows, test=test, predictor="emulator", error=error)
                for v in sorted({r["cfg"][group] for r in sel}):
                    q, t = _fits_of([r for r in sel if r["cfg"][group] == v], p)
                    if p == "c":
                        q = 100.0 * (q / t[:, None] - 1.0)
                        c_span = max(c_span, np.abs(q.mean(0)).max(), np.quantile(np.abs(q[:, 1]), 0.99) if len(q) else 0.0)
                    _strip(ax, v + shift * step[group], q, color, dark, 0.15 * step[group], rng)
                    if color == BLUE:
                        _truth_tick(ax, v, 0.0 if p == "c" else v, 0.44 * step[group])
            lim = dict(b=(0.3, 5.2), m=(0.08, 0.52))
            ax.set_xlim(lim[group])
            ticks = dict(b=[1, 2, 3, 4, 5], m=[0.1, 0.2, 0.3, 0.4, 0.5])
            ax.set_xticks(ticks[group])
            ax.set_xlabel(f"true {group}")
            if p != "c":
                ax.set_ylim(lim[p])
                ax.set_yticks(ticks[p])
            ax.grid(True)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=3)
            ax.set_ylabel({"b": "recovered b", "m": "recovered m", "c": f"recovered {COMBO},\nrelative to its true value (%)"}[p])
            if i == 0:
                ax.set_title({"b": "Input b", "m": "Input m", "c": f"{COMBO}  (not an input)"}[p], loc="left", fontweight="bold", fontsize=9.2)
    span = float(np.ceil(1.15 * c_span))
    for ax in axes[:, 2]:
        ax.set_ylim(-span, span)
    fig.suptitle("Wind parameters recovered from the rotation periods, at and between the grid values of the emulator", x=0.012, ha="left",
                 fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.062, right=0.99, top=1 - 1.42 / fig.get_figheight(), bottom=1.2 / fig.get_figheight(), wspace=0.3, hspace=0.66)
    for i, (test, head, with_error, dim) in enumerate(tests):
        fig.text(0.012, axes[i][0].get_position().y1 + (0.36 if i == 0 else 0.12) / fig.get_figheight(), head, ha="left", va="bottom", fontsize=9.2, color=INK,
                 fontweight="bold")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=ORANGE_DARK, lw=2.2, marker="o", ms=4.5, mec="white", mew=0.8, label="no emulator error in the likelihood"),
               Line2D([], [], color=BLUE_DARK, lw=2.2, marker="o", ms=4.5, mec="white", mew=0.8,
                      label="with the emulator error (validation residuals in the top row, held-out residuals below)"),
               Line2D([], [], color=INK, lw=1.1, label="true value")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.4 / fig.get_figheight()), ncol=3, fontsize=8, handlelength=1.6, columnspacing=1.8,
               borderaxespad=0.0)
    n_real = int(_known(rows, test=tests[0][0], predictor="emulator", error="none")[0]["cfg"]["realisations"])
    fig.text(0.012, 0.012, "Observed: rotation periods of 15 stars (5% noise).  Known inputs: masses, [Fe/H], age and a.  Free inputs: b and m.\n"
                           f"Small dots: posterior median of one fit (one mock cluster and one of {n_real} noise realisations; converged fits only). "
                           "Bar with marker: the 68% posterior\ninterval, averaged over the fits of the group. "
                           "Where the dots scatter further than the bar is long, the posteriors are too narrow for the error actually made.\n"
                           "In the right column a group holds clusters with different true values of the combination, so each is shown relative to its own.",
             fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    path = os.path.join(OUT, f"recovery{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_coverage(rows, suffix=""):
    plt = _style()
    groups = _groups(rows)
    if not groups:
        return None
    pars = (("b", "Input b"), ("m", "Input m"), ("c", f"{COMBO}  (not an input)"))
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 0.3 * len(groups) + 2.0), sharey=True)
    y, yticks, labels, last = 0.0, [], [], None
    for test, predictor, error, sel in groups:
        y -= 1.0 if test == last else 1.6
        last = test
        yticks.append(y)
        labels.append(f"{test}:  " + (ERROR_NAMES[error] if predictor == "emulator" else "interpolation, no network"))
        for ax, (p, _) in zip(axes, pars):
            v68, v95 = (100.0 * np.mean(np.concatenate([r["par"][p][k][r["conv"]] for r in sel])) for k in ("in68", "in95"))
            ax.plot([v68, v95], [y, y], color="#c9c9c9", lw=1.4, zorder=2, solid_capstyle="round")
            ax.scatter([v68], [y], s=34, marker="o", color=BLUE_LIGHT, edgecolors="white", linewidths=0.8, zorder=3)
            ax.scatter([v95], [y], s=30, marker="s", color=BLUE_DARK, edgecolors="white", linewidths=0.8, zorder=3)
    for ax, (p, title) in zip(axes, pars):
        for v in (68, 95):
            ax.axvline(v, color=INK2, lw=0.7, zorder=1)
            ax.text(v, -0.35, f"{v}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xlim(0, 101)
        ax.set_ylim(y - 0.8, -0.3)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set_xlabel("fits with the truth inside the interval (%)")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels(labels, color=INK)
    axes[1].scatter([], [], s=34, marker="o", color=BLUE_LIGHT, label="68% interval")
    axes[1].scatter([], [], s=30, marker="s", color=BLUE_DARK, label="95% interval")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=2, fontsize=8, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("How often the posterior intervals of the recovered inputs contain the true value", x=0.012, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.0, "Observed: rotation periods of 15 stars (5% noise); known inputs: masses, [Fe/H], age and a; free inputs: b and m. Share of the converged fits whose central\n"
                         "68% and 95% posterior intervals contain the truth; the vertical lines are 68 and 95. Rows: where the true wind parameters lie for the emulator "
                         "(at its grid values, or\nbetween them because it was trained without the true b or m), and the emulator error put in the likelihood.",
             fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.085, 1, 0.955))
    path = os.path.join(OUT, f"coverage{suffix}.png")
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
        ax.plot(M, 10.0 ** emu, color=BLUE, lw=1.3, marker="o", ms=3.2, zorder=3, label="emulator at the true inputs")
        ax.errorbar(M, 10.0 ** obs, yerr=[10.0 ** obs * (1 - 10.0 ** -SIGMA_OBS), 10.0 ** obs * (10.0 ** SIGMA_OBS - 1)], fmt="o", ms=3.0, color=INK, ecolor=INK,
                    elinewidth=0.8, mec="white", mew=0.4, zorder=5, label="mock observations, with their noise")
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
    fig.suptitle("The other direction, from the inputs to the observable: periods of one mock cluster", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.0, f"Mock cluster with a = {a:g}, b = {b:g}, m = {m:g}, [Fe/H] = {feh:g} at {age:g} Gyr: 15 stars at grid masses.\n"
                        "Lower panels: error of the emulator at the true inputs; shaded: the 5% noise of the mock observations.", fontsize=7.5, color=INK2,
             ha="left", va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.83, bottom=0.16, wspace=0.06)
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


def _mass_levels(H, fractions=(0.68, 0.95)):
    """Heights of the 2-D histogram H above which the given fractions of its mass lie."""
    v = np.sort(H.ravel())[::-1]
    cs = np.cumsum(v) / v.sum()
    return [float(v[min(int(np.searchsorted(cs, f)), len(v) - 1)]) for f in fractions]


def _number(x, err):
    d = int(np.clip(1 - np.floor(np.log10(max(err, 1e-12))), 0, 5))
    return f"{x:.{d}f}"


def _interval(v):
    lo, med, hi = np.quantile(v, [0.16, 0.5, 0.84])
    err = max(min(hi - med, med - lo), 1e-12)
    return f"{_number(med, err)} (+{_number(hi - med, err)} −{_number(med - lo, err)})"


_CONTEXT = {}


def _context():
    """Dataset, Rotevol table and emulators (mock_inference_v2.Context), on the CPU."""
    if "ctx" not in _CONTEXT:
        if "jax" not in sys.modules:                                         # never take a GPU for a figure
            os.environ["JAX_PLATFORMS"] = "cpu"
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import mock_inference_v2 as mi
        _CONTEXT["ctx"] = mi.Context(os.path.join(HERE, ".cache_v2", "master_Prot0.npy"))
    return _CONTEXT["ctx"]


def _load_fit(r, k, n_pred=400):
    """Realisation k of run r: the posterior draws {name: (draws, ...)}, the observations, Rotevol at the true inputs and
    the emulator at `n_pred` of the draws. Observations, Rotevol and predictions are (..., stars, q) with q = log Prot,
    and log Teff as well when the fit used it; for the fit of all outputs, the seven outputs in the order of the emulator."""
    import jax
    import jax.numpy as jnp
    import mock_inference_v2 as mi

    ctx = _context()
    cfg, cl = r["cfg"], dict(r["meta"]["cluster"])
    cl["M"] = np.array(cl["M"], float)
    with np.load(r["path"]) as z:
        d = {name[len("samples__"):]: z[name][k] for name in z.files if name.startswith("samples__")}
        obs = np.array(z["Y"][k], float)
    d = {name: v.reshape(-1, *v.shape[2:]).astype(float) for name, v in d.items()}
    emu = ctx.emulator(cfg["model_split"])
    if any(not np.allclose(emu.wind_box[key], PRIOR[key]) for key in ("a", "b", "m")) or not np.allclose(emu.mass_range, PRIOR["M"]):
        raise ValueError("the prior ranges written in the figures (PRIOR) are not those of this emulator")
    sel = np.unique(np.linspace(0, len(d["b"]) - 1, min(n_pred, len(d["b"]))).astype(int))
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    a = d["a"][sel] if "a" in d else np.full(len(sel), cl["a"])
    if cfg["fit"] == "wind":
        mu_fn, data = mi.emulator_prot(emu, cl)
        pred = np.asarray(jax.jit(jax.vmap(lambda a, b, m: mu_fn(a, b, m, data)))(f32(a), f32(d["b"][sel]), f32(d["m"][sel])), float)[..., None]
        rot, obs = np.array(r["meta"]["truth_logProt"], float)[:, None], obs[:, None]
    elif cfg["fit"] == "full":
        one = lambda M, fe, a, b, m, la: jax.vmap(lambda Mi: emu.predict(Mi, fe, a, b, m, 10.0 ** la))(M)
        pred = np.asarray(jax.jit(jax.vmap(one))(f32(d["M"][sel]), f32(d["feh"][sel]), f32(a), f32(d["b"][sel]), f32(d["m"][sel]), f32(d["log_age"][sel])), float)
        rot = np.array(r["meta"]["truth_all"], float)
        d["age"] = 10.0 ** d["log_age"]
    else:
        one = lambda M, a, b, m, la: jax.vmap(lambda Mi: emu.predict(Mi, cl["feh"], a, b, m, 10.0 ** la)[:2])(M)
        pred = np.asarray(jax.jit(jax.vmap(one))(f32(d["M"][sel]), f32(a), f32(d["b"][sel]), f32(d["m"][sel]), f32(d["log_age"][sel])), float)[..., ::-1]
        rot = mi.make_cluster(ctx.ds, ctx.rot, cl["a"], cl["b"], cl["m"], cl["feh"], cl["age"])["truth"][:, [1, 0]]
        obs = obs[:, ::-1]                                                   # saved as (log Teff, log Prot)
        d["age"] = 10.0 ** d["log_age"]
    if "M" in d:                                                             # the mass of star i on its own, for the corner plots
        d.update({f"M{i}": d["M"][:, i] for i in range(d["M"].shape[1])})
    return dict(draws=d, obs=obs, pred=pred, rot=rot, cluster=cl, cfg=cfg, run=r, feh_range=tuple(float(v) for v in emu.feh_range))


def _input_rows(fits):
    """The table of the six inputs of the emulator for a figure of single fits: (input, what the fit did with it, true
    value, result per fit, kind) with kind 'free', 'known' or 'derived' (the combination of a, b and m, last row)."""
    cl, cfg = fits[0]["cluster"], fits[0]["cfg"]
    free = fits[0]["draws"]
    blank = [""] * len(fits)
    result = lambda key, unit="": [_interval(f["draws"][key]) + unit for f in fits]
    uniform = lambda key, unit="": f"free: uniform prior, {PRIOR[key][0]:g} to {PRIOR[key][1]:g}{unit}"
    span = f"{cl['M'].min():.2f} to {cl['M'].max():.2f} {MSUN}"
    rows = []
    if "M" in free:
        cells = []
        for f in fits:
            q = np.quantile(f["draws"]["M"], [0.16, 0.5, 0.84], axis=0)
            cells.append(f"median offset {np.median(np.abs(q[1] - cl['M'])):.3f} {MSUN}; 68% interval ±{np.median(0.5 * (q[2] - q[0])):.3f} {MSUN}")
        rows.append(("mass of each star", "free, one per star: " + uniform("M", f" {MSUN}")[6:], span, cells, "free"))
    else:
        rows.append(("mass of each star", "known", span, blank, "known"))
    if "feh" in free:
        lo, hi = fits[0]["feh_range"]
        rows.append(("[Fe/H]", f"free: uniform prior, {lo:g} to {hi:g}", f"{cl['feh']:g}", result("feh"), "free"))
    else:
        rows.append(("[Fe/H]", "known", f"{cl['feh']:g}", blank, "known"))
    for key in ("a", "b", "m"):
        rows.append((key, uniform(key), f"{cl[key]:g}", result(key), "free") if key in free else (key, "known", f"{cl[key]:g}", blank, "known"))
    if "age" in free:
        how = (f"free: uniform prior in log age, {fits[0]['run']['meta']['age_range_gyr'][0]:g} to {fits[0]['run']['meta']['age_range_gyr'][1]:g} Gyr"
               if cfg["fit"] == "full" else f"free: Gaussian prior, {cfg['age_prior_sd']:g} dex in log age")
        rows.append(("age", how, f"{cl['age']:g} Gyr", result("age", " Gyr"), "free"))
    else:
        rows.append(("age", "known", f"{cl['age']:g} Gyr", blank, "known"))
    rows.append((COMBO, "not an input; a and b enter Prot only through it", f"{cl['c']:g}", result("c"), "derived"))
    return rows


def _observed_all(fig, box, fits, x0, y0, width, height):
    """Left block of the figure of the fit of all outputs: the six outputs other than Teff, each against Teff, with the
    mock observations, Rotevol at the true inputs and the emulator at the posterior draws. `box(x, y, w, h)` places axes
    in inches from the top left; the block starts at (x0, y0) and is `width` by `height`."""
    f0 = fits[0]
    rot, obs = f0["rot"].copy(), f0["obs"].copy()                           # (stars, 7), log10, in the order of the emulator
    sig = np.array(f0["run"]["meta"]["sigma_obs_all_dex"])
    day = np.log10(86400.0)                                                  # the turnover time is stored in seconds
    panels = [(1, "rotation period (d)", 0.0), (6, "luminosity (L$_\\odot$)", 0.0), (2, "coronal field (B$_\\odot$)", 0.0),
              (5, "mass-loss rate (Rotevol units)", 0.0), (4, "convective turnover time (d)", day), (3, "photospheric pressure (cgs)", 0.0)]
    gap_x, gap_y = 0.9, 0.16
    w, h = 0.5 * (width - gap_x), (height - 2 * gap_y) / 3.0
    bars = lambda v, s: [v * (1 - 10.0 ** -s), v * (10.0 ** s - 1)]
    x_rot, x_obs = 10.0 ** rot[:, 0], 10.0 ** obs[:, 0]
    for k, (c, label, shift) in enumerate(panels):
        ax = fig.add_axes(box(x0 + (k % 2) * (w + gap_x), y0 + (k // 2) * (h + gap_y), w, h))
        ax.plot(x_rot, 10.0 ** (rot[:, c] - shift), color=INK2, lw=1.1, zorder=2)
        for f in fits:
            q = np.quantile(f["pred"], [0.16, 0.5, 0.84], axis=0)            # (3, stars, 7)
            x = 10.0 ** q[1][:, 0]
            ax.fill_between(x, 10.0 ** (q[0][:, c] - shift), 10.0 ** (q[2][:, c] - shift), color=f["color"], alpha=0.25, lw=0, zorder=3)
            ax.plot(x, 10.0 ** (q[1][:, c] - shift), color=f["color"], lw=1.3, zorder=4)
        y = 10.0 ** (obs[:, c] - shift)
        ax.errorbar(x_obs, y, yerr=bars(y, sig[c]), xerr=bars(x_obs, sig[0]), fmt="o", ms=2.8, color=INK, ecolor=INK, elinewidth=0.8, mec="white", mew=0.4, zorder=5)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        cand = [mant * 10.0 ** e for e in range(-30, 31) for mant in (1, 2, 5)]
        ticks = [t for t in cand if lo <= t <= hi]
        if len(ticks) > 5:
            ticks = [t for t in cand[::3] if lo <= t <= hi]                 # decades only
        if len(ticks) > 5:
            ticks = ticks[::2]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_ylabel(label, labelpad=2)
        ax.set_xlim(max(x_rot.max(), x_obs.max()) * 1.03, min(x_rot.min(), x_obs.min()) * 0.97)               # cool stars on the right
        ax.set_xticks([6000, 5000, 4000])
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=3, labelsize=7.5)
        if k // 2 == 2:
            ax.set_xlabel("effective temperature (K)")
        else:
            ax.set_xticklabels([])


def _mass_label(M, unit=True):
    return f"M$_{{{M:.2f}}}$" + (f" ({MSUN})" if unit else "")


def _corner_priors(f0):
    """For every scalar parameter a fit can have: the true value, the prior density (a function) and, for uniform priors,
    the prior range. The mass of star i is 'M<i>'."""
    cl, cfg = f0["cluster"], f0["cfg"]
    truth = dict(a=cl["a"], b=cl["b"], m=cl["m"], age=cl["age"], feh=cl["feh"])
    flat = lambda lo, hi: (lambda x: np.where((x >= lo) & (x <= hi), 1.0 / (hi - lo), 0.0))
    box_of = dict(a=PRIOR["a"], b=PRIOR["b"], m=PRIOR["m"], feh=f0["feh_range"])
    for i, Mi in enumerate(cl["M"]):
        truth[f"M{i}"], box_of[f"M{i}"] = float(Mi), PRIOR["M"]
    prior = {key: flat(*box_of[key]) for key in box_of}
    if cfg["fit"] == "full":                                                 # uniform in log age
        lo_age, hi_age = f0["run"]["meta"]["age_range_gyr"]
        prior["age"] = lambda x: np.where((x >= lo_age) & (x <= hi_age), 1.0 / (x * np.log(hi_age / lo_age)), 0.0)
    else:                                                                    # Gaussian in log age, centred on the true age
        sd = float(cfg["age_prior_sd"])
        prior["age"] = lambda x: np.exp(-0.5 * ((np.log10(x) - np.log10(cl["age"])) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd * x * np.log(10.0))
    return truth, prior, box_of


def _corner_limits(fits, params, truth, box_of):
    """Axis limits of the parameters of a corner plot: the range of the draws and the true value, or the whole prior
    range when the posterior is about as wide as a uniform prior."""
    lim = {}
    for key, _ in params:
        v = np.concatenate([f["draws"][key] for f in fits])
        lo, hi = np.quantile(v, [0.001, 0.999])
        lo, hi = min(lo, truth[key]), max(hi, truth[key])
        lim[key] = (lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        if key in box_of and hi - lo > 0.6 * (box_of[key][1] - box_of[key][0]):
            pad = 0.06 * (box_of[key][1] - box_of[key][0])
            lim[key] = (box_of[key][0] - pad, box_of[key][1] + pad)
    return lim


def _draw_corner(fig, place, fits, params, truth, prior, lim, guide=None, bins=30, smooth=1.1, nticks=3, tick_size=7.5, label_size=8.5):
    """The panels of a corner plot: histograms on the diagonal (with the prior and the true value), 68% and 95% contours
    below it. `place(i, j)` gives the rectangle of the panel in row i and column j. `guide` is a cluster: the line of
    constant 4mb + a - 2ma through its true b and m is then drawn in the (b, m) panel."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.ticker import MaxNLocator
    from scipy.ndimage import gaussian_filter

    n = len(params)
    for i, (ky, label_y) in enumerate(params):
        for j, (kx, label_x) in enumerate(params):
            if j > i:
                continue
            a_c = fig.add_axes(place(i, j))
            if i == j:
                for f in fits:
                    h, e = np.histogram(f["draws"][kx], bins=bins, range=lim[kx], density=True)
                    a_c.stairs(h, e, color=f["color"], lw=1.2, zorder=3)
                    a_c.stairs(h, e, color=f["color"], fill=True, alpha=0.14, lw=0, zorder=2)
                xx = np.linspace(*lim[kx], 400)
                a_c.plot(xx, prior[kx](xx), color=PRIOR_GREY, lw=1.0, ls=(0, (1.2, 1.6)), zorder=1)
                a_c.axvline(truth[kx], color=INK, lw=0.9, zorder=4)
                a_c.set_yticks([])
                a_c.spines["left"].set_visible(False)
                a_c.set_ylim(bottom=0)
            else:
                for f in fits:
                    Hh, xe, ye = np.histogram2d(f["draws"][kx], f["draws"][ky], bins=bins, range=[lim[kx], lim[ky]])
                    Hh = gaussian_filter(Hh, smooth)
                    l68, l95 = _mass_levels(Hh)
                    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                    if l95 < l68 < Hh.max():
                        a_c.contourf(xc, yc, Hh.T, levels=[l95, l68, Hh.max() * 1.001], colors=[to_rgba(f["color"], 0.13), to_rgba(f["color"], 0.32)], zorder=2)
                        a_c.contour(xc, yc, Hh.T, levels=[l95, l68], colors=[f["color"]], linewidths=[0.8, 1.3], zorder=3)
                if guide is not None and (kx, ky) == ("b", "m"):
                    bb, mm = np.meshgrid(np.linspace(*lim["b"], 200), np.linspace(*lim["m"], 200))
                    a_c.contour(bb, mm, 4 * mm * bb + guide["a"] - 2 * mm * guide["a"], levels=[guide["c"]], colors=[INK2], linewidths=0.9,
                                linestyles=[(0, (4, 2))], zorder=1)
                a_c.axvline(truth[kx], color=INK, lw=0.7, zorder=4)
                a_c.axhline(truth[ky], color=INK, lw=0.7, zorder=4)
                a_c.scatter([truth[kx]], [truth[ky]], s=14 if nticks > 2 else 8, marker="s", color=INK, zorder=5)
                a_c.set_ylim(lim[ky])
                a_c.yaxis.set_major_locator(MaxNLocator(nticks, prune="both"))
                a_c.tick_params(axis="y", length=3)
            a_c.set_xlim(lim[kx])
            a_c.xaxis.set_major_locator(MaxNLocator(nticks, prune="both"))
            a_c.tick_params(labelsize=tick_size)
            if i == n - 1:
                a_c.set_xlabel(label_x, fontsize=label_size)
                plt.setp(a_c.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
            else:
                a_c.set_xticklabels([])
            if j == 0 and i > 0:
                a_c.set_ylabel(label_y, fontsize=label_size)
            elif i != j:
                a_c.set_yticklabels([])


def _corner_figure(fit, params, names, path, title, caption, cell=0.64, gap=0.045):
    """Corner plot of one fit over all of `params` [(key, axis label)], with the medians and 68% intervals listed in the
    empty corner under the plain `names` of the parameters."""
    plt = _style()
    import textwrap
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n = len(params)
    side = n * cell + (n - 1) * gap
    left, top = 0.72, 0.62
    W = left + side + 0.18
    caption = "\n".join(line for part in caption.split("\n") for line in textwrap.wrap(part, int(17.5 * W)))
    H = top + side + 0.72 + 0.148 * (caption.count("\n") + 1) + 0.1
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: [x / W, 1 - (y + h) / H, w / W, h / H]          # x from the left, y from the top, inches
    fx, fy = (lambda x: x / W), (lambda y: 1 - y / H)
    truth, prior, box_of = _corner_priors(fit)
    lim = _corner_limits([fit], params, truth, box_of)
    _draw_corner(fig, lambda i, j: box(left + j * (cell + gap), top + i * (cell + gap), cell, cell), [fit], params, truth, prior, lim,
                 nticks=2, tick_size=5.6, label_size=7.5)
    fig.text(fx(0.14), fy(0.12), title, ha="left", va="top", fontsize=11, fontweight="bold")
    handles = [Patch(facecolor=to_rgba(fit["color"], 0.32), edgecolor=fit["color"], label="posterior: 68% and 95% contours"),
               Line2D([], [], color=INK, lw=0.9, marker="s", ms=3.5, label="true value"),
               Line2D([], [], color=PRIOR_GREY, lw=1.0, ls=(0, (1.2, 1.6)), label="prior")]
    x_tab = W - 0.18 - 4.3                                                   # the list of results, in the empty corner
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(fx(x_tab), fy(top + 0.05)), fontsize=8.5, handlelength=1.5, labelspacing=0.5,
               borderaxespad=0.0)
    y = top + 0.95
    for x, text in ((x_tab, "input"), (x_tab + 1.15, "true value"), (x_tab + 2.2, "recovered: median and 68% interval")):
        fig.text(fx(x), fy(y), text, ha="left", va="top", fontsize=8.0, color=INK2)
    y += 0.25
    for (key, _), name in zip(params, names):
        fig.text(fx(x_tab), fy(y), name, ha="left", va="top", fontsize=8.4, color=INK, fontweight="bold")
        fig.text(fx(x_tab + 1.15), fy(y), f"{truth[key]:g}", ha="left", va="top", fontsize=8.4, color=INK)
        fig.text(fx(x_tab + 2.2), fy(y), _interval(fit["draws"][key]), ha="left", va="top", fontsize=8.4, color=INK)
        y += 0.2
    fig.text(fx(0.14), 0.06 / H, caption, fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.savefig(path)
    plt.close(fig)
    return path


def _fit_figure(fits, params, path, title, observed, inferred, caption, bins=30, smooth=1.1):
    """A figure of one or two fits of the same mock observations.

    Left: what was observed, with Rotevol at the true inputs and the emulator at the posterior draws of each fit.
    Right: the posterior of the free inputs (68% and 95% contours). When the masses were free, three of them are added
    to the corner (the lightest, a middle and the heaviest star) and all of them are shown in a panel above it.
    Below: the six inputs of the emulator, with what was known, what was free, the truth and the result.
    fits: [dict(name, color, **_load_fit(...))]; params: [(key, axis label)] of the corner."""
    plt = _style()
    import textwrap
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
    from matplotlib.ticker import MaxNLocator

    f0 = fits[0]
    cl, cfg = f0["cluster"], f0["cfg"]
    joint, full = f0["obs"].shape[1] == 2, f0["obs"].shape[1] == 7
    params = list(params)
    if "M" in f0["draws"]:                                                   # three of the masses join the corner
        for target in (cl["M"].min(), np.median(cl["M"]), cl["M"].max()):
            i = int(np.argmin(np.abs(cl["M"] - target)))
            params.append((f"M{i}", _mass_label(cl["M"][i])))
    n = len(params)
    cell = {2: 1.85, 3: 1.52}.get(n, max(0.98, 6.6 / n))
    gap = 0.09 if n == 2 else 0.08 if n < 7 else 0.07
    Hc = n * cell + (n - 1) * gap                                            # the corner is a square of this side, in inches
    XL, LW = 0.80, (max(4.8, 0.66 * Hc) if full else 3.3)                    # left block: left edge and width of its panels
    XA = XL + LW + 0.14                                                      # the arrow starts here
    XC = XA + 0.86 + 0.70                                                    # left edge of the corner
    W = XC + Hc + 0.16
    table = _input_rows(fits)
    title = "\n".join(textwrap.wrap(title, int(10.2 * W)))
    caption = "\n".join(line for part in caption.split("\n") for line in textwrap.wrap(part, int(17.5 * W)))
    y_head = 0.14 + 0.21 * (title.count("\n") + 1) + 0.2                     # inches from the top
    y_block = y_head + 0.42 + 0.22 + 0.165 * (2 + len(fits))               # room for the legend of the left panels
    y_table = y_block + Hc + 0.74
    y_caption = y_table + 0.3 + 0.2 * len(table) + 0.2 + (0.19 if len(fits) > 1 else 0.0)
    H = y_caption + 0.148 * (caption.count("\n") + 1) + 0.08
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: [x / W, 1 - (y + h) / H, w / W, h / H]          # x from the left, y from the top, inches
    fx, fy = (lambda x: x / W), (lambda y: 1 - y / H)

    fig.text(fx(0.14), fy(0.12), title, ha="left", va="top", fontsize=11, fontweight="bold", linespacing=1.3)
    for x, (bold, rest) in ((0.14, observed), (XC - 0.62, inferred)):
        fig.text(fx(x), fy(y_head), bold, ha="left", va="top", fontsize=9.8, fontweight="bold", color=INK)
        fig.text(fx(x), fy(y_head + 0.21), rest, ha="left", va="top", fontsize=8.0, color=INK2)

    # ---- left: the observables --------------------------------------------------------------------------------------
    M, rot, obs = cl["M"], f0["rot"], f0["obs"]
    if full:
        h_main = Hc
        _observed_all(fig, box, fits, XL, y_block, LW, Hc)
    else:
        n_res = 2 if joint else 1
        h_res = max(0.92, 0.19 * Hc) if joint else 1.05
        h_main = Hc - n_res * (h_res + 0.13)
        ax = fig.add_axes(box(XL, y_block, LW, h_main))
        res = [fig.add_axes(box(XL, y_block + h_main + 0.13 + i * (h_res + 0.13), LW, h_res)) for i in range(n_res)]
        x_star = 10.0 ** rot[:, 1] if joint else M                               # where a star sits in the lower panels
        x_obs = 10.0 ** obs[:, 1] if joint else M
        pct = lambda dex: 100.0 * (10.0 ** np.asarray(dex) - 1.0)
        ax.plot(x_star, 10.0 ** rot[:, 0], color=INK2, lw=1.1, zorder=2)
        for f in fits:
            q = np.quantile(f["pred"], [0.16, 0.5, 0.84], axis=0)                # (3, stars, quantities)
            x = 10.0 ** q[1][:, 1] if joint else M
            ax.fill_between(x, 10.0 ** q[0][:, 0], 10.0 ** q[2][:, 0], color=f["color"], alpha=0.25, lw=0, zorder=3)
            ax.plot(x, 10.0 ** q[1][:, 0], color=f["color"], lw=1.3, zorder=4)
            for i, a_res in enumerate(res):
                a_res.fill_between(x_star, pct(q[0][:, i] - rot[:, i]), pct(q[2][:, i] - rot[:, i]), color=f["color"], alpha=0.25, lw=0, zorder=3)
                a_res.plot(x_star, pct(q[1][:, i] - rot[:, i]), color=f["color"], lw=1.3, zorder=4)
        sig = (SIGMA_OBS, SIGMA_TEFF)
        bars = lambda v, s: [v * (1 - 10.0 ** -s), v * (10.0 ** s - 1)]
        ax.errorbar(x_obs, 10.0 ** obs[:, 0], yerr=bars(10.0 ** obs[:, 0], sig[0]), xerr=bars(x_obs, sig[1]) if joint else None, fmt="o", ms=3.0, color=INK,
                    ecolor=INK, elinewidth=0.8, mec="white", mew=0.4, zorder=5)
        ax.set_yscale("log")
        inside = lambda values: [t for t in values if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
        ticks = inside((0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100))
        ticks = ticks if len(ticks) <= 6 else inside((0.2, 0.5, 1, 2, 5, 10, 20, 50, 100))
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_ylabel("rotation period (d)")
        ax.set_xticklabels([])
        for i, a_res in enumerate(res):
            a_res.axhline(0, color=INK2, lw=1.1, zorder=2)
            a_res.errorbar(x_star, pct(obs[:, i] - rot[:, i]), yerr=pct(sig[i]), fmt="o", ms=3.0, color=INK, ecolor=INK, elinewidth=0.8, mec="white", mew=0.4, zorder=5)
            a_res.set_ylabel(("Prot", "Teff")[i] + " relative to\nRotevol (%)")
            top = max(np.abs(a_res.get_ylim()).max(), 2.6 * pct(sig[i]))
            a_res.set_ylim(-top, top)
            a_res.yaxis.set_major_locator(MaxNLocator(4, symmetric=True))
            if i < n_res - 1:
                a_res.set_xticklabels([])
        for a_all in [ax] + res:
            a_all.grid(True)
            a_all.set_axisbelow(True)
            a_all.tick_params(axis="y", length=3)
            if joint:
                a_all.set_xlim(max(x_star.max(), x_obs.max()) * 1.03, min(x_star.min(), x_obs.min()) * 0.97)     # cool stars on the right
            else:
                a_all.set_xlim(M.min() - 0.035, M.max() + 0.035)
        res[-1].set_xlabel("effective temperature (K)" if joint else f"mass ({MSUN}), a known input in this fit")

    handles = [Line2D([], [], ls="none", marker="o", ms=3.5, color=INK, label="mock observations, with their noise"),
               Line2D([], [], color=INK2, lw=1.1, label="Rotevol at the true inputs")]
    for f in fits:
        handles.append(Line2D([], [], color=f["color"], lw=1.3, label="emulator at the posterior draws" + (f": {f['name']}" if len(fits) > 1 else "")))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(fx(XL - 0.08), fy(y_block - 0.08)), ncol=1, fontsize=7.6, handlelength=1.5,
               labelspacing=0.32, borderaxespad=0.0)

    # ---- the arrow ---------------------------------------------------------------------------------------------------
    y_arrow = y_block + (0.3 if full else 0.5) * h_main
    fig.add_artist(FancyArrowPatch((fx(XA), fy(y_arrow)), (fx(XA + 0.86), fy(y_arrow)), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                   color=INK2, lw=1.4))
    fig.text(fx(XA + 0.4), fy(y_arrow - 0.12), "NUTS, with\nthe emulator\nas the model", ha="center", va="bottom", fontsize=7.6, color=INK2, linespacing=1.3)

    # ---- right: the posterior of the free inputs ------------------------------------------------------------------------
    truth, prior, box_of = _corner_priors(f0)
    lim = _corner_limits(fits, params, truth, box_of)
    guide = "a" not in f0["draws"]                                           # the line of constant 4mb + a - 2ma through the truth, when a is known
    small = cell < 1.2
    _draw_corner(fig, lambda i, j: box(XC + j * (cell + gap), y_block + i * (cell + gap), cell, cell), fits, params, truth, prior, lim,
                 guide=cl if guide else None, bins=bins, smooth=smooth, nticks=2 if small else 3, tick_size=6.8 if small else 7.5)
    handles = [Patch(facecolor=to_rgba(f["color"], 0.32), edgecolor=f["color"], label=f["name"]) for f in fits]
    handles.append(Line2D([], [], color=INK, lw=0.9, marker="s", ms=3.5, label="true value"))
    handles.append(Line2D([], [], color=PRIOR_GREY, lw=1.0, ls=(0, (1.2, 1.6)), label="prior"))
    if guide:
        handles.append(Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 2)), label=f"constant {COMBO}"))
    skip = 1 if n <= 3 else 2 if n <= 6 else 3                               # corner columns left of the panel of the masses
    y_legend = y_block + (skip * (cell + gap) + 0.1 if "M" in f0["draws"] else 0.02)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(fx(XC + Hc), fy(y_legend)), fontsize=8, handlelength=1.5, labelspacing=0.5, borderaxespad=0.0)
    if "M" in f0["draws"]:                                                   # the masses, in the empty corner
        x0 = XC + skip * (cell + gap) + 0.62
        a_m = fig.add_axes(box(x0, y_block + 0.02, XC + Hc - x0, skip * (cell + gap) - gap - 0.5))
        a_m.axhline(0, color=INK, lw=0.9, zorder=2)
        for f in fits:
            q = np.quantile(f["draws"]["M"], [0.16, 0.5, 0.84], axis=0)
            a_m.errorbar(M, q[1] - M, yerr=[q[1] - q[0], q[2] - q[1]], fmt="o", ms=3.2, color=f["color"], ecolor=f["color"], elinewidth=1.0, mec="white", mew=0.4, zorder=3)
        a_m.set_xlabel(f"true mass ({MSUN})", labelpad=2)
        a_m.set_ylabel(f"recovered − true\nmass ({MSUN})")
        a_m.yaxis.set_major_locator(MaxNLocator(4, symmetric=True))
        a_m.tick_params(labelsize=7.5)
        a_m.tick_params(axis="y", length=3)
        a_m.grid(True)
        a_m.set_axisbelow(True)

    # ---- below: the six inputs ---------------------------------------------------------------------------------------
    cols = [0.14, 1.72, 4.55, 5.62] + ([5.62 + 0.5 * (W - 0.16 - 5.62)] if len(fits) > 1 else [])
    y = y_table
    fig.add_artist(Line2D([fx(0.14), fx(W - 0.16)], [fy(y - 0.1), fy(y - 0.1)], transform=fig.transFigure, color="#bdbdbd", lw=0.6))
    for x, text in zip(cols, ["input of the emulator", "in this fit", "true value", "recovered: median and 68% interval"]):
        fig.text(fx(x + (0.16 if x == cols[3] and len(fits) == 1 else 0.0)), fy(y), text, ha="left", va="top", fontsize=8.0, color=INK2)
    if len(fits) > 1:                                                        # one column per fit, named on a second line
        y += 0.19
    for x, f in zip(cols[3:], fits):
        fig.add_artist(Rectangle((fx(x), fy(y + 0.125)), 0.1 / W, 0.1 / H, transform=fig.transFigure, facecolor=to_rgba(f["color"], 0.32), edgecolor=f["color"], lw=0.8))
        if len(fits) > 1:
            fig.text(fx(x + 0.16), fy(y), f["short"], ha="left", va="top", fontsize=8.0, color=INK2)
    y += 0.27
    for name, status, true, cells, kind in table:
        if kind == "derived":
            fig.add_artist(Line2D([fx(0.14), fx(W - 0.16)], [fy(y - 0.035), fy(y - 0.035)], transform=fig.transFigure, color=GRID, lw=0.6))
            y += 0.03
        color, weight = (INK, "bold") if kind == "free" else (INK2, "normal")
        fig.text(fx(cols[0]), fy(y), name, ha="left", va="top", fontsize=8.4, color=INK if kind != "derived" else INK2, fontweight=weight)
        fig.text(fx(cols[1]), fy(y), status, ha="left", va="top", fontsize=8.4, color=color)
        fig.text(fx(cols[2]), fy(y), true, ha="left", va="top", fontsize=8.4, color=color)
        for x, text in zip(cols[3:], cells):
            fig.text(fx(x), fy(y), text, ha="left", va="top", fontsize=8.4, color=color, fontweight=weight)
        y += 0.2
    fig.text(fx(0.14), 0.06 / H, caption, fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_fits(rows, suffix=""):
    """The figures of single fits; see the module docstring. `rows` are the runs of the report; runs saved with the
    tag 'corner' (longer chains) replace them when they exist."""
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

    def first_converged(runs):
        """First noise realisation that every run kept and converged on (the realisations are the same data in every run)."""
        return next((k for k in range(min(kept(r) for r in runs)) if all(r["conv"][k] for r in runs)), None)

    def note(runs, lower=True):
        n = sorted({int(r["cfg"]["chains"]) * int(r["cfg"]["samples"]) for r in runs})
        return (f"One mock cluster, one noise realisation. Contours enclose 68% and 95% of the {' and '.join(str(v) for v in n)} posterior draws "
                f"(NUTS, {int(runs[0]['cfg']['chains'])} chains).\nLeft: the coloured line is the median and the band 68% of the emulator over these draws"
                + ("; the lower panels are relative to Rotevol at the true inputs." if lower else "."))

    P = dict(a=("a", "a"), b=("b", "b"), m=("m", "m"), age=("age", "age (Gyr)"), feh=("feh", "[Fe/H]"))
    periods = ("Observed", "rotation periods of 15 stars, with 5% noise")
    out = []

    # released emulator, truth at a grid value
    r = find("wind", False, "random", "val", (1.0, 2.0, 0.3, 0.0, 0.6))
    if r is not None and first_converged([r]) is not None:
        fit = dict(name="released emulator", short="", color=BLUE, **_load_fit(r, first_converged([r])))
        out.append(_fit_figure([fit], [P["b"], P["m"]], os.path.join(OUT, "fit_grid_values.png"),
                               "From the rotation periods of a mock cluster to the inputs b and m of the emulator", periods,
                               ("Inferred: inputs of the emulator", "posterior of the free inputs, b and m"),
                               note([r]) + "\nReleased emulator, with its validation residuals as the emulator error in the likelihood. "
                               "The true inputs are at grid values of the training set."))

    # an emulator that never saw the true b: without and with the held-out error term
    for b_true, truth in ((2.0, (1.0, 2.0, 0.3, 0.0, 0.6)), (3.0, (2.0, 3.0, 0.3, 0.0, 0.6))):
        pair = [(name, color, find("wind", False, f"lovo/b/{b_true:g}", error, truth), short) for name, short, color, error in
                (("held-out residuals in the likelihood", "with held-out residuals", BLUE, "heldout"),
                 ("no emulator error in the likelihood", "with no emulator error", ORANGE, "none"))]
        pair = [x for x in pair if x[2] is not None]
        if not pair:
            continue
        k = first_converged([x[2] for x in pair])
        if k is None:                                     # show the fits that converged on their own first realisation
            pair = [x for x in pair if first_converged([x[2]]) == 0]
            k = 0
        if not pair:
            continue
        fits = [dict(name=name, short=short, color=color, **_load_fit(r, k)) for name, color, r, short in pair]
        out.append(_fit_figure(fits, [P["b"], P["m"]], os.path.join(OUT, f"fit_heldout_b{b_true:g}.png"),
                               f"The same inference with an emulator trained without any track at the true b = {b_true:g}", periods,
                               ("Inferred: inputs of the emulator", "posterior of the free inputs, b and m, for two treatments of the emulator error"),
                               note([x[2] for x in pair]) + f"\nThe emulator of this figure never saw a track with b = {b_true:g}, so the true b lies between the values "
                               "it was trained on. The two fits use the same mock observations."))

    # a free
    r = find("wind", True, "random", "val", (1.0, 2.0, 0.3, 0.0, 0.6))
    if r is not None and first_converged([r]) is not None:
        fit = dict(name="released emulator", short="", color=BLUE, **_load_fit(r, first_converged([r])))
        out.append(_fit_figure([fit], [P["a"], P["b"], P["m"]], os.path.join(OUT, "fit_a_free.png"),
                               "From the rotation periods of a mock cluster to the inputs a, b and m of the emulator", periods,
                               ("Inferred: inputs of the emulator", "posterior of the free inputs, a, b and m"),
                               note([r]) + "\nReleased emulator, with its validation residuals as the emulator error in the likelihood. "
                               "The posterior of a is its prior: the periods do not constrain a."))

    # masses and age free
    r = find("joint", False, "random", "val", (1.0, 2.0, 0.3, 0.0, 0.6))
    if r is not None and first_converged([r]) is not None:
        fit = dict(name="released emulator", short="", color=BLUE, **_load_fit(r, first_converged([r])))
        out.append(_fit_figure([fit], [P["b"], P["m"], P["age"]], os.path.join(OUT, "fit_joint.png"),
                               "From Teff and rotation periods of a mock cluster to the inputs of the emulator: masses, age, b and m",
                               ("Observed", "Teff (0.007 dex) and rotation period (5%) of 15 stars"),
                               ("Inferred: inputs of the emulator", "posterior of b, m, the age and three of the 15 masses (corner), and all 15 masses (top right)"),
                               note([r]) + "\nReleased emulator, with its validation residuals as the emulator error in the likelihood. "
                               "The age prior is centred on the true age.\nM with a subscript is the mass of the star whose true mass is the "
                               "subscript. Top right: all 15 masses, posterior median and 68% interval."))

    # every output observed, every input free
    r = find("full", True, "random", "val", (1.0, 2.0, 0.3, 0.1, 0.6))
    if r is not None and first_converged([r]) is not None:
        fit = dict(name="released emulator", short="", color=BLUE, **_load_fit(r, first_converged([r])))
        out.append(_fit_figure([fit], [P["feh"], P["a"], P["b"], P["m"], P["age"]], os.path.join(OUT, "fit_all_outputs.png"),
                               "From all seven outputs of the emulator to all six inputs, for one mock cluster",
                               ("Observed", "all seven outputs of 15 stars: Teff (0.007 dex), and rotation period, luminosity, coronal field, mass-loss rate,\n"
                                            "turnover time and photospheric pressure (5% each)"),
                               ("Inferred: inputs of the emulator", "posterior of [Fe/H], a, b, m, the age and three of the 15 masses (corner), and all 15 masses (top right); "
                                                                   "every input is free"),
                               note([r], lower=False) + "\nM with a subscript is the mass of the star whose true mass is the subscript. "
                               "Top right: all 15 masses, posterior median and 68% interval. corner_all_inputs.png has all 20 parameters.\n"
                               "Released emulator, with its validation residuals of every output as the emulator error in the likelihood. "
                               "The true a = 1 is the lower edge of its prior range.\n"
                               "An idealised case: coronal field, mass-loss rate, turnover time and photospheric pressure are not measured to 5% for real stars."))
        masses = fit["cluster"]["M"]
        everything = [P["feh"], P["a"], P["b"], P["m"], P["age"]] + [(f"M{i}", _mass_label(Mi, unit=False)) for i, Mi in enumerate(masses)]
        names = ["[Fe/H]", "a", "b", "m", "age (Gyr)"] + [_mass_label(Mi, unit=False) for Mi in masses]
        out.append(_corner_figure(fit, everything, names, os.path.join(OUT, "corner_all_inputs.png"),
                                  "Posterior of all 20 free inputs when all seven outputs are observed: [Fe/H], a, b, m, the age and the 15 masses",
                                  note([r], lower=False).split("\n")[0] + " The fit is the one of fit_all_outputs.png.\n"
                                  f"M with a subscript is the mass of the star whose true mass is the subscript, in {MSUN}. "
                                  "The true a = 1 is the lower edge of its prior range."))
    return [p for p in out if p]


def make_all(rows, suffix=""):
    figures = [fig_inputs_recovered(rows, suffix), fig_recovery(rows, suffix), fig_coverage(rows, suffix), fig_cluster_periods(rows, suffix),
               fig_error_term(suffix), fig_gradient_check(suffix)]
    return [p for p in figures + fig_fits(rows, suffix) if p]
