#!/usr/bin/env python
"""Tables and figures from the saved runs of mock_inference_v2.py (inference_v2/runs/*.npz).

    python mock_report_v2.py                # inference_v2/report.txt, report.json and the figures
    python mock_report_v2.py --tag pilot    # the runs saved with --tag pilot instead of the untagged ones

Nothing is sampled here and no GPU is used.

How the numbers are defined. A cluster is one set of true wind parameters, age and metallicity; it is
fitted once per noise realisation. For a parameter p of one fit, z = (posterior mean - truth) /
posterior standard deviation. The emulator error is the same in every realisation of a cluster, so
the realisations of one cluster share their offset, and the tables pool many clusters:

    offset        median over clusters of |posterior median - truth|, averaged over realisations first
    width         median posterior standard deviation
    in 68 / 95    share of all fits whose central 68% / 95% interval contains the truth
    |z| > 2       share of clusters whose mean z lies beyond 2
    n.c.          share of fits that did not converge: r_hat above 1.05 for a free parameter. With an emulator
                  that is wrong by more than the noise the likelihood can have two separate modes, and chains
                  started at random then stay in different ones. These fits are counted here and left out of
                  the other columns; a cluster without any converged fit is left out altogether.
"""

import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inference_v2")
TESTS = ("held-out b", "held-out m", "grid values")
ERRORS = ("none", "val", "heldout", "heldout-cov")
ERROR_NAMES = {"none": "no error term", "val": "validation residuals", "heldout": "held-out residuals", "heldout-cov": "held-out, correlated"}
R_HAT_MAX = 1.05


def test_of(split):
    return "held-out b" if split.startswith("lovo/b/") else "held-out m" if split.startswith("lovo/m/") else "grid values"


def load_runs(tag=None):
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, "runs", "*.npz"))):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            cfg = meta["cfg"]
            if (cfg.get("tag") or None) != tag:
                continue
            row = dict(path=path, name=os.path.basename(path)[:-4], cfg=cfg, meta=meta, test=test_of(cfg["model_split"]),
                       fit=cfg["fit"], free_a=bool(cfg.get("free_a", True)), predictor=cfg["predictor"], error=cfg["error"],
                       cluster=(cfg["model_split"], cfg["a"], cfg["b"], cfg["m"], cfg["feh"], cfg["age"]),
                       model_error=np.abs(np.array(meta["model_error_at_truth_dex"])), par={},
                       divergences=z["_sampler__divergences"], steps=z["_sampler__steps"])
            for p, cov in meta["coverage"].items():
                t, q = cov["truth"], z[f"{p}__q"]
                row["par"][p] = dict(truth=t, z=(z[f"{p}__mean"] - t) / z[f"{p}__sd"], offset=q[:, 2] - t, sd=z[f"{p}__sd"], mean=z[f"{p}__mean"], q=q,
                                     in68=(q[:, 1] <= t) & (t <= q[:, 3]), in95=(q[:, 0] <= t) & (t <= q[:, 4]),
                                     r_hat=z[f"{p}__r_hat"], n_eff=z[f"{p}__n_eff"])
            row["conv"] = np.max([v["r_hat"] for v in row["par"].values()], axis=0) <= R_HAT_MAX
            rows.append(row)
    return rows


def pick(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def recovery(rows, p, relative):
    """Pooled recovery of parameter p over the runs in `rows`, converged fits only (see the module docstring)."""
    rows = [r for r in rows if p in r["par"]]
    if not rows:
        return None
    not_converged = float(1.0 - np.mean(np.concatenate([r["conv"] for r in rows])))
    used = [r for r in rows if r["conv"].any()]
    if not used:
        return dict(clusters=len(rows), clusters_used=0, not_converged=not_converged)
    scale = lambda r: 100.0 / r["par"][p]["truth"] if relative else 1.0
    get = lambda r, k: r["par"][p][k][r["conv"]]
    offsets = [abs(np.mean(get(r, "offset"))) * scale(r) for r in used]
    return dict(clusters=len(rows), clusters_used=len(used), fits=int(sum(r["conv"].sum() for r in used)), not_converged=not_converged,
                offset=float(np.median(offsets)), offset_q90=float(np.quantile(offsets, 0.9)),
                width=float(np.median(np.concatenate([get(r, "sd") * scale(r) for r in used]))),
                in68=float(np.mean(np.concatenate([get(r, "in68") for r in used]))),
                in95=float(np.mean(np.concatenate([get(r, "in95") for r in used]))),
                z_beyond_2=float(np.mean([abs(np.mean(get(r, "z"))) > 2.0 for r in used])),
                z_rms=float(np.sqrt(np.mean(np.concatenate([get(r, "z") for r in used]) ** 2))))


def model_error(rows):
    e = np.concatenate([r["model_error"] for r in rows])
    return dict(median=float(np.median(e)), q90=float(np.quantile(e, 0.9)), max=float(e.max()))


def sampler(rows):
    pars = sorted({p for r in rows for p in r["par"] if p != "c"})
    r_hat = np.concatenate([np.max([r["par"][p]["r_hat"] for p in r["par"]], axis=0) for r in rows])
    n_eff = np.concatenate([np.min([r["par"][p]["n_eff"] for p in r["par"]], axis=0) for r in rows])
    cfg = rows[0]["cfg"]
    sec = [r["meta"]["sampler_seconds"] for r in rows if "sampler_seconds" in r["meta"] and not r["meta"].get("sampler_compiled_in_this_run")]
    return dict(clusters=len(rows), fits=int(len(r_hat)), free=pars, draws=int(cfg["chains"]) * int(cfg["samples"]),
                r_hat_median=float(np.median(r_hat)), r_hat_max=float(np.max(r_hat)), r_hat_above_1p05=float(np.mean(r_hat > 1.05)),
                n_eff_median=float(np.median(n_eff)), n_eff_q10=float(np.quantile(n_eff, 0.1)),
                fits_with_divergences=float(np.mean(np.concatenate([r["divergences"] for r in rows]) > 0)),
                divergent_draws=float(np.mean(np.concatenate([r["divergences"] for r in rows])) / (int(cfg["chains"]) * int(cfg["samples"]))),
                gradients_per_draw=float(np.mean(np.concatenate([r["steps"] for r in rows]))),
                seconds_per_cluster=float(np.median(sec)) if sec else None, realisations=int(cfg["realisations"]),
                device=rows[0]["meta"].get("device"))


def line_recovery(label, rows):
    c, m, e = recovery(rows, "c", True), recovery(rows, "m", False), model_error(rows)
    head = f"{label:44s} {c['clusters']:4d}  {100 * c['not_converged']:4.0f}   {e['median']:.4f} / {e['q90']:.4f}   "
    if not c["clusters_used"]:
        return head + "no converged fit"
    return (head + f"{c['offset']:5.2f}  {c['width']:5.2f}  {100 * c['in68']:3.0f} / {100 * c['in95']:3.0f}   {100 * c['z_beyond_2']:3.0f}     "
            f"{m['offset']:.4f}  {m['width']:.4f}  {100 * m['in68']:3.0f} / {100 * m['in95']:3.0f}   {100 * m['z_beyond_2']:3.0f}")


HEAD = (f"{'':44s} {'':4s}  {'':4s}   {'model error':15s}   {'c':^31s}     {'m':^33s}\n"
        f"{'':44s} {'n':>4s}  {'n.c.':>4s}   {'median / 90th':15s}   {'offset':>5s}  {'width':>5s}  {'in 68/95':>9s}  {'|z|>2':>5s}     "
        f"{'offset':>6s}  {'width':>6s}  {'in 68/95':>9s}  {'|z|>2':>5s}\n"
        f"{'':44s} {'':4s}  {'%':>4s}   {'dex':15s}   {'%':>5s}  {'%':>5s}  {'%':>9s}  {'%':>5s}     {'':>6s}  {'':>6s}  {'%':>9s}  {'%':>5s}")


def build_report(rows):
    lines, res = [], {}
    say = lines.append
    wind = pick(rows, fit="wind")
    known = pick(wind, free_a=False)

    say("Mock inference with NUTS: recovery of the wind parameters from the rotation periods of a mock cluster")
    say("15 stars of 0.40 to 1.10 Msun, one age and metallicity, Rotevol periods with 5% Gaussian noise; masses, [Fe/H] and age known.")
    say("offset: median over clusters of |posterior median - truth| (c in % of the truth). width: median posterior s.d.")
    say("in 68/95: share of fits whose 68% / 95% interval contains the truth. |z|>2: share of clusters more than 2 s.d. off on average.")
    say("model error: |model - Rotevol| in log Prot of the cluster stars at the true parameters.")
    say(f"n.c.: share of fits that did not converge (r_hat > {R_HAT_MAX}); they are left out of the other columns.")

    say("")
    say("1. b and m free, a known")
    say(HEAD)
    res["recovery"] = {}
    for test in TESTS:
        for predictor in ("emulator", "interpolation"):
            for error in ERRORS:
                sel = pick(known, test=test, predictor=predictor, error=error)
                if not sel:
                    continue
                label = f"{test}, {predictor}, {ERROR_NAMES[error]}"
                say(line_recovery(label, sel))
                res["recovery"][label] = dict(c=recovery(sel, "c", True), m=recovery(sel, "m", False), b=recovery(sel, "b", False),
                                              model_error=model_error(sel))

    say("")
    say("2. The same by held-out value and by age (emulator)")
    say(HEAD)
    res["by_value"] = {}
    for test, dim in (("held-out b", "b"), ("held-out m", "m")):
        for value in sorted({r["cfg"][dim] for r in pick(known, test=test)}):
            for error in ERRORS:
                sel = [r for r in pick(known, test=test, predictor="emulator", error=error) if r["cfg"][dim] == value]
                if sel:
                    label = f"{dim} = {value:g} held out, {ERROR_NAMES[error]}"
                    say(line_recovery(label, sel))
                    res["by_value"][label] = dict(c=recovery(sel, "c", True), m=recovery(sel, "m", False), model_error=model_error(sel))
    for test in TESTS:
        for age in sorted({r["cfg"]["age"] for r in pick(known, test=test)}):
            for error in ERRORS:
                sel = [r for r in pick(known, test=test, predictor="emulator", error=error) if r["cfg"]["age"] == age]
                if sel:
                    label = f"{test}, {age:g} Gyr, {ERROR_NAMES[error]}"
                    say(line_recovery(label, sel))
                    res["by_value"][label] = dict(c=recovery(sel, "c", True), m=recovery(sel, "m", False), model_error=model_error(sel))

    free = pick(wind, free_a=True)
    if free:
        say("")
        say("3. a free as well (a, b, m), against a known, on the same clusters")
        say("   s.d. of a: posterior standard deviation of a; its uniform prior on [1, 2] has 0.289. mean of a: posterior mean (the truth is 1 or 2).")
        say(f"{'':44s} {'n':>4s}  {'n.c.':>4s}   {'c: offset %':>11s}  {'width %':>7s}  {'in 68/95 %':>10s}   {'s.d. of a':>9s}  {'mean of a, truth 1 | 2':>22s}")
        res["free_a"] = {}
        for test in TESTS:
            for error in ERRORS:
                sel = pick(free, test=test, predictor="emulator", error=error)
                if not sel:
                    continue
                clusters = {r["cluster"] for r in sel}
                twin = [r for r in pick(known, test=test, predictor="emulator", error=error) if r["cluster"] in clusters]
                for name, group in (("a free", sel), ("a known", twin)):
                    if not group:
                        continue
                    c = recovery(group, "c", True)
                    label = f"{test}, {ERROR_NAMES[error]}, {name}"
                    if not c["clusters_used"]:
                        say(f"{label:44s} {c['clusters']:4d}   no converged fit")
                        continue
                    extra = ""
                    entry = dict(c=c)
                    if name == "a free":
                        sd_a = float(np.median(np.concatenate([r["par"]["a"]["sd"][r["conv"]] for r in group])))
                        mean_a = {t: float(np.mean(np.concatenate([r["par"]["a"]["mean"][r["conv"]] for r in group if r["cfg"]["a"] == t])))
                                  for t in (1.0, 2.0) if any(r["cfg"]["a"] == t for r in group)}
                        extra = f"   {sd_a:9.3f}  " + " | ".join(f"{v:.2f}" for v in mean_a.values()).rjust(22)
                        entry.update(sd_a=sd_a, mean_a=mean_a)
                    say(f"{label:44s} {c['clusters']:4d}  {100 * c['not_converged']:4.0f}   {c['offset']:11.2f}  {c['width']:7.2f}  {100 * c['in68']:4.0f} / {100 * c['in95']:3.0f}{extra}")
                    res["free_a"][label] = entry

    joint = pick(rows, fit="joint")
    if joint:
        say("")
        say("4. Masses and age free as well (each star has Teff and Prot; Gaussian prior on log age)")
        say(HEAD)
        res["joint"] = {}
        for free_a in (False, True):
            for test in TESTS:
                for error in ERRORS:
                    sel = pick(joint, test=test, error=error, free_a=free_a)
                    if not sel:
                        continue
                    label = f"{test}, {ERROR_NAMES[error]}{', a free' if free_a else ''}"
                    say(line_recovery(label, sel))
                    age = recovery(sel, "log_age", False)
                    masses = [r["meta"]["masses"] for r in sel if r["meta"].get("masses")]
                    say(f"{'':44s}       log age: offset {age['offset']:.4f} dex, width {age['width']:.4f} dex, in 68/95: {100 * age['in68']:.0f} / {100 * age['in95']:.0f} %"
                        + (f";  masses: width {np.median([s['sd'] for s in masses]):.4f} Msun, in 68/95: "
                           f"{100 * np.mean([s['cover68'] for s in masses]):.0f} / {100 * np.mean([s['cover95'] for s in masses]):.0f} %" if masses else ""))
                    res["joint"][label] = dict(c=recovery(sel, "c", True), m=recovery(sel, "m", False), log_age=age, masses=masses)

    say("")
    say("5. The sampler (NUTS, dense mass matrix; r_hat and effective sample size are the worst of the free parameters of a fit)")
    say(f"{'':40s} {'fits':>5s}  {'draws':>5s}  {'r_hat median / max':>18s}  {'>1.05':>6s}  {'n_eff median / 10th pct':>23s}  {'divergent draws':>15s}  "
        f"{'gradients per draw':>18s}  {'s per cluster':>13s}")
    res["sampler"] = {}
    for fit in ("wind", "joint"):
        for free_a in (False, True):
            for predictor in ("emulator", "interpolation"):
                sel = pick(rows, fit=fit, free_a=free_a, predictor=predictor)
                if not sel:
                    continue
                s = sampler(sel)
                label = f"{'periods only' if fit == 'wind' else 'masses and age free'}, {'a free' if free_a else 'a known'}, {predictor}"
                sec = "-" if s["seconds_per_cluster"] is None else f"{s['seconds_per_cluster']:.0f} ({s['realisations']} fits)"
                say(f"{label:40s} {s['fits']:5d}  {s['draws']:5d}  {s['r_hat_median']:8.3f} / {s['r_hat_max']:7.3f}  {100 * s['r_hat_above_1p05']:5.1f}%  "
                    f"{s['n_eff_median']:10.0f} / {s['n_eff_q10']:10.0f}  {100 * s['divergent_draws']:14.2f}%  {s['gradients_per_draw']:18.1f}  {sec:>13s}")
                res["sampler"][label] = s
    return lines, res


def run(tag=None, figures=True):
    rows = load_runs(tag)
    if not rows:
        raise SystemExit("no saved runs in inference_v2/runs" + (f" with tag {tag}" if tag else ""))
    lines, res = build_report(rows)
    print("\n".join(lines))
    suffix = f"_{tag}" if tag else ""
    with open(os.path.join(OUT, f"report{suffix}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, f"report{suffix}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nwritten: inference_v2/report{suffix}.txt and .json ({len(rows)} runs)")
    if figures:
        import mock_figures_v2
        for path in mock_figures_v2.make_all(rows, suffix):
            print("figure:", os.path.relpath(path, HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default=None, help="report the runs saved with this tag (default: the untagged runs)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    run(args.tag, not args.no_figures)


if __name__ == "__main__":
    main()
