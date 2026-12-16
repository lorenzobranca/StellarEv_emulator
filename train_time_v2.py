#!/usr/bin/env python
"""One monotone time model for the data-driven (KDE) pseudo-time: pseudo-time -> age.

It fuses the two time models of the first submission (the log-time model and the time-increment
model) into one: the network predicts positive increments of log age
and accumulates them.

    rate(u; M, [Fe/H]) = softplus( branch(M, [Fe/H]) . trunk(u) + mean(u) )        > 0
    log10 age(u)       = log10 t_start + SPAN * integral_0^u rate du'              (trapezoid on the grid)

Consequences:
  * age is strictly increasing in pseudo-time by construction: no sorting at inference;
  * one model for all ages: no age thresholds to switch between two models;
  * the loss is in log age, so young and old ages count alike;
  * the first age is exact (all tracks start at the same age).

Inputs are (M, [Fe/H]) only. The age grid of a track does not depend on the wind parameters,
so the dataset holds 69 distinct curves (structure.npz: log_age), not 4140.

    python train_time_v2.py fit  --cpu                       # fit all 69 curves and save the model
    python train_time_v2.py fit  --cpu --split lovo/M/0.95   # the model a fold may use (held-out curves left out)
    python train_time_v2.py lomo --cpu                       # leave-one-mass-out and leave-one-[Fe/H]-out, against interpolation

The network and the inference-time map (age -> pseudo-time) live in agemap_v2.py.

The honest test is `lomo`: a random split of rotation tracks would show every (M, [Fe/H]) in
training. Works on either dataset (--dir); on the closed-form one the map is a formula and this
model is not needed, which makes it a useful sanity check.

GPU policy: without --cpu the script waits for a completely free GPU (autocvd default mode).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGE_BINS = [(0.0, 1e-3, "< 1 Myr"), (1e-3, 0.05, "1-50 Myr"), (0.05, 1.0, "50 Myr-1 Gyr"), (1.0, 20.0, "> 1 Gyr")]
LOMO_STEPS = 8000        # per fold in `lomo` (22 fits); `fit` uses the default of agemap_v2 (30000)


def fit(cfg, x, la, u, verbose=False):
    """Fit the model to curves la (n, N) [log10 age] with inputs x (n, 2). Returns a predict(x) function."""
    import jax
    import jax.numpy as jnp
    import optax

    xm, xs = x.mean(0), x.std(0) + 1e-12
    la0, span = float(la[:, 0].mean()), float((la[:, -1] - la[:, 0]).mean())
    from agemap_v2 import build_time_network

    model = build_time_network(cfg)
    uj = jnp.asarray(u, jnp.float32)
    xj, yj = jnp.asarray((x - xm) / xs, jnp.float32), jnp.asarray((la - la0) / span, jnp.float32)
    params = model.init(jax.random.PRNGKey(cfg["seed"]), xj[:1], uj)
    warmup = min(200, max(1, cfg["steps"] // 10))
    sched = optax.warmup_cosine_decay_schedule(0.0, cfg["lr"], warmup, cfg["steps"], end_value=cfg["lr"] * 0.01)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    opt = tx.init(params)

    # the dataset grid is uniform in pseudo-time; the running-sum form of the integral is then used
    uniform = bool(np.allclose(np.diff(u), 1.0 / (len(u) - 1), rtol=0, atol=1e-12) and u[0] == 0.0)
    method = "on_uniform_grid" if uniform else None

    def loss_fn(p, xb, yb):
        return jnp.mean((model.apply(p, xb, uj, method=method) - yb) ** 2)

    chunk = 1000

    @jax.jit
    def run(params, opt, xb, yb):
        def step(c, _):
            p, o = c
            loss, g = jax.value_and_grad(loss_fn)(p, xb, yb)
            upd, o = tx.update(g, o, p)
            return (optax.apply_updates(p, upd), o), loss
        (params, opt), losses = jax.lax.scan(step, (params, opt), None, length=chunk)
        return params, opt, losses[-1]

    t0 = time.time()
    for done in range(0, cfg["steps"], chunk):
        params, opt, loss = run(params, opt, xj, yj)
        if verbose:
            print(f"   step {done + chunk:5d} | rms {float(np.sqrt(loss)) * span:.5f} dex | {time.time() - t0:.0f} s", flush=True)

    apply = jax.jit(lambda p, xq: model.apply(p, xq, uj, method=method))

    def predict(xq):
        return np.asarray(apply(params, jnp.asarray((np.atleast_2d(xq) - xm) / xs, jnp.float32)), np.float64) * span + la0

    return predict, dict(params=params, x_mean=xm.tolist(), x_std=xs.tolist(), la0=la0, span=span, model=model)


def report(err, la_true, title):
    age = 10.0 ** la_true
    print(title)
    out = {}
    for lo, hi, label in AGE_BINS + [(0.0, 20.0, "all ages")]:
        e = err[(age >= lo) & (age < hi)]
        if len(e):
            out[label] = dict(q50=float(np.quantile(e, .5)), q90=float(np.quantile(e, .9)), max=float(e.max()))
            print(f"   {label:14s} q50 {out[label]['q50']:.4f}  q90 {out[label]['q90']:.4f}  max {out[label]['max']:.3f}")
    return out


def fit_and_save(ds, split="random", steps=None, verbose=True, if_busy="wait"):
    """Fit the time model on the curves `split` may use and save it. Returns the directory.

    Safe when several processes ask for the same model: the first one takes a lock folder and the model
    appears in one move when it is complete; the others wait for it (if_busy="wait") or return at once
    (if_busy="skip"). A model that already exists is not fitted again."""
    from agemap_v2 import DEFAULT_TIME_CFG, fold_struct_ids, save_time_model, time_model_dir

    out_dir = time_model_dir(ds, split)
    done = lambda: os.path.isfile(os.path.join(out_dir, "params.msgpack"))
    lock = out_dir + ".lock"
    if done():
        return out_dir
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    try:
        os.mkdir(lock)
    except FileExistsError:
        if if_busy == "skip":
            return out_dir
        t0 = time.time()
        while not done() and os.path.isdir(lock) and time.time() - t0 < 3600:
            time.sleep(5)
        if done():
            return out_dir
        os.makedirs(lock, exist_ok=True)          # the other process gave up: take over
    try:
        s, u = ds["structure"], ds["u"]
        ids = fold_struct_ids(ds, split)
        x, la = s["params"][ids], s["log_age"][ids]
        cfg = dict(DEFAULT_TIME_CFG, steps=int(steps or DEFAULT_TIME_CFG["steps"]))
        print(f"[time model] split {split}: fitting {len(ids)} of {len(s['t_end'])} curves, {la.shape[1]} nodes, {cfg['steps']} steps", flush=True)
        predict, state = fit(cfg, x, la, u, verbose=verbose)
        pred = predict(x)
        rep = report(np.abs(pred - la), la, "\nFit on the curves used in training; |log10 age predicted - true| at fixed pseudo-time, dex:")
        print(f"   monotone: smallest predicted step between nodes {np.diff(pred, axis=1).min():.2e} dex (true {np.diff(la, axis=1).min():.2e})")
        print(f"   end age: worst error {np.abs(pred[:, -1] - la[:, -1]).max():.4f} dex")
        extra = dict(dataset=os.path.basename(ds["directory"]), split=split, n_curves=int(len(ids)), n_nodes=int(la.shape[1]), fit_report=rep)
        held = np.setdiff1d(np.arange(len(s["t_end"])), ids)
        if len(held):
            e = np.abs(predict(s["params"][held]) - s["log_age"][held])
            extra["held_out_report"] = report(e, s["log_age"][held], f"Held-out curves ({len(held)}), network alone:")
        tmp = out_dir + f".tmp{os.getpid()}"
        save_time_model(tmp, state["params"], cfg, {k: state[k] for k in ("x_mean", "x_std", "la0", "span")}, extra)
        if done():
            import shutil
            shutil.rmtree(tmp)
        else:
            os.rename(tmp, out_dir)
        print(f"[time model] saved {out_dir}", flush=True)
    finally:
        if os.path.isdir(lock):
            os.rmdir(lock)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["fit", "lomo"])
    ap.add_argument("--dir", default=None, help="dataset directory (default: the KDE dataset, preprocessing_v2)")
    ap.add_argument("--split", default="random", help="fit: split whose curves may be used (default: all curves)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--skip-if-busy", action="store_true", help="fit: return at once if another process is fitting this model")
    ap.add_argument("--steps", type=int, default=None, help=f"default: 30000 for fit, {LOMO_STEPS} per fold for lomo")
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    from train_prot_v2 import select_device
    select_device(args.cpu)
    import dataset_v2
    from agemap_v2 import DEFAULT_TIME_CFG
    from scipy.interpolate import PchipInterpolator

    ds = dataset_v2.load(args.dir or dataset_v2.DEFAULT_DIR)
    s, u = ds["structure"], ds["u"]
    x, la = s["params"], s["log_age"]
    print(f"Dataset {os.path.basename(ds['directory'])} (coordinate '{ds['coordinate']}'): {len(x)} curves, {la.shape[1]} nodes. "
          "Errors are |log10 age predicted - true| at fixed pseudo-time, in dex.")

    if args.mode == "fit":
        fit_and_save(ds, args.split, args.steps, if_busy="skip" if args.skip_if_busy else "wait")
        return

    cfg = dict(DEFAULT_TIME_CFG, steps=args.steps or LOMO_STEPS)
    out_dir = os.path.join(HERE, f"models_v2_{ds['coordinate']}", "time_model")
    os.makedirs(out_dir, exist_ok=True)
    masses, fehs = np.unique(x[:, 0]), np.unique(x[:, 1])
    res = {"time model": [], "linear in mass": [], "PCHIP in mass": []}
    truth = []
    rows = []
    for m in masses[1:-1]:
        held = np.isclose(x[:, 0], m)
        predict, _ = fit(cfg, x[~held], la[~held], u)
        e_net = np.abs(predict(x[held]) - la[held])
        e_lin, e_pch = np.zeros_like(e_net), np.zeros_like(e_net)
        for k, f in enumerate(x[held][:, 1]):
            col = ~held & np.isclose(x[:, 1], f)
            order = np.argsort(x[col, 0])
            mm, ll = x[col, 0][order], la[col][order]
            i = np.searchsorted(mm, m) - 1
            w = (m - mm[i]) / (mm[i + 1] - mm[i])
            e_lin[k] = np.abs((1 - w) * ll[i] + w * ll[i + 1] - la[held][k])
            e_pch[k] = np.abs(PchipInterpolator(mm, ll, axis=0)(m) - la[held][k])
        for name, e in (("time model", e_net), ("linear in mass", e_lin), ("PCHIP in mass", e_pch)):
            res[name].append(e)
        truth.append(la[held])
        rows.append((m, np.quantile(e_net, .9), e_net.max(), np.quantile(e_lin, .9), e_lin.max(), np.quantile(e_pch, .9), e_pch.max()))
        print(f"   held-out M={m:.2f}: time model q90 {rows[-1][1]:.4f} max {rows[-1][2]:.3f} | linear q90 {rows[-1][3]:.4f} max {rows[-1][4]:.3f} "
              f"| PCHIP q90 {rows[-1][5]:.4f} max {rows[-1][6]:.3f}", flush=True)
    truth = np.concatenate(truth)
    summary = {name: report(np.concatenate(e), truth, f"\nLeave-one-mass-out, {name}:") for name, e in res.items()}

    for f in fehs[1:-1]:
        held = np.isclose(x[:, 1], f)
        predict, _ = fit(cfg, x[~held], la[~held], u)
        e_net = np.abs(predict(x[held]) - la[held])
        lo, hi = fehs[fehs < f].max(), fehs[fehs > f].min()
        w = (f - lo) / (hi - lo)
        e_lin = np.zeros_like(e_net)
        for k, m in enumerate(x[held][:, 0]):
            a = la[np.isclose(x[:, 0], m) & np.isclose(x[:, 1], lo)][0]
            b = la[np.isclose(x[:, 0], m) & np.isclose(x[:, 1], hi)][0]
            e_lin[k] = np.abs((1 - w) * a + w * b - la[held][k])
        summary[f"feh_{f:g} time model"] = report(e_net, la[held], f"\nLeave-one-[Fe/H]-out ({f:g}), time model:")
        summary[f"feh_{f:g} linear"] = report(e_lin, la[held], f"Leave-one-[Fe/H]-out ({f:g}), linear in [Fe/H]:")
    with open(os.path.join(out_dir, "lomo_report.json"), "w") as fj:
        json.dump(dict(cfg=cfg, per_mass=[dict(zip(("M", "net_q90", "net_max", "lin_q90", "lin_max", "pchip_q90", "pchip_max"), map(float, r))) for r in rows],
                       summary=summary), fj, indent=1)
    print(f"\nsaved {os.path.join(out_dir, 'lomo_report.json')}")


if __name__ == "__main__":
    main()
