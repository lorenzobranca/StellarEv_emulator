#!/usr/bin/env python
"""Plain MLP baseline for log Prot: no pseudo-time, no operator.

    (M, [Fe/H], m, c, 1/c, log10 age)  ->  log10 Prot after the launch

It is the baseline that a reader would try first. Everything
around the network is the same as for the Prot operator (train_prot_v2.py): the splits, one
curve per degeneracy class, the test curves and their ages, the launch period before 50 Myr,
the grid points left out between the launch and the first raw row, and model selection on the
validation part only. The network sees physical age directly, so it needs no age map.

    python mlp_baseline_v2.py --cpu --splits random lovo/M/0.95
    python mlp_baseline_v2.py                          # every split, waits for a free GPU (autocvd)

Each step draws 64 curves and 128 grid points; the best validation state is kept. Output per
split in models_v2_<coordinate>/baselines/: mlp_<split>.npz (idx, pred, valid: predictions at
the post-launch grid points of the test curves), mlp_<split>.json (configuration, scaler, report)
and mlp_<split>.msgpack (the weights; load_predictor() turns the last two into a function of age).
Several copies can run side by side; splits are claimed as in run_folds_v2.py.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = dict(width=256, depth=4, lr=2e-3, final_lr_frac=0.01, warmup=500, steps=30000,
                   batch_curves=64, batch_nodes=128, eval_every=500, seed=0)


def build(cfg):
    import flax.linen as nn

    class Net(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(int(cfg["depth"])):
                x = nn.silu(nn.Dense(int(cfg["width"]))(x))
            return nn.Dense(1)(x)[..., 0]

    return Net()


def load_predictor(prefix):
    """prefix.json + prefix.msgpack -> f(X (n, 5) branch inputs, log10 age (n, K)) = log10 Prot after launch (n, K)."""
    import flax.serialization
    import jax
    import jax.numpy as jnp

    with open(prefix + ".json") as fh:
        j = json.load(fh)
    sc, model = j["scaler"], build(j["cfg"])
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 6), jnp.float32))
    with open(prefix + ".msgpack", "rb") as fh:
        params = flax.serialization.from_bytes(params, fh.read())
    xm, xs = jnp.asarray(sc["x_mean"], jnp.float32), jnp.asarray(sc["x_std"], jnp.float32)

    @jax.jit
    def f(x, log_age):
        x = (jnp.asarray(x, jnp.float32) - xm) / xs
        t = (jnp.asarray(log_age, jnp.float32) - sc["t_mean"]) / sc["t_std"]
        inp = jnp.concatenate([jnp.broadcast_to(x[:, None, :], (*t.shape, 5)), t[..., None]], axis=-1)
        return model.apply(params, inp) * sc["y_std"] + sc["y_mean"]

    return f


def train_split(split, cfg, launch=None, coordinate="kde", verbose=True):
    """Train on one split. Returns (ds, test part, prediction (n, T), valid mask, info, weights)."""
    import jax
    import jax.numpy as jnp
    import optax
    import train_prot_v2 as tp

    ds, parts, _, _ = tp.load_data(split, launch, coordinate, age_map=False)
    tr = parts["train"]
    la = lambda p: np.log10(p["age"])
    xm, xs = tr["X"].mean(0), tr["X"].std(0)
    w = tr["W"]
    tm, ts = float(la(tr)[w].mean()), float(la(tr)[w].std())
    ym, ys = float(tr["Y"][w].mean()), float(tr["Y"][w].std())

    def prep(p):
        return (jnp.asarray((p["X"] - xm) / xs, jnp.float32), jnp.asarray((la(p) - tm) / ts, jnp.float32),
                jnp.asarray((p["Y"] - ym) / ys, jnp.float32), jnp.asarray(p["W"], jnp.float32))

    data, vdata = prep(tr), prep(parts["val"])
    n, t_nodes = data[2].shape
    model = build(cfg)

    def apply(p, x, t):
        """x (B, 5), t (B, K) -> (B, K)"""
        inp = jnp.concatenate([jnp.broadcast_to(x[:, None, :], (*t.shape, x.shape[-1])), t[..., None]], axis=-1)
        return model.apply(p, inp)

    key = jax.random.PRNGKey(int(cfg["seed"]))
    key, k0 = jax.random.split(key)
    params = model.init(k0, jnp.zeros((1, 6), jnp.float32))
    steps, every = int(cfg["steps"]), int(cfg["eval_every"])
    sched = optax.warmup_cosine_decay_schedule(0.0, cfg["lr"], min(int(cfg["warmup"]), max(1, steps // 10)), steps,
                                               end_value=cfg["lr"] * cfg["final_lr_frac"])
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    opt = tx.init(params)
    bc, bn = min(int(cfg["batch_curves"]), n), min(int(cfg["batch_nodes"]), t_nodes)

    def loss_fn(p, x, t, y, m):
        return jnp.sum(m * (apply(p, x, t) - y) ** 2) / jnp.maximum(jnp.sum(m), 1.0)

    def full_loss(p, d):
        x, t, y, m = d
        err = jax.lax.map(lambda a: jnp.sum(a[3] * (apply(p, a[0][None], a[1][None])[0] - a[2]) ** 2), (x, t, y, m))
        return jnp.sum(err) / jnp.sum(m)

    @jax.jit
    def run(params, opt, key):
        x, t, y, m = data

        def step(c, k):
            p, o = c
            k1, k2 = jax.random.split(k)
            i = jax.random.choice(k1, n, (bc,), replace=False)
            j = jax.random.choice(k2, t_nodes, (bn,), replace=False)
            loss, g = jax.value_and_grad(loss_fn)(p, x[i], t[i][:, j], y[i][:, j], m[i][:, j])
            upd, o = tx.update(g, o, p)
            return (optax.apply_updates(p, upd), o), loss

        (params, opt), losses = jax.lax.scan(step, (params, opt), jax.random.split(key, every))
        return params, opt, losses.mean(), full_loss(params, vdata)

    best = dict(val=np.inf, step=0, params=params)
    t0 = time.time()
    for done in range(every, steps + 1, every):
        key, k = jax.random.split(key)
        params, opt, tl, vl = run(params, opt, k)
        tl, vl = float(np.sqrt(tl)) * ys, float(np.sqrt(vl)) * ys
        if not np.isfinite(vl):
            break
        if vl < best["val"]:
            best = dict(val=vl, step=done, params=params)
        if verbose and (done % (every * 10) == 0 or done == every):
            print(f"   step {done:6d} | train rms {tl:.5f} dex | val rms {vl:.5f} dex | best {best['val']:.5f} (step {best['step']}) "
                  f"| {time.time() - t0:.0f} s", flush=True)

    test = parts["test"]
    x, t, _, _ = prep(test)
    f = jax.jit(lambda xx, tt: apply(best["params"], xx, tt))
    pred = np.concatenate([np.asarray(f(x[i:i + 64], t[i:i + 64])) for i in range(0, x.shape[0], 64)]) * ys + ym
    info = dict(val_rms_dex=best["val"], best_step=best["step"], seconds=time.time() - t0, device=str(jax.devices()[0]),
                scaler=dict(x_mean=xm.tolist(), x_std=xs.tolist(), t_mean=tm, t_std=ts, y_mean=ym, y_std=ys))
    return ds, test, pred, test["W"].copy(), info, best["params"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="*", default=None, help="splits to run (default: random and every fold)")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde", help="dataset whose grid points are used")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--steps", type=int, default=DEFAULT_CFG["steps"])
    ap.add_argument("--width", type=int, default=DEFAULT_CFG["width"])
    ap.add_argument("--depth", type=int, default=DEFAULT_CFG["depth"])
    ap.add_argument("--label", default="mlp")
    ap.add_argument("--outdir", default=None, help="output folder (default: models_v2_<coordinate>/baselines)")
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    import train_prot_v2 as tp
    tp.select_device(args.cpu)
    import dataset_v2
    from run_folds_v2 import all_splits

    cfg = dict(DEFAULT_CFG, steps=args.steps, width=args.width, depth=args.depth)
    directory = dataset_v2.DEFAULT_DIR if args.coordinate == "kde" else dataset_v2.ANCHORED_DIR
    splits = args.splits or all_splits(directory)
    if args.reverse:
        splits = splits[::-1]
    out = args.outdir or os.path.join(tp.model_root(args.coordinate), "baselines")
    claims = os.path.join(tp.model_root(args.coordinate), f".claims_{args.label}")
    os.makedirs(out, exist_ok=True)
    os.makedirs(claims, exist_ok=True)
    for split in splits:
        tag = tp.split_tag(split)
        try:
            os.mkdir(os.path.join(claims, tag))
        except FileExistsError:
            continue
        ds, test, pred, valid, info, weights = train_split(split, cfg, args.launch, args.coordinate, verbose=len(splits) == 1)
        rep = tp.error_report(ds, test, pred, valid)
        np.savez_compressed(os.path.join(out, f"mlp_{tag}.npz"), idx=test["idx"], pred=pred.astype(np.float32), valid=valid)
        import flax.serialization
        with open(os.path.join(out, f"mlp_{tag}.msgpack"), "wb") as f:
            f.write(flax.serialization.to_bytes(weights))
        with open(os.path.join(out, f"mlp_{tag}.json"), "w") as f:
            json.dump(dict(split=split, cfg=cfg, inputs=["M", "FeH", "m", "c", "1/c", "log10 age"], report=rep, **info), f, indent=1)
        with open(os.path.join(claims, tag, "done"), "w") as f:
            f.write(info["device"] + "\n")
        r = rep["ge_0p1Gyr_regular"] if rep["ge_0p1Gyr_regular"].get("n") else rep["ge_0p1Gyr"]
        print(f"[mlp] {split:14s} val rms {info['val_rms_dex']:.5f} (step {info['best_step']}) | ages >= 0.1 Gyr, log Prot "
              f"q50 {r['q50']:.4f} q90 {r['q90']:.4f} | {info['seconds']:.0f} s on {info['device']}", flush=True)


if __name__ == "__main__":
    main()
