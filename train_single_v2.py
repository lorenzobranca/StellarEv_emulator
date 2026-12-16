#!/usr/bin/env python
"""Train one network for all seven outputs on a v2 dataset (KDE pseudo-time).

    python train_single_v2.py train --cpu                                # design of the first submission (default)
    python train_single_v2.py train --coord launch --trunk mlp --cpu     # comparison: launch-aligned pseudo-time
    python train_single_v2.py folds --config models_v2_kde/config_single.json --cpu   # every split, one configuration
    python train_single_v2.py eval                                       # one model against the raw Rotevol rows

This is the layout of the first submission: a time model turns an age into a pseudo-time, and one
output model (arch_single_don.SingleDeepONet) returns

    log Teff, log Prot, log Bcor, log Patm, log tau_cz, log Mdot, log L

from the star parameters (M, [Fe/H], a, b, m) and the pseudo-time. No structure tables and no
closed-form wind relations are used. The time model is the fused one of the split (agemap_v2).

--coord u       the trunk sees the pseudo-time u, as in the first submission (official, decided 2026-12-15;
                with --trunk table the trunk is a learned table over the grid, as there)
--coord launch  the trunk sees w: u rescaled piecewise so that the 50 Myr launch of the rotational
                evolution sits at w = 1 for every star (0 at the start of the track, 2 at its end).
                The pseudo-time of the launch is read from the time model, as the emulator does at
                inference; each training curve is read off its grid at a common set of w values
                (linear between nodes), so that all curves share one trunk evaluation.

The branch also gets c = 4mb + a - 2ma and 1/c, which are functions of its inputs.

--augment-a P   (default 0.5; 0 switches it off) the grid has only two values of a (1 and 2), and a network cannot learn from two
                values how its outputs change in between. With this option a training track is
                replaced, with probability P each time it is drawn, by the same star at a random a
                in [1, 2] and the b that keeps c unchanged. That track is known exactly without a
                new Rotevol run: Prot and the four structure outputs do not change (Prot depends on
                a and b only through c), and Bcor and Mdot follow from the wind relations of
                wind_relations_v2.py, in which b and a enter linearly. Validation and test tracks
                are grid tracks, as before.

As in train_prot_v2.py, nodes between the launch and the first raw row after it are left out of
the loss for Prot, Bcor and Mdot (the raw table holds no information there), the best epoch is
chosen on the validation part, and the test part is not read during training.

GPU policy: without --cpu the script calls autocvd in its default mode, which waits until a GPU is
completely free. With --cpu it never touches a GPU.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHANNELS = ["logTeff", "logProt", "logBcor", "logPatm", "logtau_cz", "logMdot", "logL"]
ROT = np.array([0, 1, 1, 0, 0, 1, 0], np.float32)       # channels that depend on the rotation
N_PRE, N_POST = 2401, 1201                              # common w values before / after the launch

DEFAULT_MODEL = dict(latent_dim=256, branch_width=512, branch_depth=4, trunk_width=128, trunk_depth=5, activation="gelu")
DEFAULT_TRAIN = dict(lr=1e-3, batch_size=64, num_epochs=1500, weight_decay=1e-6, warmup_epochs=20,
                     final_lr_frac=0.01, eval_every=10, seed=0, augment_a=0.5)


def model_dir(split, launch, coord, trunk, tag=None):
    name = f"single_don_{launch}_{split.replace('/', '_')}_{coord}_{trunk}" + (f"_{tag}" if tag else "")
    return os.path.join(HERE, "models_v2_kde", name)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def branch_inputs(tr, idx):
    c = tr["c"][idx]
    return np.column_stack([tr["M"][idx], tr["FeH"][idx], tr["a"][idx], tr["b"][idx], tr["m"][idx], c, 1.0 / c])


def w_from_u(u, ul):
    return np.where(u <= ul, u / ul, 1.0 + (u - ul) / (1.0 - ul))


def u_from_w(w, ul):
    return np.where(w <= 1.0, w * ul, ul + (w - 1.0) * (1.0 - ul))


def load_data(split, launch, coord):
    """Returns (ds, parts, scaler, ctx).

    parts[name], name in train / val / test:
        X (n, 7)        branch inputs
        Y (n, T, 7)     the seven outputs at the common coordinates ctx["q"]
        sid (n,)        structure track of each row
    ctx: q (T,), mask (S, T) = where Prot, Bcor and Mdot enter the loss, agemap, grid description
    """
    import dataset_v2
    from agemap_v2 import fold_age_map, fold_struct_ids
    from structure_v2 import StructureTables

    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR, launch, mmap=False)
    sp = dataset_v2.get_split(dataset_v2.load_splits(ds["directory"]), split)
    tr, s = ds["tracks"], ds["structure"]
    t_launch = ds["t_launch"]
    tab = StructureTables.from_dataset(ds, fold_struct_ids(ds, split))
    agemap = fold_age_map(ds, tab, split)
    u, n = np.asarray(ds["u"], np.float64), len(ds["u"])
    S = len(s["t_end"])
    if coord == "u":
        q = u.copy()
        uq = np.tile(u, (S, 1))
        grid = dict(n_table=n, q_max=1.0)
    else:
        # pseudo-time of the launch of every structure track, as the time model of the split gives it
        ul = np.array([agemap.locate_numpy(M, f, t_launch)[1] for M, f in s["params"]])
        q = np.concatenate([np.linspace(0.0, 1.0, N_PRE)[:-1], 1.0 + np.linspace(0.0, 1.0, N_POST)])
        uq = u_from_w(q[None, :], ul[:, None])
        grid = dict(n_table=len(q), q_max=2.0, n_pre=N_PRE, n_post=N_POST)
        if not np.allclose(np.diff(q), q[1] - q[0]):                # the table trunk needs a uniform grid
            grid["n_table"] = 0
    pos = uq * (n - 1)
    kk = np.clip(np.floor(pos).astype(int), 0, n - 2)               # (S, T)
    ff = pos - kk

    def read(arr, sid):
        """arr (k, n_grid, C) on the pseudo-time grid -> (k, T, C) at the common coordinates."""
        i, f = kk[sid][:, :, None], ff[sid][:, :, None]
        return (1.0 - f) * np.take_along_axis(arr, i, 1) + f * np.take_along_axis(arr, i + 1, 1)

    all_s = np.arange(S)
    ys = read(np.asarray(s["y"], np.float64), all_s)                 # (S, T, 4) Teff, L, Patm, tau_cz
    age = 10.0 ** read(np.asarray(s["log_age"], np.float64)[:, :, None], all_s)[:, :, 0]
    mask = (age <= t_launch) | ((age - t_launch) >= s["first_raw_tau"][:, None])
    rot = np.asarray(ds["rot"], np.float64)

    parts = {}
    for name in ("train", "val", "test"):
        idx = np.asarray(sp[name])
        sid = tr["struct_id"][idx]
        r = np.concatenate([read(rot[idx[i:i + 256]], sid[i:i + 256]) for i in range(0, len(idx), 256)])
        y = ys[sid]
        Y = np.stack([y[..., 0], r[..., 0], r[..., 1], y[..., 2], y[..., 3], r[..., 2], y[..., 1]], axis=-1)
        parts[name] = dict(idx=idx, sid=sid, X=branch_inputs(tr, idx), Y=Y.astype(np.float32))
    xtr, ytr, mtr = parts["train"]["X"], parts["train"]["Y"], mask[parts["train"]["sid"]]
    w = 1.0 + ROT * (mtr[..., None] - 1.0)                           # (n, T, 7)
    y_mean = (w * ytr).sum((0, 1)) / w.sum((0, 1))
    y_std = np.sqrt((w * (ytr - y_mean) ** 2).sum((0, 1)) / w.sum((0, 1)))
    scaler = dict(x_mean=xtr.mean(0).tolist(), x_std=xtr.std(0).tolist(), y_mean=y_mean.tolist(), y_std=y_std.tolist())
    return ds, parts, scaler, dict(q=q, mask=mask, agemap=agemap, grid=grid)


# --------------------------------------------------------------------------
# model and training
# --------------------------------------------------------------------------
def build_model(cfg):
    import flax.linen as nn
    from arch_single_don import SingleDeepONet

    act = dict(silu=nn.silu, gelu=nn.gelu, tanh=nn.tanh)[cfg["activation"]]
    return SingleDeepONet(latent_dim=int(cfg["latent_dim"]),
                          branch_layers=(int(cfg["branch_width"]),) * int(cfg["branch_depth"]),
                          trunk_layers=(int(cfg["trunk_width"]),) * int(cfg["trunk_depth"]),
                          activation=act, n_out=len(CHANNELS), trunk=cfg["trunk"], coord=cfg["coord"],
                          n_table=int(cfg.get("n_table", 0)), q_max=float(cfg.get("q_max", 1.0)))


def train(parts, scaler, model_cfg, train_cfg, ctx, verbose=True):
    """Returns (best params, validation rms per channel in dex at the best epoch, history)."""
    import jax
    import jax.numpy as jnp
    import optax

    xm, xs = np.asarray(scaler["x_mean"]), np.asarray(scaler["x_std"])
    ym, ys = np.asarray(scaler["y_mean"], np.float32), np.asarray(scaler["y_std"], np.float32)
    mask = jnp.asarray(ctx["mask"], jnp.float32)
    rotc = jnp.asarray(ROT)

    def prep(p):
        return (jnp.asarray((p["X"] - xm) / xs, jnp.float32), jnp.asarray((p["Y"] - ym) / ys, jnp.float32),
                jnp.asarray(p["sid"], jnp.int32))

    tr_data, va_data = prep(parts["train"]), prep(parts["val"])
    p_aug = float(train_cfg.get("augment_a", 0.0))
    x_raw = jnp.asarray(parts["train"]["X"], jnp.float32)                    # M, FeH, a, b, m, c, 1/c
    box = {k: (float(parts["train"]["X"][:, j].min()), float(parts["train"]["X"][:, j].max())) for k, j in (("a", 2), ("b", 3))}
    xm_j, xs_j, ym_j, ys_j = (jnp.asarray(v, jnp.float32) for v in (xm, xs, ym, ys))

    def augment(key, xr, y):
        """Some stars of the batch at a random a and the b of the same c: Prot and structure unchanged,
        Bcor and Mdot shifted by the wind relations. xr (B, 7) unscaled, y (B, T, 7) scaled."""
        import wind_relations_v2 as wind
        k1, k2 = jax.random.split(key)
        a, b, m, c = xr[:, 2], xr[:, 3], xr[:, 4], xr[:, 5]
        a_new = jax.random.uniform(k1, a.shape, minval=box["a"][0], maxval=box["a"][1])
        b_new = (c - a_new * (1.0 - 2.0 * m)) / (4.0 * m)
        use = (jax.random.uniform(k2, a.shape) < p_aug) & (b_new >= box["b"][0]) & (b_new <= box["b"][1])
        a2, b2 = jnp.where(use, a_new, a), jnp.where(use, b_new, b)
        log_tau, log_prot = y[..., 4] * ys_j[4] + ym_j[4], y[..., 1] * ys_j[1] + ym_j[1]
        g = jnp.minimum(log_tau - log_prot, wind.X_SAT) - wind.X_SUN            # (B, T)
        y = y.at[..., 2].add((b2 - b)[:, None] * g / ys_j[2])                   # log Bcor is linear in b
        y = y.at[..., 5].add((a2 - a)[:, None] * g / ys_j[5])                   # log Mdot is linear in a
        xr = xr.at[:, 2].set(a2).at[:, 3].set(b2)
        return (xr - xm_j) / xs_j, y
    n = tr_data[1].shape[0]
    q = jnp.asarray(ctx["q"], jnp.float32)
    model = build_model(model_cfg)
    key = jax.random.PRNGKey(int(train_cfg["seed"]))
    key, k0 = jax.random.split(key)
    params = model.init(k0, tr_data[0][:1], q)

    bs = min(int(train_cfg["batch_size"]), n)
    nb = n // bs
    every = int(train_cfg["eval_every"])
    epochs = int(train_cfg["num_epochs"])
    sched = optax.warmup_cosine_decay_schedule(0.0, train_cfg["lr"], int(train_cfg["warmup_epochs"]) * nb, epochs * nb,
                                               end_value=train_cfg["lr"] * train_cfg["final_lr_frac"])
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=train_cfg["weight_decay"]))
    opt_state = tx.init(params)

    def sq_err(p, x, y, sid):
        w = 1.0 + rotc * (mask[sid][..., None] - 1.0)                        # (B, T, 7)
        return jnp.sum(w * (model.apply(p, x, q) - y) ** 2, axis=(0, 1)), jnp.sum(w, axis=(0, 1))

    def loss_fn(p, x, y, sid):
        e, w = sq_err(p, x, y, sid)
        return jnp.sum(e) / jnp.sum(w)

    @jax.jit
    def run_chunk(params, opt_state, key, tr_data, va_data):
        x, y, sid = tr_data

        def epoch(carry, k):
            perm = jax.random.permutation(k, n)[:nb * bs].reshape(nb, bs)

            def step(c, inp):
                idx, ka = inp
                p, o = c
                xb, yb = (x[idx], y[idx]) if p_aug <= 0.0 else augment(ka, x_raw[idx], y[idx])
                loss, g = jax.value_and_grad(loss_fn)(p, xb, yb, sid[idx])
                upd, o = tx.update(g, o, p)
                return (optax.apply_updates(p, upd), o), loss

            carry, losses = jax.lax.scan(step, carry, (perm, jax.random.split(jax.random.fold_in(k, 1), nb)))
            return carry, losses.mean()

        (params, opt_state), tl = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, every))
        e, w = sq_err(params, *va_data)
        return params, opt_state, tl[-1], jnp.sum(e) / jnp.sum(w), jnp.sqrt(e / w)

    best = dict(val=np.inf, epoch=-1, params=params, rms=None)
    history = []
    t0 = time.time()
    for ep in range(every, epochs + 1, every):
        key, k = jax.random.split(key)
        params, opt_state, tl, vl, rms = run_chunk(params, opt_state, k, tr_data, va_data)
        tl, vl, rms = float(tl), float(vl), np.asarray(rms) * ys           # rms per channel in dex
        if not np.isfinite(vl):
            break
        history.append((ep, tl, vl))
        if vl < best["val"]:
            best = dict(val=vl, epoch=ep, params=params, rms=rms)
        if verbose and (ep % (every * 5) == 0 or ep == every):
            print(f"   epoch {ep:5d} | loss train {tl:.2e} val {vl:.2e} | val rms dex: "
                  + " ".join(f"{c[3:]} {r:.4f}" for c, r in zip(CHANNELS, rms))
                  + f" | best epoch {best['epoch']} | {time.time() - t0:.0f} s", flush=True)
    return best["params"], best["rms"], dict(best_epoch=best["epoch"], seconds=time.time() - t0, curve=history)


def save_model(directory, params, cfg):
    from flax import serialization

    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "params.msgpack"), "wb") as f:
        f.write(serialization.to_bytes(params))
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)


def load_model(directory):
    import jax
    import jax.numpy as jnp
    from flax import serialization

    with open(os.path.join(directory, "config.json")) as f:
        cfg = json.load(f)
    model = build_model(cfg["model"])
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, len(cfg["scaler"]["x_mean"])), jnp.float32),
                          jnp.zeros((2,), jnp.float32))
    with open(os.path.join(directory, "params.msgpack"), "rb") as f:
        params = serialization.from_bytes(template, f.read())
    return model, params, cfg


# --------------------------------------------------------------------------
# prediction at an age
# --------------------------------------------------------------------------
def load_predictor(directory, tr, agemap, B=16, R=1024):
    """predict(ts, age) -> (len(ts), rows, 7): the seven outputs of the tracks `ts` (which share their
    mass and metallicity) at the ages `age` (Gyr). NaN past the end of the emulated track."""
    import jax
    import jax.numpy as jnp

    model, params, cfg = load_model(directory)
    sc = cfg["scaler"]
    xm, xs = np.asarray(sc["x_mean"]), np.asarray(sc["x_std"])
    ym, ys = np.asarray(sc["y_mean"]), np.asarray(sc["y_std"])
    f = jax.jit(lambda x, q: model.apply(params, x, q))
    coord = cfg["model"]["coord"]

    def predict(ts, age):
        if len(age) > R:
            raise ValueError(f"track with {len(age)} rows; raise R")
        ts = list(ts)
        pad = np.concatenate([age, np.full(R - len(age), age[-1])])
        u, ul, lte = agemap.locate_numpy(float(tr["M"][ts[0]]), float(tr["FeH"][ts[0]]), pad)
        q = jnp.asarray(u if coord == "u" else w_from_u(u, ul), jnp.float32)
        out = []
        for i in range(0, len(ts), B):
            part = ts[i:i + B]
            x = (branch_inputs(tr, np.asarray(part + [ts[-1]] * (B - len(part)))) - xm) / xs
            out.append(np.asarray(f(jnp.asarray(x, jnp.float32), q), np.float64)[:len(part), :len(age)])
        out = np.concatenate(out) * ys + ym
        out[:, age > 10.0 ** lte] = np.nan
        return out

    return predict


def evaluate(directory, cache=None, raw_path=None):
    """Final predictions against the raw Rotevol rows on the test tracks of the split (compare_final_v2)."""
    import dataset_v2
    from agemap_v2 import fold_age_map, fold_struct_ids
    from structure_v2 import StructureTables
    import compare_final_v2 as cf

    with open(os.path.join(directory, "config.json")) as fh:
        cfg = json.load(fh)
    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR, cfg["launch"])
    split = cfg["split"]
    agemap = fold_age_map(ds, StructureTables.from_dataset(ds, fold_struct_ids(ds, split)), split)
    test = dataset_v2.get_split(dataset_v2.load_splits(ds["directory"]), split)["test"]
    raw = cf.RawRows(ds, raw_path, cache)
    d = cf.score(raw, test, load_predictor(directory, ds["tracks"], agemap))
    res = {"single": cf.summarise(d, ds["t_launch"])}
    labels = ("ages >= 0.1 Gyr", "ages >= 1 Gyr", "50 Myr - 0.1 Gyr", "before 50 Myr", "all ages")
    text = "\n\n".join(cf.table(res, label) for label in labels)
    print(f"{directory}\n{len(test)} test tracks, {len(d['age'])} raw rows; |prediction - Rotevol| in dex, q50 / q90 / q99\n\n{text}")
    with open(os.path.join(directory, "raw_rows_test.json"), "w") as fh:
        json.dump(res["single"], fh, indent=1)
    return res["single"]


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["train", "eval", "folds"])
    ap.add_argument("--split", default="random")
    ap.add_argument("--launch", default=None)
    ap.add_argument("--coord", choices=["launch", "u"], default="u")
    ap.add_argument("--trunk", choices=["mlp", "table"], default="table")
    ap.add_argument("--config", default=None, help="JSON file with 'model' and 'train' entries that replace the defaults")
    ap.add_argument("--label", default="single", help="folds: name of the campaign; claims are kept per label")
    ap.add_argument("--splits", nargs="*", default=None, help="folds: splits to run (default: random and every fold)")
    ap.add_argument("--reverse", action="store_true", help="folds: go through the list from the end")
    ap.add_argument("--branch-width", type=int, default=None)
    ap.add_argument("--branch-depth", type=int, default=None)
    ap.add_argument("--wd", type=float, default=None, help="weight decay")
    ap.add_argument("--augment-a", type=float, default=None,
                    help="probability of replacing a training track by the same star at a random a (see the top of the file)")
    ap.add_argument("--tag", default=None, help="suffix of the model folder")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--latent", type=int, default=None)
    ap.add_argument("--cache", default=os.path.join(HERE, ".cache_v2", "master_Prot0.npy"), help="eval: .npy cache of the raw table")
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    if args.command == "eval":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        from train_prot_v2 import select_device
        select_device(args.cpu)
    import dataset_v2

    launch = args.launch or dataset_v2.load(dataset_v2.DEFAULT_DIR)["launch"]
    directory = model_dir(args.split, launch, args.coord, args.trunk, args.tag)
    if args.command == "eval":
        evaluate(directory, args.cache if os.path.isfile(args.cache) else None)
        return

    base_model, base_train = dict(DEFAULT_MODEL), dict(DEFAULT_TRAIN)
    if args.config:
        with open(args.config) as fh:
            c = json.load(fh)
        base_model.update(c.get("model", {}))
        base_train.update({"augment_a": 0.0, **c.get("train", {})})       # a configuration without the entry was trained without it
    for key, val in (("num_epochs", args.epochs), ("lr", args.lr), ("batch_size", args.batch), ("weight_decay", args.wd), ("augment_a", args.augment_a)):
        if val is not None:
            base_train[key] = val
    for key, val in (("latent_dim", args.latent), ("branch_width", args.branch_width), ("branch_depth", args.branch_depth)):
        if val is not None:
            base_model[key] = val
    for key in ("trunk", "coord", "n_table", "q_max"):          # set by --coord / --trunk and the data
        base_model.pop(key, None)

    def run(split, verbose):
        t0 = time.time()
        ds, parts, scaler, ctx = load_data(split, launch, args.coord)
        model_cfg = dict(base_model, trunk=args.trunk, coord=args.coord, **{k: ctx["grid"][k] for k in ("n_table", "q_max")})
        if args.trunk == "table" and not model_cfg["n_table"]:
            raise SystemExit("the table trunk needs a uniform coordinate grid")
        if verbose:
            print(f"[data] {len(parts['train']['idx'])} train / {len(parts['val']['idx'])} val tracks, {len(ctx['q'])} coordinates "
                  f"({args.coord}), {time.time() - t0:.0f} s\n[model] {model_cfg}\n[train] {base_train}", flush=True)
        params, rms, hist = train(parts, scaler, model_cfg, base_train, ctx, verbose=verbose)
        cfg = dict(model=model_cfg, train=base_train, scaler=scaler, split=split, launch=launch, grid=ctx["grid"],
                   channels=CHANNELS, branch_inputs=["M", "FeH", "a", "b", "m", "c", "1/c"], best_epoch=hist["best_epoch"],
                   seconds=hist["seconds"], val_loss=min(v for _, _, v in hist["curve"]),
                   val_rms_dex=dict(zip(CHANNELS, map(float, rms))), curve=hist["curve"])
        directory = model_dir(split, launch, args.coord, args.trunk, args.tag)
        save_model(directory, params, cfg)
        return directory, cfg

    if args.command == "train":
        directory, cfg = run(args.split, True)
        print(f"[done] best epoch {cfg['best_epoch']}, {cfg['seconds']:.0f} s; validation loss {cfg['val_loss']:.3e}; rms in dex: "
              + ", ".join(f"{c[3:]} {r:.4f}" for c, r in cfg["val_rms_dex"].items()) + f"\nsaved {directory}", flush=True)
        return

    # folds: every split with one configuration; several copies can run side by side (claims as in run_folds_v2.py)
    from run_folds_v2 import all_splits
    splits = args.splits or all_splits(dataset_v2.DEFAULT_DIR)
    if args.reverse:
        splits = splits[::-1]
    claims = os.path.join(HERE, "models_v2_kde", f".claims_{args.label}")
    os.makedirs(claims, exist_ok=True)
    print(f"[folds] {len(splits)} splits, model {base_model}, train {base_train}", flush=True)
    for split in splits:
        claim = os.path.join(claims, split.replace("/", "_"))
        try:
            os.mkdir(claim)                      # atomic: only one worker gets the split
        except FileExistsError:
            continue
        directory, cfg = run(split, False)
        with open(os.path.join(claim, "done"), "w") as fh:
            fh.write(f"{cfg['seconds']:.0f} s\n")
        print(f"[folds] {split:14s} best epoch {cfg['best_epoch']} | validation loss {cfg['val_loss']:.3e} | rms in dex: "
              + " ".join(f"{c[3:]} {r:.4f}" for c, r in cfg["val_rms_dex"].items()) + f" | {cfg['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
