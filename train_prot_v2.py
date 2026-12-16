#!/usr/bin/env python
"""Train, tune and evaluate the Prot operator on a v2 dataset.

    python train_prot_v2.py train  --split random              # default configuration
    python train_prot_v2.py optuna --split random --trials 30  # search, objective = validation error
    python train_prot_v2.py train  --split random --from-study # retrain the best trial for longer
    python train_prot_v2.py train  --split lovo/M/0.95         # a leave-one-value-out fold
    python train_prot_v2.py eval   --split random

--coordinate kde (default) uses the data-driven pseudo-time and the fused time model;
--coordinate anchored uses the closed-form coordinate (comparison). Models go to
models_v2_<coordinate>/.

What is trained
---------------
One network (arch_prot_don.ProtDeepONet): (M, [Fe/H], m, c, 1/c) and the post-launch
pseudo-time s -> log10 Prot, with c = 4mb + a - 2ma. Before the 50 Myr launch Prot is the
launch period and is not learned. One track per degeneracy class (structure, m, c) is used,
since tracks in a class share their Prot curve.

    s = (u - u_launch) / (1 - u_launch)      0 at the launch, 1 at the end of the track

u_launch is the pseudo-time of the launch age. On the closed-form coordinate it is a constant.
On the KDE coordinate it differs from track to track (0.62 to 0.80) and is read from the time
model of the split, the same way the emulator reads it at inference; each training curve is
then read off its grid at a common set of s values (linear between nodes, as the grid is
always read), so that all curves share one trunk evaluation.

Nodes between the launch and the first raw row after it are left out of the loss and of the
metrics: the raw table holds no information there (the grid values are an interpolation from
the launch period to the first row, while the true spin-down can be almost instantaneous).

Model selection uses the validation part only: the best epoch and the Optuna objective are the
validation error. The test part is read once, at the end.

The reports of this script are for the network alone, at fixed age: the pseudo-time of each
test age comes from the age map the split may use (agemap_v2), i.e. its own time model or, on
the closed-form coordinate, the end age interpolated in (M, [Fe/H]). evaluate_v2.py gives the
end-to-end numbers of the full emulator.

GPU policy: without --cpu the script calls autocvd in its default mode, which waits until a GPU
is completely free. With --cpu it never touches a GPU.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_S_KDE = 1201          # common post-launch s values per curve on the KDE coordinate (tracks have 601-1146 nodes there)

DEFAULT_MODEL = dict(latent_dim=128, branch_width=256, branch_depth=3, trunk_width=128, trunk_depth=3,
                     activation="silu")
DEFAULT_TRAIN = dict(lr=1e-3, batch_size=128, num_epochs=3000, weight_decay=0.0, warmup_epochs=20,
                     final_lr_frac=0.01, eval_every=10, seed=0)
AGE_BINS = [(0.05, 0.1), (0.1, 1.0), (1.0, 14.0)]       # Gyr, for the report
# weight-decay choices of the search; the KDE search adds the usual AdamW value, because that model
# overfits more (train 0.006 against validation 0.010 dex rms with the first configuration)
WEIGHT_DECAYS = dict(anchored=[0.0, 1e-6, 1e-4], kde=[0.0, 1e-6, 1e-4, 1e-2])


def select_device(cpu):
    """Must run before jax is imported."""
    if cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        from autocvd import autocvd
        autocvd(num_gpus=1)     # default mode: blocks until a GPU is completely free


def split_tag(split):
    return split.replace("/", "_")


def model_root(coordinate="kde"):
    return os.path.join(HERE, f"models_v2_{coordinate}")


def model_dir(split, launch, coordinate="kde"):
    return os.path.join(model_root(coordinate), f"prot_don_{launch}_{split_tag(split)}")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def branch_inputs(tr, idx):
    c = tr["c"][idx]
    return np.column_stack([tr["M"][idx], tr["FeH"][idx], tr["m"][idx], c, 1.0 / c])


def one_per_class(tr, idx):
    _, first = np.unique(tr["mc_id"][idx], return_index=True)
    return idx[np.sort(first)]


def load_data(split, launch, coordinate="kde", age_map=True):
    """Returns (ds, parts, scaler, ctx). age_map=False skips the age map of the split (and the fit of
    its time model): for callers that only need the evaluation arrays, like the interpolation baseline.

    parts[name], name in train / val / test, one curve per degeneracy class:
        X (n, 5)                 branch inputs
        Ys, Ws (n, T)            log Prot and loss mask at the common post-launch s values ctx["s_grid"]
        age, Y, W (n, T')        true ages, log Prot and mask at the track's own post-launch grid nodes,
                                 for the reports at fixed age
    ctx: s_grid, tab (structure tables of the split), agemap (age map of the split), seen (structure ids)
    """
    import dataset_v2
    from agemap_v2 import fold_age_map, time_model_dir
    from structure_v2 import StructureTables

    directory = dataset_v2.DEFAULT_DIR if coordinate == "kde" else dataset_v2.ANCHORED_DIR
    ds = dataset_v2.load(directory, launch, mmap=False)
    if ds["coordinate"] != coordinate:
        raise ValueError(f"{directory} holds a '{ds['coordinate']}' dataset, not '{coordinate}'")
    sp = dataset_v2.get_split(dataset_v2.load_splits(ds["directory"]), split)
    tr, s = ds["tracks"], ds["structure"]
    t_launch = ds["t_launch"]
    seen = np.unique(tr["struct_id"][np.concatenate([sp["train"], sp["val"]])])
    tab = StructureTables.from_dataset(ds, seen)
    agemap = None
    if age_map:
        if coordinate == "kde" and not os.path.isfile(os.path.join(time_model_dir(ds, split), "params.msgpack")):
            import train_time_v2
            train_time_v2.fit_and_save(ds, split, verbose=False)
        agemap = fold_age_map(ds, tab, split)
    rot = np.asarray(ds["rot"][:, :, 0])

    if coordinate == "anchored":
        il = ds["pt"].i_launch
        s_grid = np.linspace(0.0, 1.0, ds["pt"].n_post)
        age_s = 10.0 ** s["log_age"][:, il:]
        on_s = lambda idx: rot[idx, il:]
        k0 = il
    else:
        u, n = ds["u"], len(ds["u"])
        # pseudo-time of the launch of every structure track, as the time model of the split gives it
        if agemap is not None:
            ul = np.array([agemap.locate_numpy(M, f, t_launch)[1] for M, f in s["params"]])
        else:
            ul = np.array([np.interp(np.log10(t_launch), la, u) for la in s["log_age"]])
        s_grid = np.linspace(0.0, 1.0, N_S_KDE)
        uq = ul[:, None] + s_grid[None, :] * (1.0 - ul[:, None])                       # (S, T)
        age_s = 10.0 ** np.stack([np.interp(uq[i], u, s["log_age"][i]) for i in range(len(ul))])
        pos = uq * (n - 1)
        kk = np.clip(np.floor(pos).astype(int), 0, n - 2)
        ff = pos - kk

        def on_s(idx):
            sid = tr["struct_id"][idx]
            r = rot[idx]
            return (1.0 - ff[sid]) * np.take_along_axis(r, kk[sid], 1) + ff[sid] * np.take_along_axis(r, kk[sid] + 1, 1)

        k0 = int((s["log_age"] <= np.log10(t_launch)).sum(1).min())                 # first post-launch node of any track

    constrained_s = (age_s - t_launch) >= s["first_raw_tau"][:, None]                 # raw rows constrain the curve here
    age_n = 10.0 ** s["log_age"][:, k0:]
    constrained_n = (age_n - t_launch) >= s["first_raw_tau"][:, None]
    parts = {}
    for name in ("train", "val", "test"):
        idx = one_per_class(tr, sp[name])
        sid = tr["struct_id"][idx]
        parts[name] = dict(idx=idx, sid=sid, X=branch_inputs(tr, idx), Ys=on_s(idx), Ws=constrained_s[sid],
                           age=age_n[sid], Y=rot[idx, k0:], W=constrained_n[sid])
    xtr, ytr, wtr = parts["train"]["X"], parts["train"]["Ys"], parts["train"]["Ws"]
    scaler = dict(x_mean=xtr.mean(0).tolist(), x_std=xtr.std(0).tolist(),
                  y_mean=float(ytr[wtr].mean()), y_std=float(ytr[wtr].std()))
    return ds, parts, scaler, dict(s_grid=s_grid, tab=tab, agemap=agemap, seen=seen)


# --------------------------------------------------------------------------
# model and training
# --------------------------------------------------------------------------
def build_model(cfg):
    import flax.linen as nn
    from arch_prot_don import ProtDeepONet

    act = dict(silu=nn.silu, gelu=nn.gelu, tanh=nn.tanh)[cfg["activation"]]
    return ProtDeepONet(latent_dim=int(cfg["latent_dim"]),
                        branch_layers=(int(cfg["branch_width"]),) * int(cfg["branch_depth"]),
                        trunk_layers=(int(cfg["trunk_width"]),) * int(cfg["trunk_depth"]),
                        activation=act)


def train(parts, scaler, model_cfg, train_cfg, s_grid, trial=None, verbose=True):
    """Returns (best params, best validation rms error in dex, history). Selection on validation only."""
    import jax
    import jax.numpy as jnp
    import optax

    xm, xs = np.asarray(scaler["x_mean"]), np.asarray(scaler["x_std"])
    ym, ys = scaler["y_mean"], scaler["y_std"]

    def prep(p):
        return (jnp.asarray((p["X"] - xm) / xs, jnp.float32), jnp.asarray((p["Ys"] - ym) / ys, jnp.float32),
                jnp.asarray(p["Ws"], jnp.float32))

    tr_data, va_data = prep(parts["train"]), prep(parts["val"])
    n = tr_data[1].shape[0]
    s_grid = jnp.asarray(s_grid, jnp.float32)
    model = build_model(model_cfg)
    key = jax.random.PRNGKey(int(train_cfg["seed"]))
    key, k0 = jax.random.split(key)
    params = model.init(k0, tr_data[0][:1], s_grid)

    bs = min(int(train_cfg["batch_size"]), n)
    nb = n // bs
    every = int(train_cfg["eval_every"])
    epochs = int(train_cfg["num_epochs"])
    sched = optax.warmup_cosine_decay_schedule(0.0, train_cfg["lr"], int(train_cfg["warmup_epochs"]) * nb, epochs * nb,
                                               end_value=train_cfg["lr"] * train_cfg["final_lr_frac"])
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=train_cfg["weight_decay"]))
    opt_state = tx.init(params)

    def loss_fn(p, x, y, w):
        return jnp.sum(w * (model.apply(p, x, s_grid) - y) ** 2) / jnp.sum(w)

    @jax.jit
    def run_chunk(params, opt_state, key, tr_data, va_data):
        x, y, w = tr_data

        def epoch(carry, k):
            perm = jax.random.permutation(k, n)[:nb * bs].reshape(nb, bs)

            def step(c, idx):
                p, o = c
                loss, g = jax.value_and_grad(loss_fn)(p, x[idx], y[idx], w[idx])
                upd, o = tx.update(g, o, p)
                return (optax.apply_updates(p, upd), o), loss

            carry, losses = jax.lax.scan(step, carry, perm)
            return carry, losses.mean()

        (params, opt_state), tl = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, every))
        return params, opt_state, tl[-1], loss_fn(params, *va_data)

    best = dict(val=np.inf, epoch=-1, params=params)
    history = []
    t0 = time.time()
    for ep in range(every, epochs + 1, every):
        key, k = jax.random.split(key)
        params, opt_state, tl, vl = run_chunk(params, opt_state, k, tr_data, va_data)
        tl, vl = float(np.sqrt(tl)) * ys, float(np.sqrt(vl)) * ys            # rms in dex
        if not np.isfinite(vl):
            break
        history.append((ep, tl, vl))
        if vl < best["val"]:
            best = dict(val=vl, epoch=ep, params=params)
        if verbose and (ep % (every * 20) == 0 or ep == every):
            print(f"   epoch {ep:5d} | train rms {tl:.5f} dex | val rms {vl:.5f} dex | best {best['val']:.5f} (epoch {best['epoch']}) "
                  f"| {time.time() - t0:.0f} s", flush=True)
        if trial is not None:
            import optuna
            trial.report(vl, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return best["params"], best["val"], dict(best_epoch=best["epoch"], seconds=time.time() - t0, curve=history)


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def _stats(e):
    if len(e) == 0:
        return dict(n=0)
    return dict(n=int(len(e)), q50=float(np.quantile(e, .5)), q90=float(np.quantile(e, .9)),
                q99=float(np.quantile(e, .99)), max=float(e.max()))


def predict_tracks(ds, part, scaler, model, params, agemap, chunk=64):
    """log10 Prot of the network at the true ages of each track in `part`; the pseudo-time of each age
    comes from `agemap`. Returns (prediction, valid mask)."""
    import jax
    import jax.numpy as jnp

    tr, idx = ds["tracks"], part["idx"]
    s = np.zeros(part["age"].shape)
    valid = np.zeros(part["age"].shape, bool)
    groups = {}
    for k, t in enumerate(idx):
        groups.setdefault((float(tr["M"][t]), float(tr["FeH"][t])), []).append(k)
    for (M, feh), ks in groups.items():                       # tracks of one structure share their ages
        u, ul, lte = agemap.locate_numpy(M, feh, part["age"][ks[0]])
        s[ks] = np.clip((u - ul) / (1.0 - ul), 0.0, 1.0)
        valid[ks] = part["W"][ks] & (part["age"][ks] <= 10.0 ** lte)
    x = (part["X"] - np.asarray(scaler["x_mean"])) / np.asarray(scaler["x_std"])
    f = jax.jit(jax.vmap(lambda xi, si: model.apply(params, xi[None], si)[0]))
    out = [np.asarray(f(jnp.asarray(x[i:i + chunk], jnp.float32), jnp.asarray(s[i:i + chunk], jnp.float32)))
           for i in range(0, len(x), chunk)]
    return np.concatenate(out) * scaler["y_std"] + scaler["y_mean"], valid


def predict_tracks_grid_mass(ds, part, scaler, model, params, struct_ids):
    """Closed-form coordinate only. Like predict_tracks, but the network is only evaluated at masses
    and metallicities of the grid (those in `struct_ids`); a star between grid values is interpolated
    across them at fixed pseudo-time, with PCHIP in mass and linearly in [Fe/H]. The network then only
    has to emulate the wind parameters, and the mass direction is left to interpolation."""
    import jax
    import jax.numpy as jnp
    from scipy.interpolate import PchipInterpolator
    from structure_v2 import StructureTables

    pt, tr = ds["pt"], ds["tracks"]
    tab = StructureTables.from_dataset(ds, struct_ids)
    masses, fehs = np.asarray(tab.masses, np.float64), np.asarray(tab.fehs, np.float64)
    idx = part["idx"]
    lte = np.asarray(jax.vmap(tab.log_t_end)(jnp.asarray(tr["M"][idx]), jnp.asarray(tr["FeH"][idx])), dtype=np.float64)
    u = pt.u_from_age(part["age"], 10.0 ** lte[:, None])
    s = np.clip((u - pt.u_launch) / (1.0 - pt.u_launch), 0.0, 1.0)
    valid = part["W"] & (u <= 1.0)
    xm, xs = np.asarray(scaler["x_mean"]), np.asarray(scaler["x_std"])
    f = jax.jit(lambda x, si: model.apply(params, x, si))
    pred = np.zeros_like(part["Y"])
    for k, t in enumerate(idx):
        M, feh, m, c = tr["M"][t], tr["FeH"][t], tr["m"][t], tr["c"][t]
        m_nodes = masses[np.isclose(masses, M)] if np.isclose(masses, M).any() else masses
        if np.isclose(fehs, feh).any():
            f_nodes, wf = fehs[np.isclose(fehs, feh)], np.array([1.0])
        else:
            j = int(np.clip(np.searchsorted(fehs, feh) - 1, 0, len(fehs) - 2))
            w = (feh - fehs[j]) / (fehs[j + 1] - fehs[j])
            f_nodes, wf = fehs[j:j + 2], np.array([1 - w, w])
        X = np.array([[mi, fj, m, c, 1.0 / c] for fj in f_nodes for mi in m_nodes])
        cur = np.asarray(f(jnp.asarray((X - xm) / xs, jnp.float32), jnp.asarray(s[k], jnp.float32)), np.float64)
        cur = cur.reshape(len(f_nodes), len(m_nodes), -1)
        at_m = cur[:, 0] if len(m_nodes) == 1 else PchipInterpolator(m_nodes, cur, axis=1)(M)
        pred[k] = (wf[:, None] * at_m).sum(0) * scaler["y_std"] + scaler["y_mean"]
    return pred, valid


def error_report(ds, part, pred, valid):
    """|error| of log10 Prot in dex: overall, for ages >= 0.1 Gyr, by age bin and by kind of track."""
    tr = ds["tracks"]
    err = np.abs(pred - part["Y"])
    age = part["age"]
    fc = tr["fc_transition"][part["idx"]][:, None] & np.ones_like(valid)
    late = valid & (age >= 0.1)
    rep = dict(all=_stats(err[valid]), ge_0p1Gyr=_stats(err[late]),
               ge_0p1Gyr_regular=_stats(err[late & ~fc]), ge_0p1Gyr_fc_transition=_stats(err[late & fc]))
    for lo, hi in AGE_BINS:
        rep[f"age_{lo:g}_{hi:g}_Gyr"] = _stats(err[valid & (age >= lo) & (age < hi)])
    M = tr["M"][part["idx"]][:, None] * np.ones_like(err)
    for lo, hi in ((0.2, 0.45), (0.5, 0.95), (1.0, 1.3)):
        rep[f"ge_0p1Gyr_M_{lo:g}_{hi:g}"] = _stats(err[late & (M >= lo - 1e-9) & (M <= hi + 1e-9)])
    return rep


def print_report(title, rep):
    print(title)
    for k, v in rep.items():
        if v.get("n", 0):
            print(f"   {k:26s} q50 {v['q50']:.4f}  q90 {v['q90']:.4f}  q99 {v['q99']:.4f}  max {v['max']:.3f}  (n={v['n']})")


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------
def save_model(directory, params, model_cfg, train_cfg, scaler, extra):
    from flax import serialization

    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "params.msgpack"), "wb") as f:
        f.write(serialization.to_bytes(params))
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(dict(model=model_cfg, train=train_cfg, scaler=scaler, **extra), f, indent=1)


def load_model(directory):
    import jax
    import jax.numpy as jnp
    from flax import serialization

    with open(os.path.join(directory, "config.json")) as f:
        cfg = json.load(f)
    model = build_model(cfg["model"])
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, len(cfg["scaler"]["x_mean"])), jnp.float32), jnp.zeros((2,), jnp.float32))
    with open(os.path.join(directory, "params.msgpack"), "rb") as f:
        params = serialization.from_bytes(template, f.read())
    return model, params, cfg


# --------------------------------------------------------------------------
def study_path(split, launch, coordinate="kde"):
    return os.path.join(model_root(coordinate), f"optuna_prot_{launch}_{split_tag(split)}.log")


def open_study(split, launch, coordinate="kde"):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    os.makedirs(model_root(coordinate), exist_ok=True)
    return optuna.create_study(study_name=f"prot_{launch}_{split_tag(split)}", direction="minimize",
                               storage=JournalStorage(JournalFileBackend(study_path(split, launch, coordinate))),
                               load_if_exists=True,
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=300))


def configs_from_trial(params, num_epochs):
    model_cfg = {k: params[k] for k in DEFAULT_MODEL}
    train_cfg = dict(DEFAULT_TRAIN, lr=params["lr"], batch_size=params["batch_size"],
                     weight_decay=params["weight_decay"], num_epochs=num_epochs)
    return model_cfg, train_cfg


def report_all(ds, parts, scaler, model, params, ctx, verbose=True):
    """Reports of the network at fixed age on val and test (and, closed-form coordinate with a held-out
    mass or metallicity, with the mass direction left to interpolation)."""
    reports = {}
    for name in ("val", "test"):
        pred, valid = predict_tracks(ds, parts[name], scaler, model, params, ctx["agemap"])
        reports[name] = error_report(ds, parts[name], pred, valid)
        if verbose:
            print_report(f"[{name}] |error| of log10 Prot at fixed age, dex", reports[name])
    if ds["coordinate"] == "anchored" and len(ctx["seen"]) < len(ds["structure"]["t_end"]):
        pred, valid = predict_tracks_grid_mass(ds, parts["test"], scaler, model, params, ctx["seen"])
        reports["test_grid_mass"] = error_report(ds, parts["test"], pred, valid)
        if verbose:
            print_report("[test, network at grid masses + interpolation across them] |error| of log10 Prot, dex", reports["test_grid_mass"])
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["train", "optuna", "eval"])
    ap.add_argument("--split", default="random", help='"random" or "lovo/<M|FeH|b|m>/<value>"')
    ap.add_argument("--coordinate", choices=["kde", "anchored"], default="kde",
                    help="kde: data-driven pseudo-time with the fused time model (default); anchored: closed form")
    ap.add_argument("--launch", default=None, help="launch column set (default: the dataset's default)")
    ap.add_argument("--cpu", action="store_true", help="run on CPU; without it the script waits for a free GPU (autocvd)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--hpo-epochs", type=int, default=1500)
    ap.add_argument("--from-study", nargs="?", const="same", default=None,
                    help="use the best Optuna trial of this split (or of the split given as value)")
    ap.add_argument("--config", default=None, help="JSON file with 'model' and/or 'train' entries")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default=None, help="suffix of the output folder, to keep a run apart from the main one")
    ap.add_argument("--enqueue-config", default=None,
                    help="optuna: JSON configuration to try first when the study is new (a known good starting point)")
    args = ap.parse_args()

    select_device(args.cpu)
    import jax
    print(f"[device] {jax.devices()[0]}", flush=True)

    ds, parts, scaler, ctx = load_data(args.split, args.launch, args.coordinate)
    launch = ds["launch"]
    print(f"[data] coordinate '{args.coordinate}', split {args.split}, launch '{launch}': {len(parts['train']['idx'])} train, "
          f"{len(parts['val']['idx'])} val, {len(parts['test']['idx'])} test curves (one per degeneracy class), "
          f"{parts['train']['Ys'].shape[1]} post-launch s values, {parts['train']['Ws'].mean():.0%} of them in the loss", flush=True)
    out_dir = model_dir(args.split, launch, args.coordinate) + (f"_{args.tag}" if args.tag else "")

    if args.mode == "optuna":
        study = open_study(args.split, launch, args.coordinate)

        def objective(trial):
            p = dict(
                latent_dim=trial.suggest_categorical("latent_dim", [64, 128, 256]),
                branch_width=trial.suggest_categorical("branch_width", [128, 256, 512]),
                branch_depth=trial.suggest_int("branch_depth", 2, 5),
                trunk_width=trial.suggest_categorical("trunk_width", [64, 128, 256]),
                trunk_depth=trial.suggest_int("trunk_depth", 2, 5),
                activation=trial.suggest_categorical("activation", ["silu", "gelu", "tanh"]),
                lr=trial.suggest_float("lr", 2e-4, 5e-3, log=True),
                batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
                weight_decay=trial.suggest_categorical("weight_decay", WEIGHT_DECAYS[args.coordinate]),
            )
            model_cfg, train_cfg = configs_from_trial(p, args.hpo_epochs)
            _, val, hist = train(parts, scaler, model_cfg, train_cfg, ctx["s_grid"], trial=trial, verbose=False)
            print(f"[optuna] trial {trial.number}: val rms {val:.5f} dex (epoch {hist['best_epoch']}, {hist['seconds']:.0f} s) {p}", flush=True)
            return val

        if args.enqueue_config and len(study.trials) == 0:
            with open(args.enqueue_config) as f:
                c = json.load(f)
            study.enqueue_trial({**c["model"], **{k: c["train"][k] for k in ("lr", "batch_size", "weight_decay")}})
        study.optimize(objective, n_trials=args.trials)
        print(f"[optuna] best val rms {study.best_value:.5f} dex with {study.best_params}")
        return

    if args.mode == "train":
        model_cfg, train_cfg = dict(DEFAULT_MODEL), dict(DEFAULT_TRAIN)
        source = "default"
        if args.from_study:
            src = args.split if args.from_study == "same" else args.from_study
            study = open_study(src, launch, args.coordinate)
            model_cfg, train_cfg = configs_from_trial(study.best_params, DEFAULT_TRAIN["num_epochs"])
            source = f"best Optuna trial of split {src} (val rms {study.best_value:.5f} dex)"
        if args.config:
            with open(args.config) as f:
                c = json.load(f)
            model_cfg.update(c.get("model", {}))
            train_cfg.update(c.get("train", {}))
            source = args.config
        if args.epochs:
            train_cfg["num_epochs"] = args.epochs
        if args.seed is not None:
            train_cfg["seed"] = args.seed
        print(f"[train] configuration from {source}: {model_cfg} {train_cfg}", flush=True)
        params, val, hist = train(parts, scaler, model_cfg, train_cfg, ctx["s_grid"])
        print(f"[train] best val rms {val:.5f} dex at epoch {hist['best_epoch']} ({hist['seconds']:.0f} s)")
        model = build_model(model_cfg)
        reports = report_all(ds, parts, scaler, model, params, ctx)
        save_model(out_dir, params, model_cfg, train_cfg, scaler,
                   dict(split=args.split, launch=launch, coordinate=args.coordinate, branch_inputs=["M", "FeH", "m", "c", "1/c"],
                        n_s=int(len(ctx["s_grid"])), best_epoch=hist["best_epoch"], val_rms_dex=val, seconds=hist["seconds"],
                        device=str(jax.devices()[0]), source=source, reports=reports, curve=hist["curve"]))
        print(f"[train] saved {out_dir}")
        return

    model, params, cfg = load_model(out_dir)
    report_all(ds, parts, cfg["scaler"], model, params, ctx)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
