#!/usr/bin/env python
"""Final predictions against the raw Rotevol rows, for every version of the emulator.

One question, one measure: ask a predictor for the seven outputs of a star at an age, and
compare with what Rotevol gives for that star at that age (a row of master_Prot0.dat). No
pseudo-time grid, no resampled dataset and no intermediate quantity enters the score.

Predictors
    submitted, log-time model     make_inferences_log.py   (first submission, as released)
    submitted, increment model    make_inferences_diff.py  (first submission, as released)
    new emulator                  emulator_single_v2.py, model of the random split: the fused time model
                                  and one output model for all seven outputs, as in the first submission
                                  (official, decided 2026-12-15)
    launch-aligned trunk          the same with the pseudo-time aligned at the launch (comparison)
    tables + Prot network         emulator_v2.py: structure tables, a network for Prot only, Bcor and Mdot
                                  from the closed-form wind relations (comparison)
    tables + Prot by MLP          the previous one with its Prot network replaced by the plain MLP of
                                  mlp_baseline_v2.py

Every predictor is scored on tracks it has not been trained on: the submitted emulator on the
test part of its own random split (90/10 by track, seed 0), the new ones on the test part of
the new random split (80/10/10 by degeneracy class). The tracks that are test tracks for both
are scored as well, as a like-for-like check on few tracks.

    python compare_final_v2.py --cache .cache_v2/master_Prot0.npy

Runs on the CPU. Output: evaluation_v2/final_comparison.txt and final_comparison.json.
"""

import argparse
import json
import os
import sys
import warnings

os.environ["JAX_PLATFORMS"] = "cpu"            # CPU only: the first-submission scripts would otherwise ask for a GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["Teff", "Prot", "Bcor", "Patm", "tau_cz", "Mdot", "L"]
PAR = ("M", "FeH", "a", "b", "m")
# The scripts of the first version sit next to this file, or in legacy_v1/ (the layout of the public repository).
V1 = HERE if os.path.isfile(os.path.join(HERE, "make_inferences_log.py")) else os.path.join(HERE, "legacy_v1")
OLD_DATA = os.path.join(V1, "preprocessing_new_log15")


class RawRows:
    """The rows of the raw table of a track, between the common start age and the end of the track."""

    def __init__(self, ds, raw=None, cache=None):
        import data_maker_v2 as dm
        self.ds = ds
        names, self.data = dm.read_raw(raw or dm.DEFAULT_RAW, cache)
        self.col, launch_cols = dm.column_map(names)
        keys, start, stop = dm.find_tracks(self.data, self.col)
        self.lookup = {tuple(k): (a, b) for k, a, b in zip(map(tuple, keys), start, stop)}
        self.rc = launch_cols[ds["launch"]]
        self.t_start = ds["meta"]["pseudotime"]["t_start"]

    def key(self, t):
        return tuple(np.round([self.ds["tracks"][k][t] for k in PAR], 9))

    def rows(self, ts, sid):
        """Ages (rows,) and truth (len(ts), rows, 7) of tracks `ts`, which share structure track `sid`."""
        col, rc = self.col, self.rc
        r0, r1 = self.lookup[self.key(ts[0])]
        age = np.asarray(self.data[r0:r1, col["age"]])
        sel = (age >= self.t_start) & (age <= self.ds["structure"]["t_end"][sid])
        truth = []
        for t in ts:
            a0, a1 = self.lookup[self.key(t)]
            blk = np.asarray(self.data[a0:a1])[sel]
            truth.append(np.column_stack([blk[:, col["logTeff"]], np.log10(blk[:, rc[0]]), np.log10(blk[:, rc[1]]),
                                          np.log10(blk[:, col["Patm"]]), np.log10(blk[:, col["tau"]]),
                                          np.log10(blk[:, rc[2]]), np.log10(blk[:, col["L"]])]))
        return age[sel], np.stack(truth)


def score(raw, track_ids, predict):
    """|prediction - raw row| for the tracks `track_ids`. predict(ts, age) -> (len(ts), rows, 7), NaN = no answer."""
    tr = raw.ds["tracks"]
    by_struct = {}
    for t in track_ids:
        by_struct.setdefault(int(tr["struct_id"][t]), []).append(int(t))
    E, A, FC, T = [], [], [], []
    for sid, ts in by_struct.items():
        age, truth = raw.rows(ts, sid)
        E.append(np.abs(predict(ts, age) - truth).reshape(-1, 7))
        A.append(np.tile(age, len(ts)))
        FC.append(np.repeat(tr["fc_transition"][ts], len(age)))
        T.append(np.repeat(ts, len(age)))
    return dict(err=np.concatenate(E), age=np.concatenate(A), fc=np.concatenate(FC), track=np.concatenate(T))


# --------------------------------------------------------------------------
# predictors
# --------------------------------------------------------------------------
def submitted_predictor(module_name, tr, B=16):
    """The first-submission emulator, called exactly as its inference script is meant to be called."""
    import importlib
    P = importlib.import_module(module_name).CombinedPredictor(output_mode="physical")

    def predict(ts, age):
        ic = np.column_stack([tr[k][ts] for k in PAR]).astype(np.float32)
        out = []
        for i in range(0, len(ts), B):
            chunk = ic[i:i + B]
            n = len(chunk)
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], B - n, axis=0)])        # fixed batch: one compilation
            out.append(P.predict(chunk, target_time=np.tile(age, (B, 1)))["query_output"][:n])
        return np.concatenate(out)

    return predict


def emulator_predictor(emu, tr, B=16, R=1024):
    import jax
    import jax.numpy as jnp
    f = jax.jit(jax.vmap(jax.vmap(emu.predict, in_axes=(None, None, None, None, None, 0))))
    end_age = jax.jit(emu.end_age)

    def predict(ts, age):
        if len(age) > R:
            raise ValueError(f"track with {len(age)} rows; raise R")
        te = float(end_age(jnp.asarray(tr["M"][ts[0]]), jnp.asarray(tr["FeH"][ts[0]])))
        pad = np.concatenate([age, np.full(R - len(age), age[-1])])
        out = []
        for i in range(0, len(ts), B):
            part = ts[i:i + B]
            chunk = part + [ts[-1]] * (B - len(part))
            par = [jnp.asarray(tr[k][chunk]) for k in PAR]
            out.append(np.asarray(f(*par, jnp.asarray(np.tile(pad, (B, 1)))), dtype=np.float64)[:len(part), :len(age)])
        out = np.concatenate(out)
        out[:, age > te] = np.nan                       # past the end of the emulated track: no answer
        return out

    return predict


def mlp_variant_predictor(emu, tr, mlp, t_launch):
    """The new emulator with log Prot after the launch from the plain MLP; Bcor and Mdot follow from it."""
    import train_prot_v2 as tp
    import wind_relations_v2 as wind
    base = emulator_predictor(emu, tr)

    def predict(ts, age):
        y = base(ts, age)                                                       # (k, rows, 7)
        log_teff, log_patm, log_tau, log_l = y[..., 0], y[..., 3], y[..., 4], y[..., 6]
        post = np.asarray(mlp(tp.branch_inputs(tr, np.asarray(ts)), np.tile(np.log10(age), (len(ts), 1))), dtype=np.float64)
        log_prot = np.where(age[None, :] <= t_launch, y[..., 1], post)          # before launch: the launch period
        a, b = tr["a"][ts][:, None], tr["b"][ts][:, None]
        out = np.stack([log_teff, log_prot, wind.log_bcor(log_prot, log_tau, log_patm, b, xp=np), log_patm, log_tau,
                        wind.log_mdot(log_prot, log_tau, log_l, a, xp=np), log_l], axis=-1)
        out[np.isnan(y[..., 0])] = np.nan
        return out

    return predict


def submitted_test_tracks(raw):
    """Test part of the first-submission split (utils.train_test_split_unaligned, seed 0), as track ids of the
    new dataset. Tracks that the new dataset leaves out (1.40 Msun, the anomalous wind combination) are dropped."""
    import jax
    ic = np.load(os.path.join(OLD_DATA, "initial_conditions.npy"))
    perm = np.asarray(jax.random.permutation(jax.random.PRNGKey(0), len(ic)))
    cut = int(len(ic) * 0.9)
    tr = raw.ds["tracks"]
    index = {raw.key(t): t for t in range(len(tr["M"]))}

    def to_new(rows):
        ids = [index.get(tuple(np.round(ic[r], 9))) for r in rows]
        return np.array([i for i in ids if i is not None], dtype=int), sum(i is None for i in ids)

    test, dropped = to_new(perm[cut:])
    train, _ = to_new(perm[:cut])
    return test, train, dropped


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def quantiles(e):
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return None
    q = np.quantile(e, [.5, .9, .99])
    return dict(n=int(len(e)), q50=float(q[0]), q90=float(q[1]), q99=float(q[2]), max=float(e.max()))


def summarise(d, t_launch):
    reg = ~d["fc"]
    sel = {"ages >= 0.1 Gyr": reg & (d["age"] >= 0.1),
           "ages >= 1 Gyr": reg & (d["age"] >= 1.0),
           "50 Myr - 0.1 Gyr": reg & (d["age"] > t_launch) & (d["age"] < 0.1),
           "before 50 Myr": reg & (d["age"] <= t_launch),
           "all ages": reg,
           "ages >= 0.1 Gyr, fully convective transition": d["fc"] & (d["age"] >= 0.1)}
    return {label: {name: quantiles(d["err"][m, k]) for k, name in enumerate(NAMES)} for label, m in sel.items()}


def table(results, label, stat_keys=("q50", "q90", "q99")):
    """Side-by-side text table: one row per output, one block of columns per predictor."""
    methods = list(results)
    width = 8 * len(stat_keys) + 2
    lines = [f"{label}", "   " + " " * 8 + "".join(f"{m:>{width}s}" for m in methods),
             "   " + " " * 8 + "".join(f"{' / '.join(stat_keys):>{width}s}" for _ in methods)]
    for name in NAMES:
        row = f"   {name:8s}"
        for m in methods:
            st = results[m][label][name]
            row += f"{'-':>{width}s}" if st is None else f"{' / '.join(f'{st[k]:.4f}' for k in stat_keys):>{width}s}"
        lines.append(row)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=None, help="raw master table (default: as data_maker_v2.py)")
    ap.add_argument("--cache", default=None, help=".npy cache of the raw table")
    ap.add_argument("--mlp", default=os.path.join(HERE, "models_v2_kde", "baselines_refit", "mlp_random"),
                    help="prefix of the MLP of the random split (.json and .msgpack); skipped if missing")
    ap.add_argument("--out", default=os.path.join(HERE, "evaluation_v2"))
    args = ap.parse_args()

    os.chdir(V1)                                     # the first-submission scripts use relative paths
    sys.path.insert(0, V1)
    sys.path.insert(0, HERE)
    warnings.filterwarnings("ignore")
    import dataset_v2
    from emulator_v2 import load_emulator

    ds = dataset_v2.load(dataset_v2.DEFAULT_DIR)
    tr, t_launch = ds["tracks"], ds["t_launch"]
    raw = RawRows(ds, args.raw, args.cache)
    new_test = dataset_v2.get_split(dataset_v2.load_splits(dataset_v2.DEFAULT_DIR), "random")["test"]
    new_seen = np.concatenate([dataset_v2.get_split(dataset_v2.load_splits(dataset_v2.DEFAULT_DIR), "random")[k]
                               for k in ("train", "val")])
    old_test, old_train, dropped = submitted_test_tracks(raw)
    common = np.intersect1d(old_test, new_test)
    print(f"[sets] submitted split: {len(old_test)} test tracks in the new dataset ({dropped} dropped); "
          f"new split: {len(new_test)} test tracks; test tracks of both: {len(common)}", flush=True)

    import emulator_single_v2 as es
    import train_single_v2 as single
    hybrid = load_emulator("random")
    predictors = {"submitted, log-time": (submitted_predictor("make_inferences_log", tr), old_test),
                  "submitted, increment": (submitted_predictor("make_inferences_diff", tr), old_test),
                  "new emulator": (emulator_predictor(es.load_emulator("random"), tr), new_test)}
    if os.path.isfile(os.path.join(single.model_dir("random", ds["launch"], "launch", "mlp"), "params.msgpack")):
        predictors["launch-aligned trunk"] = (emulator_predictor(es.load_emulator("random", coord="launch", trunk="mlp"), tr), new_test)
    predictors["tables + Prot network"] = (emulator_predictor(hybrid, tr), new_test)
    if os.path.isfile(args.mlp + ".msgpack"):
        from mlp_baseline_v2 import load_predictor
        predictors["tables + Prot by MLP"] = (mlp_variant_predictor(hybrid, tr, load_predictor(args.mlp), t_launch), new_test)
    else:
        print(f"[mlp] {args.mlp}.msgpack not found: the MLP variant is left out", flush=True)

    own, both, J = {}, {}, dict(sets=dict(submitted_test=int(len(old_test)), submitted_dropped=int(dropped),
                                          new_test=int(len(new_test)), common=int(len(common))))
    for name, (predict, tracks) in predictors.items():
        d = score(raw, tracks, predict)
        own[name] = summarise(d, t_launch)
        m = np.isin(d["track"], common)
        both[name] = summarise({k: v[m] for k, v in d.items()}, t_launch)
        st = own[name]["ages >= 0.1 Gyr"]["Prot"]
        print(f"[{name}] {len(tracks)} tracks, {len(d['age'])} raw rows | log Prot, ages >= 0.1 Gyr: "
              f"q50 {st['q50']:.4f} q90 {st['q90']:.4f} q99 {st['q99']:.4f} max {st['max']:.3f}", flush=True)
    J["own_test_tracks"], J["common_test_tracks"] = own, both

    lines = ["Final predictions against the raw Rotevol rows (master_Prot0.dat)",
             "|prediction - Rotevol| in dex, at the ages of the Rotevol rows; regular tracks; q50 / q90 / q99",
             f"Submitted emulator: {len(old_test)} test tracks of its own split. New emulator and its comparison versions: {len(new_test)} test tracks of the new split.",
             "new emulator = the fused time model and one output model for all seven outputs (official); see the top of compare_final_v2.py for the others.",
             ""]
    for label in ("ages >= 0.1 Gyr", "ages >= 1 Gyr", "50 Myr - 0.1 Gyr", "before 50 Myr", "all ages",
                  "ages >= 0.1 Gyr, fully convective transition"):
        lines += [table(own, label), ""]
    lines += [f"Like-for-like check: the {len(common)} tracks that are test tracks of both splits", ""]
    for label in ("ages >= 0.1 Gyr", "all ages"):
        lines += [table(both, label), ""]
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "final_comparison.txt"), "w") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "final_comparison.json"), "w") as fh:
        json.dump(J, fh, indent=1)
    print("saved", os.path.join(args.out, "final_comparison.txt"))


if __name__ == "__main__":
    main()
