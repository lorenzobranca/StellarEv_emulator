"""Time the v2 emulator through its user-facing wrapper (official bundle: a time model and one output model).

    taskset -c 20 python bench_emulator_v2.py cpu --tag cpu_1core      # one pinned core
    python bench_emulator_v2.py cpu --tag cpu_16core                   # as many cores as the process may use
    python bench_emulator_v2.py gpu --tag gpu                          # waits for a completely free GPU (autocvd)
    python bench_emulator_v2.py cpu --bundle release_v2/stellarev_v2_mid --tag cpu_hybrid       # comparison versions
    python bench_emulator_v2.py cpu --bundle release_v2/stellarev_v2_mid_anchored --tag cpu_anchored

Tags: the files bench_cpu_1core.json, bench_cpu_16core.json and bench_gpu.json in release_v2/ were made with the
comparison version (structure tables, Prot network, wind relations); use tags that start with "single_" for the
official bundle so that they are kept.

Reference runtimes (collaborator, 2026-09-11, 1 Msun, stop at X_H,c < 1e-3 at 9.5 Gyr):
    non-rotating YREC track 100.233 s + Rotevol 0.152 s = 100.385 s
The fair reference for the emulator is Rotevol alone: structure depends on mass and metallicity
only and can be tabulated, so what the emulator saves is the 0.152 s step, not the YREC run.

What is timed, after a warm-up call (medians, host transfer included as in the first release):
    full track     CombinedPredictor.predict(ic): all 7 outputs and the ages on the 3001-node grid.
                   This is what one Rotevol run delivers and what bench_emulator.py timed.
    point query    outputs at given ages only (native=False): what a likelihood evaluation needs.
    gradient       Jacobian of the 7 outputs with respect to the 6 inputs at one (star, age).
Single precision unless --x64 is given. Results are printed and saved to release_v2/bench_<tag>.json.
"""

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("device", choices=["cpu", "gpu"])
ap.add_argument("--tag", default=None)
ap.add_argument("--x64", action="store_true")
ap.add_argument("--gpu-wait", type=int, default=None, help="give up after this many seconds if no GPU becomes free")
ap.add_argument("--bundle", default=None, help="model bundle to time (default: the official one)")
ap.add_argument("--device-ready", action="store_true",
                help="the calling process has already selected and holds its device (used when one GPU job runs several steps)")
args = ap.parse_args()

if args.device_ready:
    pass
elif args.device == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
else:
    from autocvd import autocvd
    autocvd(num_gpus=1, timeout=args.gpu_wait)        # default mode: waits until a GPU is completely free
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
if args.x64:
    os.environ["JAX_ENABLE_X64"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                      # noqa: E402
import jax                              # noqa: E402
import jax.numpy as jnp                 # noqa: E402

T_ROTEVOL, T_YREC_PLUS = 0.152, 100.385
n_cores = len(os.sched_getaffinity(0))
tag = args.tag or (f"cpu_{n_cores}core" if args.device == "cpu" else "gpu")

t0 = time.perf_counter()
from make_inferences_v2 import CombinedPredictor     # noqa: E402
pred = CombinedPredictor(bundle_dir=args.bundle)
t_load = time.perf_counter() - t0
emu = pred.emulator
print(f"device={jax.devices()[0]} cores={n_cores} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r} "
      f"precision={'double' if args.x64 else 'single'} jax={jax.__version__}", flush=True)

ic = np.array([1.0, 0.0, 1.5, 2.1, 0.3])              # solar mass, solar metallicity, as in bench_emulator.py
age_q = np.array([9.5])


def bench(fn, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), float(np.min(ts))


def batch_ic(B):
    icb = np.tile(ic, (B, 1))
    icb[:, 0] = np.linspace(0.6, 1.3, B)
    return icb


res = dict(tag=tag, device=str(jax.devices()[0]), cores=n_cores, precision="double" if args.x64 else "single",
           jax=jax.__version__, coordinate=pred.emulator.coordinate, design=getattr(pred.emulator, "design", "hybrid"), grid_nodes=pred.n_eval, load_s=t_load, reference=dict(rotevol_s=T_ROTEVOL, yrec_plus_rotevol_s=T_YREC_PLUS))
reps = 50 if args.device == "gpu" else 30

t = time.perf_counter(); pred.predict(ic); res["first_call_s"] = time.perf_counter() - t
res["track_single_s"], _ = bench(lambda: pred.predict(ic), reps)
pred.predict(ic, target_time=age_q)
res["track_single_plus_query_s"], _ = bench(lambda: pred.predict(ic, target_time=age_q), reps)
for B in (100, 1000):
    icb = batch_ic(B)
    pred.predict(icb)
    res[f"track_batch{B}_per_star_s"] = bench(lambda: pred.predict(icb), 5)[0] / B

pred.predict(ic, target_time=age_q, native=False)
res["point_single_s"], _ = bench(lambda: pred.predict(ic, target_time=age_q, native=False), 200)
for B in (1000, 100000):
    icb = batch_ic(B)
    tq = np.linspace(0.06, 4.0, B)[:, None]
    pred.predict(icb, target_time=tq, native=False)
    res[f"point_batch{B}_per_star_s"] = bench(lambda: pred.predict(icb, target_time=tq, native=False), 5)[0] / B

jac = jax.jit(jax.jacfwd(lambda v: emu.predict(*v)))
q = jnp.asarray(np.r_[ic, 4.57])
jax.block_until_ready(jac(q))
res["gradient_single_s"], _ = bench(lambda: jax.block_until_ready(jac(q)), 200)
jacb = jax.jit(jax.vmap(jax.jacfwd(lambda v: emu.predict(*v))))
qb = jnp.asarray(np.column_stack([batch_ic(1000), np.linspace(0.06, 4.0, 1000)]))
jax.block_until_ready(jacb(qb))
res["gradient_batch1000_per_star_s"] = bench(lambda: jax.block_until_ready(jacb(qb)), 5)[0] / 1000

rows = [("full track, one star", "track_single_s"), ("full track + query at 9.5 Gyr, one star", "track_single_plus_query_s"),
        ("full track, batch of 100, per star", "track_batch100_per_star_s"), ("full track, batch of 1000, per star", "track_batch1000_per_star_s"),
        ("point query, one star and age", "point_single_s"), ("point query, batch of 1000, per star", "point_batch1000_per_star_s"),
        ("point query, batch of 100 000, per star", "point_batch100000_per_star_s"),
        ("Jacobian (7 x 6), one star and age", "gradient_single_s"), ("Jacobian, batch of 1000, per star", "gradient_batch1000_per_star_s")]
print(f"\nRESULT {tag}: load {t_load:.2f} s (one-off), first call with compilation {res['first_call_s']:.2f} s")
print(f"   {'mode':42s} {'time':>12s}   {'vs Rotevol alone':>17s}   {'vs YREC + Rotevol':>18s}")
for label, key in rows:
    v = res[key]
    unit = f"{v * 1e3:9.3f} ms" if v >= 1e-4 else f"{v * 1e6:9.2f} us"
    ratio = "" if key.startswith("gradient") else f"{T_ROTEVOL / v:17.0f}   {T_YREC_PLUS / v:18.2e}"
    print(f"   {label:42s} {unit:>12s}   {ratio}")
os.makedirs(os.path.join(HERE, "release_v2"), exist_ok=True)
path = os.path.join(HERE, "release_v2", f"bench_{tag}.json")
with open(path, "w") as f:
    json.dump(res, f, indent=1)
print(f"saved {path}")
