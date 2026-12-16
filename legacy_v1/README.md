# StellarEv_emulator, first version

> This folder is the first version of the emulator, kept as it was released. The current version is described in the
> [README one level up](../README.md). Run the scripts below from inside this folder: they look for `checkpoints_new/`
> in the folder they are run from. `data_maker.py` looks for the raw table one directory above this folder, which is now
> the top of the repository, or at `STELLAREV_DATA`.

Fast emulator for a 7-dimensional stellar-evolution output vector as a function of **5 initial-condition (IC) parameters** and **time**.

The emulator is built as a **Neural Operator / DeepONet-style model** evaluated on an internal fixed grid, plus a learned **time-mapping model**. In practice, you provide:

- **IC**: a vector of length **5**
- **t_phys**: one or more **physical times**

and you get back:

- **y(t)**: a vector of length **7** (or a batch of them), in physical units (after de-scaling).

---

## Which inference script should I use?

This repository provides **two user-facing inference scripts**, optimized for different time regimes:

- **`make_inferences_log.py`** → **best at early times** (small `t_phys`)
  - Uses a log-time treatment to better resolve early-time dynamics.

- **`make_inferences_diff.py`** → **best at late times** (large `t_phys`)
  - Uses a time model that stays accurate when the system evolves slowly and late-time precision matters.

A simple rule of thumb:
- If your science depends on **early evolution** (small times / rapid transients), start with `make_inferences_log.py`.
- If your science depends on **late evolution** (large times / slow drift), start with `make_inferences_diff.py`.

On the test set the two variants cross over at **~1 Gyr**: below it the log variant is more
accurate (by up to a factor ~40 in the 1-30 Myr range), between 1 and 5 Gyr they are equivalent,
above 5 Gyr the diff variant is more accurate by a factor 2-3. See *Accuracy* below.

You can also run both and stitch results if you want a single curve spanning the full time range.

---

## Model I/O

### Inputs

- `IC`: shape `(5,)` or `(B, 5)` for a batch, `float32`
- `t_phys`: scalar or array of shape `(T,)` (physical query times, in **Gyr**)

The 5 initial-condition parameters, **in this exact order**, are:

| idx | name    | meaning                                                                 | units         |
|-----|---------|-------------------------------------------------------------------------|---------------|
| 0   | `Mstar` | stellar mass                                                            | M<sub>☉</sub> |
| 1   | `FeH`   | metallicity `[Fe/H]`                                                    | dex           |
| 2   | `PMMA`  | rotational-evolution parameter — mass loss vs. angular velocity: `dM/dt ∝ ω^PMMA` | dimensionless |
| 3   | `PMMB`  | rotational-evolution parameter — magnetic field vs. angular velocity: `B ∝ ω^PMMB` | dimensionless |
| 4   | `PMMM`  | rotational-evolution parameter — angular-momentum coupling `m`: `dJ/dt ∝ B^(4m) · (dM/dt)^(1−2m)` | dimensionless |

`Mstar`/`FeH` set the stellar model; `PMMA`/`PMMB`/`PMMM` are the Rotevol
angular-momentum-evolution scaling exponents. Example (from the scripts):
`IC = [1.0, 0.1, 1.5, 2.1, 0.3]`.

> **Tip:** To reproduce a Skumanich spin-down index, set `PMMA = 2`,
> `PMMB = 1`, and `PMMM = 0.22`.

#### ⚠️ Training-set boundaries (valid input domain)

The emulator was trained on **4320 simulations** sampled on a **discrete grid**.
Predictions are only reliable **inside** the ranges below — the model
**interpolates** within the sampled grid, and **extrapolating outside these
ranges (or far from the sampled grid points) is not safe** and can give
non-physical results.

| idx | param   | min | max | sampled grid values                    |
|-----|---------|-----|-----|----------------------------------------|
| 0   | `Mstar` | 0.2 | 1.4 | 0.2 → 1.3 in steps of 0.05, then 1.4 (M<sub>☉</sub>) |
| 1   | `FeH`   | 0.0 | 0.2 | 0.0, 0.1, 0.2 (dex)                    |
| 2   | `PMMA`  | 1.0 | 2.0 | 1.0, 2.0                               |
| 3   | `PMMB`  | 0.5 | 5.0 | 0.5, 1.0, 2.0, 3.0, 4.0, 5.0          |
| 4   | `PMMM`  | 0.1 | 0.5 | 0.1, 0.2, 0.3, 0.4, 0.5               |

- **Physical time `t_phys`**: the training tracks span roughly
  **1.1×10⁻⁶ Gyr to 13.8 Gyr**. The exact valid time window is
  IC-dependent; the inference scripts warn when a requested time falls outside
  the model's predicted range for a given IC.

### Outputs (7 channels)

The emulator returns **7 predicted quantities** per query time, **in this exact order**:

| idx | name       | meaning                        | units                    |
|-----|------------|--------------------------------|--------------------------|
| 0   | `logTeff`  | effective surface temperature  | log₁₀(K)                 |
| 1   | `Prot`     | rotation period                | days                     |
| 2   | `Bcoronal` | coronal magnetic field strength| B / B<sub>☉</sub> (dimensionless) |
| 3   | `Patm`     | photospheric pressure          | cgs                      |
| 4   | `tau_cz`   | convective turnover time       | s                        |
| 5   | `dMdt`     | mass-loss rate                 | M<sub>☉</sub>/yr         |
| 6   | `luminosity` | stellar luminosity           | L<sub>☉</sub>            |

(These match the `output_cols` list in `data_maker.py` and the `OUTPUT_NAMES`
labels in the inference scripts.)

---

## Quickstart

### 1) Create an environment
You need Python + JAX + Flax (GPU optional but recommended):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install jax jaxlib flax optax numpy scipy matplotlib autocvd
```

> If you use CUDA, install the correct JAX build for your CUDA version (see JAX docs).

### 2) Run one of the inference scripts

```bash
python make_inferences_log.py
# or
python make_inferences_diff.py
```

Each script contains an example section where you set:
- `ic_single = np.array([...], dtype=np.float32)`  (length 5)
- `user_time = np.array([...], dtype=np.float64)`  (physical times)

---

## Using the emulator from Python

Both scripts expose a `CombinedPredictor` class. Example:

```python
import numpy as np
from make_inferences_log import CombinedPredictor  # early-time
# from make_inferences_diff import CombinedPredictor  # late-time

pred = CombinedPredictor(output_mode="physical")

ic = np.array([1.0, 0.1, 1.5, 2.1, 0.3], dtype=np.float32)  # (5,)
tq = np.array([1e-4, 1e-2, 1e0], dtype=np.float64)

y = pred.predict(ic, target_time=tq)  # returns 7 outputs per query time
```

---

## Model checkpoints (too large for GitHub)

The trained checkpoint folders are **not stored in this repository** because they exceed GitHub’s 100 MB file limit.

Instead:
- They are stored on **Zenodo**.
- The inference scripts include a loader that:
  1) tries to load from a **local path** (fast, offline),
  2) otherwise **downloads** the corresponding `.zip` from Zenodo,
  3) extracts it into the expected checkpoint folder structure,
  4) restores the Flax/JAX checkpoint.

Zenodo record (concept DOI, always resolves to the latest version):
```
https://zenodo.org/records/19736518
```
Versions: **v2** (record 22708204, 2026-09-11) ships the Optuna-best time-diff model (latent 816, 8 layers, silu),
which is what `make_inferences_diff.py` now expects. **v1** (record 19736519, 2026-04-24) had a
smaller time-diff model (latent 138); the output and time (log) models are identical in both.

> If you downloaded the checkpoints **before 2026-09-11**, delete
> `checkpoints_new/deeponet_params_new_log15_time_diff/` and re-run: the loader will fetch the
> v2 bundle. Loading the old folder with the new code fails with a `ScopeParamShapeError` on
> `grid_basis` (expected `(3999, 816)`, found `(3999, 138)`).

### Expected local layout
```
checkpoints_new/
  deeponet_params_new_log15_output/
    checkpoint_0/...
  deeponet_params_new_log15_time/
    checkpoint_0/...
  deeponet_params_new_log15_time_diff/
    checkpoint_0/...
```

- `make_inferences_log.py` uses **output** + **time** (`..._time`)
- `make_inferences_diff.py` uses **output** + **time_diff** (`..._time_diff`)

If you already have the checkpoints locally, place them under `checkpoints_new/` and the scripts will not download anything.

---

## Performance

Measured 2026-09-11 on one NVIDIA A100 (40 GB) and an AMD EPYC 7452 CPU with JAX 0.11,
for a solar-mass star, using `bench_emulator.py`. Each `CombinedPredictor.predict` call returns
the full 7-channel track on the 3999-point internal grid plus the age axis (out to ~13 Gyr).
Both predictors `jax.jit` their network forward pass at load time. One-off costs are excluded:
model loading (~6 s) and first-call compilation (~1 s per new batch shape).

| mode (log variant)               | per star, GPU | per star, CPU |
|----------------------------------|--------------:|--------------:|
| single star                      |        3.1 ms |        7.5 ms |
| single star + age query          |        3.5 ms |        8.3 ms |
| batch of 1000 stars              |       0.16 ms |       0.33 ms |
| network forward only (2 models)  |       0.71 ms |        6.6 ms |

The diff variant (`make_inferences_diff.py`) times within noise of the log variant: 3.4-4.4 ms per
single star and 0.19 ms per star in a batch of 1000 on the GPU, for both the v1 and v2 time-diff models.

**Speed-up over the physical code.** Reference timings for a 1 M☉ star evolved to 9.5 Gyr
(stopping at central X_H < 10⁻³): non-rotating YREC track 100.2 s + rotevol 0.15 s = **100.4 s**;
full YREC model with rotation **142.0 s** (single run, one CPU).

| emulator mode (GPU)     | vs YREC + rotevol (100.4 s) | vs rotating YREC (142.0 s) |
|-------------------------|----------------------------:|---------------------------:|
| single star             |                    ~3 × 10⁴ |                 ~4.6 × 10⁴ |
| batch of 1000, per star |                    ~6 × 10⁵ |                   ~9 × 10⁵ |

Round numbers: four orders of magnitude for single-star latency, five to six for batched
throughput. Reproduce with

```bash
python bench_emulator.py gpu log    # or: cpu | diff
```

---

## Accuracy

The two combined emulators (time model + output model) are validated against the held-out
**test set** (10 % of the 4320 tracks, 432 stars, split seed 0). For every test star the emulator
is run once, its predicted age axis is inverted, and the 7 outputs are evaluated at the **true age
of every grid point**, so the errors below include both the time-model and the output-model error.
All 7 channels are compared in log₁₀, i.e. errors are in **dex**.

Grid points where the reference age is repeated (the padded ends of the preprocessed tracks,
12.9 % of all test points) are excluded from the age-binned statistics: there the age→output
mapping is degenerate and an "error at the true age" is not defined.

### Scripts

| script | what it does | output folder |
|--------|--------------|---------------|
| `compare_log.py`  | log variant vs. data: 10 example tracks, HR diagram, error histogram, q90 per age bin (+ per-point error dump `errors_log.npz`) | `plots/plots_combined_compare/` |
| `compare_diff.py` | same for the diff variant, plus a t(u) time-map check | `plots/plots_compare_diff/` |
| `plot_q90_log_vs_diff.py` | 7-panel figure, q90 vs. age, log vs. diff (reads the two `q90_per_age_bin_*.csv`) | `plots/plots_compare_log_vs_diff/` |
| `plot_q90_pooled_log_vs_diff.py` | single-panel figure, q90 pooled over all channels vs. age, log axis below 1 Gyr and linear above (reads the two `errors_*.npz`) | `plots/plots_compare_log_vs_diff/` |
| `error_stats.py` | shared helpers (log-binned histogram, padding mask, q90 per age bin, CSV/npz export) | – |

`compare_*.py` need a GPU/CPU with the checkpoints; the two `plot_q90_*` scripts only read the
tables/dumps they write and run in seconds. Run them in this order:

```bash
python compare_log.py
python compare_diff.py
python plot_q90_log_vs_diff.py
python plot_q90_pooled_log_vs_diff.py
```

### Results

90th percentile of |error| pooled over all channels, log variant (solid) vs. diff variant (dashed):

![q90 pooled over channels vs age](plots/plots_compare_log_vs_diff/q90_pooled_vs_age_log_vs_diff.png)

Per channel:

![q90 per channel vs age](plots/plots_compare_log_vs_diff/q90_vs_age_log_vs_diff.png)

A LaTeX caption for the pooled figure is in
`plots/plots_compare_log_vs_diff/q90_pooled_vs_age_log_vs_diff_caption.tex`.

Per-variant diagnostics (example tracks, HR diagram, error histogram):
`plots/plots_combined_compare/` (log) and `plots/plots_compare_diff/` (diff).

---

## Notes & troubleshooting

- **GPU selection**: the scripts call `autocvd(num_gpus=1)` at import to pick a free GPU,
  but only if `CUDA_VISIBLE_DEVICES` is not already set. To force a device, or to run on CPU:
  ```bash
  CUDA_VISIBLE_DEVICES=0 python make_inferences_log.py   # specific GPU
  CUDA_VISIBLE_DEVICES="" python make_inferences_log.py  # CPU only
  ```
- **First call per batch shape** takes ~1 s extra: the network forward pass is `jax.jit`-compiled
  once per distinct input batch size. Repeated calls with the same shape are fast (see *Performance*).
- **First run can be slow** if it has to download and extract checkpoints.
- **Re-running the preprocessing** (`data_maker.py`, only needed to rebuild the training set) expects
  the raw AMANDA/rotevol table `master_Prot0.dat` one directory above the repo. Point it elsewhere with
  ```bash
  STELLAREV_DATA=/path/to/master_Prot0.dat python data_maker.py
  ```
- If Zenodo filenames change, update the configuration used by `params_loader.py`.

---
