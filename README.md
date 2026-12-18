# StellarEv_emulator

A fast, differentiable emulator of the rotational evolution of low-mass stars: Rotevol spin-down on
non-rotating YREC structure tracks. Given a star and an age it returns seven quantities, and it is written
in JAX, so it runs under `jit`, `vmap` and `grad`.

This is **version 2** of the emulator. The first version, with its own README, is in
[`legacy_v1/`](legacy_v1/).

> **The model bundle of version 2 is not on Zenodo yet.** Until it is uploaded, the quick start below stops
> with a message that the bundle is missing. See [The model bundle](#the-model-bundle).

| | |
|---|---|
| Inputs | mass, [Fe/H], the three wind-braking parameters `PMMA` (a), `PMMB` (b), `PMMM` (m), and an age |
| Outputs | Teff, Prot, coronal field, photospheric pressure, convective turnover time, mass-loss rate, luminosity |
| Model | a time model (age to pseudo-time) and one output model (a DeepONet) for all seven outputs |
| Accuracy | Prot within 0.008 dex of Rotevol for 90% of the test rows at ages above 0.1 Gyr ([Accuracy](#accuracy)) |
| Speed | about 2 ms for a full track on one CPU core; 0.35 μs per star for batched single-age queries on a GPU |

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # tested versions; see "Installation" for a minimal set
python make_inferences_v2.py             # downloads the model (10 MB) on first use and prints an example
```

From Python:

```python
import numpy as np
from make_inferences_v2 import CombinedPredictor

predictor = CombinedPredictor()                         # loads the model bundle

ic = np.array([1.0, 0.0, 1.5, 2.1, 0.3])                # M, [Fe/H], PMMA, PMMB, PMMM (one star, or a batch (n, 5))
res = predictor.predict(ic, target_time=[0.6, 2.5, 4.57])   # ages in Gyr

res["query_output"]            # (1, 3, 7)  log10 of the seven outputs at the three ages
res["in_range"]                # (1, 3)     False where the query lies outside what the model was trained on
res["time_physical_native"]    # (1, 3001)  ages of the whole track on the internal grid
res["output_native"]           # (1, 3001, 7)
```

For this star (1 M☉, solar metallicity) the emulator gives Teff = 5746 K, Prot = 13.9 d and L = 1.02 L☉ at
4.57 Gyr. `CombinedPredictor(output_mode="linear")` returns the quantities themselves instead of their
logarithms, and `predict(..., native=False)` skips the full tracks when only `target_time` is needed.

---

## Inputs

`ic` has shape `(5,)` or `(batch, 5)`, in this order:

| idx | name | meaning | training grid |
|---|---|---|---|
| 0 | `Mstar` | stellar mass (M☉) | 0.20 to 1.30 in steps of 0.05 |
| 1 | `FeH` | metallicity [Fe/H] (dex) | 0.0, 0.1, 0.2 |
| 2 | `PMMA` (a) | mass loss against angular velocity, `dM/dt ∝ ω^a` | 1, 2 |
| 3 | `PMMB` (b) | magnetic field against angular velocity, `B ∝ ω^b` | 0.5, 1, 2, 3, 4, 5 |
| 4 | `PMMM` (m) | angular-momentum coupling, `dJ/dt ∝ B^(4m) (dM/dt)^(1−2m)` | 0.1, 0.2, 0.3, 0.4, 0.5 |

Ages are in Gyr. A track starts at 3 kyr and ends at 13.8 Gyr or at the end of the main sequence (central
hydrogen below 10⁻⁴), whichever comes first.

**Nothing is extrapolated silently.** Mass, metallicity, age and each wind parameter are clipped to the
ranges above, and `res["in_range"]` is `False` for every query that was clipped.

Three properties of the training data that matter when you use the emulator:

- **Rotation starts at 50 Myr.** Before that age the period of every track is its constant launch period.
- **Periods depend on a and b only through `c = 4mb + a − 2ma`.** Two stars with the same mass, metallicity,
  m and c have the same Prot at every age; they differ in the coronal field and the mass-loss rate.
- **One launch condition.** The tracks use the launch-period column set labelled "mid" in the Rotevol table.

## Outputs

Seven channels, in this order (`res["channels"]`). The default `output_mode="physical"` returns log₁₀ values.

| idx | channel | quantity | unit of the quantity |
|---|---|---|---|
| 0 | `logTeff` | effective temperature | K |
| 1 | `logProt` | rotation period | d |
| 2 | `logBcor` | coronal magnetic field | B☉ |
| 3 | `logPatm` | photospheric pressure | cgs |
| 4 | `logtau_cz` | convective turnover time | s |
| 5 | `logMdot` | mass-loss rate | as in the Rotevol table |
| 6 | `logL` | luminosity | L☉ |

---

## How it works

The layout is the one of the first version, a time model followed by an output model, with three changes.

1. **Pseudo-time.** Every track is resampled on 3001 nodes of a pseudo-time `u` in [0, 1] that follows where
   the Rotevol rows are dense, so that fast and slow phases get comparable resolution.
2. **One time model.** A network with inputs (M, [Fe/H]) gives the age of every node. It predicts positive
   increments of log age and adds them up, so age increases with `u` by construction: nothing is sorted and
   there is no age threshold between models. An age is turned into a pseudo-time by inverting this curve.
3. **One output model.** A DeepONet returns the seven outputs from (M, [Fe/H], a, b, m) and the pseudo-time.
   Its trunk is a learned table over the nodes, read linearly between them.

The whole prediction is one JAX function, `predictor.emulator.predict(M, feh, a, b, m, age)`.

---

## Accuracy

Final predictions (star parameters and a physical age in, seven outputs out) against the rows of the raw
Rotevol table, on test tracks that were not used for training. |error| in dex, ages ≥ 0.1 Gyr:
median / 90th / 99th percentile.

| Output | Version 2 (407 test tracks) | First version, log-time variant (413 test tracks) |
|---|---|---|
| Prot | 0.0022 / 0.0076 / 0.024 | 0.0170 / 0.0585 / 0.204 |
| Bcor | 0.0055 / 0.0189 / 0.068 | 0.0319 / 0.1122 / 0.442 |
| Mdot | 0.0034 / 0.0132 / 0.049 | 0.0144 / 0.0528 / 0.176 |
| tau_cz | 0.0009 / 0.0034 / 0.020 | 0.0097 / 0.0342 / 0.110 |
| L | 0.0008 / 0.0028 / 0.011 | 0.0067 / 0.0225 / 0.059 |
| Patm | 0.0004 / 0.0014 / 0.006 | 0.0039 / 0.0125 / 0.036 |
| Teff | 0.0001 / 0.0003 / 0.001 | 0.0005 / 0.0015 / 0.004 |

The full table, with other age ranges and the comparison versions, is
[`evaluation_v2/final_comparison.txt`](evaluation_v2/final_comparison.txt).

**Between grid values the error is larger.** Each value of a parameter was left out of training in turn and
the emulator tested on it, which puts the test at twice the grid spacing. Prot, ages ≥ 0.1 Gyr
([`evaluation_v2_single/raw_report.txt`](evaluation_v2_single/raw_report.txt)):

| Test | Prot, median / 90th / 99th percentile (dex) |
|---|---|
| Random test tracks (all grid values seen) | 0.0022 / 0.0076 / 0.024 |
| Held-out mass (21 masses in turn) | 0.0098 / 0.046 / 0.23 |
| Held-out [Fe/H] (0.1) | 0.0084 / 0.032 / 0.076 |
| Held-out b (1, 2, 3, 4 in turn) | 0.0067 / 0.030 / 0.13 |
| Held-out m (0.2, 0.3, 0.4 in turn) | 0.0048 / 0.025 / 0.14 |

Known weak points:

- **Masses of 0.25–0.45 M☉ and 0.85–1.00 M☉** interpolate worst (90th percentile of 0.04 to 0.47 dex for a
  held-out mass). The convective turnover time jumps at the fully convective boundary near 0.35 M☉, and
  tracks start to reach the end of the main sequence near 0.9 M☉.
- **Between b = 1 and b = 3** Prot changes fastest and the grid is coarse.
- **Just after 50 Myr** the error is larger: Prot 0.003 / 0.017 / 0.085 dex between 50 Myr and 0.1 Gyr.
- **Teff, L, Patm and tau_cz do not depend on the wind parameters in Rotevol, but the emulator takes them as
  inputs for every output.** At grid values its luminosity varies by 0.004 dex (median) across wind
  parameters at fixed star and age; between grid values by 0.01 to 0.05 dex.

![error in log Prot against age](evaluation_v2_single/fig_prot_error_vs_age.png)

---

## Gradients and inference

```python
import jax
f = predictor.emulator.predict                    # (M, feh, a, b, m, age) -> (7,) log10 outputs
jax.jacfwd(f, argnums=(2, 3, 4))(1.0, 0.0, 1.5, 2.1, 0.3, 4.57)     # derivatives with respect to a, b, m
```

Derivatives from JAX agree with finite differences of the emulator to 4 × 10⁻⁸
(`check_gradients_v2.py`, [`inference_v2/gradient_check_random.txt`](inference_v2/gradient_check_random.txt)).

`mock_inference_v2.py` recovers wind parameters from mock clusters with NUTS (NumPyro): 15 stars of 0.40 to
1.10 M☉ with Rotevol periods and 5% noise, 48 clusters per test, 20 noise realisations each. Full tables are
in [`inference_v2/report.txt`](inference_v2/report.txt). In short:

- **Periods constrain c and m.** They say nothing about a on its own: with a free, its posterior equals its
  prior.
- **When the true parameters sit at grid values the posteriors are right.** c is recovered to 0.6%, and the
  68% and 95% intervals contain the truth in 66% and 94% of the fits.
- **When they lie between grid values (tested at twice the grid spacing) the posteriors are too narrow.**
  c is 1.5 to 1.7% off for a posterior width of 1.2 to 1.6%. Adding the emulator error to the likelihood,
  taken from the held-out tests, repairs this for m and for b outside the range 1 to 3.
- **Masses and age can be free as well** (18 parameters): at grid values c is recovered to 0.8% and the
  masses to 0.016 M☉.
- **With all seven outputs observed, every input can be free** (20 parameters; one mock cluster, one noise
  realisation, 5% noise on each output and 0.007 dex on Teff): [Fe/H] is recovered to 0.004, a and b to
  0.01 each, m to 0.01 to 0.02, the age to 0.1 Gyr at 0.6 Gyr and the masses to 0.005 M☉
  (`inference_v2/fit_all_outputs.png`; `corner_all_inputs.png` is the corner plot of all 20 parameters). This is an
  idealised case: coronal field, mass-loss rate, turnover
  time and photospheric pressure are not measured to 5% for real stars.

The figures in `inference_v2/` read from the observables to the inputs of the emulator. The first one below
shows every input that was fitted against its true value, for the released emulator: b and m (and a, when it
is left free) from rotation periods alone, and the masses, the age, b and m from Teff and rotation periods.
The second shows one fit in full: the observed periods, the posterior of the free inputs, and what each of
the six inputs was in that fit. `recovery.png` and `coverage.png` repeat the comparison between grid
values, and `fit_*.png` are the other single fits.

![every fitted input of the emulator, recovered against its true value](inference_v2/inputs_recovered.png)

![one fit: observed rotation periods, posterior of b and m, and the six inputs](inference_v2/fit_grid_values.png)

---

## Speed

Measured with `bench_emulator_v2.py` in single precision on an AMD EPYC 7452 and an NVIDIA A100, on a
shared machine. One-off costs (loading, first-call compilation) are excluded.

| | 1 CPU core | GPU |
|---|---|---|
| Full track (3001 nodes, 7 outputs), one star | 1.9 ms | 2.2 ms |
| Full track, per star in a batch of 1000 | 0.85 ms | 57 μs |
| One age, one star | 0.87 ms | 2.9 ms |
| One age, per star in a batch of 100 000 | 0.20 ms | 0.35 μs |
| Jacobian of all outputs, one star | 1.4 ms | 0.61 ms |

For reference, Rotevol alone takes 0.15 s for one track on a precomputed structure track, and the
non-rotating YREC track it runs on takes about 100 s.

---

## Installation

Python 3.12 or later. For predictions you need `jax`, `flax`, `numpy` and `scipy`. Training also needs
`optax` and `optuna`, the mock inference `numpyro`, the figures `matplotlib`, and rebuilding the dataset
`pandas`. `requirements.txt` lists the versions everything here was run with (JAX 0.11.0, Flax 0.12.8).

JAX runs on the CPU unless you ask for a GPU. For the predictor set `STELLAREV_DEVICE=gpu` before importing
`make_inferences_v2`. The training and evaluation scripts use a GPU unless you pass `--cpu`. In both cases
the GPU is chosen with [`autocvd`](https://pypi.org/project/autocvd/), which waits for a free one; if you
have set `CUDA_VISIBLE_DEVICES` yourself the predictor leaves it alone.

### The model bundle

**Status: not uploaded yet.** The archive will be published as the next version of the Zenodo record below.
Until then the automatic download is switched off and the bundle has to be on disk.

The trained model is not in this repository. It is one archive, `stellarev_v2_mid_single.zip` (10 MB, MD5
`b52993f44cc41b7560404de79810b574`), on Zenodo in the record that also holds the checkpoints of the first
version:

```
https://zenodo.org/records/19736518
```

`CombinedPredictor()` downloads it into `release_v2/stellarev_v2_mid_single/` on first use and checks the
MD5 sum. To install it by hand, unpack the archive into that folder; to use a mirror or a local copy, set
`STELLAREV_BUNDLE_URL` to its address.

---

## Reproducing the results

The raw Rotevol table (`master_Prot0.dat`, 4.5 GB) is not distributed with this repository, and every step
below starts from it. With the table one directory above the repository:

```bash
python data_maker_v2.py                 # dataset on the pseudo-time grid and the fixed splits -> preprocessing_v2/
python check_data_v2.py                 # checks of the dataset
python train_time_v2.py fit             # the time model
python train_single_v2.py train         # the output model on the random split
python train_single_v2.py folds --config models_v2_kde/config_single.json     # all 30 splits
python emulator_single_v2.py            # export the model bundle -> release_v2/
python evaluate_raw_v2.py               # final error against the raw rows, every split
python report_v2.py                     # tables and figures -> evaluation_v2_single/
python compare_final_v2.py              # version 2 against the first version, same measure
python check_gradients_v2.py            # gradients against finite differences and against Rotevol
python mock_inference_v2.py sweep --set grid       # mock clusters; also heldout_b, heldout_m, corner
python mock_inference_v2.py report      # tables and figures -> inference_v2/
```

Every script explains its options in its first lines and with `--help`.

## Files

| Group | Files |
|---|---|
| Use the emulator | `make_inferences_v2.py` (predictor), `emulator_single_v2.py` (the JAX function and the bundle), `arch_single_don.py` (output model), `agemap_v2.py` (time model), `pseudotime.py` |
| Data | `data_maker_v2.py`, `dataset_v2.py`, `check_data_v2.py` |
| Training | `train_time_v2.py`, `train_single_v2.py`, `models_v2_kde/config_single.json` |
| Evaluation | `evaluate_v2.py`, `evaluate_raw_v2.py`, `report_v2.py`, `compare_final_v2.py`, `check_offgrid_a_v2.py`, `bench_emulator_v2.py` |
| Gradients and inference | `check_gradients_v2.py`, `mock_inference_v2.py`, `mock_report_v2.py`, `mock_figures_v2.py` |
| Tests | `test_emulator_single_v2.py` |
| Results | `evaluation_v2_single/` (the emulator on all splits), `evaluation_v2/` (comparison versions, and `final_comparison.txt`), `inference_v2/` |
| Comparison versions | `emulator_v2.py`, `structure_v2.py`, `wind_relations_v2.py`, `arch_prot_don.py`, `train_prot_v2.py`, `run_folds_v2.py`, `prot_baseline_v2.py`, `mlp_baseline_v2.py`, `test_emulator_v2.py`, `models_v2_kde/config_final.json` |
| First version | `legacy_v1/` |

The comparison versions are other ways of building the emulator that were evaluated against it: structure
tables with a network for Prot only and closed-form wind relations, plain interpolation of the grid, and a
plain MLP in physical age. They are not needed to use the emulator, but the emulator's code imports shared
helpers from `emulator_v2.py`, `wind_relations_v2.py` and `train_prot_v2.py`, so keep the files together.
Their trained models are not distributed.

## Tests

```bash
python test_emulator_single_v2.py       # or: pytest test_emulator_single_v2.py
```

13 tests, on the CPU. They need the model bundle; two of them also need the dataset and are skipped
without it.

## Licence

GNU General Public License v3.0, see [`LICENSE`](LICENSE).
