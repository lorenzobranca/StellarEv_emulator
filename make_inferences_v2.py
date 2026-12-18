"""StellarEV emulator v2: the user-facing predictor, with the call style of the first release.

The model has the layout of the first release: a time model turns an age into a pseudo-time, and one
output model returns the seven outputs at that pseudo-time (emulator_single_v2.py).

    from make_inferences_v2 import CombinedPredictor

    predictor = CombinedPredictor()                              # loads the model bundle (about 10 MB)
    ic = np.array([1.0, 0.0, 1.5, 2.1, 0.3])                     # M, [Fe/H], PMMA, PMMB, PMMM (one star or a batch)
    res = predictor.predict(ic)                                  # whole track on the pseudo-time grid
    res = predictor.predict(ic, target_time=[0.6, 2.5, 4.57])    # plus the outputs at these ages (Gyr)

    res["time_physical_native"]   (batch, N)        ages of the grid nodes, Gyr
    res["output_native"]          (batch, N, 7)     outputs on the grid
    res["query_output"]           (batch, n_t, 7)   outputs at the requested ages
    res["in_range"]               (batch, n_t)      False where the query is outside the grid, the track,
                                                    or the wind-parameter region the model was trained on

Channels (res["channels"]): logTeff, logProt, logBcor, logPatm, logtau_cz, logMdot, logL.
output_mode="physical" (default) returns log10 values, as "physical" did in the first release;
output_mode="linear" returns Teff [K], Prot [d], Bcor [Bsun], Patm [cgs], tau_cz [s], Mdot, L [Lsun].

For gradients and samplers use the JAX function underneath, which takes scalars and works under
jit, vmap and grad:

    f = predictor.emulator.predict            # (M, feh, a, b, m, age) -> (7,) log10 outputs
    jax.jacfwd(f, argnums=(2, 3, 4))(1.0, 0.0, 1.5, 2.1, 0.3, 4.57)

Differences from the first release (make_inferences_log.py / make_inferences_diff.py):
  * one time model instead of two (log-time and time-increment): it is monotone by construction, so
    ages are never sorted and there is no age threshold between models;
  * no "scaled" output mode and no time_scaled keys: there is no global scaler;
  * queries outside the grid are clipped to it and flagged in res["in_range"] instead of extrapolated
    (each of a, b and m is tested against the range of the training grid);
  * pass native=False to skip the full tracks when only target_time is needed;
  * large batches are processed in pieces (track_chunk stars for full tracks, query_chunk for ages) to
    bound memory; the result is the same.

CombinedPredictor(bundle_dir=HYBRID_BUNDLE) loads the comparison version instead: structure tables, a
network for Prot only, and Bcor and Mdot from the closed-form wind relations (emulator_v2.py).

Device. JAX runs on the CPU unless you ask for a GPU: set STELLAREV_DEVICE=gpu before importing this
module and it calls autocvd in its default mode, which waits for a completely free GPU. If you have
already set CUDA_VISIBLE_DEVICES or JAX_PLATFORMS yourself, they are left alone.
"""

import hashlib
import os
import sys
import urllib.request
import zipfile
from typing import Any, Dict, Optional, Union

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _select_device():
    choice = os.environ.get("STELLAREV_DEVICE", "").lower()
    if choice not in ("", "cpu", "gpu"):
        raise ValueError("STELLAREV_DEVICE must be 'cpu' or 'gpu'")
    if choice == "gpu":
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            from autocvd import autocvd
            autocvd(num_gpus=1)          # default mode: blocks until a GPU is completely free
    elif choice == "cpu" or ("CUDA_VISIBLE_DEVICES" not in os.environ and "JAX_PLATFORMS" not in os.environ):
        os.environ["JAX_PLATFORMS"] = "cpu"


_select_device()

import jax                              # noqa: E402
import jax.numpy as jnp                 # noqa: E402

from emulator_v2 import CHANNELS, UNITS                                   # noqa: E402
from emulator_single_v2 import DEFAULT_BUNDLE, HYBRID_BUNDLE, load_bundle  # noqa: E402,F401

IC_DIM = 5
SAVE_DIR = os.path.join(HERE, "inference_results_v2")
# The model bundle (a zip holding bundle.json, output_params.msgpack, time_params.msgpack) is on Zenodo, as a
# version of the record that also holds the checkpoints of the first emulator (concept record 19736518).
# BUNDLE_ZENODO_RECORD is the id of the version with the bundle; while it is None the bundle has to be on disk.
# STELLAREV_BUNDLE_URL overrides the address (a mirror, or a local file:// URL).
BUNDLE_ARCHIVE = "stellarev_v2_mid_single.zip"
BUNDLE_MD5 = "b52993f44cc41b7560404de79810b574"      # of the archive written by `python emulator_single_v2.py --pack`
BUNDLE_ZENODO_CONCEPT = 19736518
BUNDLE_ZENODO_RECORD = 25384885          # version v3 of the record, published 2026-12-18 (DOI 10.5281/zenodo.25384885)
BUNDLE_ZENODO_URL = (f"https://zenodo.org/records/{BUNDLE_ZENODO_RECORD}/files/{BUNDLE_ARCHIVE}?download=1"
                     if BUNDLE_ZENODO_RECORD else None)


def ensure_bundle(directory=DEFAULT_BUNDLE, url=None, md5=None):
    """Return a directory that holds the bundle, downloading and unpacking it if it is missing. Without `url` the
    official bundle is fetched from STELLAREV_BUNDLE_URL or from Zenodo, and checked against its MD5 sum."""
    if url is None:
        url = os.environ.get("STELLAREV_BUNDLE_URL")
        if not url and os.path.abspath(directory) == os.path.abspath(DEFAULT_BUNDLE):
            url, md5 = BUNDLE_ZENODO_URL, BUNDLE_MD5

    def find(root):
        if os.path.isfile(os.path.join(root, "bundle.json")):
            return root
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):               # zip with one top-level folder
                if os.path.isfile(os.path.join(root, name, "bundle.json")):
                    return os.path.join(root, name)
        return None

    found = find(directory)
    if found:
        return found
    if not url:
        raise FileNotFoundError(
            f"no model bundle in {directory}. Download {BUNDLE_ARCHIVE} from https://zenodo.org/records/{BUNDLE_ZENODO_CONCEPT} "
            "(latest version) and unpack it there, or set STELLAREV_BUNDLE_URL to its address, or export a bundle with "
            "`python emulator_single_v2.py` (needs a trained model and the dataset).")
    os.makedirs(directory, exist_ok=True)
    archive = os.path.join(directory, "bundle_download.zip")
    print(f"[bundle] downloading {url}")
    with urllib.request.urlopen(url) as r, open(archive, "wb") as f:
        f.write(r.read())
    if md5:
        with open(archive, "rb") as f:
            found_md5 = hashlib.md5(f.read()).hexdigest()
        if found_md5 != md5:
            os.remove(archive)
            raise OSError(f"the file downloaded from {url} has MD5 {found_md5}, expected {md5}")
    with zipfile.ZipFile(archive) as z:
        z.extractall(directory)
    os.remove(archive)
    found = find(directory)
    if not found:
        raise FileNotFoundError(f"the downloaded archive holds no bundle.json (looked in {directory})")
    return found


def ensure_batch_ic(ic):
    ic = np.asarray(ic, dtype=np.float64)
    if ic.ndim == 1:
        ic = ic[None, :]
    if ic.ndim != 2 or ic.shape[1] != IC_DIM:
        raise ValueError(f"IC must have shape ({IC_DIM},) or (batch, {IC_DIM}): M, [Fe/H], PMMA, PMMB, PMMM; got {ic.shape}")
    return ic


def normalize_target_time(target_time, batch_size):
    if target_time is None:
        return None
    t = np.asarray(target_time, dtype=np.float64)
    if t.ndim == 0:
        t = t[None]
    if t.ndim == 1:
        t = np.broadcast_to(t[None, :], (batch_size, t.shape[0]))
    elif t.ndim != 2 or t.shape[0] != batch_size:
        raise ValueError(f"target_time must be a scalar, (n_times,) or (batch, n_times); got {t.shape} for batch {batch_size}")
    if np.any(t <= 0):
        raise ValueError("all query ages must be > 0 (Gyr)")
    return t


class CombinedPredictor:
    def __init__(self, output_mode: str = "physical", bundle_dir: Optional[str] = None,
                 track_chunk: int = 1000, query_chunk: int = 20000):
        if output_mode == "scaled":
            raise ValueError('the v2 emulator has no "scaled" outputs; use output_mode="physical" (log10) or "linear"')
        if output_mode not in ("physical", "linear"):
            raise ValueError('output_mode must be "physical" (log10 values) or "linear"')
        self.output_mode = output_mode
        self.track_chunk, self.query_chunk = int(track_chunk), int(query_chunk)
        self.emulator = emu = load_bundle(ensure_bundle(bundle_dir or DEFAULT_BUNDLE))
        self.channels, self.units = list(CHANNELS), dict(UNITS)
        self.n_eval = emu.n
        self.u_native = np.arange(emu.n) / (emu.n - 1)
        region = emu.grid if hasattr(emu, "grid") else emu.tab
        self.mass_range, self.feh_range = region.mass_range, region.feh_range

        def query(M, feh, a, b, m, ages):
            y, u, ok = jax.vmap(lambda t: emu.query(M, feh, a, b, m, t))(ages)
            return y, u, ok & emu.in_range_wind(a, b, m), jnp.clip(ages, emu.t_start, emu.end_age(M, feh))

        self._native = jax.jit(jax.vmap(emu.native_track))
        self._query = jax.jit(jax.vmap(query))

    @staticmethod
    def _in_chunks(fn, arrays, size):
        """Call fn on slices of at most `size` rows and join the outputs."""
        n = arrays[0].shape[0]
        if n <= size:
            return fn(*arrays)
        outs = [fn(*[a[i:i + size] for a in arrays]) for i in range(0, n, size)]
        return tuple(np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(len(outs[0])))

    def _convert(self, y):
        y = np.asarray(y, dtype=np.float64)
        return 10.0 ** y if self.output_mode == "linear" else y

    def predict(self, ic: Union[np.ndarray, list], target_time: Optional[Union[np.ndarray, list, float]] = None,
                native: bool = True) -> Dict[str, Any]:
        """ic: (5,) or (batch, 5) = M, [Fe/H], PMMA, PMMB, PMMM. target_time: ages in Gyr, a scalar,
        (n_times,) shared by the batch, or (batch, n_times). Returns a dict of numpy arrays."""
        ic = ensure_batch_ic(ic)
        batch = ic.shape[0]
        cols = [jnp.asarray(ic[:, k]) for k in range(IC_DIM)]
        res: Dict[str, Any] = dict(output_mode=self.output_mode, channels=self.channels,
                                   u_native=None, time_physical_native=None, output_native=None,
                                   requested_time_physical=None, query_u=None, query_output=None,
                                   query_time_physical=None, in_range=None)
        if native:
            age, y = self._in_chunks(self._native, cols, self.track_chunk)
            res["u_native"] = np.broadcast_to(self.u_native[None, :], (batch, self.n_eval))
            res["time_physical_native"] = np.asarray(age, dtype=np.float64)
            res["output_native"] = self._convert(y)
        t = normalize_target_time(target_time, batch)
        if t is not None:
            y, u, ok, t_used = self._in_chunks(self._query, [*cols, jnp.asarray(t)], self.query_chunk)
            res["requested_time_physical"] = t
            res["query_u"] = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
            res["query_output"] = self._convert(y)
            res["query_time_physical"] = np.asarray(t_used, dtype=np.float64)
            res["in_range"] = np.asarray(ok)
        return res

    def save_results(self, result: Dict[str, Any], filename: str = "predictions.npz"):
        os.makedirs(SAVE_DIR, exist_ok=True)
        path = os.path.join(SAVE_DIR, filename)
        np.savez(path, **{k: np.asarray(v) for k, v in result.items() if v is not None})
        return path


if __name__ == "__main__":
    predictor = CombinedPredictor()
    info = predictor.emulator.info
    print(f"bundle: {predictor.emulator.coordinate} pseudo-time, launch column set '{info.get('launch')}', masses {predictor.mass_range[0]:g}-{predictor.mass_range[1]:g} Msun, "
          f"[Fe/H] {predictor.feh_range[0]:g} to {predictor.feh_range[1]:g}, {predictor.n_eval} grid nodes, device {jax.devices()[0]}")

    ic_single = np.array([1.0, 0.0, 1.5, 2.1, 0.3])
    result_native = predictor.predict(ic_single)
    print("native track:", result_native["output_native"].shape, "ages", result_native["time_physical_native"][0, [0, -1]], "Gyr")
    print("saved", predictor.save_results(result_native, "native_curves.npz"))

    user_time = np.array([1e-4, 3e-2, 1e-1, 3e-1, 1e0, 4.57, 12.0])
    result_query = predictor.predict(ic_single, target_time=user_time, native=False)
    print("saved", predictor.save_results(result_query, "queried_outputs.npz"))
    print(f"\nM=1.0, [Fe/H]=0, (a, b, m) = (1.5, 2.1, 0.3); log10 outputs\n age [Gyr]  in range  " + "  ".join(f"{c:>9s}" for c in predictor.channels))
    for t, ok, row in zip(user_time, result_query["in_range"][0], result_query["query_output"][0]):
        print(f" {t:9.4g}  {str(bool(ok)):>8s}  " + "  ".join(f"{v:9.4f}" for v in row))
