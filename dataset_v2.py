"""Loader for the v2 dataset written by data_maker_v2.py.

    ds = load()                                  # default launch column set
    ds["structure"]["y"]      (n_struct, n_grid, 4)   logTeff, logL, logPatm, logtau_cz
    ds["structure"]["log_age"] (n_struct, n_grid)     log10 age [Gyr] at the grid nodes
    ds["rot"]                 (n_tracks, n_grid, 3)   logProt, logBcor, logMdot
    ds["tracks"]              dict of per-track columns (M, FeH, a, b, m, c, struct_id, ...)
    ds["coordinate"]          "kde" (data-driven pseudo-time, age map stored and learned) or "anchored"
    ds["pt"]                  PseudoTime (closed-form age <-> u) for an anchored dataset, else None

    u_from_age(ds, struct_id, age) / age_from_u(ds, struct_id, u) read the stored age map of a
    grid track and work for both coordinates.

    sp = get_split(load_splits(), "random")      # or "lovo/M/0.95", "lovo/b/2", ...
"""

import json
import os

import numpy as np

from pseudotime import PseudoTime

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, "preprocessing_v2")                    # official: kde pseudo-time
ANCHORED_DIR = os.path.join(HERE, "preprocessing_v2_anchored")          # closed-form alternative

_INT_COLS = ("idx", "struct_id", "wind_id", "mc_id", "class_size")
_BOOL_COLS = ("anomalous", "fc_transition")


def load(directory=DEFAULT_DIR, launch=None, mmap=True):
    with open(os.path.join(directory, "meta.json")) as f:
        meta = json.load(f)
    launch = launch or meta["default_launch"]
    if launch not in meta["launches"]:
        raise ValueError(f"launch must be one of {meta['launches']}")
    with np.load(os.path.join(directory, "structure.npz")) as z:
        structure = {k: z[k] for k in z.files}
    table = np.genfromtxt(os.path.join(directory, "tracks.csv"), delimiter=",", names=True)
    tracks = {}
    for name in table.dtype.names:
        v = np.asarray(table[name])
        tracks[name] = v.astype(int) if name in _INT_COLS else v.astype(bool) if name in _BOOL_COLS else v
    rot = np.load(os.path.join(directory, f"rotation_{launch}.npy"), mmap_mode="r" if mmap else None)
    coordinate = meta.get("coordinate", "anchored")
    pt = PseudoTime.from_dict(meta["pseudotime"]) if coordinate == "anchored" else None
    return dict(meta=meta, coordinate=coordinate, pt=pt, t_launch=float(meta["pseudotime"]["t_launch"]),
                u=structure["u"], structure=structure, tracks=tracks, rot=rot, launch=launch, directory=directory)


def u_from_age(ds, struct_id, age):
    """Pseudo-time of `age` (Gyr) on grid structure track `struct_id`, from its stored age map."""
    return np.interp(np.log10(age), ds["structure"]["log_age"][struct_id], ds["u"])


def age_from_u(ds, struct_id, u):
    """Age (Gyr) at pseudo-time `u` on grid structure track `struct_id`, from its stored age map."""
    return 10.0 ** np.interp(u, ds["u"], ds["structure"]["log_age"][struct_id])


def load_splits(directory=DEFAULT_DIR):
    with open(os.path.join(directory, "splits.json")) as f:
        return json.load(f)


def get_split(splits, name):
    """`name` is "random" or "lovo/<dim>/<value>" with dim in M, FeH, b, m."""
    node = splits
    for key in name.split("/"):
        node = node[key]
    return {k: np.asarray(v, dtype=int) for k, v in node.items()}


def legacy_arrays(ds, idx=None):
    """(initial_conditions, time, output) in the layout of preprocessing_new_log15, on the v2 grid:
    initial_conditions (n, 5) = M, [Fe/H], a, b, m; time (n, n_grid) = log_1.5(age / Gyr);
    output (n, n_grid, 7) = logTeff, logProt, logBcor, logPatm, logtau_cz, logMdot, logL.
    Lets the first-submission training scripts run on the new coordinate for comparison."""
    tr, s = ds["tracks"], ds["structure"]
    idx = np.arange(len(tr["idx"])) if idx is None else np.asarray(idx)
    sid = tr["struct_id"][idx]
    ic = np.column_stack([tr[k][idx] for k in ("M", "FeH", "a", "b", "m")])
    t = s["log_age"][sid] / np.log10(1.5)
    y, r = s["y"][sid], np.asarray(ds["rot"][np.sort(idx)])[np.argsort(np.argsort(idx))]
    out = np.stack([y[..., 0], r[..., 0], r[..., 1], y[..., 2], y[..., 3], r[..., 2], y[..., 1]], axis=-1)
    return ic, t, out
