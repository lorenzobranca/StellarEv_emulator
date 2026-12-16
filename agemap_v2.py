"""Age <-> pseudo-time maps for the v2 emulator, in JAX.

Two maps with the same interface, one per dataset coordinate:

    LearnedAgeMap      data-driven (KDE) pseudo-time, the official one. A single monotone time
                       model, the fusion of the two time models of the first submission, gives
                       log10 age at every grid node:

                           rate(u; M, [Fe/H]) = softplus( branch(M, [Fe/H]) . trunk(u) + mean(u) )   > 0
                           log10 age(u)       = log10 t_start + SPAN * integral_0^u rate du'

                       (trapezoid rule on the grid). Age increases with pseudo-time by
                       construction, so age -> pseudo-time is its inverse, read off the grid by
                       linear interpolation. Nothing is sorted and no age threshold is needed.
    ClosedFormAgeMap   anchored coordinate (comparison): a formula; only the end age is
                       interpolated in (M, [Fe/H]).

Interface (M and feh are scalars; everything works under jit, vmap and grad):

    track(M, feh)         -> ages of the N grid nodes in Gyr (N,), pseudo-time of the launch, log10 end age
    locate(M, feh, age)   -> pseudo-time of `age` (any shape, clipped to [0, 1]), pseudo-time of the launch,
                             log10 end age
    locate_numpy(...)     the same in double-precision numpy, for evaluation scripts

"Pseudo-time of the launch" is where the map puts the launch age (50 Myr): Prot is the launch
period before it and the Prot network takes over after it.

With feh_mode="grid" (default) the time model is evaluated at the two grid metallicities that
bracket the star and the two curves are blended linearly at fixed pseudo-time, exactly as the
structure tables and the Prot network are. The grid has three [Fe/H] values, too few for a
network to interpolate on its own: with one metallicity held out the time model alone is off by
0.11 dex (median), the blend by 0.004 dex.
"""

import json
import os
from typing import Sequence

import numpy as np
import flax.linen as nn
import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TIME_CFG = dict(latent_dim=64, branch_width=128, branch_depth=3, trunk_width=128, trunk_depth=3,
                        n_fourier=12, lr=2e-3, steps=30000, seed=0)


# --------------------------------------------------------------------------
# the fused monotone time model
# --------------------------------------------------------------------------
class _MLP(nn.Module):
    features: Sequence[int]

    @nn.compact
    def __call__(self, x):
        for f in self.features[:-1]:
            x = nn.silu(nn.Dense(int(f))(x))
        return nn.Dense(int(self.features[-1]))(x)


class MonotoneTimeModel(nn.Module):
    latent_dim: int = 64
    branch_layers: Sequence[int] = (128, 128, 128)
    trunk_layers: Sequence[int] = (128, 128, 128)
    n_fourier: int = 12

    def setup(self):
        self.branch = _MLP((*self.branch_layers, self.latent_dim))
        self.trunk = _MLP((*self.trunk_layers, self.latent_dim + 1))

    def trunk_table(self, u):
        """Trunk outputs on pseudo-times u (T,): (T, p + 1), the last column is the mean rate."""
        k = jnp.arange(1, self.n_fourier + 1)
        ang = 2.0 * jnp.pi * u[:, None] * k[None, :]
        return self.trunk(jnp.concatenate([2.0 * u[:, None] - 1.0, jnp.sin(ang), jnp.cos(ang)], axis=-1))

    def branch_vec(self, x):
        return self.branch(x)

    def rate(self, x, u):
        """Positive d(log age)/du in units of SPAN. x: (B, 2), u: (T,). Returns (B, T)."""
        return rate_from_parts(self.branch(x), self.trunk_table(u))

    def __call__(self, x, u):
        """Accumulated log age above the start, in units of SPAN, on the increasing grid u (u[0] = 0)."""
        return accumulate(self.rate(x, u), u)

    def on_uniform_grid(self, x, u):
        """The same for a grid that is uniform over [0, 1], as a running sum of the rates (equal up to
        rounding, several times faster on a CPU)."""
        r = self.rate(x, u)
        return (jnp.cumsum(r, axis=1) - 0.5 * (r + r[:, :1])) / (r.shape[1] - 1)


def rate_from_parts(b, t):
    """b: (B, p) branch outputs, t: (T, p + 1) trunk table. Returns the positive rates (B, T)."""
    return jax.nn.softplus(b @ t[:, :-1].T / jnp.sqrt(b.shape[-1]) + t[None, :, -1])


def accumulate(r, u):
    """Trapezoid integral of the rates r (B, T) from u[0] to every node. Returns (B, T), first column 0."""
    inc = 0.5 * (r[:, 1:] + r[:, :-1]) * jnp.diff(u)[None, :]
    return jnp.concatenate([jnp.zeros((r.shape[0], 1), r.dtype), jnp.cumsum(inc, axis=1)], axis=1)


def accumulate_uniform(r):
    """The same integral for one curve r (T,) on a uniform grid over [0, 1], written as a running sum of
    the rates. Equal to `accumulate` up to rounding and four times faster on a CPU."""
    return (jnp.cumsum(r) - 0.5 * (r + r[0])) / (r.shape[0] - 1)


def build_time_network(cfg):
    return MonotoneTimeModel(latent_dim=int(cfg["latent_dim"]),
                             branch_layers=(int(cfg["branch_width"]),) * int(cfg["branch_depth"]),
                             trunk_layers=(int(cfg["trunk_width"]),) * int(cfg["trunk_depth"]),
                             n_fourier=int(cfg["n_fourier"]))


def save_time_model(directory, params, cfg, scaler, extra=None):
    """scaler: dict(x_mean, x_std, la0, span). Writes params.msgpack and config.json."""
    from flax import serialization

    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "params.msgpack"), "wb") as f:
        f.write(serialization.to_bytes(params))
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(dict(cfg=cfg, inputs=["M", "FeH"], **scaler, **(extra or {})), f, indent=1)


def time_params_template(cfg):
    model = build_time_network(cfg)
    return model.init(jax.random.PRNGKey(0), jnp.zeros((1, 2), jnp.float32), jnp.linspace(0.0, 1.0, 4, dtype=jnp.float32))


def load_time_model(directory):
    """Returns (cfg, params, scaler) of a time model saved by train_time_v2.py."""
    from flax import serialization

    with open(os.path.join(directory, "config.json")) as f:
        c = json.load(f)
    with open(os.path.join(directory, "params.msgpack"), "rb") as f:
        params = serialization.from_bytes(time_params_template(c["cfg"]), f.read())
    return c["cfg"], params, {k: c[k] for k in ("x_mean", "x_std", "la0", "span")}


def fold_struct_ids(ds, split):
    """Structure tracks a model of this split may use: those with a track in its train or validation part."""
    import dataset_v2

    sp = dataset_v2.get_split(dataset_v2.load_splits(ds["directory"]), split)
    return np.unique(ds["tracks"]["struct_id"][np.concatenate([sp["train"], sp["val"]])])


def time_model_dir(ds, split="random"):
    """Where the time model of a split lives. Splits that keep every (M, [Fe/H]) share one model."""
    root = os.path.join(HERE, f"models_v2_{ds['coordinate']}")
    full = len(fold_struct_ids(ds, split)) == len(ds["structure"]["t_end"])
    return os.path.join(root, "time_model" if full else "time_model_" + split.replace("/", "_"))


# --------------------------------------------------------------------------
# the two maps
# --------------------------------------------------------------------------
class LearnedAgeMap:
    coordinate = "kde"

    def __init__(self, cfg, params, scaler, n, t_launch, mass_range, fehs, feh_mode="grid"):
        if feh_mode not in ("grid", "network"):
            raise ValueError("feh_mode must be 'grid' or 'network'")
        self.cfg, self.params, self.scaler = dict(cfg), params, {k: scaler[k] for k in ("x_mean", "x_std", "la0", "span")}
        self.n, self.feh_mode = int(n), feh_mode
        self.t_launch, self.t_start = float(t_launch), float(10.0 ** scaler["la0"])
        self.mass_range = tuple(float(v) for v in mass_range)
        self.fehs = jnp.asarray(np.asarray(fehs, np.float64))
        self.feh_range = (float(fehs[0]), float(fehs[-1]))
        self.model = build_time_network(cfg)
        self.u = jnp.asarray(np.arange(self.n) / (self.n - 1))
        # the grid is fixed, so the trunk is tabulated once; a query costs one branch evaluation
        self._trunk = jnp.asarray(np.asarray(self.model.apply(params, self.u, method="trunk_table")))
        self._x_mean, self._x_std = jnp.asarray(scaler["x_mean"]), jnp.asarray(scaler["x_std"])
        self._np_curve = None

    @classmethod
    def from_directory(cls, directory, n, t_launch, mass_range, fehs, feh_mode="grid"):
        cfg, params, scaler = load_time_model(directory)
        return cls(cfg, params, scaler, n, t_launch, mass_range, fehs, feh_mode)

    def log_age_nodes(self, M, feh):
        """log10 age (Gyr) at the grid nodes, (N,). Strictly increasing."""
        M = jnp.clip(M, *self.mass_range)
        if self.feh_mode == "network":
            fe, w = jnp.stack([jnp.clip(feh, *self.feh_range)]), jnp.ones((1,), jnp.result_type(feh))
        else:
            fehs = self.fehs
            j = jnp.clip(jnp.searchsorted(fehs, feh, side="right") - 1, 0, fehs.shape[0] - 2)
            t = jnp.clip((feh - fehs[j]) / (fehs[j + 1] - fehs[j]), 0.0, 1.0)
            fe, w = jnp.stack([fehs[j], fehs[j + 1]]), jnp.stack([1.0 - t, t])
        x = (jnp.stack([M * jnp.ones_like(fe), fe], axis=-1) - self._x_mean) / self._x_std
        b = self.model.apply(self.params, x, method="branch_vec")
        # the integral is linear in the rates, so the two metallicities are blended before it
        rate = jnp.sum(w[:, None] * rate_from_parts(b, self._trunk), axis=0)
        return self.scaler["la0"] + self.scaler["span"] * accumulate_uniform(rate)

    def track(self, M, feh):
        la = self.log_age_nodes(M, feh)
        return 10.0 ** la, jnp.interp(np.log10(self.t_launch), la, self.u), la[-1]

    def locate(self, M, feh, age):
        la = self.log_age_nodes(M, feh)
        return (jnp.interp(jnp.log10(age), la, self.u), jnp.interp(np.log10(self.t_launch), la, self.u), la[-1])

    def locate_numpy(self, M, feh, age):
        if self._np_curve is None:
            self._np_curve = jax.jit(self.log_age_nodes)
        la = np.asarray(self._np_curve(jnp.asarray(M), jnp.asarray(feh)), np.float64)
        u = np.asarray(self.u, np.float64)
        return np.interp(np.log10(age), la, u), float(np.interp(np.log10(self.t_launch), la, u)), float(la[-1])

    def first_possible_post_launch_node(self, n_mass=2001, margin=16):
        """Index below which every grid node is before the launch for every star in the grid's range.
        The launch pseudo-time is scanned on a fine mass grid at the grid metallicities (between two
        metallicities it lies between their values, because the blend is linear) and a margin is taken."""
        masses = jnp.asarray(np.linspace(*self.mass_range, n_mass))
        ul = jax.vmap(lambda f: jax.vmap(lambda M: self.track(M, f)[1])(masses))(self.fehs)
        return max(0, int(np.floor(float(ul.min()) * (self.n - 1))) - margin)

    def bundle_meta(self):
        return dict(kind="kde", n=self.n, t_start=self.t_start, t_launch=self.t_launch,
                    time_model=dict(cfg=self.cfg, **self.scaler))


class ClosedFormAgeMap:
    coordinate = "anchored"

    def __init__(self, pt, tab):
        self.pt, self.tab = pt, tab
        self.n, self.t_launch, self.t_start = pt.n, float(pt.t_launch), float(pt.t_start)
        self.u = jnp.asarray(pt.u_grid())

    def track(self, M, feh):
        lte = self.tab.log_t_end(M, feh)
        return self.pt.age_from_u(self.u, 10.0 ** lte, xp=jnp), self.pt.u_launch, lte

    def locate(self, M, feh, age):
        lte = self.tab.log_t_end(M, feh)
        return jnp.clip(self.pt.u_from_age(age, 10.0 ** lte, xp=jnp), 0.0, 1.0), self.pt.u_launch, lte

    def locate_numpy(self, M, feh, age):
        lte = float(self.tab.log_t_end(jnp.asarray(M), jnp.asarray(feh)))
        return np.clip(self.pt.u_from_age(np.asarray(age, np.float64), 10.0 ** lte), 0.0, 1.0), self.pt.u_launch, lte

    def first_possible_post_launch_node(self):
        return self.pt.i_launch + 1

    def bundle_meta(self):
        return dict(kind="anchored", **self.pt.to_dict())


def fold_age_map(ds, tab, split="random", feh_mode="grid"):
    """The age map a model of `split` may use, for the tables `tab` of that split."""
    if ds["coordinate"] == "anchored":
        return ClosedFormAgeMap(ds["pt"], tab)
    directory = time_model_dir(ds, split)
    if not os.path.isfile(os.path.join(directory, "params.msgpack")):
        raise FileNotFoundError(f"no time model in {directory}; run `python train_time_v2.py fit --split {split}` first")
    return LearnedAgeMap.from_directory(directory, tab.n, ds["t_launch"], tab.mass_range, np.asarray(tab.fehs), feh_mode)
