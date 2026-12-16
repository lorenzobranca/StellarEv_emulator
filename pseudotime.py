"""Pseudo-time coordinates for the StellarEV emulator (dataset v2).

Two coordinates are available; data_maker_v2.py builds either one.

1. Data-driven pseudo-time (official): `kde_node_log_ages`
   The pseudo-time of the first submission. For each track, u is the cumulative
   distribution of the track's own rows in log age (Gaussian KDE), so the grid
   follows the sampling of the stellar-evolution code and needs no knowledge of
   the physics of a particular grid. The link between age and u has no formula:
   it is stored per track and learned by the time model. The only change from the
   first submission is that the CDF is normalised to [0, 1] between the first and
   last age, which removes the repeated grid points.

2. Anchored closed-form coordinate (alternative and comparison): `PseudoTime`
   A piecewise rescaling of age with three anchors that mean the same thing on
   every track:

    u = 0          common start age            t_start   (3 kyr)
    u = u_launch   rotational launch           t_launch  (50 Myr; Rotevol holds
                                               Prot fixed up to this age)
    u = 1          end of track                t_end = min(t_max, TAMS)

   Between the anchors:

    pre-launch   u in [0, u_launch]:  u is linear in log10(age)
    post-launch  u in [u_launch, 1]:  u is linear in log10(1 + tau / delta),
                                      tau = age - t_launch (time since launch)

   The age map is analytic; the only track-dependent quantity is t_end(M, [Fe/H]).
   It is tied to this grid (a single launch age, tracks that reach the turn-off or
   t_max) and can break on tables built differently. Its functions take `xp`
   (numpy by default, pass jax.numpy to use them under jit / vmap / grad).
"""

from dataclasses import dataclass, asdict

import numpy as np

LN10 = float(np.log(10.0))


@dataclass(frozen=True)
class PseudoTime:
    t_start: float = 3.0e-6   # Gyr, common first age (every raw track starts earlier)
    t_launch: float = 0.05    # Gyr, age at which Rotevol starts the rotational evolution
    delta: float = 1.0e-3     # Gyr, softening of the time-since-launch clock
    n_pre: int = 1001         # grid nodes on [t_start, t_launch], both ends included
    n_post: int = 2001        # grid nodes on [t_launch, t_end], both ends included

    # ---- grid -----------------------------------------------------------
    @property
    def n(self):
        """Total number of grid nodes (the launch node is shared)."""
        return self.n_pre + self.n_post - 1

    @property
    def i_launch(self):
        """Index of the launch node."""
        return self.n_pre - 1

    @property
    def u_launch(self):
        return self.i_launch / (self.n - 1)

    def u_grid(self):
        return np.arange(self.n) / (self.n - 1)

    # ---- age <-> u ------------------------------------------------------
    def _w_end(self, t_end, xp=np):
        return xp.log1p((t_end - self.t_launch) / self.delta) / LN10

    def age_from_u(self, u, t_end, xp=np):
        """Age in Gyr at pseudo-time u for a track that ends at t_end (Gyr)."""
        ul = self.u_launch
        lt0, ltl = np.log10(self.t_start), np.log10(self.t_launch)
        u_pre = xp.minimum(u, ul)
        age_pre = 10.0 ** (lt0 + (u_pre / ul) * (ltl - lt0))
        w = xp.maximum(u - ul, 0.0) / (1.0 - ul) * self._w_end(t_end, xp)
        age_post = self.t_launch + self.delta * xp.expm1(w * LN10)
        return xp.where(u <= ul, age_pre, age_post)

    def u_from_age(self, age, t_end, xp=np):
        """Pseudo-time of a given age (Gyr) for a track that ends at t_end (Gyr).

        Ages outside [t_start, t_end] map outside [0, 1]; the caller decides
        whether to clip or to flag them.
        """
        ul = self.u_launch
        lt0, ltl = np.log10(self.t_start), np.log10(self.t_launch)
        a_pre = xp.minimum(age, self.t_launch)
        u_pre = ul * (xp.log10(a_pre) - lt0) / (ltl - lt0)
        tau = xp.maximum(age - self.t_launch, 0.0)
        u_post = ul + (1.0 - ul) * (xp.log1p(tau / self.delta) / LN10) / self._w_end(t_end, xp)
        return xp.where(age <= self.t_launch, u_pre, u_post)

    def node_ages(self, t_end):
        """Ages (Gyr) of the grid nodes of one track; the three anchors are exact."""
        age = np.asarray(self.age_from_u(self.u_grid(), float(t_end)), dtype=np.float64).copy()
        age[0], age[self.i_launch], age[-1] = self.t_start, self.t_launch, float(t_end)
        return age

    def node_w(self, t_end):
        """Post-launch clock w = log10(1 + tau/delta) at the post-launch nodes (first is 0)."""
        return np.linspace(0.0, float(self._w_end(float(t_end))), self.n_post)

    # ---- (de)serialisation ---------------------------------------------
    def to_dict(self):
        d = asdict(self)
        d.update(n=self.n, i_launch=self.i_launch, u_launch=self.u_launch)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in ("t_start", "t_launch", "delta", "n_pre", "n_post")})


def kde_node_log_ages(log_age_knots, n, bw_method=None):
    """Data-driven pseudo-time: log10(age) at n nodes uniform in u for one track.

    `log_age_knots` are the log ages of the track's rows between its first and last
    age (both included, strictly increasing). u is the Gaussian-KDE cumulative
    distribution of those rows, normalised to run from 0 at the first knot to 1 at
    the last, and is inverted by linear interpolation through the knots, as in the
    first submission. `bw_method` is passed to scipy (default: Scott's rule). The
    result does not depend on the base of the logarithm.
    """
    from scipy.stats import gaussian_kde

    x = np.asarray(log_age_knots, dtype=np.float64)
    if np.any(np.diff(x) <= 0):
        raise ValueError("knots must be strictly increasing")
    kde = gaussian_kde(x, bw_method=bw_method)
    cdf = np.array([kde.integrate_box_1d(-np.inf, v) for v in x])
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    if np.any(np.diff(cdf) <= 0):
        raise ValueError("the KDE cumulative distribution is not strictly increasing at the knots")
    nodes = np.interp(np.arange(n) / (n - 1), cdf, x)
    nodes[0], nodes[-1] = x[0], x[-1]
    return nodes
