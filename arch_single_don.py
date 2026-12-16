"""One DeepONet for all seven outputs, as the output model of the first submission.

    branch   MLP on the standardised star parameters                       -> (B, n_out, p)
    trunk    a function of the pseudo-time coordinate q                    -> (T, p + n_out)
    output   branch . trunk[:p] / sqrt(p) + trunk[p:]                      -> (B, T, n_out)

The last n_out trunk outputs are mean curves that do not depend on the star.

Two trunks:

    trunk="table"   one free vector per grid node, read linearly between nodes. This is the trunk
                    of the first submission (arch_grid_split_don.GridSplitBranchDeepONet).
    trunk="mlp"     a network on fixed features of q, continuous in q.

Two coordinates (the caller supplies q):

    coord="u"       the pseudo-time u in [0, 1] itself (first submission)
    coord="launch"  w in [0, 2], the pseudo-time aligned at the launch of the rotational
                    evolution: w = u / u_launch before the launch and 1 + (u - u_launch) /
                    (1 - u_launch) after it, so that the launch sits at w = 1 for every star.
"""

from typing import Callable, Sequence

import flax.linen as nn
import jax.numpy as jnp


class MLP(nn.Module):
    features: Sequence[int]
    activation: Callable = nn.gelu

    @nn.compact
    def __call__(self, x):
        for feat in self.features[:-1]:
            x = self.activation(nn.Dense(int(feat))(x))
        return nn.Dense(int(self.features[-1]))(x)


def _waves(x, ks):
    return [f(2.0 * jnp.pi * k * x) for k in ks for f in (jnp.sin, jnp.cos)]


def features_u(u):
    u = jnp.clip(u, 0.0, 1.0)
    return jnp.stack([2.0 * u - 1.0, *_waves(u, (1, 2, 4, 8))], axis=-1)


def features_launch(w):
    """Features of w in [0, 2]. The part before the launch and the part after it get their own
    features; those of the other part are constant there. The square root and the logarithms
    resolve the steep start of the spin-down (as in arch_prot_don)."""
    pre = jnp.clip(w, 0.0, 1.0)
    s = jnp.clip(w - 1.0, 0.0, 1.0)
    return jnp.stack([
        2.0 * pre - 1.0,
        *_waves(pre, (1, 2, 4, 8)),
        2.0 * s - 1.0,
        2.0 * jnp.sqrt(s) - 1.0,
        (jnp.log10(s + 3e-3) + 1.26) / 1.26,
        (jnp.log10(s + 3e-2) + 0.76) / 0.76,
        *_waves(s, (1, 2, 4)),
    ], axis=-1)


class SingleDeepONet(nn.Module):
    latent_dim: int = 256
    branch_layers: Sequence[int] = (512, 512, 512, 512)
    trunk_layers: Sequence[int] = (128, 128, 128, 128, 128)
    activation: Callable = nn.gelu
    n_out: int = 7
    trunk: str = "mlp"          # "mlp" or "table"
    coord: str = "launch"       # "launch" or "u"
    n_table: int = 0            # nodes of the table trunk
    q_max: float = 1.0          # the table covers q in [0, q_max] uniformly

    def setup(self):
        self.branch = MLP((*self.branch_layers, self.n_out * self.latent_dim), self.activation)
        if self.trunk == "mlp":
            self.trunk_net = MLP((*self.trunk_layers, self.latent_dim + self.n_out), self.activation)
        else:
            self.table = self.param("table", nn.initializers.normal(0.02), (self.n_table, self.latent_dim + self.n_out))

    def trunk_out(self, q):
        """q: (T,) coordinates -> (T, p + n_out)."""
        if self.trunk == "mlp":
            return self.trunk_net(features_launch(q) if self.coord == "launch" else features_u(q))
        pos = jnp.clip(q / self.q_max, 0.0, 1.0) * (self.n_table - 1)
        k = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, self.n_table - 2)
        f = (pos - k)[:, None]
        table = jnp.asarray(self.table)             # loaded weights are numpy arrays
        return (1.0 - f) * table[k] + f * table[k + 1]

    def __call__(self, x, q):
        """x: (B, D) star parameters, q: (T,) coordinates shared by the stars. Returns (B, T, n_out)."""
        p = self.latent_dim
        b = self.branch(x).reshape(x.shape[0], self.n_out, p)
        t = self.trunk_out(q)
        return jnp.einsum("bkp,tp->btk", b, t[:, :p]) / jnp.sqrt(p) + t[None, :, p:]
