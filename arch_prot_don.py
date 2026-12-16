"""DeepONet for log Prot after launch, with a real trunk network in pseudo-time.

    branch   MLP on the standardised track parameters (M, [Fe/H], m, c, 1/c)  -> (B, p)
    trunk    MLP on features of the post-launch pseudo-time s in [0, 1]        -> (T, p + 1)
    output   branch . trunk[:p] / sqrt(p) + trunk[p]                           -> (B, T)

Unlike the first submission's learned table (one free basis vector per grid node), the
trunk is a smooth function of s, so the prediction is continuous between grid nodes and
can be evaluated at any age. The last trunk output is a parameter-independent mean curve.
"""

from typing import Callable, Sequence

import flax.linen as nn
import jax.numpy as jnp


class MLP(nn.Module):
    features: Sequence[int]
    activation: Callable = nn.silu

    @nn.compact
    def __call__(self, x):
        for feat in self.features[:-1]:
            x = self.activation(nn.Dense(int(feat))(x))
        return nn.Dense(int(self.features[-1]))(x)


def trunk_features(s):
    """Fixed features of s in [0, 1]. The log terms resolve the steep start of the spin-down."""
    s = jnp.clip(s, 0.0, 1.0)
    return jnp.stack([
        2.0 * s - 1.0,
        2.0 * jnp.sqrt(s) - 1.0,
        (jnp.log10(s + 3e-3) + 1.26) / 1.26,
        (jnp.log10(s + 3e-2) + 0.76) / 0.76,
    ], axis=-1)


class ProtDeepONet(nn.Module):
    latent_dim: int = 128
    branch_layers: Sequence[int] = (256, 256, 256)
    trunk_layers: Sequence[int] = (128, 128, 128)
    activation: Callable = nn.silu

    def setup(self):
        self.branch = MLP((*self.branch_layers, self.latent_dim), self.activation)
        self.trunk = MLP((*self.trunk_layers, self.latent_dim + 1), self.activation)

    def __call__(self, x, s):
        """x: (B, D) track parameters, s: (T,) shared pseudo-times. Returns (B, T)."""
        b = self.branch(x)
        t = self.trunk(trunk_features(s))
        return b @ t[:, :-1].T / jnp.sqrt(self.latent_dim) + t[None, :, -1]

    def pointwise(self, x, s):
        """x: (B, D), s: (B,) one pseudo-time per track. Returns (B,)."""
        b = self.branch(x)
        t = self.trunk(trunk_features(s))
        return jnp.sum(b * t[:, :-1], axis=-1) / jnp.sqrt(self.latent_dim) + t[:, -1]
