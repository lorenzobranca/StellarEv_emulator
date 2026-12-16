"""Structure from (M, [Fe/H]) by interpolation, in JAX. No network.

The 69 structure tracks of a v2 dataset are tabulated on a rectangular (M, [Fe/H]) grid at
fixed pseudo-time u. A query interpolates

    along mass     piecewise-cubic Hermite with PCHIP slopes (default) or linear
    along [Fe/H]   linear (three grid values)
    along u        linear between grid nodes

for log Teff, log L, log Patm, log tau_cz (`at_u`), and the same in (M, [Fe/H]) for two
per-track numbers: the launch period and the end age. Everything works under jit, vmap and
grad. Queries outside the grid in M or [Fe/H] are clipped to its edge.

The tables work for either pseudo-time coordinate. Which pseudo-time belongs to an age is the
job of the age map (agemap_v2): the fused time model for the data-driven (KDE) coordinate, a
formula for the closed-form one. For the closed-form coordinate this class also offers
`u_from_age`, `at_age` and `in_range`, which only need the tabulated end age.

Run this file to print the leave-one-out interpolation test of the closed-form coordinate.
"""

import numpy as np
import jax.numpy as jnp
from scipy.interpolate import PchipInterpolator

from pseudotime import PseudoTime


def _cell(x, xq):
    """Cell index, width and clipped fractional position of xq on the knots x."""
    i = jnp.clip(jnp.searchsorted(x, xq, side="right") - 1, 0, x.shape[0] - 2)
    h = x[i + 1] - x[i]
    return i, h, jnp.clip((xq - x[i]) / h, 0.0, 1.0)


def _hermite(t, h, y0, y1, d0, d1):
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * h * d0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * d1)


class StructureTables:
    """Interpolation tables on a rectangular (M, [Fe/H]) grid.

    masses (nM,), fehs (nF,)   grid values, increasing
    y      (nM, nF, N, C)      structure channels at the N pseudo-time nodes
    scal   (nM, nF, 2)         log10 end age [Gyr] and log10 launch period [d]
    pt                         pseudotime.PseudoTime of a closed-form dataset, None for the KDE one

    Build with `from_dataset` (from a dataset on disk) or directly from arrays (from a model bundle).
    """

    def __init__(self, masses, fehs, y, scal, pt, channels, mass_interp="pchip"):
        if mass_interp not in ("pchip", "linear"):
            raise ValueError("mass_interp must be 'pchip' or 'linear'")
        masses, fehs, y, scal = (np.asarray(v, dtype=np.float64) for v in (masses, fehs, y, scal))
        if y.shape[:2] != (len(masses), len(fehs)) or scal.shape != (len(masses), len(fehs), 2):
            raise ValueError("table shapes do not match the (M, [Fe/H]) grid")
        self.pt: PseudoTime = pt
        self.mass_interp = mass_interp
        self.channels = list(channels)
        self.n = y.shape[2]
        self._np = dict(masses=masses, fehs=fehs, y=y, scal=scal)
        self.masses, self.fehs = jnp.asarray(masses), jnp.asarray(fehs)
        self.y, self.scal = jnp.asarray(y), jnp.asarray(scal)
        if mass_interp == "pchip":
            dy = PchipInterpolator(masses, y, axis=0).derivative()(masses)
            ds_ = PchipInterpolator(masses, scal, axis=0).derivative()(masses)
        else:
            dy, ds_ = np.zeros_like(y), np.zeros_like(scal)
        self.dy, self.dscal = jnp.asarray(dy), jnp.asarray(ds_)
        self.mass_range = (float(masses[0]), float(masses[-1]))
        self.feh_range = (float(fehs[0]), float(fehs[-1]))

    @classmethod
    def from_dataset(cls, ds, struct_ids=None, mass_interp="pchip"):
        """Tables from a v2 dataset (dataset_v2.load). struct_ids: optional subset of structure tracks
        (they must still form a full (M, [Fe/H]) rectangle); this is how a leave-one-out fold
        removes a mass or a metallicity."""
        s = ds["structure"]
        ids = np.arange(len(s["t_end"])) if struct_ids is None else np.asarray(struct_ids)
        params = s["params"][ids]
        masses, fehs = np.unique(params[:, 0]), np.unique(params[:, 1])
        if len(ids) != len(masses) * len(fehs):
            raise ValueError("the structure tracks do not form a full (M, [Fe/H]) rectangle")
        ids = ids[np.lexsort((params[:, 1], params[:, 0]))]             # M major, [Fe/H] minor
        shape = (len(masses), len(fehs))
        y = s["y"][ids].reshape(*shape, *s["y"].shape[1:])
        launch = ds["meta"]["launches"].index(ds["launch"])
        scal = np.stack([np.log10(s["t_end"][ids]), np.log10(s["p_launch"][ids, launch])], axis=-1).reshape(*shape, 2)
        return cls(masses, fehs, y, scal, ds["pt"], ds["meta"]["struct_channels"], mass_interp)

    def arrays(self):
        """The numpy tables this object was built from (for export)."""
        return dict(self._np)

    # ---- (M, [Fe/H]) interpolation of a table with trailing shape --------
    def _mass_feh(self, values, slopes, M, feh):
        """values/slopes: callables (i, j) -> array at mass node i and [Fe/H] node j."""
        i, h, t = _cell(self.masses, M)
        j, _, tf = _cell(self.fehs, feh)

        def along_mass(jj):
            y0, y1 = values(i, jj), values(i + 1, jj)
            if self.mass_interp == "linear":
                return (1 - t) * y0 + t * y1
            return _hermite(t, h, y0, y1, slopes(i, jj), slopes(i + 1, jj))

        return (1 - tf) * along_mass(j) + tf * along_mass(j + 1)

    def log_t_end(self, M, feh):
        """log10 of the end age (Gyr) of a star of mass M and metallicity feh."""
        return self._mass_feh(lambda i, j: self.scal[i, j, 0], lambda i, j: self.dscal[i, j, 0], M, feh)

    def log_p_launch(self, M, feh):
        """log10 of the launch period (d): Prot up to the launch age."""
        return self._mass_feh(lambda i, j: self.scal[i, j, 1], lambda i, j: self.dscal[i, j, 1], M, feh)

    def at_u(self, M, feh, u):
        """Structure channels (log Teff, log L, log Patm, log tau_cz) at pseudo-time u. Scalars in, (C,) out."""
        x = jnp.clip(u, 0.0, 1.0) * (self.n - 1)
        k = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, self.n - 2)
        tu = x - k
        val = lambda i, j: (1 - tu) * self.y[i, j, k] + tu * self.y[i, j, k + 1]
        slp = lambda i, j: (1 - tu) * self.dy[i, j, k] + tu * self.dy[i, j, k + 1]
        return self._mass_feh(val, slp, M, feh)

    def u_from_age(self, M, feh, age):
        """Pseudo-time of `age` (Gyr); exceeds 1 when the age is past the star's end age.
        Closed-form coordinate only."""
        if self.pt is None:
            raise ValueError("this coordinate has no formula for the age map; use agemap_v2.LearnedAgeMap")
        return self.pt.u_from_age(age, 10.0 ** self.log_t_end(M, feh), xp=jnp)

    def at_age(self, M, feh, age):
        """Structure channels at a given age (Gyr). Scalars in, (C,) out; vmap for batches."""
        return self.at_u(M, feh, self.u_from_age(M, feh, age))

    def in_range(self, M, feh, age):
        """True where the query lies inside the tabulated masses, metallicities and ages (closed-form coordinate)."""
        return self.in_grid(M, feh) & (age >= self.pt.t_start) & (age <= 10.0 ** self.log_t_end(M, feh))

    def in_grid(self, M, feh):
        """True where the mass and metallicity lie inside the tabulated ranges."""
        return ((M >= self.mass_range[0]) & (M <= self.mass_range[1])
                & (feh >= self.feh_range[0]) & (feh <= self.feh_range[1]))


# --------------------------------------------------------------------------
def leave_one_out(ds, mass_interp, threshold=0.1, verbose=True):
    """Hold out each interior mass (and the interior [Fe/H]); predict it at its own ages."""
    import jax

    s = ds["structure"]
    names = ds["meta"]["struct_channels"]
    l_launch = np.log10(ds["t_launch"])
    masses, fehs = np.unique(s["params"][:, 0]), np.unique(s["params"][:, 1])
    rows, pooled = [], []

    def run(held_ids):
        keep = np.setdiff1d(np.arange(len(s["t_end"])), held_ids)
        tab = StructureTables.from_dataset(ds, keep, mass_interp)
        f = jax.jit(jax.vmap(tab.at_age, in_axes=(None, None, 0)))
        out = []
        for sid in held_ids:
            M, feh = s["params"][sid]
            age = 10.0 ** s["log_age"][sid]
            lte = float(tab.log_t_end(M, feh))
            ok = s["log_age"][sid] <= lte
            err = np.abs(np.asarray(f(M, feh, jnp.asarray(age))) - s["y"][sid])
            err[~ok] = np.nan
            pre = s["log_age"][sid] < l_launch
            out.append(dict(pre=np.nanmax(err[pre], 0), post=np.nanmax(err[~pre], 0), all_post=err[~pre],
                            end=abs(lte - np.log10(s["t_end"][sid])),
                            pl=abs(float(tab.log_p_launch(M, feh)) - np.log10(s["p_launch"][sid, ds["meta"]["launches"].index(ds["launch"])]))))
        return out

    for m in masses[1:-1]:
        res = run(np.flatnonzero(np.isclose(s["params"][:, 0], m)))
        pooled += [r["all_post"] for r in res]
        rows.append((m, np.max([r["pre"] for r in res], 0), np.max([r["post"] for r in res], 0),
                     max(r["end"] for r in res), max(r["pl"] for r in res)))
    pooled = np.concatenate(pooled)
    feh_res = [run(np.flatnonzero(np.isclose(s["params"][:, 1], f))) for f in fehs[1:-1]]
    if verbose:
        print(f"\nmass interpolation: {mass_interp}. Leave-one-mass-out, error at fixed age, |dex|, worst case over [Fe/H]")
        print("   columns: " + ", ".join(names) + " (before launch | after launch), end age, launch period")
        for m, pre, post, end, pl in rows:
            flag = "  <-- " + ", ".join(n for n, v in zip(names, post) if v > threshold) if (post > threshold).any() else ""
            print(f"   {m:.2f}  " + " ".join(f"{v:7.4f}" for v in pre) + "  |  " + " ".join(f"{v:7.4f}" for v in post)
                  + f"  |  {end:.4f}  {pl:.4f}{flag}")
        print("   pooled after launch: " + "; ".join(
            f"{n} q50 {np.nanquantile(pooled[:, k], .5):.4f} q90 {np.nanquantile(pooled[:, k], .9):.4f} max {np.nanmax(pooled[:, k]):.3f}"
            for k, n in enumerate(names)))
        for f, res in zip(fehs[1:-1], feh_res):
            print(f"   leave-one-[Fe/H]-out ({f:g}), worst mass after launch: "
                  + " ".join(f"{v:.4f}" for v in np.max([r['post'] for r in res], 0))
                  + f"; end age {max(r['end'] for r in res):.4f}; launch period {max(r['pl'] for r in res):.4f}")
    return rows, pooled


if __name__ == "__main__":
    import dataset_v2

    ds = dataset_v2.load(dataset_v2.ANCHORED_DIR, mmap=True)
    for scheme in ("linear", "pchip"):
        leave_one_out(ds, scheme)
