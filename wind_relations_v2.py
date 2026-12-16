"""Closed-form relations for the coronal field and the mass-loss rate.

Bcor and Mdot in the Rotevol grid are exact functions of quantities the emulator already
has, so they are computed, not emulated:

    log Bcor = C_B    + 0.5 * log Patm + b * (min(x, X_SAT) - X_SUN)
    log Mdot = C_MDOT +       log L    + a * (min(x, X_SAT) - X_SUN)
    x = log tau_cz [s] - log Prot [d]            (minus the log Rossby number, up to a constant)

i.e. Bcor/Bsun = (Patm/Patm_sun)^0.5 (Ro_sun / max(Ro, Ro_sat))^b and
Mdot/Mdot_sun = (L/Lsun) (Ro_sun / max(Ro, Ro_sat))^a, saturating at Ro_sat = 0.1066 Ro_sun.

The four constants were fitted to the raw table (master_Prot0.dat). With them the relations
reproduce all 9 035 460 raw rows of all three launch column sets, including the giant-branch
rows, the 1.4 Msun tracks and the anomalous wind combination, to 1.3e-8 dex, which is the
precision of the printed values. They imply Patm_sun = 87 173 (cgs), Mdot_sun = 2.0148e-14
(raw units) and tau_cz/Prot = 4.1945e4 s/d at the solar calibration point.

The exact expressions still have to be confirmed with the grid's authors; the numbers here are a
fit, not their source code.

All logs are base 10. Pass xp=jax.numpy to use the functions under jit / vmap / grad.
"""

import numpy as np

C_B = -2.470190996        # = -0.5 log10(Patm_sun)
C_MDOT = -13.69575785     # = log10(Mdot_sun / Lsun)
X_SAT = 5.595114233       # log10(tau_cz/Prot) above which the star is saturated
X_SUN = 4.622678533       # log10(tau_cz/Prot) at the solar calibration point


def _x_eff(log_prot, log_tau_cz, xp):
    return xp.minimum(log_tau_cz - log_prot, X_SAT) - X_SUN


def log_bcor(log_prot, log_tau_cz, log_patm, b, xp=np):
    """log10 of the coronal field strength in solar units."""
    return C_B + 0.5 * log_patm + b * _x_eff(log_prot, log_tau_cz, xp)


def log_mdot(log_prot, log_tau_cz, log_L, a, xp=np):
    """log10 of the mass-loss rate, in the units of the raw table."""
    return C_MDOT + log_L + a * _x_eff(log_prot, log_tau_cz, xp)


def saturated(log_prot, log_tau_cz):
    return (log_tau_cz - log_prot) > X_SAT
