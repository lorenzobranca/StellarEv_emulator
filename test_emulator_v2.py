"""Tests for the v2 emulator bundle and its wrapper.

    python test_emulator_v2.py          # plain runner, prints one line per test
    pytest test_emulator_v2.py          # the same tests under pytest

    STELLAREV_TEST_BUNDLE=anchored python test_emulator_v2.py     # the closed-form comparison bundle

They run on the CPU and never touch a GPU. Most need only the model bundle (official:
release_v2/stellarev_v2_mid, KDE pseudo-time with the fused time model); the ones that compare
against grid tracks also need the dataset (preprocessing_v2) and are skipped when it is missing.
"""

import os
import subprocess
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DOUBLE = os.environ.get("STELLAREV_TEST_SINGLE", "") != "1"
if DOUBLE:
    os.environ["JAX_ENABLE_X64"] = "1"

import numpy as np                                    # noqa: E402
import jax                                            # noqa: E402
import jax.numpy as jnp                               # noqa: E402

import dataset_v2                                     # noqa: E402
import wind_relations_v2 as wind                      # noqa: E402
from emulator_v2 import ANCHORED_BUNDLE, CHANNELS, DEFAULT_BUNDLE, EmulatorV2, truth_at_nodes     # noqa: E402

ANCHORED = os.environ.get("STELLAREV_TEST_BUNDLE", "") == "anchored"
BUNDLE = ANCHORED_BUNDLE if ANCHORED else DEFAULT_BUNDLE
DATA_DIR = dataset_v2.ANCHORED_DIR if ANCHORED else dataset_v2.DEFAULT_DIR

C = {name: k for k, name in enumerate(CHANNELS)}
# fixed queries used by several tests: off the grid in every parameter, away from the launch age
QUERIES = np.array([
    [0.87, 0.07, 1.4, 2.6, 0.27, 2.3],
    [0.33, 0.13, 1.9, 0.8, 0.12, 0.4],
    [1.22, 0.02, 1.1, 4.4, 0.44, 3.1],
    [0.61, 0.17, 1.6, 1.7, 0.35, 9.0],
    [1.02, 0.05, 1.2, 3.3, 0.21, 0.08],
    [0.48, 0.11, 1.8, 2.2, 0.18, 0.012],
])

# median and 90th-percentile limits (dex) of test_prot_reproduces_grid_tracks; a few times the measured values
PROT_LIMITS = dict(kde=(0.01, 0.04), anchored=(0.005, 0.02))

_cache = {}


def emulator():
    if "emu" not in _cache:
        _cache["emu"] = EmulatorV2.from_bundle(BUNDLE)
        _cache["predict"] = jax.jit(jax.vmap(_cache["emu"].predict))
    return _cache["emu"]


def predict(q):
    emulator()
    q = np.atleast_2d(q)
    return np.asarray(_cache["predict"](*[jnp.asarray(q[:, k]) for k in range(6)]))


def dataset():
    if "ds" not in _cache:
        ok = os.path.isfile(os.path.join(DATA_DIR, "meta.json"))
        _cache["ds"] = dataset_v2.load(DATA_DIR) if ok else None
    return _cache["ds"]


class Skip(Exception):
    pass


# --------------------------------------------------------------------------
def test_bundle_is_self_contained():
    emu = emulator()
    files = ["bundle.json", "prot_params.msgpack", "tables.npz"] + ([] if ANCHORED else ["time_params.msgpack"])
    assert sorted(os.listdir(BUNDLE)) == sorted(files)
    assert emu.coordinate == ("anchored" if ANCHORED else "kde")
    assert emu.tab.mass_range == (0.2, 1.3) and emu.tab.feh_range == (0.0, 0.2)
    assert emu.info["channels"] == CHANNELS and emu.agemap.n == emu.tab.n
    size = sum(os.path.getsize(os.path.join(BUNDLE, f)) for f in os.listdir(BUNDLE))
    assert size < 20e6, "the bundle should stay small"


def test_structure_reproduces_the_tables_at_grid_stars():
    """At a grid mass and metallicity and at the ages the emulator gives its grid nodes, the structure
    channels are the table values."""
    emu = emulator()
    t = emu.tab.arrays()
    nodes = np.arange(0, emu.n, 37)
    node_ages = jax.jit(lambda M, feh: emu.agemap.track(M, feh)[0])
    worst = 0.0
    for i, M in enumerate(t["masses"]):
        for j, feh in enumerate(t["fehs"]):
            age = np.asarray(node_ages(jnp.asarray(M), jnp.asarray(feh)))[nodes]
            q = np.column_stack([np.full(len(nodes), M), np.full(len(nodes), feh), np.full(len(nodes), 1.5),
                                 np.full(len(nodes), 2.0), np.full(len(nodes), 0.3), age])
            y = predict(q)
            got = y[:, [C["logTeff"], C["logL"], C["logPatm"], C["logtau_cz"]]]
            worst = max(worst, np.abs(got - t["y"][i, j, nodes]).max())
    assert worst < (1e-9 if DOUBLE else 2e-3), worst


def test_prot_is_the_launch_period_before_launch():
    emu = emulator()
    t = emu.tab.arrays()
    ages = np.array([1e-5, 1e-3, 0.02, 0.05])
    for i, j in ((0, 0), (10, 1), (22, 2)):
        q = np.column_stack([np.full(4, t["masses"][i]), np.full(4, t["fehs"][j]), np.full(4, 1.0), np.full(4, 3.0),
                             np.full(4, 0.2), ages])
        assert np.abs(predict(q)[:, C["logProt"]] - t["scal"][i, j, 1]).max() < (1e-12 if DOUBLE else 1e-5)
    off = QUERIES[0].copy()
    lp = [predict(np.r_[off[:5], a])[0, C["logProt"]] for a in (1e-4, 0.01, 0.05, 0.3)]
    assert lp[0] == lp[1] == lp[2] and abs(lp[3] - lp[0]) > 0.05, lp


def test_bcor_and_mdot_follow_the_closed_forms():
    y = predict(QUERIES)
    b, a = QUERIES[:, 3], QUERIES[:, 2]
    tol = 1e-10 if DOUBLE else 1e-4
    assert np.abs(wind.log_bcor(y[:, C["logProt"]], y[:, C["logtau_cz"]], y[:, C["logPatm"]], b) - y[:, C["logBcor"]]).max() < tol
    assert np.abs(wind.log_mdot(y[:, C["logProt"]], y[:, C["logtau_cz"]], y[:, C["logL"]], a) - y[:, C["logMdot"]]).max() < tol


def test_prot_depends_on_a_and_b_only_through_c():
    """(a, b) = (1, 3) and (2, 1) at m = 0.1 share c = 2: same Prot, different Bcor and Mdot."""
    base = [0.9, 0.1]
    y1, y2 = predict([[*base, 1.0, 3.0, 0.1, 2.0]])[0], predict([[*base, 2.0, 1.0, 0.1, 2.0]])[0]
    assert abs(y1[C["logProt"]] - y2[C["logProt"]]) < (1e-12 if DOUBLE else 1e-5)
    assert abs(y1[C["logBcor"]] - y2[C["logBcor"]]) > 0.1 and abs(y1[C["logMdot"]] - y2[C["logMdot"]]) > 0.1


def test_structure_outputs_do_not_depend_on_the_wind_parameters():
    """Teff, L, Patm and tau_cz are functions of (M, [Fe/H], age) only: identical for any (a, b, m)."""
    rng = np.random.default_rng(3)
    base = QUERIES[[0, 2, 3]]
    keep = [C["logTeff"], C["logL"], C["logPatm"], C["logtau_cz"]]
    for q in base:
        var = np.tile(q, (8, 1))
        var[:, 2], var[:, 3], var[:, 4] = rng.uniform(1, 2, 8), rng.uniform(0.5, 5, 8), rng.uniform(0.1, 0.5, 8)
        y = predict(var)
        assert np.ptp(y[:, keep], axis=0).max() == 0.0
        assert np.ptp(y[:, C["logProt"]]) > 1e-3                 # while Prot does respond


def test_vmap_matches_single_calls_and_native_track():
    emu = emulator()
    f = jax.jit(emu.predict)
    y = predict(QUERIES)
    single = np.array([np.asarray(f(*q)) for q in QUERIES])
    assert np.abs(y - single).max() < (1e-12 if DOUBLE else 1e-4)
    age, track = jax.jit(emu.native_track)(*QUERIES[0, :5])
    age, track = np.asarray(age), np.asarray(track)
    assert np.all(np.diff(age) > 0) and np.isfinite(track).all()
    pts = np.column_stack([np.tile(QUERIES[0, :5], (len(age), 1)), age])[::23]
    assert np.abs(predict(pts) - track[::23]).max() < (1e-10 if DOUBLE else 2e-3)


def test_gradients_match_finite_differences():
    if not DOUBLE:
        raise Skip("needs double precision")
    emu = emulator()
    f = jax.jit(lambda v: emu.predict(*v))
    jac = jax.jit(jax.jacfwd(lambda v: emu.predict(*v)))
    jacr = jax.jit(jax.jacrev(lambda v: emu.predict(*v)))
    for q in QUERIES:
        J = np.asarray(jac(jnp.asarray(q)))
        assert np.isfinite(J).all()
        assert np.abs(J - np.asarray(jacr(jnp.asarray(q)))).max() < 1e-9
        fd = np.zeros_like(J)
        for k in range(6):
            h = 1e-6 * max(abs(q[k]), 1e-2)
            qp, qm = q.copy(), q.copy()
            qp[k] += h
            qm[k] -= h
            fd[:, k] = (np.asarray(f(jnp.asarray(qp))) - np.asarray(f(jnp.asarray(qm)))) / (2 * h)
        assert np.abs(J - fd).max() < 1e-5 * max(1.0, np.abs(J).max()), (q, np.abs(J - fd).max())
        assert np.abs(J[C["logProt"], 2:5]).max() > 0 or q[5] <= emu.t_launch         # Prot does respond to the wind parameters


def test_out_of_range_queries_are_flagged_not_extrapolated():
    emu = emulator()
    ok = jax.jit(jax.vmap(emu.in_range))
    q = np.array([[0.9, 0.1, 4.0], [1.5, 0.1, 1.0], [0.1, 0.1, 1.0], [0.9, 0.3, 1.0], [0.9, -0.1, 1.0],
                  [1.2, 0.0, 12.0], [0.9, 0.1, 1e-7], [0.9, 0.1, 20.0]])
    flags = np.asarray(ok(*[jnp.asarray(q[:, k]) for k in range(3)]))
    assert flags.tolist() == [True, False, False, False, False, False, False, False], flags
    full = np.column_stack([q[:, 0], q[:, 1], np.full(len(q), 1.5), np.full(len(q), 2.0), np.full(len(q), 0.3), q[:, 2]])
    y = predict(full)
    assert np.isfinite(y).all()
    assert np.allclose(y[1], predict([[1.3, 0.1, 1.5, 2.0, 0.3, 1.0]])[0], atol=1e-9 if DOUBLE else 1e-4)   # clipped to the grid edge


def test_wind_parameters_are_checked_through_m_and_c():
    emu = emulator()
    ok = lambda a, b, m: bool(emu.in_range_wind(jnp.asarray(a), jnp.asarray(b), jnp.asarray(m)))
    assert ok(1.5, 2.0, 0.3) and ok(1.0, 0.5, 0.1) and ok(2.0, 5.0, 0.5)
    assert ok(2.6, 1.0, 0.2)                 # a is outside the grid values, but c = 2.36 is inside
    assert not ok(1.5, 8.0, 0.3) and not ok(1.5, 2.0, 0.6) and not ok(0.2, 0.5, 0.3)
    star = [0.9, 0.1]
    # same (m, c), different (a, b), one of them outside the grid values of a: same Prot
    p1 = predict([[*star, 2.6, 1.0, 0.2, 2.0]])[0, C["logProt"]]
    p2 = predict([[*star, 1.0, 3.0, 0.2, 2.0]])[0, C["logProt"]]           # c = 2.4 + 0.6 = 3.0 vs 0.8 + 1.56 = 2.36: different
    p3 = predict([[*star, 1.6, 1.75, 0.2, 2.0]])[0, C["logProt"]]          # c = 1.4 + 0.96 = 2.36: same as p1
    assert abs(p1 - p3) < (1e-12 if DOUBLE else 1e-5) and abs(p1 - p2) > 1e-3
    # beyond the largest c of the grid the network input is held at the edge; Bcor still follows b
    far, edge = predict([[*star, 2.0, 9.0, 0.3, 2.0]])[0], predict([[*star, 2.0, 5.0, 0.3, 2.0]])[0]
    assert abs(far[C["logProt"]] - edge[C["logProt"]]) < (1e-12 if DOUBLE else 1e-5)
    assert abs(far[C["logBcor"]] - edge[C["logBcor"]]) > 0.1


def test_wrapper_call_style_shapes_and_modes():
    from make_inferences_v2 import CombinedPredictor

    p = CombinedPredictor(bundle_dir=BUNDLE)
    n = p.n_eval
    r = p.predict(QUERIES[0, :5])
    assert r["output_native"].shape == (1, n, 7) and r["time_physical_native"].shape == (1, n) and r["query_output"] is None
    r = p.predict(QUERIES[:, :5], target_time=[0.5, 2.0, 30.0])
    assert r["output_native"].shape == (6, n, 7) and r["query_output"].shape == (6, 3, 7) and r["in_range"].shape == (6, 3)
    assert not r["in_range"][:, 2].any() and r["in_range"][:, 0].all()
    out = p.predict([[0.9, 0.1, 1.5, 9.0, 0.3], [0.9, 0.1, 1.5, 2.0, 0.3]], target_time=[1.0], native=False)["in_range"]
    assert out.tolist() == [[False], [True]]                                      # b = 9 is outside the trained wind region
    assert np.all(r["query_time_physical"][:, 2] < 30.0)                         # clipped to the end of the track
    ages = QUERIES[:, 5:6]
    r2 = p.predict(QUERIES[:, :5], target_time=ages, native=False)
    assert r2["output_native"] is None and np.abs(r2["query_output"][:, 0] - predict(QUERIES)).max() < (1e-10 if DOUBLE else 1e-4)
    lin = CombinedPredictor(output_mode="linear", bundle_dir=BUNDLE).predict(QUERIES[:, :5], target_time=ages, native=False)
    assert np.allclose(lin["query_output"], 10.0 ** r2["query_output"], rtol=1e-9 if DOUBLE else 1e-4)
    for bad in (dict(output_mode="scaled"), dict(output_mode="nonsense")):
        try:
            CombinedPredictor(bundle_dir=BUNDLE, **bad)
            raise AssertionError("an unsupported output mode was accepted")
        except ValueError:
            pass
    for bad_ic in (np.zeros(4), np.zeros((2, 6))):
        try:
            p.predict(bad_ic)
            raise AssertionError("a malformed IC was accepted")
        except ValueError:
            pass


def test_single_and_double_precision_agree():
    if not DOUBLE:
        raise Skip("this is the single-precision child run")
    code = ("import numpy as np, test_emulator_v2 as t; "
            "np.save(r'%s', t.predict(t.QUERIES))")
    path = os.path.join(HERE, "release_v2", "_single_precision_check.npy")
    env = dict(os.environ, STELLAREV_TEST_SINGLE="1")
    env.pop("JAX_ENABLE_X64", None)
    out = subprocess.run([sys.executable, "-c", code % path], cwd=HERE, env=env, capture_output=True, text=True)
    try:
        assert out.returncode == 0, out.stderr[-2000:]
        single = np.load(path)
    finally:
        if os.path.exists(path):
            os.remove(path)
    assert single.dtype == np.float32
    assert np.abs(single - predict(QUERIES)).max() < 2e-3, np.abs(single - predict(QUERIES)).max()


def test_age_map_is_monotone_and_reproduces_the_grid_ages():
    """The ages the emulator gives its grid nodes increase strictly and match the stored ages of the grid tracks."""
    ds = dataset()
    if ds is None:
        raise Skip("dataset not found")
    emu, s = emulator(), ds["structure"]
    node_ages = jax.jit(lambda M, feh: emu.agemap.track(M, feh)[0])
    err = []
    for sid in range(0, len(s["t_end"]), 4):
        age = np.asarray(node_ages(*[jnp.asarray(v) for v in s["params"][sid]]), np.float64)
        assert np.all(np.diff(age) > 0), f"ages not increasing for structure track {sid}"
        err.append(np.abs(np.log10(age) - s["log_age"][sid]))
    err = np.concatenate(err)
    q50, worst = (1e-9, 1e-6) if ANCHORED and DOUBLE else (2e-3, 3e-2)        # measured for the time model: 0.0005 / 0.012 dex
    assert np.median(err) < q50 and err.max() < worst, (np.median(err), err.max())


def test_prot_reproduces_grid_tracks():
    """Loose regression check against the dataset, ages >= 0.1 Gyr, regular tracks (limits in PROT_LIMITS)."""
    ds = dataset()
    if ds is None:
        raise Skip("dataset not found")
    tr, s = ds["tracks"], ds["structure"]
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(~tr["anomalous"] & ~tr["fc_transition"])
    idx = np.sort(rng.choice(pool, 150, replace=False))
    truth, age = truth_at_nodes(ds, idx)
    nodes = np.arange(0, age.shape[1], 11)
    errs = []
    for k, t in enumerate(idx):
        sel = nodes[(age[k, nodes] >= 0.1) & (age[k, nodes] - ds["t_launch"] >= s["first_raw_tau"][tr["struct_id"][t]])]
        q = np.column_stack([np.tile([tr[c][t] for c in ("M", "FeH", "a", "b", "m")], (len(sel), 1)), age[k, sel]])
        errs.append(np.abs(predict(q)[:, C["logProt"]] - truth[k, sel, C["logProt"]]))
    e = np.concatenate(errs)
    lim50, lim90 = PROT_LIMITS["anchored" if ANCHORED else "kde"]
    assert np.median(e) < lim50 and np.quantile(e, 0.9) < lim90, (np.median(e), np.quantile(e, 0.9))


def test_solar_like_star_against_the_raw_table():
    """1 Msun, [Fe/H] = 0, (a, b, m) = (2, 1, 0.2): 7.568 d at 4.57 Gyr in master_Prot0.dat."""
    y = predict([[1.0, 0.0, 2.0, 1.0, 0.2, 4.57]])[0]
    assert abs(10.0 ** y[C["logProt"]] - 7.568) < 0.1, 10.0 ** y[C["logProt"]]
    assert 5700 < 10.0 ** y[C["logTeff"]] < 5800 and abs(y[C["logL"]]) < 0.02


# --------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok       {name}")
        except Skip as e:
            print(f"skipped  {name} ({e})")
        except Exception as e:                                   # noqa: BLE001
            failed += 1
            print(f"FAILED   {name}: {type(e).__name__}: {str(e)[:300]}")
    print(f"\n{len(tests) - failed} of {len(tests)} passed or skipped, {failed} failed "
          f"({'double' if DOUBLE else 'single'} precision, {jax.devices()[0]})")
    sys.exit(1 if failed else 0)
