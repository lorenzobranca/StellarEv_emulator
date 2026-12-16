"""Tests for the official v2 emulator bundle (a time model and one output model) and its wrapper.

    python test_emulator_single_v2.py          # plain runner, prints one line per test
    pytest test_emulator_single_v2.py          # the same tests under pytest

    STELLAREV_TEST_BUNDLE_DIR=<folder> python test_emulator_single_v2.py     # another bundle of this design

They run on the CPU and never touch a GPU. Most need only the model bundle
(release_v2/stellarev_v2_mid_single); the ones that compare against grid tracks also need the
dataset (preprocessing_v2) and are skipped when it is missing. test_emulator_v2.py holds the tests
of the comparison version (structure tables, Prot network, closed-form wind relations).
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
from emulator_v2 import CHANNELS, truth_at_nodes      # noqa: E402
from emulator_single_v2 import DEFAULT_BUNDLE, EmulatorSingleV2     # noqa: E402

BUNDLE = os.environ.get("STELLAREV_TEST_BUNDLE_DIR", DEFAULT_BUNDLE)
DATA_DIR = dataset_v2.DEFAULT_DIR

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

# median and 90th-percentile limits (dex) of test_outputs_reproduce_grid_tracks, ages >= 0.1 Gyr; a few times
# the errors measured on the test tracks of the random split
LIMITS = dict(logTeff=(0.001, 0.003), logProt=(0.01, 0.04), logBcor=(0.03, 0.1), logPatm=(0.005, 0.015),
              logtau_cz=(0.01, 0.03), logMdot=(0.02, 0.07), logL=(0.01, 0.03))

_cache = {}


def emulator():
    if "emu" not in _cache:
        _cache["emu"] = EmulatorSingleV2.from_bundle(BUNDLE)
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


def sample_tracks(ds, n=150):
    tr = ds["tracks"]
    pool = np.flatnonzero(~tr["anomalous"] & ~tr["fc_transition"])
    return np.sort(np.random.default_rng(0).choice(pool, n, replace=False))


class Skip(Exception):
    pass


# --------------------------------------------------------------------------
def test_bundle_is_self_contained():
    emu = emulator()
    assert sorted(os.listdir(BUNDLE)) == ["bundle.json", "output_params.msgpack", "time_params.msgpack"], os.listdir(BUNDLE)
    assert emu.design == "single" and emu.coordinate == "kde"
    assert emu.mass_range == (0.2, 1.3) and emu.feh_range == (0.0, 0.2)
    assert emu.info["channels"] == CHANNELS and emu.agemap.n == emu.n
    assert emu.model_cfg["coord"] == "u" and emu.model_cfg["trunk"] == "table", "the official bundle is the paper design"
    size = sum(os.path.getsize(os.path.join(BUNDLE, f)) for f in os.listdir(BUNDLE))
    assert size < 40e6, "the bundle should stay small"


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
        if q[5] > emu.t_launch:                              # after the launch every rotation output responds to the wind
            assert all(np.abs(J[C[name], 2:5]).max() > 1e-3 for name in ("logProt", "logBcor", "logMdot"))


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


def test_wind_parameters_are_checked_against_the_training_ranges():
    emu = emulator()
    ok = lambda a, b, m: bool(emu.in_range_wind(jnp.asarray(a), jnp.asarray(b), jnp.asarray(m)))
    assert ok(1.5, 2.0, 0.3) and ok(1.0, 0.5, 0.1) and ok(2.0, 5.0, 0.5)
    assert not ok(2.6, 1.0, 0.2) and not ok(1.5, 8.0, 0.3) and not ok(1.5, 2.0, 0.6) and not ok(0.2, 0.5, 0.3)
    star = [0.9, 0.1]
    # outside its range a wind parameter is held at the edge: the outputs are those of the edge
    far, edge = predict([[*star, 2.0, 9.0, 0.3, 2.0]])[0], predict([[*star, 2.0, 5.0, 0.3, 2.0]])[0]
    assert np.abs(far - edge).max() < (1e-12 if DOUBLE else 1e-5)
    inside = predict([[*star, 2.0, 4.0, 0.3, 2.0]])[0]
    assert abs(inside[C["logProt"]] - edge[C["logProt"]]) > 1e-3 and abs(inside[C["logBcor"]] - edge[C["logBcor"]]) > 1e-2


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
    code = ("import numpy as np, test_emulator_single_v2 as t; "
            "np.save(r'%s', t.predict(t.QUERIES))")
    path = os.path.join(HERE, "release_v2", "_single_precision_check_single.npy")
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
    assert np.median(err) < 2e-3 and err.max() < 3e-2, (np.median(err), err.max())      # measured: 0.0005 / 0.012 dex


def test_outputs_reproduce_grid_tracks():
    """Loose regression check of all seven outputs against the dataset, ages >= 0.1 Gyr, regular tracks (LIMITS)."""
    ds = dataset()
    if ds is None:
        raise Skip("dataset not found")
    tr, s = ds["tracks"], ds["structure"]
    idx = sample_tracks(ds)
    truth, age = truth_at_nodes(ds, idx)
    nodes = np.arange(0, age.shape[1], 11)
    errs = []
    for k, t in enumerate(idx):
        sel = nodes[(age[k, nodes] >= 0.1) & (age[k, nodes] - ds["t_launch"] >= s["first_raw_tau"][tr["struct_id"][t]])]
        q = np.column_stack([np.tile([tr[c][t] for c in ("M", "FeH", "a", "b", "m")], (len(sel), 1)), age[k, sel]])
        errs.append(np.abs(predict(q) - truth[k, sel]))
    e = np.concatenate(errs)
    for name, (lim50, lim90) in LIMITS.items():
        q50, q90 = np.median(e[:, C[name]]), np.quantile(e[:, C[name]], 0.9)
        assert q50 < lim50 and q90 < lim90, (name, q50, q90)


def test_prot_before_launch_is_the_launch_period():
    """Before 50 Myr the rotation period of a grid track is its launch period; the output model has to learn that."""
    ds = dataset()
    if ds is None:
        raise Skip("dataset not found")
    tr, s = ds["tracks"], ds["structure"]
    idx = sample_tracks(ds, 60)
    col = ds["meta"]["launches"].index(ds["launch"])
    ages = np.array([0.003, 0.008, 0.02, 0.04])
    errs = []
    for t in idx:
        q = np.column_stack([np.tile([tr[c][t] for c in ("M", "FeH", "a", "b", "m")], (len(ages), 1)), ages])
        errs.append(np.abs(predict(q)[:, C["logProt"]] - np.log10(s["p_launch"][tr["struct_id"][t], col])))
    e = np.concatenate(errs)
    assert np.median(e) < 0.002 and np.quantile(e, 0.9) < 0.006, (np.median(e), np.quantile(e, 0.9))


def test_structure_outputs_barely_depend_on_the_wind_parameters():
    """Teff, L, Patm and tau_cz depend on mass and metallicity only. The output model sees the wind parameters
    as well, so this is not exact: the spread across the wind grid has to stay far below the error budget."""
    a, b, m = np.meshgrid([1.0, 2.0], [0.5, 1.0, 2.0, 3.0, 4.0, 5.0], [0.1, 0.2, 0.3, 0.4, 0.5], indexing="ij")
    wind = np.column_stack([a.ravel(), b.ravel(), m.ravel()])
    spread = []
    for M, feh, age in ((0.3, 0.0, 0.5), (0.6, 0.1, 2.0), (0.8, 0.2, 6.0), (1.0, 0.0, 4.57), (1.2, 0.1, 1.0), (0.95, 0.05, 0.02)):
        y = predict(np.column_stack([np.full(len(wind), M), np.full(len(wind), feh), wind, np.full(len(wind), age)]))
        spread.append(y.max(0) - y.min(0))
    spread = np.array(spread)
    # measured on the first bundle over all grid stars: 90th percentile 0.001 (Teff), 0.009 (L), 0.004 (Patm), 0.013 (tau_cz)
    for name, limit in (("logTeff", 0.004), ("logL", 0.03), ("logPatm", 0.02), ("logtau_cz", 0.06)):
        assert spread[:, C[name]].max() < limit, (name, spread[:, C[name]].max())


def test_prot_follows_c_at_values_of_a_between_the_grid_values():
    """Prot depends on a and b only through c = 4mb + a - 2ma. The grid has a = 1 and 2 only; the training set adds
    stars at intermediate a built from that rule (train_single_v2.py --augment-a), so the emulator has to obey it."""
    ages = [0.3, 2.0, 6.0]
    worst = 0.0
    for M, feh, m, c in ((0.9, 0.1, 0.2, 3.0), (0.6, 0.0, 0.3, 4.0), (1.1, 0.2, 0.4, 6.0)):
        rows = []
        for a in (1.0, 1.25, 1.5, 1.75, 2.0):
            b = (c - a * (1.0 - 2.0 * m)) / (4.0 * m)
            assert 0.5 <= b <= 5.0
            rows.append(predict([[M, feh, a, b, m, t] for t in ages]))
        y = np.array(rows)                                            # (5 values of a, 3 ages, 7)
        worst = max(worst, np.ptp(y[..., C["logProt"]], axis=0).max())
        for name, limit in (("logTeff", 0.002), ("logL", 0.01), ("logPatm", 0.01), ("logtau_cz", 0.02)):
            assert np.ptp(y[..., C[name]], axis=0).max() < limit, (name, np.ptp(y[..., C[name]], axis=0).max())
    assert worst < 0.03, worst


def test_solar_like_star_against_the_raw_table():
    """1 Msun, [Fe/H] = 0, (a, b, m) = (2, 1, 0.2): 7.568 d at 4.57 Gyr in master_Prot0.dat."""
    y = predict([[1.0, 0.0, 2.0, 1.0, 0.2, 4.57]])[0]
    assert abs(10.0 ** y[C["logProt"]] - 7.568) < 0.2, 10.0 ** y[C["logProt"]]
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
