from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial
import pytest
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accel_manifest import BANKS, BANDS, CAP, DURATIONS, design, evaluate, material, source
from accel_preflight import run
from accel_response import box, harmonics, orbit_correction, response, widths


def test_design_counts_splits_and_orbits():
    families, nulls = design()
    assert design() == (families, nulls)
    inject = [r for r in families for _ in range(1 + r["pair"])]
    cases = inject + nulls
    assert sum(r["bytes"] for r in cases) == 29_941_720_200
    assert Counter(r["role"] for r in cases) == dict(
        development=78, blind=390, calibration=78, holdout=39)
    assert Counter((r["bank"], r["requested_duration"]) for r in cases) == {
        (bank, t): n for bank, (_, _, _, counts) in BANKS.items() for t, n in zip(DURATIONS, counts)}
    assert Counter(r["band_low"] for r in families if not r["pair"]) == {
        lo: n for lo, _, n in BANDS}
    assert Counter(r["anchor_white_900s"] for r in families if r["pair"]) == {8: 26, 12: 26, 18: 26}
    assert Counter((r["seconds"], r["pb_s"], phase) for r in families if r["model"] == "orbit"
                   for phase in r["phases"]) == dict.fromkeys(product(DURATIONS, (7200, 14400, 28800), range(8)), 1)
    for model, ntier, count in (("accel", 4, 42), ("jerk", 3, 48), ("snap", 3, 12)):
        assert Counter((r["tier"], r["sign"]) for r in inject if r["model"] == model) == {
            (t, sign): count//2 for t in range(ntier) for sign in (-1, 1)}


def test_fixed_pairs_vary_only_the_declared_factor():
    expected = dict(dm={"dm_trial", "dm_true"}, scatter={"tau_fraction"},
                    noise={"knee_hz"}, orbit_phase={"theta_rad"})
    for r in (r for r in design()[0] if r["pair"]):
        base = source(r)
        a, b = [material(r, base, 0, arm) for arm in (0, 1)]
        assert {k for k in a if a[k] != b[k]} == expected[r["axis"]]
    for axis in expected:
        r = next(r for r in design()[0] if r.get("axis") == axis)
        a, b = evaluate(r)
        for key in ("mean_flux", "white_seed", "red_seed", "role"):
            assert a[key] == b[key]
        assert a["snr"]["white"] == pytest.approx(r["anchor_white_900s"]*np.sqrt(r["duration"]/900))
        assert a["checked_reference_snr"] == pytest.approx(a["snr"]["jerk"], abs=.02)


def test_orbital_delay_against_independent_scalar_root():
    pb, period, theta, T = 7200., .011, .67, 3600.
    omega = 2*np.pi/pb
    v = np.linspace(-1, 1, 23)
    t = v*T/2
    phase, f = orbit_correction(v, period, T, pb, theta)
    # At Pb=2 hours, the projected light travel time in this suite is one second.
    emitted = np.array([brentq(lambda u: u + np.sin(theta+omega*u) - np.sin(theta) - ti,
                               ti-2.1, ti+2.1) for ti in t])
    assert f == pytest.approx(1/(period*(1+omega*np.cos(theta))))
    np.testing.assert_allclose(phase, emitted/period - f*t, atol=1e-9)


def test_overbright_proposals_are_redrawn_without_clipping_or_changing_the_source():
    family = next(r for r in design()[0] if r["family"] == "family-092")
    base = source(family)
    record, = evaluate(family)
    assert len(record["rejected"]) == 5
    assert all(p["required_white"] > CAP for p in record["rejected"])
    assert record["snr"]["white"] < CAP
    assert record["source"] == material(family, base, 5, 0)
    assert all(record["source"][k] == v for k, v in base.items())
    assert record["snr"]["jerk"] == pytest.approx(family["target"])
    assert record["checked_reference_snr"] == pytest.approx(family["target"], abs=.02)


def test_residual_response_does_not_alias_large_linear_drifts():
    h = np.arange(1, 33)
    residual = Polynomial([.125, 137.1875])
    expected = np.exp(2j*np.pi*h*.125)*np.sinc(2*h*137.1875)
    np.testing.assert_allclose(response(residual, .012), expected, atol=3e-15)


def test_boxcar_real_nyquist_and_profile_normalisation():
    H = 32
    coeffs = np.zeros(H, dtype=complex)
    coeffs[0], coeffs[H-1] = 1.5-.25j, -.3+1.2j
    phi = 2*np.pi*np.arange(2*H)/(2*H)
    profile = 3*np.cos(phi)+.5*np.sin(phi)-.3*np.cos(H*phi)
    best = 0.
    for w, _ in widths(H):
        noise_power = sum(2*abs(sum(np.exp(1j*k*phi[:w])))**2 for k in range(1, H)) + .5*(w % 2)
        signal = max(sum(np.take(profile, np.arange(start, start+w), mode="wrap"))
                     for start in range(2*H))
        best = max(best, signal/np.sqrt(noise_power))
    assert box(coeffs, H) == pytest.approx(best, abs=1e-12)


def test_propagation_loss_for_narrow_five_ms_pulse():
    base = dict(duty=.02, period=.005, second_height=0., second_phase=0., phase=0., knee_hz=0.)
    for dm, tau, expected in ((0., 0., 11.67), (100., 0., 5.98), (500., .02, 1.90)):
        initial, observed = harmonics(dict(base, dm_trial=dm, dm_true=dm, tau_fraction=tau),
                                      200., 49.152e-6)
        assert 12*np.linalg.norm(observed)/np.linalg.norm(initial) == pytest.approx(expected, abs=.01)


def test_preflight_refuses_to_replace_published_inputs(tmp_path):
    with pytest.raises(FileExistsError):
        run(tmp_path, 1)
