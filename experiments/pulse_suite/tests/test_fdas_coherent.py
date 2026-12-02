import sys
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    available = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    available = False
pytestmark = pytest.mark.skipif(not available, reason="requires CUDA")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accel_response import box
from fdas_coherent import coefficients, detect
from fdas_fft_benchmark import full_record
from fdas_report import noise_threshold


@pytest.mark.parametrize("n,r,z", [(511, 1.03, -5.125), (512, 14.487, 0.),
                                   (513, 38.123, 7.125), (512, 30.9, -8.5)])
def test_complex_matches_direct_including_wrap_and_nyquist(n, r, z):
    x = np.random.default_rng(n).normal(size=n).astype("f")
    u = (np.arange(n)+.5)/n-.5
    rs = r + np.arange(7)/64
    zs = z + np.arange(3)/8
    h = np.arange(1, 9)
    exact = np.array([[(x @ np.exp(-2j*np.pi*(f*u+.5*w*u*u)[:, None]*h))/np.sqrt(n)
                       for f in rs] for w in zs])
    dx = cp.asarray(x)
    for data, guard in ((dx, None), (cp.fft.rfft(dx), n)):
        a = coefficients(data, n, r, zs, nr=len(rs), harmonics=len(h), guard=guard)
        np.testing.assert_allclose(a.get(), exact, atol=4e-6, rtol=2e-6)
        expected = [[box(cell, len(h)) for cell in row] for row in exact]
        np.testing.assert_allclose(detect(a, cp).get(), expected, atol=8e-6)


def test_partial_band_matches_explicit_discrete_correlation():
    n, h, r, z = 4095, 1, 9.46, -20.
    x = np.random.default_rng(123).normal(size=n).astype("f")
    # DC crossing, non-integer frequency, finite guard, no discarded bins
    # silently wrapped into positive power. Only midpoint quadrature differs.
    ft = np.fft.fft(x)
    u = (np.arange(n)+.5)/n-.5
    lo, hi = int(np.floor(r-abs(z)/2))-32, int(np.ceil(r+abs(z)/2))+32
    k = np.arange(lo, hi+1)
    template = np.fft.fft(np.exp(2j*np.pi*(r*u+.5*z*u*u)))
    exact = np.vdot(template[k % n], ft[k % n])/(n*np.sqrt(n))
    ds = cp.fft.rfft(cp.asarray(x))
    errors = [abs(coefficients(ds, n, r, [z], nr=1, harmonics=h, guard=32,
                               oversample=q).item()-exact) for q in (4, 8, 64)]
    assert errors[0] < 1e-3
    assert errors[1] < .35*errors[0]
    assert errors[2] < 3e-6


@pytest.mark.parametrize("n", [2047, 2048])
def test_full_record_fft_baseline_subbin_phase_and_shared_drift(n):
    x = np.random.default_rng(n).standard_normal(n).astype("f")
    rs = 8.495 + np.arange(9)/64
    zs = np.array([-2., -1., 0., 1., 2.])
    h = np.arange(1, 9)
    u = (np.arange(n)+.5)/n-.5
    expected = np.array([[(x @ np.exp(-2j*np.pi*(r*u + .5*z*u*u)[:, None]*h))/np.sqrt(n)
                          for r in rs] for z in zs])
    actual, count = full_record(cp.asarray(x), rs, zs, len(h))
    assert count == len(set((h[:, None]*zs).ravel()))
    np.testing.assert_allclose(actual.get(), expected, atol=4e-5)
    valid = np.ones((len(zs), len(rs)), bool)
    valid[0] = False
    valid[1:4, :2] = False
    pruned, _ = full_record(cp.asarray(x), rs, zs, len(h), valid=valid)
    np.testing.assert_allclose(pruned.get()[valid], expected[valid], atol=4e-5)
    assert not np.any(pruned.get()[~valid])


def test_drifting_pulse_recovered_only_by_correct_drift():
    n, r, z, phase = 65536, 341.487, -160.125, .37
    u = (np.arange(n)+.5)/n-.5
    turns = (r*u+.5*z*u*u-phase+.5) % 1 - .5
    x = np.exp(-.5*(turns/.025)**2).astype("f")
    x -= x.mean()
    a = coefficients(cp.fft.rfft(cp.asarray(x)), n, r, [-z, 0., z],
                     nr=1, harmonics=32, guard=128)
    scores = detect(a, cp).get().ravel()
    assert scores[2] > 5*max(scores[:2])
    k = np.arange(1, 33)
    truth = x @ np.exp(-2j*np.pi*(r*u+.5*z*u*u)[:, None]*k)/np.sqrt(n)
    expected = box(truth, 32)
    # Finite guard: test signal-amplitude retention, not numerical equality.
    assert abs(scores[2]/expected-1) < .001
    full = coefficients(cp.asarray(x), n, r, [z], nr=1, harmonics=32, guard=None)
    np.testing.assert_allclose(full.get().ravel(), truth, atol=5e-6)


def test_window_false_alarm_cutoff_uses_only_calibration_maxima():
    shuffled = np.random.default_rng(4).permutation(np.arange(1., 79.))
    assert noise_threshold(shuffled) == 76
    assert np.count_nonzero(shuffled > 76) == 2
