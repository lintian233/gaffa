import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from chirp_screen import (BANK, DR, DZ, H, HARMONICS, LEVELS, NR, NZ, ScreenOracle,
                          block_size, evaluate, factors, search, slopes, width_max)
from chirp_tree import direct, patch_factors, shrink


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    lib = tmp_path_factory.mktemp("screen")/"chirp.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++20", "-fopenmp",
                    "-shared", "-fPIC", str(HERE/"chirp_oracle.cpp"), "-o", str(lib)], check=True)
    return ScreenOracle(lib)


def test_bounds_use_global_norm_and_irfft_nyquist(oracle):
    rng = np.random.default_rng(413)
    x = rng.normal(size=4097).astype("f4")
    u = (np.arange(x.size)+.5)/x.size-.5
    np.testing.assert_allclose(oracle.absolute_moments(x),
        (np.abs(x) @ np.array([abs(u), u*u/2]).T)/np.sqrt(x.size), rtol=1e-13)
    coeff = rng.normal(size=H)+1j*rng.normal(size=H)
    for iw, (w, scale) in enumerate(BANK):
        weights = np.stack([np.exp(2j*np.pi*HARMONICS[:, None] *
                            (p+np.arange(w))/(2*H)).sum(axis=1) for p in range(2*H)])*scale
        weights[:, :-1] *= 2
        np.testing.assert_allclose(2*np.pi*abs(weights) @ HARMONICS, slopes()[iw], atol=1e-10)
        assert width_max(coeff)[iw] == pytest.approx((weights @ coeff).real.max(), abs=1e-12)


@pytest.mark.parametrize("level", [0, 1, 4, LEVELS-1])
def test_masked_projection_matches_direct_at_true_cell_centers(oracle, level):
    rng = np.random.default_rng(5)
    x = rng.normal(size=4097).astype("f4")
    u = (np.arange(x.size)+.5)/x.size-.5
    rc, zc = 23.25, -7.125
    coeff = oracle.project(x, rc, zc)
    nodes = (coeff @ patch_factors()[0]).transpose(1, 0, 2).reshape(H, -1)
    sz, sr = block_size(level)
    valid = np.zeros((NZ//sz, NR//sr), dtype=bool)
    valid[:3:2, :5:2] = True
    result = evaluate(nodes, level, valid)[0]
    for z, r in np.argwhere(valid):
        rt, zt = rc+(r*sr+(sr-1)/2-NR//2)*DR, zc+(z*sz+(sz-1)/2-NZ//2)*DZ
        ref = direct(x, rt, zt, u)/np.sqrt(x.size)
        np.testing.assert_allclose(result[z,r], ref, atol=2e-10, rtol=0)


@pytest.mark.parametrize("amplitude,threshold", [(0., 7.), (1., 4.), (.3, 1.2)])
def test_independent_pruned_search_matches_dense(oracle, amplitude, threshold):
    rng = np.random.default_rng(54)
    x = (rng.normal(size=2049)*amplitude).astype("f4")
    valid = np.zeros((NZ, NR), dtype=bool)
    valid[:3, :7] = True
    valid[-1, -1] = True
    ref, truth = search(oracle, x, 17.3125, 5., valid, "dense", threshold)
    for method in ("center", "oracle", "guard"):
        result, hits = search(oracle, x, 17.3125, 5., valid, method, threshold)
        assert np.array_equal(hits, truth)
        exact = ref.scores
        for level in range(1, LEVELS):
            exact = shrink(exact)
            if level in result.bounds:
                upper = result.bounds[level]
                mask = np.isfinite(upper)
                assert (upper[mask]+1e-8 >= exact[mask]).all()
        if not amplitude:
            assert not result.fallback and not np.isfinite(result.scores).any()
            assert result.fine_projected == (valid.sum() if method == "oracle" else 0)
        elif method == "guard" and result.fallback:
            assert result.centers == 0 and result.fine_projected == valid.sum()
