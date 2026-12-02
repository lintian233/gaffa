import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from accel_response import box, widths
from chirp_tree import (DR, DZ, H, HARMONICS, NR, NZ, SLACK, Oracle, best, direct,
                        geometry, patch, pyramid, shrink, tree, walk)


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    lib = tmp_path_factory.mktemp("chirp")/"chirp.so"
    subprocess.run([os.environ.get("CXX","c++"),"-O2","-std=c++20","-fopenmp",
                    "-shared","-fPIC",str(HERE/"chirp_oracle.cpp"),"-o",str(lib)],check=True)
    return Oracle(lib)


@pytest.mark.parametrize("n",[2048,2049])
def test_zero_drift_matches_rfft_with_sample_midpoints(n):
    rng = np.random.default_rng(n)
    x = rng.normal(size=n)
    u = (np.arange(n)+.5)/n-.5
    k = 17*HARMONICS
    ref = np.fft.rfft(x)[k]*np.exp(2j*np.pi*k*(.5-.5/n))
    np.testing.assert_allclose(tree(x,17,0,u,4),ref,atol=3e-10,rtol=0)


def test_nyquist_stays_complex_until_root():
    n = 4097
    u = (np.arange(n)+.5)/n-.5
    x = np.random.default_rng(15).normal(size=n)
    r,z = 37.35,-19.25
    actual = tree(x,r,z,u,3)
    truth = direct(x,r,z,u)
    np.testing.assert_allclose(actual,truth,atol=5e-10,rtol=0)
    assert abs(actual[-1].imag)>1
    assert best(actual)[0] == pytest.approx(box(truth,H))


@pytest.mark.parametrize("n",[8192,8193])
def test_actual_data_cache_matches_direct_both_halves(oracle,n):
    raw = np.random.default_rng(123).normal(size=n).astype("f4")
    x = oracle.whiten(raw,100.)
    assert x.mean(dtype=float) == pytest.approx(0,abs=1e-7)
    assert np.std(x,dtype=float) == pytest.approx(1,abs=1e-6)
    u = (np.arange(n)+.5)/n-.5
    r,z = 70.375, -30.5
    coeff = patch(oracle.project(x,r,z))
    for iz, ir in ((0,0),(NZ-1,NR-1),(NZ//2,NR//2),(16,75)):
        rt,zt = r+(ir-NR//2)*DR, z+(iz-NZ//2)*DZ
        ref = np.stack([direct(x[m],rt,zt,u[m])/np.sqrt(n) for m in (u<0,u>=0)])
        np.testing.assert_allclose(coeff[:,iz,ir],ref,atol=4e-10,rtol=0)
        np.testing.assert_allclose(oracle.spot(x,rt,zt),ref,atol=4e-10,rtol=0)


def brute_profile(coeff):
    # Independent evaluation by direct complex synthesis and circular window sum.
    t = np.arange(2*H)
    sig = 2*(coeff[:-1,None]*np.exp(2j*np.pi*HARMONICS[:-1,None]*t/(2*H))).real.sum(axis=0)
    sig += coeff[-1].real*(-1.)**t
    return np.array([[sum(sig[(p+np.arange(w))%(2*H)])*s for p in t] for w,s in widths(H)])


def test_relaxed_cell_is_fixed_width_and_phase_not_separate_best():
    rng = np.random.default_rng(63)
    a = rng.normal(size=(2,4,8,H))+1j*rng.normal(size=(2,4,8,H))
    valid = rng.random(size=(4,8))>.15
    valid[:2,:2] = False
    bounds, maxima = pyramid(a,valid)
    l,r = [[brute_profile(c) for c in side[valid]] for side in a]
    ref = np.max(np.array(l)+r,axis=(1,2))
    np.testing.assert_allclose(maxima[0][valid],ref,atol=1e-12)
    expected = np.max(np.max(l,axis=0)+np.max(r,axis=0))
    assert bounds[-1].item() == pytest.approx(expected)
    for i in range(1,len(bounds)):
        g = np.isfinite(maxima[i])
        assert np.all(bounds[i][g]+1e-10 >= shrink(bounds[i-1])[g])
    for t in [ref.min()-.1,*np.quantile(ref,[.2,.5,.8]),ref.max()+.1]:
        counts, levels = walk(bounds,maxima,t)
        assert counts["hits"] == (ref>t).sum()
        assert counts["missed"] == counts["extra"] == 0
        assert counts["hits"] <= counts["fine"] <= valid.sum()
        assert levels[0]["visited"] == 1


def test_weak_halves_recover_strong_parent_and_threshold_is_strict():
    a = np.zeros((2,2,2,H),complex)
    a[:,0,0,0] = 1
    u,e = pyramid(a,np.ones((2,2),bool))
    score = e[0][0,0]
    assert best(a[0,0,0])[0]<score*.75
    assert walk(u,e,score*.75)[0]["hits"] == 1
    assert walk(u,e,score)[0]["hits"] == 0
    assert walk(u,e,score+SLACK/2)[0]["fine"] == 4
    assert walk(u,e,score+.001)[0]["fine"] == 0


def test_invalid_mask_and_data_split():
    with pytest.raises(ValueError):
        pyramid(np.zeros((2,2,2,H)),np.zeros((2,2),bool))
    with pytest.raises(ValueError):
        pyramid(np.zeros((2,2,3,H)),np.ones((2,3),bool))
    cfg = dict(role="development", duration=900.,nsamples=1800000,period_min=.5,
               period_max=20.,grid_points={"accel":[45.,0.,0.,0.]})
    r,z,m = geometry(cfg)
    assert m[:, :NR//2].sum()==0 and m[NZ//2,NR//2:].all()
    assert not m[0].any()
    for role in ("holdout","blind"):
        with pytest.raises(ValueError,match="only"):
            geometry(dict(cfg,role=role))
