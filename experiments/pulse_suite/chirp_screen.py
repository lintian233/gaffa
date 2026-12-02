"""Finite-grid CPU experiment for the Lean center bound (not a production search)."""

import ctypes as ct
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter

import numpy as np

from accel_response import widths
from chirp_tree import (DR, DZ, H, HARMONICS, LEAVES, NR, NZ, ORDER, SLACK,
                        Oracle, boxes, patch_factors, prefix, shrink)


class ScreenOracle(Oracle):
    def __init__(self, library):
        super().__init__(library)
        array = np.ctypeslib.ndpointer
        self.lib.abs_time_moments.argtypes = [
            array(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"), ct.c_int64,
            array(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")]
        self.lib.abs_time_moments.restype = None

    def absolute_moments(self, x):
        out = np.empty(2)
        self.lib.abs_time_moments(x, x.size, out)
        return out


LEVELS = max(NR, NZ).bit_length()
BANK = widths(H)


@lru_cache(1)
def slopes():
    # irfft: conjugate harmonic pairs enter twice; Nyquist is real and enters once.
    phase = np.arange(2*H)*np.pi/H
    synth = np.exp(1j * HARMONICS[:, None] * phase)
    synth[:-1] *= 2
    return np.array([2*np.pi * scale * (HARMONICS @ abs(synth[:, :w].sum(axis=1)))
                     for w, scale in BANK])


def block_size(level):
    return min(2**level, NZ), min(2**level, NR)


@lru_cache(None)
def factors(level):
    if level == 0:
        _, freq, drift = patch_factors()
        return freq, drift
    sz, sr = block_size(level)
    angles = (np.arange(ORDER)+.5)*np.pi/ORDER
    u = ((np.arange(LEAVES)[:, None]+.5+np.cos(angles)/2)/LEAVES-.5).reshape(-1)
    r = (np.arange(0, NR, sr)+(sr-1)/2-NR//2)*DR
    z = (np.arange(0, NZ, sz)+(sz-1)/2-NZ//2)*DZ
    h = HARMONICS[:, None, None]
    return (np.exp(-2j*np.pi*h*u[None, :, None]*r),
            np.exp(-1j*np.pi*h*z[None, :, None]*u**2))


def populations(valid):
    levels = []
    for level in range(LEVELS):
        sz, sr = block_size(level)
        levels.append(valid.reshape(NZ//sz, sz, NR//sr, sr).sum(axis=(1, 3)))
    return levels


def _indices(values):
    if values[-1]-values[0]+1 == len(values):
        return slice(values[0], values[-1]+1)
    return values


def evaluate(nodes, level, active, split=False):
    """Matrix products only for requested coordinates; batch equal row masks for BLAS."""
    freq, drift = factors(level)
    out = np.empty((2 if split else 1, *active.shape, H), complex)
    groups = {}
    for row in np.flatnonzero(active.any(axis=1)):
        groups.setdefault(active[row].tobytes(), []).append(row)
    mid = nodes.shape[1]//2
    parts = (slice(None, mid), slice(mid, None)) if split else (slice(None),)
    for rows in groups.values():
        ri = np.array(rows)
        ci = np.flatnonzero(active[ri[0]])
        iz, ir = _indices(ri), _indices(ci)
        for j, sl in enumerate(parts):
            coeff = (drift[:, iz, sl] * nodes[:, None, sl]) @ freq[:, sl, ir]
            out[j, ri[:, None], ci, :] = coeff.transpose(1, 2, 0)
    return out


def width_max(coeff):
    sums = prefix(coeff)
    return np.stack([boxes(sums, w, scale).max(axis=-1) for w, scale in BANK], axis=-1)


def leaf_scores(coeff, active):
    scores = np.full(active.shape, -np.inf)
    if active.any():
        scores[active] = width_max(coeff[active]).max(axis=-1)
    return scores


def expand(keep, population):
    return (keep.repeat(population.shape[0]//keep.shape[0], axis=0)
            .repeat(population.shape[1]//keep.shape[1], axis=1) & (population != 0))


def oracle_bounds(half, valid):
    # This reference pays to compute BOTH dense half-spectra. Do not use it in center_search.
    # Set inactive entries before prefix() to avoid arithmetic on uninitialized coefficients.
    half[:, ~valid] = 0
    sums = prefix(half)
    bounds = [None]*LEVELS
    for w, scale in BANK:
        a, b = boxes(sums, w, scale)
        a[~valid] = b[~valid] = -np.inf
        for level in range(1, LEVELS):
            a, b = shrink(a), shrink(b)
            val = (a+b).max(axis=-1)
            bounds[level] = val if bounds[level] is None else np.maximum(bounds[level], val)
    return bounds


@dataclass
class Result:
    scores: np.ndarray = None
    bounds: dict = field(default_factory=dict)
    root_coeff: np.ndarray = None
    moments_s: float = 0.
    project_s: float = 0.
    screen_s: float = 0.
    leaves_s: float = 0.
    search_s: float = 0.
    floor: float = 0.
    centers: int = 0
    fine_projected: int = 0
    fallback: bool = False


def center_search(nodes, counts, m1, m2, threshold, result):
    active = counts[-1] != 0
    for level in reversed(range(1, LEVELS)):
        if not active.any():
            return np.zeros(counts[0].shape, dtype=bool)
        # A singleton is cheaper to score directly at its actual valid trial.
        need = active & (counts[level] >= 2)
        keep = active.copy()
        if need.any():
            sz, sr = block_size(level)
            coef = evaluate(nodes, level, need)[0][need]
            budget = (sr-1)*DR/2*m1 + (sz-1)*DZ/2*m2
            u = (width_max(coef) + budget*slopes()).max(axis=-1)
            keep[need] = u + SLACK >= threshold
            result.centers += len(coef)
            if level == LEVELS-1:
                result.root_coeff = coef[0].copy()
            upper = np.full(active.shape, np.nan)
            upper[need] = u
            result.bounds[level] = upper
        active = expand(keep, counts[level-1])
    return active


def search(oracle, x, rc, zc, valid, method, threshold):
    """Timed from whitened samples to hit mask; no other method's products are accepted."""
    start = perf_counter()
    result = Result()
    counts = populations(valid) if method in ("oracle", "center") else None
    if method in ("center", "guard"):
        t = perf_counter()
        m1, m2 = oracle.absolute_moments(x)
        # At width one the mean over all phases is zero, so the best phase score is >= 0.
        # Any cell with two distinct grid points has at least one half-step of radius.
        result.floor = slopes()[0] * min(DR*m1/2, DZ*m2/2)
        result.moments_s = perf_counter()-t
        if method == "guard":
            result.fallback = bool(result.floor > threshold + SLACK)
            if not result.fallback:
                counts = populations(valid)
    t = perf_counter()
    weights = oracle.project(x, rc, zc)
    transform, _, _ = patch_factors()
    nodes = np.ascontiguousarray((weights @ transform).transpose(1, 0, 2).reshape(H, -1))
    result.project_s = perf_counter()-t
    t = perf_counter()
    if method == "oracle":
        half = evaluate(nodes, 0, valid, split=True)
        result.fine_projected = int(valid.sum())
        upper = oracle_bounds(half, valid)
        active = counts[-1] != 0
        for level in reversed(range(1, LEVELS)):
            result.bounds[level] = upper[level]
            active = expand(active & (upper[level]+SLACK >= threshold), counts[level-1])
        result.screen_s = perf_counter()-t
        t = perf_counter()
        scores = np.full(valid.shape, -np.inf)
        if active.any():
            scores[active] = width_max(half[0, active]+half[1, active]).max(axis=-1)
    else:
        if method == "center" or (method == "guard" and not result.fallback):
            active = center_search(nodes, counts, m1, m2, threshold, result)
        elif method == "dense" or result.fallback:
            active = valid
        else:
            raise ValueError(method)
        result.screen_s = perf_counter()-t
        t = perf_counter()
        result.fine_projected = int(active.sum())
        if active.any():
            scores = leaf_scores(evaluate(nodes, 0, active)[0], active)
        else:
            scores = np.full(valid.shape, -np.inf)
    result.scores = scores
    hits = scores > threshold
    result.leaves_s = perf_counter()-t
    result.search_s = perf_counter()-start
    return result, hits
