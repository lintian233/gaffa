"""Finite-grid laboratory for a constant-acceleration coherent search."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy import fft

from accel_response import C, widths

H, LEAVES, ORDER = 32, 128, 20
DR, DZ = 1/64, 1/8
NR, NZ = 128, 64
SLACK = 1e-6
HARMONICS = np.arange(1, H + 1)


def direct(x, r, z, u):
    phase = -2j*np.pi*(r*u + .5*z*u*u)
    return np.array([np.dot(x, np.exp(h*phase)) for h in HARMONICS])


def tree(x, r, z, u, depth):
    """Coherent transform in each node's own centered time frame."""
    if not depth:
        return direct(x, r, z, u)
    total = np.zeros(H, dtype=complex)
    for sign, mask in ((-1, u < 0), (1, u >= 0)):
        child = tree(x[mask], r/2 + sign*z/8, z/4, 2*u[mask]-sign/2, depth-1)
        total += child * np.exp(-2j*np.pi*HARMONICS*(sign*r/4 + z/32))
    return total


def prefix(coeff):
    a = np.zeros((*coeff.shape[:-1], H+1), dtype=complex)
    a[..., 1:] = coeff
    profile = np.fft.irfft(a, n=2*H) * (2*H)
    profile -= profile.mean(axis=-1, keepdims=True)
    return np.concatenate([np.zeros_like(profile[..., :1]),
                           np.cumsum(np.tile(profile, (1,)*(profile.ndim-1)+(2,)),
                                     axis=-1)], axis=-1)


def boxes(sums, width, weight):
    return (sums[..., width:width+2*H] - sums[..., :2*H])*weight


def best(coeff):
    sums = prefix(coeff)
    bank = widths(H)
    scores = np.stack([boxes(sums, w, scale) for w, scale in bank])
    iw, phase = np.unravel_index(np.argmax(scores), scores.shape)
    return float(scores[iw, phase]), bank[iw][0], int(phase)


class Oracle:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        array = np.ctypeslib.ndpointer
        row = array(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
        dst = array(dtype=np.complex128, flags="C_CONTIGUOUS")
        for name in ("moments", "spot"):
            f = getattr(self.lib, name)
            f.argtypes = [row, ct.c_int64, ct.c_double, ct.c_double, dst]
            f.restype = None
        self.lib.whiten.argtypes = [array(dtype=np.complex64, ndim=1, flags="C_CONTIGUOUS"),
                                    ct.c_int64, ct.c_double]
        self.lib.whiten.restype = ct.c_int

    def whiten(self, raw, duration):
        spectrum = fft.rfft(raw - np.float32(raw.mean(dtype=np.float64)))
        if self.lib.whiten(spectrum, raw.size, duration):
            raise ValueError("PRESTO reference rejected observation spectrum")
        x = fft.irfft(spectrum, n=raw.size, overwrite_x=True)
        x -= np.float32(x.mean(dtype=np.float64))
        x /= np.float32(np.sqrt(np.einsum("i,i->", x, x, dtype=np.float64)/x.size))
        return x

    def project(self, x, r, z):
        weights = np.empty((LEAVES,H,ORDER), dtype=complex)
        self.lib.moments(x, x.size, r, z, weights)
        return weights

    def spot(self, x, r, z):
        out = np.empty((2,H), dtype=complex)
        self.lib.spot(x, x.size, r, z, out)
        return out


@lru_cache(1)
def patch_factors():
    angles = np.pi*(np.arange(ORDER)+.5)/ORDER
    to_nodes = np.cos(np.arange(ORDER)[:,None]*angles) * (2/ORDER)
    to_nodes[0] *= .5
    u = ((np.arange(LEAVES)[:,None]+.5+np.cos(angles)/2)/LEAVES-.5).ravel()
    rs, zs = (np.arange(NR)-NR//2)*DR, (np.arange(NZ)-NZ//2)*DZ
    # Only the residual chirp is interpolated. No spectral band is dropped.
    freq = np.exp(-2j*np.pi*HARMONICS[:,None,None]*u[None,:,None]*rs)
    drift = np.exp(-1j*np.pi*HARMONICS[:,None,None]*zs[None,:,None]*u**2)
    return to_nodes, freq, drift


def patch(weights):
    transform, freq, drift = patch_factors()
    coeff = (weights @ transform).transpose(1,0,2).reshape(H,-1)
    half = LEAVES*ORDER//2
    out = np.empty((2,NZ,NR,H), dtype=complex)
    for side in range(2):
        sl = slice(side*half,(side+1)*half)
        out[side] = ((drift[:,:,sl]*coeff[:,None,sl]) @ freq[:,sl,:]).transpose(1,2,0)
    return out


def geometry(case):
    role, T = case["role"], case["duration"]
    lo, hi = T/case["period_max"], T/case["period_min"]
    if role == "development":
        rc, zc = case["grid_points"]["accel"][:2]
    elif role == "calibration":
        # Deterministic, data-independent frequency and signed drift for controls.
        rng = np.random.default_rng(case["white_seed"])
        rc = lo + round((np.exp(rng.uniform(np.log(lo),np.log(hi)))-lo)/DR)*DR
        zc = round((rc*T*500/C)*rng.uniform(-.85,.85)/DZ)*DZ
    else:
        raise ValueError("development or calibration only")
    rs = rc+(np.arange(NR)-NR//2)*DR
    zs = zc+(np.arange(NZ)-NZ//2)*DZ
    valid = (rs >= lo-1e-10) & (rs <= hi+1e-10) & (abs(zs[:,None]) <= 500*rs*T/C)
    if not valid.any():
        raise ValueError("empty experimental window")
    if H*(rs.max()+abs(zs).max()/2) >= case["nsamples"]/2:
        raise ValueError("window would cross Nyquist at H=32")
    return rc, zc, valid


def shrink(x):
    z, r = x.shape[:2]
    dz, dr = 1+(z>1), 1+(r>1)
    return x.reshape(z//dz,dz,r//dr,dr,*x.shape[2:]).max(axis=(1,3))


def pyramid(halves, valid):
    """Exhaustive oracle: fixed profile width/phase, independently relaxed theta."""
    if valid.shape != halves.shape[1:3] or not valid.any():
        raise ValueError("invalid cell mask")
    if any(n & (n-1) for n in valid.shape):
        raise ValueError("dyadic grid required")
    prefixes = prefix(halves)
    bounds = []
    exact = np.full(valid.shape,-np.inf)
    for w, scale in widths(H):
        l, r = boxes(prefixes,w,scale)
        l[~valid] = -np.inf
        r[~valid] = -np.inf
        i = 0
        while True:
            value = (l+r).max(axis=-1)
            if not i:
                np.maximum(exact,value,out=exact)
            if i == len(bounds):
                bounds.append(value)
            else:
                np.maximum(bounds[i],value,out=bounds[i])
            if l.shape[:2] == (1,1):
                break
            l, r = shrink(l), shrink(r)
            i += 1
    maxima = [exact]
    for u in bounds[1:]:
        e = shrink(maxima[-1])
        good = np.isfinite(e)
        if np.any(u[good]+SLACK < e[good]):
            raise AssertionError("unsafe bound")
        maxima.append(e)
    return bounds, maxima


def walk(bounds, maxima, threshold):
    # Count every child that needs a fine score, BEFORE its own threshold test.
    active = np.isfinite(bounds[-1])
    levels = []
    for i in reversed(range(len(bounds))):
        u, e = bounds[i], maxima[i]
        good = np.isfinite(e)
        gap = (u[good]-e[good])
        levels.append(dict(depth=len(bounds)-1-i, cells=int(good.sum()),
                           visited=int(active.sum()), gap_sum=float(gap.sum()),
                           gap_max=float(gap.max())))
        if i:
            children = bounds[i-1]
            keep = active & (u+SLACK >= threshold)
            active = (keep.repeat(children.shape[0]//u.shape[0], axis=0)
                      .repeat(children.shape[1]//u.shape[1], axis=1) & np.isfinite(children))
    exact_hits = maxima[0] > threshold
    tree_hits = active & exact_hits
    return dict(hits=int(exact_hits.sum()), missed=int((exact_hits & ~tree_hits).sum()),
                extra=int((tree_hits & ~exact_hits).sum()),
                border=int((np.abs(maxima[0]-threshold) <= SLACK).sum()),
                fine=int(active.sum())), levels
