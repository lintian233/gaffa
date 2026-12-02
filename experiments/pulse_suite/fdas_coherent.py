"""Single-DM complex FDAS, midpoint phase convention. Experiment only (CuPy).

The Fourier response is correlated with one input band per harmonic. Synthesize
that band on a short midpoint lattice, multiply by each independent drift
filter, then use a Bluestein FFT to evaluate the requested fractional bins.
There is no power detection, drift recursion or per-harmonic threshold.
"""

from dataclasses import dataclass
from functools import lru_cache

import cupy as cp
import numpy as np
from scipy.fft import next_fast_len

from accel_response import widths
from chirp_tree import DR, H, NR


def phasor(cycles):
    return cp.exp((2j * np.pi) * cycles).astype(cp.complex64)


@dataclass
class Zoom:
    length: int
    before: cp.ndarray
    kernel: cp.ndarray
    after: cp.ndarray


def make_zoom(m, count, step):
    length = next_fast_len(m + count - 1)
    t = cp.arange(m, dtype=cp.float64)
    j = cp.arange(count, dtype=cp.float64)
    # Use chirp convolution for exp(-2 pi i step * t * j / m).
    before = phasor(-.5 * step / m * t**2)
    b = cp.zeros(length, dtype=cp.complex64)
    b[:count] = phasor(.5 * step / m * j**2)
    if m > 1:
        b[-(m-1):] = before[1:][::-1].conj()
    after = phasor(-.5 * step / m * j**2 - step * (.5/m - .5) * j)
    return Zoom(length, before, cp.fft.fft(b), after)


# Keep only small tables; a full-time reference plan may be hundreds of MiB.
_small_zoom = lru_cache(maxsize=48)(make_zoom)


def drift_rows(envelope, d0, step, drift, count):
    """Independent complex correlations, normalized by the caller's envelope."""
    m = envelope.size
    zoom = (_small_zoom if m <= 65536 else make_zoom)(m, count, step)
    u = (cp.arange(m, dtype=cp.float64) + .5) / m - .5
    mid = float(drift[len(drift)//2])
    base = envelope * zoom.before * phasor(-d0*u - .5*mid*u*u)
    # Bound temporary arrays for full-duration FFTs. Shared chirps and the
    # forward transform of the Bluestein kernel are reused by all drift rows.
    block = max(1, min(len(drift), (1 << 22) // zoom.length))
    out = cp.empty((len(drift), count), dtype=cp.complex64)
    for start in range(0, len(drift), block):
        w = cp.asarray(drift[start:start+block] - mid)
        v = base * phasor(-.5*w[:, None]*(u*u))
        a = cp.fft.fft(v, n=zoom.length, axis=-1)
        a *= zoom.kernel
        out[start:start+len(w)] = cp.fft.ifft(a, axis=-1)[:, :count] * zoom.after
    return out


def band_envelope(spectrum, n, center, lo, hi, oversample):
    # 'spectrum' is an unnormalized RFFT. Reconstruct both sides, including
    # negative frequencies when a wide template near DC needs them.
    size = hi - lo + 1
    if size >= n:
        lo, hi, size = -(n//2), (n-1)//2, n
    m = min(n, max(256, 1 << (int(np.ceil(size*oversample))-1).bit_length()))
    k = cp.arange(lo, hi+1, dtype=cp.int64)
    index = k % n
    a = spectrum[cp.minimum(index, n-index)]
    a = cp.where(index <= n//2, a, a.conj())
    offset = k-center
    v = cp.zeros(m, dtype=cp.complex64)
    # Rotate from the original sample origin to the *short lattice* midpoint
    # origin, and heterodyne by center. The IFFT contributes quadrature's 1/m.
    v[offset % m] = (a * ((-1 if center % 2 else 1) / np.sqrt(n))
                      * phasor(.5*(offset/m - k/n)))
    return cp.fft.ifft(v)


def coefficients(data, n, rfirst, z, *, guard, dr=DR, nr=NR, harmonics=H,
                 oversample=4):
    """guard=None: full-time dechirp + zoom FFT, no guard/quadrature truncation.

    With guard set, data is a whitened RFFT; otherwise it is the whitened
    real series. Output is [drift, fractional frequency, complex harmonic].
    """
    z = np.asarray(z, dtype=np.float64)
    if (not len(z) or n < 2 or nr < 1 or dr <= 0 or oversample < 1
            or (guard is not None and guard < 0)):
        raise ValueError("invalid FDAS window")
    if data.ndim != 1 or data.size != (n if guard is None else n//2+1):
        raise ValueError("wrong input extent")
    out = cp.empty((len(z), nr, harmonics), dtype=cp.complex64)
    for h in range(1, harmonics+1):
        low, high = h*rfirst, h*(rfirst+(nr-1)*dr)
        if guard is None:
            # Divide once, not once per FFT bin.
            if h == 1:
                envelope = data / np.float32(np.sqrt(n))
            center = 0
        else:
            center = round(.5*(low+high))
            half_drift = .5*h*max(abs(z.min()), abs(z.max()))
            lo = int(np.floor(low-half_drift))-guard
            hi = int(np.ceil(high+half_drift))+guard
            envelope = band_envelope(data, n, center, lo, hi, oversample)
        out[..., h-1] = drift_rows(envelope, low-center, h*dr, h*z, nr)
    return out


def detect(coeff, xp):
    """Same DC-free real profile, real Nyquist and circular widths on CPU/GPU."""
    h = coeff.shape[-1]
    padded = xp.zeros((*coeff.shape[:-1], h+1), dtype=coeff.dtype)
    padded[..., 1:] = coeff
    profile = xp.fft.irfft(padded, n=2*h) * (2*h)
    profile -= profile.mean(axis=-1, keepdims=True)
    prefix = xp.concatenate((xp.zeros_like(profile[..., :1]),
                             xp.cumsum(xp.concatenate((profile, profile), axis=-1),
                                       axis=-1)), axis=-1)
    peak = xp.full(coeff.shape[:-1], -xp.inf, dtype=profile.dtype)
    for w, scale in widths(h):
        box = (prefix[..., w:w+2*h] - prefix[..., :2*h]).max(axis=-1)
        peak = xp.maximum(peak, box*scale)
    return peak
