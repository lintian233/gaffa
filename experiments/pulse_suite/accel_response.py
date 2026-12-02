"""Signal-only, long-observation harmonic response; no observation-sized arrays."""

from functools import lru_cache
from itertools import product
from math import ceil, factorial, sqrt

import numpy as np
from numpy.polynomial import Legendre, Polynomial
from numpy.polynomial import polynomial as poly


C = 299_792_458.
HS = (8, 16, 32)
MODELS = ("frequency", "accel", "jerk", "snap")
# Coordinates are r=f*T, z=f'*T^2, w=f''*T^3, q=f'''*T^4, at mid-observation.
STEPS = (1/64, 1/8, 1., 8.)
LIMITS = (500., .5, .0003)
FACTORS = np.array([2.**k * factorial(k) for k in range(1, 5)])
RF = np.linspace(1000., 1500., 513)
NU = (RF[1:] + RF[:-1]) / 2
WEIGHTS = (NU/1500.)**-1.6


def orbit_correction(v, period, duration, pb, theta):
    """Phase minus its midpoint tangent and the instantaneous frequency at arrival."""
    omega = 2*np.pi/pb
    x = (pb/7200.)**(2/3)  # light seconds; fixed mass function
    t = np.asarray(v)*duration/2
    slope = 1 + x*omega*np.cos(theta)
    em = t.copy()
    for _ in range(4):
        angle = theta + omega*em
        delay = x*(np.sin(angle) - np.sin(theta))
        em -= (em - t + delay)/(1 + x*omega*np.cos(angle))
    phase = ((1 - 1/slope)*t - x*(np.sin(theta + omega*em) - np.sin(theta)))/period
    return phase, 1/(slope*period)


def phase_law(s, duration):
    if s["model"] == "orbit":
        def correction(v):
            return orbit_correction(v, s["period"], duration, s["pb_s"], s["theta_rad"])[0]
        # This interpolation represents the exact light-time solution, not a
        # searched Taylor order. Independently check it between fit nodes.
        p = np.polynomial.Chebyshev.interpolate(correction, 18).convert(kind=Polynomial)
        probes = np.linspace(-1, 1, 97)
        if np.max(np.abs(p(probes) - correction(probes))) > 1e-8:
            raise ValueError("orbit interpolation exceeds the phase tolerance")
        f = orbit_correction(0., s["period"], duration, s["pb_s"], s["theta_rad"])[1]
        return f, p
    f = 1/s["period"]
    coords = [-f*s[k]*duration**n/C for n, k in enumerate(("a", "j", "s"), 2)]
    return f, Polynomial([0., 0., *(coords / FACTORS[1:])]).trim()


def profile_harmonics(s, f, dt):
    # Same 512-channel transfer as pulse_injection.h. Unit amplitude is unit
    # *mean* source flux in sample-noise units, not unit peak height.
    h = np.arange(1, max(32, ceil(2.25/s["duty"])) + 1)
    omega = (2*np.pi*f*h)[:, None]
    gaussian = np.exp(-.5*(2*np.pi*h*s["duty"]/np.sqrt(8*np.log(2)))**2)
    second = s["second_height"]*np.exp(-2j*np.pi*h*s["second_phase"])
    intrinsic = gaussian*(1+second)/(1+s["second_height"])
    smear = 4148.808*s["dm_true"]*(RF[:-1]**-2 - RF[1:]**-2)
    residual = 4148.808*(s["dm_true"]-s["dm_trial"])*(NU**-2 - 1500.**-2)
    tau = s["tau_fraction"]*s["period"]*(NU/1500.)**-4
    transfer = (np.sinc(omega*smear/(2*np.pi)) * np.exp(-1j*omega*residual)
                / (1 + 1j*omega*tau)) @ WEIGHTS / WEIGHTS.sum()
    observed = intrinsic*transfer*np.sinc(h*f*dt)*np.exp(-2j*np.pi*h*s["phase"])
    observed[h*f >= .5/dt] = 0
    return intrinsic, observed


def harmonics(s, f, dt):
    intrinsic, raw = profile_harmonics(s, f, dt)
    h = np.arange(1, len(raw)+1)
    return intrinsic, raw / np.sqrt(1 + (s["knee_hz"]/(h*f))**2)


@lru_cache(None)
def widths(H):
    b, w = 2*H, 1
    bank = []
    h = np.arange(1, H)
    while w/b <= .4:
        variance = 2*np.sum((np.sin(np.pi*h*w/b)/np.sin(np.pi*h/b))**2) + .5*(w % 2)
        bank.append((w, 1/np.sqrt(variance)))
        w = max(w+1, 3*w//2)
    return bank


def box(coeffs, H):
    """Expected standardized score for all allowed widths and discrete phases."""
    b = 2*H
    profile = np.fft.irfft(np.r_[0., coeffs[:H]], n=b)*b
    prefix = np.r_[0., np.cumsum(np.tile(profile, 2))]
    return max(float(np.max(prefix[w:w+b] - prefix[:b]))*weight for w, weight in widths(H))


def response(residual, tolerance):
    # Integrate the exponential of each *linear* phase segment exactly. A
    # point-sampled average can alias very large residual drifts into a signal.
    h = np.arange(1, 33)
    curvature = np.sum(np.abs(residual.deriv(2).coef))
    intervals = max(32, ceil(sqrt(32*curvature/(2*tolerance))))
    edges = residual(np.linspace(-1, 1, intervals+1))
    mid = .5*(edges[:-1] + edges[1:])
    return np.mean(np.exp((2j*np.pi)*mid[:, None]*h)
                   * np.sinc(np.diff(edges)[:, None]*h), axis=0)


def trial_points(p, order, r, duration, fmin, fmax):
    # Bounds are in physical units; the rectangular cell lattice is in r,z,w,q.
    # Use a full-window projection and local Taylor fits to seed a finite set
    # of attainable grid points. This is not an exhaustive blind bank maximum.
    fits = [p.convert(kind=Legendre).truncate(order+1).convert(kind=Polynomial)]
    if p.degree() > order:
        for x in (-.75, 0., .75):
            fits.append(p(Polynomial([x, 1])).truncate(order+1)(Polynomial([-x, 1])))
    first = fmin*duration
    last_index = int(np.floor((fmax*duration-first)/STEPS[0]))
    points = set()
    for fit in fits:
        coords = np.zeros(order)
        n = min(order, fit.degree())
        coords[:n] = fit.coef[1:n+1]*FACTORS[:n]
        coords[0] += r-first
        lower = np.floor(coords/STEPS[:order]).astype(int)
        for bits in product((0, 1), repeat=order):
            indices = lower + bits
            indices[0] = np.clip(indices[0], 0, last_index)
            rt = first + indices[0]*STEPS[0]
            for i in range(1, order):
                limit = int(np.floor(rt*duration**i*LIMITS[i-1]/(C*STEPS[i])))
                indices[i] = np.clip(indices[i], -limit, limit)
            point = list(indices*STEPS[:order])
            point[0] = rt-r
            points.add(tuple(point + [0.]*(4-order)))
    return sorted(points)


def predict(case, s):
    """Return S/N per unit mean flux and the evaluated H=32 grid witnesses."""
    T = case["duration"]
    f, p = phase_law(s, T)
    intrinsic, observed = harmonics(s, f, case["tsamp"])
    root_n = sqrt(case["nsamples"])
    b = observed[:32]*root_n
    unit = dict(white=root_n*np.linalg.norm(intrinsic)*sqrt(2),
                oracle=root_n*np.linalg.norm(observed)*sqrt(2))
    unit.update({f"exact_h{H}": box(b, H) for H in HS})
    witnesses, cache = {}, {}
    candidates = set()
    fine_delta = 0.
    for order, name in enumerate(MODELS, 1):
        candidates.update(trial_points(p, order, f*T, T, 1/case["period_max"], 1/case["period_min"]))
        for pt in sorted(candidates - cache.keys()):
            diff = p - Polynomial([0., *(pt/FACTORS)])
            cache[pt] = box(b*response(diff, .012), 32)
        winner = max(sorted(candidates), key=cache.__getitem__)
        # Re-integrate the winning template with a tighter curvature bound.
        diff = p - Polynomial([0., *(winner/FACTORS)])
        score = box(b*response(diff, .001), 32)
        fine_delta = max(fine_delta, abs(score-cache[winner])/unit["white"])
        unit[name] = score
        witnesses[name] = [f*T + winner[0], *winner[1:]]
    for key in ("accel", "jerk", "snap"):
        # The finer integral can change the order of nearly tied winners.
        prev = MODELS[MODELS.index(key)-1]
        if unit[prev] > unit[key]:
            unit[key], witnesses[key] = unit[prev], witnesses[prev]
    derivatives = [float(p.deriv(i)(0.)*2**i) for i in (2, 3, 4)]
    return ({k: float(v) for k, v in unit.items()}, witnesses,
            dict(f_mid_hz=float(f), z=derivatives[0], w=derivatives[1], q=derivatives[2],
                 **{k: -C*x/(f*T**i) for i, (k,x) in
                    enumerate(zip(("a_mid", "j_mid", "s_mid"), derivatives), 2)}),
            float(fine_delta))


def check_witness(case, s, flux, point):
    """Independent midpoint integration, phase deposition and Fourier readout."""
    T = case["duration"]
    f, p = phase_law(s, T)
    _, obs = harmonics(s, f, case["tsamp"])
    coords = np.array(point)
    coords[0] -= f*T
    trial = Polynomial([0., *(coords/FACTORS)])
    speed = np.sum(np.abs((p-trial).deriv().coef))
    # At least 12 samples per fastest residual harmonic cycle; stream nodes.
    n = max(4096, ceil(2*speed*32*12))
    bins = 8192
    hist = np.zeros(bins)
    for start in range(0, n, 32768):
        v = 2*(np.arange(start, min(start+32768,n))+.5)/n-1
        true = (orbit_correction(v, s["period"], T, s["pb_s"], s["theta_rad"])[0]
                if s["model"] == "orbit" else p(v))
        phase = ((true-trial(v)) % 1)*bins
        i = phase.astype(int)
        frac = phase-i
        hist += np.bincount(i%bins, 1-frac, minlength=bins)
        hist += np.bincount((i+1)%bins, frac, minlength=bins)
    rotations = np.fft.ifft(hist)[1:33]*(bins/n)
    return box(obs[:32]*rotations, 32)*sqrt(case["nsamples"])*flux
