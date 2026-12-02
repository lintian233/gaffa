"""Deterministic design and amplitude preflight for the binary injection suite."""

from collections import Counter
from math import pi, sqrt
import random

from accel_response import check_witness, predict
from pulse_suite import seed, smooth_samples


VERSION = "coherent-accel-v1"
BANKS = {
    "fast": (49.152e-6, .005, .030, (80, 50, 20)),
    "middle": (196.608e-6, .030, .5, (100, 70, 40)),
    "slow": (512e-6, .5, 20., (80, 80, 65)),
}
DURATIONS = (900, 1800, 3600)
BANDS = ((5, 6, 48), (6, 8, 72), (8, 10, 120), (10, 16, 72))
SCALES = {"accel": (0., 10., 50., 200., 500.), "jerk": (.001, .01, .1, .5),
          "snap": (1.e-6, 1.e-5, 1.e-4, 3.e-4)}
MODELS = ("isolated", "accel", "jerk", "snap", "orbit")
CAP = 64.


def rng(*parts):
    return random.Random(seed(VERSION, *parts))


def shuffled(items, *parts):
    items = list(items)
    rng(*parts).shuffle(items)
    return items


def families():
    records = []
    def add(model, pair, **fields):
        records.append(dict(family=f"family-{len(records):03d}", model=model,
                            pair=pair, **fields))
    for n, paired in ((8, True), (32, False)):
        for _ in range(n):
            add("isolated", paired)
    for model, total, pairs in (("accel", 42, 7), ("jerk", 48, 8), ("snap", 12, 2)):
        for tier in range(len(SCALES[model])-1):
            # A fixed family consumes two observations with the same sign.
            signs = [(-1)**(i+tier) for i in range(pairs)]
            for sign in signs:
                add(model, True, sign=sign, tier=tier)
            for sign in (-1, 1):
                for _ in range(total//2 - 2*signs.count(sign)):
                    add(model, False, sign=sign, tier=tier)
    for t, seconds in enumerate(DURATIONS):
        for k, hours in enumerate((2, 4, 8)):
            start = (2*t + k) % 8
            pairs = [(start, (start+2) % 8)]
            if t == k:
                pairs.append(((start+4) % 8, (start+6) % 8))
            common = dict(seconds=seconds, pb_s=3600.*hours)
            for phases in pairs:
                add("orbit", True, phases=phases, **common)
            for v in sorted(set(range(8)) - {v for pair in pairs for v in pair}):
                add("orbit", False, phases=(v,), **common)
    for model, dev_p, dev_s in zip(MODELS, (1, 5, 4, 1, 2), (5, 19, 16, 4, 8)):
        for pair, ndev in ((True, dev_p), (False, dev_s)):
            group = shuffled((r for r in records if r["model"] == model and r["pair"] == pair),
                             "split", model, pair)
            for i, r in enumerate(group):
                r["role"] = "development" if i < ndev else "blind"
    pairs = [r for r in records if r["pair"]]
    for r, anchor in zip(pairs, shuffled([8., 12., 18.]*26, "anchor")):
        r["anchor_white_900s"] = anchor
    for r, axis in zip((r for r in pairs if r["model"] != "orbit"),
                       shuffled(["dm", "scatter", "noise"]*22, "axis")):
        r["axis"] = axis
    for r in pairs:
        r.setdefault("axis", "orbit_phase")
    # Stratified targets avoid gaps within a band and keep interpolation away
    # from its boundary. Assign them without reference to recovery or noise.
    targets = [(lo, hi, lo+(hi-lo)*(i+.5)/n) for lo,hi,n in BANDS for i in range(n)]
    for r, (lo,hi,target) in zip((r for r in records if not r["pair"]),
                                shuffled(targets, "target")):
        r.update(band_low=lo, band_high=hi, target=target)
    return records


def slot(bank, seconds):
    dt, low, high, _ = BANKS[bank]
    n = smooth_samples(seconds, dt)
    return dict(bank=bank, requested_duration=seconds, nsamples=n, tsamp=dt,
                duration=n*dt, bytes=n*4, period_min=low, period_max=high)


def design():
    available, nulls = {}, []
    for bank, (_, _, _, counts) in BANKS.items():
        for t, (seconds,n) in enumerate(zip(DURATIONS, counts)):
            available[bank,seconds] = 4*n//5
            for i in range(n//5):
                identifier = f"null-{bank}-{seconds}-{i:02d}"
                nulls.append(dict(id=identifier, family=identifier, track="noise", source=None,
                                  white_seed=seed(VERSION, identifier, "white"),
                                  red_seed=seed(VERSION, identifier, "red"),
                                  knee_hz=(0., .3, 1., 3.)[(t+i)%4], **slot(bank, seconds)))
    # Largest remainders across the nine observing geometries.
    order = sorted(available, key=lambda k: -(2*available[k]//4 % 3))
    nc = {k: (2*available[k]//4)//3 for k in order}
    for k in order[:78-sum(nc.values())]:
        nc[k] += 1
    for k in order:
        group = shuffled((r for r in nulls if (r["bank"],r["requested_duration"]) == k), "null", *k)
        for i,r in enumerate(group):
            r["role"] = "calibration" if i < nc[k] else "holdout"
    rs = shuffled(families(), "slots")
    random_slots = rng("allocation")
    for r in sorted(rs, key=lambda v: ("seconds" not in v, not v["pair"])):
        n = 2 if r["pair"] else 1
        choices = [k for k,free in available.items() if free >= n and
                   ("seconds" not in r or r["seconds"] == k[1])]
        k, = random_slots.choices(choices, weights=[available[k] for k in choices])
        r.update(slot(*k))
        available[k] -= n
    assert sum(available.values()) == 0
    return rs, nulls


def source(r):
    gen = rng(r["family"], "source")
    f_lo = 1/r["period_max"]
    T = r["duration"]
    period = r["period_min"]*(r["period_max"]/r["period_min"])**gen.uniform(.005, .995)
    half_cell = seed(VERSION, r["family"], "edge") % 4 == 0
    if half_cell and r["model"] != "orbit":
        period = 1/(f_lo + (int((1/period - f_lo)*T*64)+.5)/(64*T))
    model = r["model"]
    s = dict(model=model, period=period, phase=gen.random(),
             duty=gen.choice((.02, .05, .10, .20)), a=0., j=0., s=0.)
    shape = gen.choice(("single", "single", "single", "double", "interpulse"))
    s.update(shape=shape, second_height=0. if shape == "single" else gen.choice((.3,.6,.9)),
             second_phase=.5 if shape == "interpulse" else .2)
    if model == "orbit":
        s.update(pb_s=r["pb_s"], x_lts=(r["pb_s"]/7200.)**(2/3))
    elif model in SCALES:
        lo, hi = SCALES[model][r["tier"]:r["tier"]+2]
        mag = gen.uniform(lo,hi) if lo == 0 else lo*(hi/lo)**gen.random()
        if model in ("jerk", "snap"):
            s["a"] = gen.choice((0., gen.uniform(-500,500), gen.uniform(-100,100)))
        if model == "snap":
            s["j"] = gen.choice((0.,gen.uniform(-.5,.5)))
        key = {"accel":"a", "jerk":"j", "snap":"s"}[model]
        if half_cell:
            power, step = {"accel":(2,.125), "jerk":(3,1.), "snap":(4,8.)}[model]
            scale = T**power/(299792458.*period)
            edge = (int(mag*scale/step)+.5)*step/scale
            if lo < edge <= hi:
                mag = edge
        s[key] = r["sign"]*mag
    return s


def material(r, base, attempt, arm):
    gen = rng(r["family"], "environment", attempt)
    dm = gen.choice((0.,30.,100.,300.,600.,1000.,1500.))
    off = gen.choice((0., 0., -.5, -.25, .25, .5))
    tau = gen.choice((0., 0., .001, .01, .02, .05, .1))
    knee = gen.choice((0., 0., .3, 1., 3.))
    s = base.copy()
    if r["pair"]:
        # Identical random draws for both arms; vary exactly the named axis.
        if r["axis"] == "dm":
            low, high = gen.choice((0.,30.)), gen.choice((100.,300.,600.,1000.))
            dm, off = (low if arm == 0 else high), 0.
        elif r["axis"] == "scatter":
            strong = gen.choice((.01,.02,.05,.1))
            tau = 0. if arm == 0 else strong
        elif r["axis"] == "noise":
            red = gen.choice((.3,1.,3.))
            knee = 0. if arm == 0 else red
    if r["model"] == "orbit":
        s["theta_rad"] = pi*r["phases"][arm]/4
    step = .5 if dm < 300 else 1. if dm < 1500 else 2.5
    return dict(s, dm_trial=dm, dm_true=dm+(abs(off) if dm == 0 else off)*step,
                tau_fraction=tau, knee_hz=knee)


def evaluate(r):
    out = []
    base = source(r)
    for arm in range(2 if r["pair"] else 1):
        rejected = []
        for attempt in range(64):
            s = material(r, base, attempt, arm)
            unit, witnesses, coordinates, err = predict(r, s)
            if r["pair"]:
                flux = r["anchor_white_900s"]*sqrt(r["duration"]/900)/unit["white"]
            else:
                flux = r["target"]/unit["jerk"]
            white = flux*unit["white"]
            if white <= CAP:
                break
            rejected.append(dict(attempt=attempt, required_white=white,
                                 **{k:s[k] for k in ("dm_true","dm_trial","knee_hz","tau_fraction")}))
        else:
            raise ValueError(f"unattainable target under brightness cap: {r}")
        track = "fixed" if r["pair"] else "calibrated"
        key = r["family"]
        ident = key + (("-A","-B")[arm] if r["pair"] else "")
        entry = dict(slot(r["bank"], r["requested_duration"]), id=ident, family=key, track=track,
                     role=r["role"], source=s, coordinates=coordinates, mean_flux=flux,
                     white_seed=seed(VERSION,key,"white"), red_seed=seed(VERSION,key,"red"),
                     pair_axis=r.get("axis"), arm="AB"[arm] if r["pair"] else None,
                     unit_snr=unit, snr={k:flux*v for k,v in unit.items()}, grid_points=witnesses,
                     integration_check_snr=err*white, rejected=rejected)
        for field in ("target", "band_low", "band_high", "anchor_white_900s", "tier"):
            if field in r:
                entry[field] = r[field]
        entry["checked_reference_snr"] = check_witness(r, s, flux, witnesses["jerk"])
        out.append(entry)
    return out


def validate(rows):
    assert len(rows) == len({r["id"] for r in rows}) == 585
    assert sum(r["bytes"] for r in rows) == 29_941_720_200
    assert Counter(r["role"] for r in rows) == dict(development=78, blind=390, calibration=78, holdout=39)
    assert Counter(r["track"] for r in rows) == dict(fixed=156, calibrated=312, noise=117)
    families_by_seed = {}
    for r in rows:
        for name in ("white_seed","red_seed"):
            assert families_by_seed.setdefault(r[name], (r["family"],r["role"],name)) == (r["family"],r["role"],name)
        if r["source"]:
            assert 0 < r["snr"]["jerk"] <= r["snr"]["white"] <= CAP
            assert abs(r["checked_reference_snr"]-r["snr"]["jerk"]) < .02
        if r["track"] == "calibrated":
            assert r["band_low"] <= r["snr"]["jerk"] < r["band_high"]
            assert r["band_low"] <= r["checked_reference_snr"] < r["band_high"]
    fixed = [r for r in rows if r["track"] == "fixed"]
    for a,b in zip(fixed[::2], fixed[1::2]):
        assert (a["family"],a["arm"],b["arm"]) == (b["family"],"A","B")
        assert a["mean_flux"] == b["mean_flux"] and a["role"] == b["role"]
    assert Counter(r["source"]["model"] for r in rows if r["source"]) == dict(
        isolated=48, accel=168, jerk=144, snap=36, orbit=72)
    assert Counter(r["band_low"] for r in rows if r["track"] == "calibrated") == {
        lo:n for lo,_,n in BANDS}
