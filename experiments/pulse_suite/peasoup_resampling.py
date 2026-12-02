"""Sensitivity A/B, not a Peasoup pipeline or a blind acceleration survey.

Run with DATA ORACLE OUT/runs/N.jsonl --shards 2 --shard N --device N.
One physical acceleration and the same fractional frequency bank per method.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import cupy as cp
import numpy as np

from accel_response import C
from chirp_tree import DR, H, Oracle
from fdas_coherent import detect
from fdas_fft_benchmark import interpolate, readout
from fdas_trial import load_suite, prepare, window


METHODS = ("reference", "pea_nn", "pea_sinc", "inverse_nn")
RADIUS, SUB = 24, 65536


@lru_cache(1)
def sinc_table():
    d = np.arange(RADIUS*SUB+1, dtype=float)/SUB
    weights = np.sinc(d)*np.i0(12*np.sqrt(np.maximum(0, 1-(d/RADIUS)**2)))/np.i0(12)
    return cp.asarray(weights.astype("f4"))


warp = cp.ElementwiseKernel(
    "raw float32 x, raw float32 w, int64 n, float64 k, float64 kp, int32 method, "
    "int32 native, int32 rad, int32 sub", "float32 y", r"""
    const double s = i, m2 = n-1., A = 1. + k*m2;
    const double pea = s + s*kp*(s-double(n));
    const double exact = native ? pea : 2.*s/(A+sqrt(A*A-4.*k*s));
    if (k == 0.) { y = x[i]; return; }
    if (method == 1 || method == 3) {
        y = x[__double2ll_rn(method == 1 ? pea : exact)]; return;
    }
    // Reference: adjoint of band-limited interpolation at each ORIGINAL
    // sample's true phase time. This retains the original sampling measure.
    // Method 2 instead interpolates x at the unrounded Peasoup read index.
    const double t = method == 0 ? exact : pea;
    const long long base = __double2ll_rn(t);
    const double b = base, d0 = (b-s) - k*b*(b-m2);
    const double slope = 1. + k*(m2-2.*b), B = 1.+kp*(2.*s-n);
    double acc = 0.;
    for (int j=-rad-1; j<=rad+1; ++j) {
        const long long idx = base+j;
        if (idx < 0 || idx >= n) continue;
        double d;
        if (method != 0) d = (b-t)+j;
        else if (!native) d = d0 + j*(slope-k*j);
        else {
            const double q = (b-pea)+j;
            d = 2.*q/(B+sqrt(B*B+4.*kp*q));
        }
        if (fabs(d) <= rad) acc += double(x[idx])*w[__double2ll_rn(fabs(d)*sub)];
    }
    y = float(acc);
    """, "peasoup_sensitivity_warp")


def curvature(a, dt):
    # In device_resampleII(), both host arguments are floats before a*tsamp.
    return a*dt/(2*C), float(np.float32(a)*np.float32(dt))/(2*C)


def measure(x, dt, a, rc, offsets, native=False, oracle_row=None, methods=METHODS, coeffs=None):
    n = x.size
    k, kp = curvature(a, dt)
    if max(abs(k), abs(kp))*n > .01:
        raise ValueError("outside experimentally supported monotone range")
    rs = rc + offsets
    hrs = (rs[:, None]*np.arange(1, H+1)).ravel()
    if hrs.min()*2 < 25 or hrs.max()*2+25 > n:
        raise ValueError("FFT readout touches a spectral boundary")
    centers, group, ph, weights = readout(n, hrs)
    rotate = cp.asarray(np.exp(2j*np.pi*(hrs*(k*((n-1)*.5)**2/n) % 1)).astype("c8"))
    out, validation = {}, {}
    for i, method in enumerate(METHODS):
        if method not in methods:
            continue
        if (not a and i) or (native and i == 3):
            out[method] = out["pea_nn" if native and i == 3 else "reference"].copy()
            continue
        y = warp(x, sinc_table(), np.int64(n), k, kp, np.int32(i), np.int32(native),
                 np.int32(RADIUS), np.int32(SUB), size=n)
        ft = cp.fft.rfft(y, n=2*n)
        coeff = (interpolate(ft, centers, group, ph, weights, np.int64(2*n))*rotate).reshape(-1,H)
        if coeffs is not None:
            coeffs[method] = coeff
        if method == "reference" and oracle_row is not None:
            idx, expected = oracle_row
            validation["oracle_max_abs"] = float(np.max(abs(coeff[idx].get()-expected)))
            if validation["oracle_max_abs"] > .003:
                raise AssertionError(validation)
        scores = detect(coeff, cp).get()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite search scores")
        best = int(scores.argmax())
        out[method] = dict(peak=float(scores[best]), dr=float(offsets[best]),
                           center=float(scores[np.argmin(abs(offsets))]))
        del ft, coeff, y
    return out, validation


pulse = cp.ElementwiseKernel(
    "raw float32 table, int64 m, int64 n, float64 r, float64 k, float64 kp, int32 native",
    "float32 x", r"""
    const double b=i, mid=(n-1.)*.5;
    double cycles;
    if (!native) {
        const double u=b-mid;
        cycles=r/n*u*(1.-k*u);
    } else {
        const double A=1.-kp*n;
        const double s=2.*b/(A+sqrt(A*A+4.*kp*b));
        cycles=r/n*(s-mid-k*mid*mid);
    }
    const double z=(cycles-floor(cycles))*m;
    const long long j=(long long)z;
    x=table[j]+float(z-j)*(table[(j+1)%m]-table[j]);
    """, "peasoup_control_pulse")


def control_cases():
    cases = [(T,P,a,w,False) for T in (900,3600) for P in (.005,.020,.100,1.)
             for a in (100,500) for w in (.01,.05,.15)]
    return cases + [(3600,.005,a,w,native) for a,native in
                    ((0,False),(-500,False),(500,True),(-500,True)) for w in (.01,.05,.15)]


def make_control(case):
    T, P, a, duty, native = case
    dt = .00005
    n, r = round(T/dt), T/P
    k, kp = curvature(a, dt)
    h = np.arange(1,H+1)
    # Gaussian with a fixed sub-bin phase, finite sample exposure, H=32.
    truth = (np.exp(-.5*(2*np.pi*h*duty/np.sqrt(8*np.log(2)))**2)
             *np.sinc(h*dt/P)*np.exp(-2j*np.pi*h*.173))
    m = 1<<16
    table = cp.asarray((np.fft.irfft(np.r_[0.,truth], n=m)*m).astype("f4"))
    x = pulse(table, np.int64(m), np.int64(n), r, k, kp, np.int32(native), size=n)
    return x, dt, r


def control(case):
    T, P, a, duty, native = case
    x, dt, r = make_control(case)
    offsets = np.arange(-512,513)*DR
    out, _ = measure(x, dt, a, r, offsets, native)
    return dict(kind="control", duration=T, P=P, a=a, duty=duty, native=native, methods=out)


def refit(case):
    T, P, a, duty, native = case
    x, dt, r = make_control(case)
    offsets = np.arange(-512,513)*DR
    scores = {}

    def sample(milli):
        if 490000 <= milli <= 500000 and milli not in scores:
            out, _ = measure(x,dt,milli/1000,r,offsets,methods=("pea_nn",))
            scores[milli] = out["pea_nn"]

    for m in range(490000,500001,100):
        sample(m)
    # Refine the three best separated coarse peaks, then the winning fine cell.
    seeds = []
    for m in sorted(scores,key=lambda v:-scores[v]["peak"]):
        if all(abs(s-m)>150 for s in seeds):
            seeds.append(m)
            if len(seeds)==3:
                break
    for m in seeds:
        for test in range(m-100,m+101,10):
            sample(test)
    winner = max(scores,key=lambda v:scores[v]["peak"])
    for test in range(winner-10,winner+11):
        sample(test)
    winner = max(scores,key=lambda v:scores[v]["peak"])
    return dict(kind="refit",duration=T,P=P,a=a,duty=duty,native=native,
                trials=len(scores),best_a=winner/1000,**scores[winner])


STRESS_METHODS = ("reference","pea_nn","inverse_nn")
STRESS_OFFSETS = np.arange(-512,513)*DR


@lru_cache(1)
def stress_template():
    x,dt,r = make_control((3600,.005,500,.05,False))
    c = {}
    s,_ = measure(x,dt,500,r,STRESS_OFFSETS,methods=STRESS_METHODS,coeffs=c)
    scale = 1/s["reference"]["peak"]
    return x,dt,r,scale,{m:v*scale for m,v in c.items()}


def stress(i):
    # A post-whitening stress test. Complex coefficients, not peak scores,
    # add linearly; all S/N levels in an arm use the exact same noise.
    template,dt,r,scale,signal = stress_template()
    seed = 7312000+i
    x = cp.random.RandomState(seed).standard_normal(template.size,dtype="f4")
    c = {}
    noise,_ = measure(x,dt,500,r,STRESS_OFFSETS,methods=STRESS_METHODS,coeffs=c)
    levels = (0,) if i<96 else (0,6,8,10)
    scores = {m:{"0":v["peak"]} for m,v in noise.items()}
    for amp in levels[1:]:
        for m in STRESS_METHODS:
            scores[m][str(amp)] = float(detect(c[m]+amp*signal[m],cp).max())
    error = None
    if i in (96,97):
        other,_ = measure(x+np.float32(8*scale)*template,dt,500,r,STRESS_OFFSETS,methods=STRESS_METHODS)
        error = max(abs(other[m]["peak"]-scores[m]["8"]) for m in STRESS_METHODS)
        if error > .001:
            raise AssertionError(("input-level injection vs coefficient addition",error))
    return dict(kind="stress",role="calibration" if i<96 else "holdout",seed=seed,
                scores=scores,linear_check=error)


def suite_case(case, data, files, oracle, spot):
    x, ft = prepare(data, case, files[case["id"]], oracle)
    del ft
    rc, zc, _ = window(case)
    T, n, dt = case["duration"], x.size, case["tsamp"]
    a = -C*zc/(rc*T)
    offsets = np.arange(-32,33)*DR
    inside = (rc+offsets >= T/case["period_max"]-1e-10) & (rc+offsets <= T/case["period_min"]+1e-10)
    offsets = offsets[inside]
    truth = None
    if spot:
        i = len(offsets)//3
        r = rc+offsets[i]
        truth = i, oracle.spot(x,r,-r*a*T/C).sum(axis=0)
    out, val = measure(cp.asarray(x), dt, a, rc, offsets, oracle_row=truth)
    source = case["source"] or {}
    return dict(id=case["id"], kind="suite", role=case["role"], family=case["family"],
                bank=case["bank"], model=source.get("model","noise"), n=n,
                duration=case["requested_duration"], a=a, tsamp=dt, P=T/rc,
                duty=source.get("duty"), predicted=(case.get("snr") or {}).get("accel"),
                methods=out, **val)


def selftest():
    rng = np.random.default_rng(139141)
    # Read the active upstream index expression verbatim as a separate CUDA
    # kernel, including uint64 round-to-nearest. Test repeated/skipped indices.
    upstream = cp.ElementwiseKernel("raw float32 x, float64 fact, float64 n", "float32 y",
            "unsigned long id=i; y=x[__double2ull_rn(id+id*fact*(id-n))];","actual_pea_idx")
    for n,a in ((100000,0.),(100000,500.),(100001,-500.)):
        dt = .03
        x = rng.standard_normal(n).astype("f4")
        dx = cp.asarray(x)
        k,kp = curvature(a,dt)
        for i in ((0,1,2,3) if not a else (1,)):
            y = warp(dx,sinc_table(),np.int64(n),k,kp,np.int32(i),np.int32(0),
                     np.int32(RADIUS),np.int32(SUB),size=n)
            np.testing.assert_array_equal(y.get(),upstream(dx,kp,float(n),size=n).get())
        rc, offsets = 499.572, np.array([-.125,0.,.25])
        r = rc+offsets[1]
        u = (np.arange(n)+.5)/n-.5
        phase = -2j*np.pi*r*u*(1-a*dt*n*u/(2*C))
        expected = np.array([np.dot(x,np.exp(j*phase))/np.sqrt(n) for j in range(1,H+1)])
        measure(dx,dt,a,rc,offsets,oracle_row=(1,expected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","library","record"):
        p.add_argument(key,type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--refit",action="store_true")
    p.add_argument("--stress",action="store_true")
    args=p.parse_args()
    cp.cuda.Device(args.device).use()
    cp.fft.config.get_plan_cache().set_memsize(3*1024**3)
    selftest()
    cases, files = load_suite(args.data)
    cases = [c for c in cases if c["role"] in ("calibration","holdout","blind")]
    jobs = [("control",i,c) for i,c in enumerate(control_cases())]
    jobs += [("suite",i,c) for i,c in enumerate(cases)]
    if args.refit:
        jobs = [("refit",i,(3600,P,500,w,False)) for i,(P,w) in
                enumerate(((.005,.01),(.005,.05),(.005,.15),(.020,.05)))]
    elif args.stress:
        jobs = [("stress",i,None) for i in range(192)]
    jobs = jobs[args.shard::args.shards]
    oracle = Oracle(args.library.resolve())
    args.record.parent.mkdir(parents=True,exist_ok=True)
    done = set()
    if args.record.exists():
        done = {json.loads(line)["job"] for line in args.record.read_text().splitlines()}
    with args.record.open("a") as f:
        for j,(kind,i,c) in enumerate(jobs,1):
            key = f"{kind}-{i}"
            if key not in done:
                if kind=="stress":
                    row = stress(i)
                elif kind=="refit":
                    row = refit(c)
                elif kind=="control":
                    row = control(c)
                else:
                    row = suite_case(c,args.data,files,oracle,i%23==0)
                f.write(json.dumps(dict(job=key,**row),allow_nan=False)+"\n")
                f.flush()
            if j%25==0 or j==len(jobs):
                print(f"device={args.device} {j}/{len(jobs)}",flush=True)


if __name__=="__main__":
    main()
