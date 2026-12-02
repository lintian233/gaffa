"""Render the single CSV/MD pair for peasoup_resampling.py ROOT/runs/*.jsonl."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("reference","pea_nn","pea_sinc","inverse_nn")
LABELS = ("Coherent reference","Peasoup NN","Peasoup sinc","Taylor inverse NN")


def scores(cases):
    return np.array([[c["methods"][m]["peak"] for m in METHODS] for c in cases])


def boot(cal, signal, family, rank):
    # Resample matched methods together, re-calibrate on resampled nulls, and
    # keep both arms of each injection family together.
    rng = np.random.default_rng(490351)
    keys, inverse = np.unique(family,return_inverse=True)
    vals = []
    for _ in range(5000):
        t = np.partition(cal[rng.integers(len(cal),size=len(cal))],rank,axis=0)[rank]
        weights = np.bincount(rng.integers(len(keys),size=len(keys)),minlength=len(keys))[inverse]
        hit = (signal>t).astype(float)
        vals.append(100*weights@(hit-hit[:,:1])/weights.sum())
    return np.percentile(vals,[2.5,97.5],axis=0)


def main(root):
    allrows = [json.loads(line) for p in sorted((root/"runs").glob("*.jsonl"))
               for line in p.read_text().splitlines()]
    assert len(allrows)==len(set(c["job"] for c in allrows))
    suites = sorted((c for c in allrows if c["kind"]=="suite"),key=lambda c:c["id"])
    control = {(c["duration"],c["P"],c["a"],c["duty"],c["native"]): c for c in allrows
               if c["kind"]=="control"}
    refit = [c for c in allrows if c["kind"]=="refit"]
    stress = [c for c in allrows if c["kind"]=="stress"]
    assert Counter(c["role"] for c in suites)=={"blind":390,"calibration":78,"holdout":39}
    assert len(set(c["id"] for c in suites))==507 and len(control)==60 and len(refit)==4
    assert len({c["seed"] for c in stress})==192
    assert Counter(c["role"] for c in stress)=={"calibration":96,"holdout":96}
    sources = [c for c in suites if c["role"]=="blind"]
    cal,noise = [scores([c for c in suites if c["role"]==r]) for r in ("calibration","holdout")]
    signal = scores(sources)
    rank = int(np.ceil(.95*(len(cal)+1)))-1
    threshold = np.sort(cal,axis=0)[rank]
    hit = signal>threshold
    lo,hi = boot(cal,signal,[c["family"] for c in sources],rank)
    rows, doc = [], []
    doc += ["# Peasoup time-resampling sensitivity", "",
            "Only the acceleration operator changes: the same whitened samples, fractional frequency grid, 32 complex harmonics and 64-bin boxcar detector. Peasoup NN is the gather in Peasoup 78cb72b, not its subsequent power summing. Peasoup sinc keeps the very same time map and replaces rounding with a 24-sample-radius Kaiser-sinc. Inverse NN keeps nearest-neighbor sampling but inverts the arrival-time quadratic exactly. The coherent reference deposits the original samples at their model phase times before the FFT; numerical checks use independent direct time sums.", "",
            "## Paired observations","",
            "The frozen 900/1800/3600 s single-DM set contributed 390 held-out injections, 78 calibration noise observations and 39 independent nulls; no development examples. Each injection uses its pre-existing constant-a witness, noise uses a predetermined independent location. Search +/-0.5 fundamental Fourier bin with spacing 1/64 (clipped to the band). Threshold = 76th ascending calibration score, strictly exceeded, targeting 5% per local window. A recovery is a threshold crossing within that window. Weak = predicted constant-a score in [5,8).", "",
            "| Method | Threshold | False /39 | Recovered /390 | Accel /139 | Weak | Lost/gained vs ref |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    sub = dict(all=np.ones(len(sources),bool),
               weak=np.array([5<=c["predicted"]<8 for c in sources]))
    for attr in ("model","bank","duration"):
        for key in sorted({c[attr] for c in sources}):
            sub[f"{attr}:{key}"] = np.array([c[attr]==key for c in sources])
    fp = (noise>threshold).sum(axis=0)
    for j,m in enumerate(METHODS):
        for key,mask in sub.items():
            n = int(mask.sum())
            lost = int(np.sum(mask & hit[:,0] & ~hit[:,j]))
            gained = int(np.sum(mask & ~hit[:,0] & hit[:,j]))
            row = dict(kind="recovery",stratum=key,method=m,n=n,threshold=threshold[j],
                       recovered=int(hit[mask,j].sum()),lost=lost,gained=gained,
                       median_score_ratio=np.median(signal[mask,j]/signal[mask,0]))
            if key=="all":
                row.update(n_null=len(noise),false=int(fp[j]),n_cal=len(cal),
                           fixed_reference_threshold_count=int((signal[:,j]>threshold[0]).sum()),
                           delta_ci95_lo_pp=lo[j],delta_ci95_hi_pp=hi[j])
            rows.append(row)
        doc.append(f"| {LABELS[j]} | {threshold[j]:.4f} | {fp[j]} | {hit[:,j].sum()} | "
                   f"{hit[sub['model:accel'],j].sum()} | {hit[sub['weak'],j].sum()}/{sub['weak'].sum()} | "
                   f"{(hit[:,0]&~hit[:,j]).sum()}/{(~hit[:,0]&hit[:,j]).sum()} |")
    fixed = (signal>threshold[0]).sum(axis=0)
    doc += ["",f"Peasoup NN minus reference: {100*(hit[:,1].mean()-hit[:,0].mean()):+.2f} percentage points; paired 95% family-bootstrap interval [{lo[1]:+.2f}, {hi[1]:+.2f}] including calibration uncertainty (5,000 draws). At one common reference threshold the counts are {', '.join(map(str,fixed))}, in table order. Rates apply to local windows, not a full blind survey.",""]
    for c in suites:
        for j,m in enumerate(METHODS):
            rows.append(dict(kind="observation",stratum=c["role"],id=c["id"],family=c["family"],
                             model=c["model"],bank=c["bank"],duration_s=c["duration"],tsamp_s=c["tsamp"],
                             period_s=c["P"],a_m_s2=c["a"],duty=c["duty"],predicted=c["predicted"],
                             method=m,threshold=threshold[j],above=int(c["methods"][m]["peak"]>threshold[j]),
                             oracle_max_abs=c.get("oracle_max_abs") if j==0 else None,**c["methods"][m]))
    def pct(c,m):
        return 100*c["methods"][m]["peak"]/c["methods"]["reference"]["peak"]

    for key,c in sorted(control.items()):
        for m,v in c["methods"].items():
            rows.append(dict(kind="control",model="peasoup_map" if c["native"] else "arrival_taylor",
                             duration_s=c["duration"],tsamp_s=.00005,period_s=c["P"],duty=c["duty"],
                             a_m_s2=c["a"],method=m,peak_retained_pct=pct(c,m),
                             center_retained_pct=100*v["center"]/c["methods"]["reference"]["center"],**v))
    doc += ["## Signal-only controls","",
            "Injected sample-integrated, H32-band-limited Gaussian profiles at 50 us. Entries are percentages of the maximum coherent reference score, not power or detection probability. Each cell lists 1% / 5% / 15% duty in that order. Search +/-8 Fourier bins at 1/64 spacing at the injected acceleration. This table uses quadratic spin phase in arrival time.", "",
            "| P (ms) | 900 s, +100 | 900 s, +500 | 3600 s, +100 | 3600 s, +500 (m/s^2) |",
            "|---:|---:|---:|---:|---:|"]
    for P in (.005,.020,.100,1.):
        vals = [" / ".join(f"{pct(control[(T,P,a,w,False)],'pea_nn'):.1f}" for w in (.01,.05,.15))
                for T in (900,3600) for a in (100,500)]
        doc.append(f"| {P*1000:g} | "+" | ".join(vals)+" |")
    doc += ["","## Cause of the loss","",
            "At 3600 s, +500 m/s^2, entries below are retained score (%). Local frequency/acceleration refit uses the original Peasoup NN and scans 490..500 m/s^2 in steps of 0.1, then 0.01 and 0.001 around peak cells; not a continuous-global optimum. The last column changes the injection to match the unrounded Peasoup gather: its reference then uses that matching phase law.", "",
            "| P (ms) | Duty | Peasoup NN | Peasoup sinc | Inverse NN | Peasoup NN, refit (best a) | Matched Peasoup-law NN |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(refit,key=lambda r:(r["P"],r["duty"])):
        P,w = r["P"],r["duty"]
        c = control[(3600,P,500,w,False)]
        native = control.get((3600,P,500,w,True))
        retained = 100*r["peak"]/c["methods"]["reference"]["peak"]
        rows.append(dict(kind="refit",method="pea_nn",model="arrival_taylor",duration_s=3600,
                         tsamp_s=.00005,period_s=P,duty=w,a_m_s2=500,best_a_m_s2=r["best_a"],
                         trials=r["trials"],peak=r["peak"],dr=r["dr"],peak_retained_pct=retained))
        doc.append(f"| {P*1000:g} | {w:.0%} | {pct(c,'pea_nn'):.2f} | {pct(c,'pea_sinc'):.2f} | "
                   f"{pct(c,'inverse_nn'):.2f} | {retained:.2f} ({r['best_a']:.3f}) | "
                   + (f"{pct(native,'pea_nn'):.2f}" if native else "n/a")+" |")
    corner = sum(c["duration"]==3600 and c["P"]<=.02 and abs(c["a"])>=300 for c in sources)
    doc += ["","## Weak-source stress test","",
            f"The suite contains {corner}/390 held-out cases with T=3600 s, P<=20 ms and |trial a|>=300 m/s^2. For the +500 m/s^2, P=5 ms, 5%-duty Taylor source, add it at reference noiseless scores 6/8/10 to 96 independent post-whitening, unit-Gaussian backgrounds. Calibrate on 96 different noise seeds (93rd ascending score; goal 5% per window). All methods use the same +/-8-bin frequency search at the true physical acceleration. Table entries are threshold crossings anywhere in the local window; the same backgrounds with no source give the first count.", "",
            "| Method | Threshold | Noise /96 | S/N=6 /96 | S/N=8 /96 | S/N=10 /96 |",
            "|---|---:|---:|---:|---:|---:|"]
    for j in (0,1,3):
        m = METHODS[j]
        th = sorted(c["scores"][m]["0"] for c in stress if c["role"]=="calibration")[92]
        held = [c for c in stress if c["role"]=="holdout"]
        counts = [sum(c["scores"][m][str(lev)]>th for c in held) for lev in (0,6,8,10)]
        doc.append(f"| {LABELS[j]} | {th:.4f} | "+" | ".join(map(str,counts))+" |")
        for lev,count in zip((0,6,8,10),counts):
            rows.append(dict(kind="stress_recovery",model="arrival_taylor",method=m,threshold=th,n=96,
                             n_cal=96,predicted=lev,above=count,period_s=.005,duty=.05,
                             duration_s=3600,a_m_s2=500))
        for c in stress:
            for lev,peak in c["scores"][m].items():
                rows.append(dict(kind="stress_seed",stratum=c["role"],method=m,id=c["seed"],
                                 predicted=lev,peak=peak,threshold=th,above=int(peak>th)))
    zero = [c for c in control.values() if not c["a"]]
    assert all(c["methods"][m]==c["methods"]["reference"] for c in zero for m in METHODS)
    checks = [c["oracle_max_abs"] for c in suites if "oracle_max_abs" in c]
    neg = [pct(control[(3600,.005,-500,w,False)],"pea_nn") for w in (.01,.05,.15)]
    linear = [c["linear_check"] for c in stress if c["linear_check"] is not None]
    assert len(linear)==2
    doc += ["",f"At -500 m/s^2, 5 ms, original NN retained {', '.join(f'{v:.2f}%' for v in neg)}. At zero acceleration all maps are identical. Separate even/odd and signed-acceleration CUDA index checks matched the upstream expression exactly; {len(checks)} independent CPU direct-sum spots on whitened observations had maximum absolute normalized complex-harmonic error {max(checks):.3g}. In the stress test, explicit time-domain injection vs adding complex coefficients changed the score by at most {max(linear):.3g} in two independent checks.", "",
            "Interpretation: for a phase quadratic in arrival time, the Peasoup gather is the first-order inverse; its residual contains a cubic term, scaling in cycles as f(a/c)^2 T^3. For 3600 s and 500 m/s^2 the leading maximum time residual before frequency refitting is about 3.12 ms. Frequency refitting can absorb a linear term and an acceleration refit can help, but neither removes a cubic phase over the whole observation. When the injected law matches the Peasoup map, most of the extreme loss vanishes; the remaining narrow-pulse loss includes nearest-neighbor rounding.", "",
            "Recommendation: keep one resampling and FFT per physical acceleration, shared by all frequencies and harmonics. If targeting arrival-time Taylor phase, use the stable analytic inverse: for k=a/(2c), u=t-k*t*(t-T), t=2*u/(1+k*T+sqrt((1+k*T)^2-4*k*u)), up to the consistent half-sample time origin. These are simulations, not evidence for a universal orbital-model choice; no real telescope/RFI data, default Peasoup acceleration bank, incoherent harmonic summation, survey-level FAP, or timing comparison here. [Published Peasoup pipeline](https://doi.org/10.1093/mnras/sty3328)."]
    out=root/"report"
    out.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out/"results.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)
    (out/"report.md").write_text("\n".join(doc)+"\n")
    print("\n".join(doc))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
