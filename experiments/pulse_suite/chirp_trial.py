"""Run A/B with an experiment-only oracle .so built from chirp_oracle.cpp.

c++ -O3 -std=c++20 -march=native -fopenmp -shared -fPIC chirp_oracle.cpp -o /tmp/chirp.so
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python chirp_trial.py DATA OUT /tmp/chirp.so
"""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import resource
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from chirp_tree import (C, DR, DZ, H, NR, NZ, SLACK, Oracle, best, direct, geometry,
                        patch, pyramid, tree, walk)

THRESHOLDS = (4, 5, 6, 7, 8)


def algebra():
    rng = np.random.default_rng(30112026)
    rows = []
    specs = [(8191, 42.375, -37.1875), (8192, 29, 0), (8192, 51.2345, 0),
             (8193, 53.625, 79.125), (4095, 22.75, -.375),
             (8192, 39.03125, 19.625), (524288, 4000.203125, -4320),
             (524288, 4000.125, 4320)]
    for index, (n,r,z) in enumerate(specs):
        u = (np.arange(n)+.5)/n-.5
        x = rng.standard_normal(n)
        if index%3 != 0:
            phase = (r*u+.5*z*u*u+.371)%1
            x += .3*((phase < .036)-.036)
        truth = direct(x,r,z,u)/np.sqrt(n)
        score, width, phase = best(truth)
        for depth in (1,3,6):
            v = tree(x,r,z,u,depth)/np.sqrt(n)
            s, w, p = best(v)
            rows.append(dict(kind="algebra", id=f"synthetic-{index}", nsamples=n,
                             rc=r,zc=z,depth=depth,coeff_error=float(abs(v-truth).max()),
                             score_error=abs(s-score), width_phase_diff=int((p,w)!=(phase,width))))
    return rows


def measure(arg):
    data, library, case, record = arg
    rc, zc, valid = geometry(case)
    o = Oracle(library)
    start = perf_counter()
    raw = np.fromfile(data/record["input_file"],dtype="<f4")
    if raw.size != case["nsamples"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"wrong input: {case['id']}")
    x = o.whiten(raw,case["duration"])
    del raw
    s1 = perf_counter()
    half = patch(o.project(x,rc,zc))
    s2 = perf_counter()
    bounds, maxima = pyramid(half,valid)
    s3 = perf_counter()
    corner = np.argwhere(valid)[-1]
    winner = np.unravel_index(maxima[0].argmax(), valid.shape)
    base = dict(id=case["id"],role=case["role"],bank=case["bank"],
                family=case["family"],duration=case["requested_duration"],
                nsamples=case["nsamples"],rc=rc,zc=zc,valid=int(valid.sum()))
    coeff_err, score_err, mismatch = 0., 0., 0
    for iz,ir in (corner,winner):
        reference = o.spot(x,rc+(ir-NR//2)*DR,zc+(iz-NZ//2)*DZ)
        coeff_err = max(coeff_err,float(abs(reference-half[:,iz,ir]).max()))
        a,b,p = best(reference.sum(axis=0))
        sample = half[:,iz,ir].sum(axis=0)
        v,w,q = best(sample)
        score_err = max(score_err,abs(v-a),abs(v-maxima[0][iz,ir]))
        mismatch += int((w,q)!=(b,p))
    case_row = dict(base,kind="window", coeff_error=coeff_err,score_error=score_err,
                    width_phase_diff=mismatch,spot_checks=2,score=float(maxima[-1].item()),
                    upper=float(bounds[-1].item()),io_whiten_s=s1-start,dense_s=s2-s1,
                    bound_s=s3-s2,
                    motion_model=(case["source"] or {}).get("model","noise"))
    rows = [case_row]
    for threshold in THRESHOLDS:
        counts, levels = walk(bounds,maxima,threshold)
        rows.append(dict(base,kind="threshold",threshold=threshold,**counts))
        rows.extend(dict(base,kind="level",threshold=threshold,**level) for level in levels)
    case_row["worker_max_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    return rows


def report(rows, sha, wall, jobs):
    cases = [x for x in rows if x["kind"]=="window"]
    algebra_rows = [x for x in rows if x["kind"]=="algebra"]
    operating = [x for x in rows if x["kind"]=="threshold"]
    levels = [x for x in rows if x["kind"]=="level" and x["threshold"]==7]
    fmt = lambda n: f"{n:,}"
    total = lambda items,k: sum(x[k] for x in items)
    lines = ["# 恒加速度相干树：可行性实验 A/B", "",
             f"单 DM 全时长 1D 模拟序列；{len(cases)} 条，每条一个局部窗口。"
             "900/1800/3600 s 三档观测数分别为 " +
             "/".join(str(sum(x["duration"]==t for x in cases)) for t in (900,1800,3600)) + "。"
             "开发注入以 manifest 恒加速度见证模板为中心；校准噪声窗口由冻结 seed 抽取，不看谱。"
             "390 条盲测注入、39 条留出噪声未读取。未运行整频带、GPU 搜索或修改生产代码。",
             f"输入 SHA-256：`{sha}`。数据按生成记录逐条验哈希。"
             "全段仅白化一次（实验的 PRESTO C++ 参考，逆变换后零均值、单位总体方差）。",
             "H=32、64 个相位、宽度 1/2/3/4/6/9/13/19 bins；中点为相位零点；"
             "Δr=1/64，Δz=1/8，每窗 128×64 格（跨度约 2×8），只算频带及 |a|≤500 m/s² 内格点。"
             "32 个复谐波保留到根，再作实轮廓、循环 boxcar，严格 S>阈值。",
             "", "## A：复数正确性", "",
             f"{len(algebra_rows)//3} 个小型/极端样例，递归深度 1/3/6，"
             "涵盖零、正、负漂移、非整频、奇偶长度及 |z|=4320；与直接双精度时间求和比较。"
             f"最大复系数绝对误差 {max(x['coeff_error'] for x in algebra_rows):.3g}，"
             f"最大 S 误差 {max(x['score_error'] for x in algebra_rows):.3g}，"
             f"最佳宽度/相位不同 {total(algebra_rows,'width_phase_diff')}/{len(algebra_rows)}。",
             f"全时长窗口的密集对照用 128 段 × 20 项 Chebyshev 投影"
             "（19 次多项式，全时域数据，不截谐波频带）。窗口边缘及窗口最佳模板共 "
             f"{total(cases,'spot_checks')} 次独立直接求和；左右半段最大复系数误差 "
             f"{max(x['coeff_error'] for x in cases):.3g}，根 S 最大误差 "
             f"{max(x['score_error'] for x in cases):.3g}，最佳宽度/相位不同 "
             f"{total(cases,'width_phase_diff')}。", "", "## B：同阈值与穷举比较", "",
             f"开发注入 {fmt(sum(x['valid'] for x in cases if x['role']=='development'))} 格，"
             f"校准噪声 {fmt(sum(x['valid'] for x in cases if x['role']=='calibration'))} 格。"
             "表内为有命中窗口数 / 过阈模板数 / 假设上界免费可得时仍需打分的细格比例；"
             "一个信号可命中许多模板。噪声列只代表局部窗口，不能作为整带误报率。",
             "", "|S>|开发（窗 / 格 / 细格）|噪声（窗 / 格 / 细格）|漏 / 多 / 阈值边界格|",
             "|--:|--:|--:|--:|"]
    for t in THRESHOLDS:
        g = [x for x in operating if x["threshold"]==t]
        cells = []
        for role in ("development","calibration"):
            sub = [x for x in g if x["role"]==role]
            cells.append(f"{sum(x['hits']>0 for x in sub)}/{len(sub)} / "
                         f"{fmt(total(sub,'hits'))} / {100*total(sub,'fine')/total(sub,'valid'):.3f}%")
        lines.append("| " + " | ".join([str(t),*cells,
                      f"{total(g,'missed')} / {total(g,'extra')} / {total(g,'border')}"]) + " |")
    roots = [sum(x["upper"]+SLACK<7 for x in cases if x["role"]==r)
             for r in ("development","calibration")]
    strata = [ [x for x in operating if x["threshold"]==7 and x["bank"]==b
                and x["role"]=="development"] for b in ("fast","middle","slow")]
    # Uniform fundamental-frequency grid; ignore endpoints and fixed pipeline costs.
    fast_ratio = 1 + 2*500*3600**2/C * (.5*(1/.005+1/.03)) / DZ
    lines += ["", f"S>7，直接在根排除开发 {roots[0]}/78、噪声 {roots[1]}/78。"
              "5–30 ms / 30–500 ms / 0.5–20 s 三档开发注入的命中窗口及细格比例："
              + "；".join(f"{sum(x['hits']>0 for x in g)}/{len(g)}，"
                         f"{100*total(g,'fine')/total(g,'valid'):.2f}%" for g in strata)+"。",
              "根至细格（合计访问/有效节点）： " +
              " → ".join(f"{fmt(total(g,'visited'))}/{fmt(total(g,'cells'))}"
                         for i in sorted({x["depth"] for x in levels})
                         for g in [[x for x in levels if x["depth"]==i]]) + "。",
              "根上界减去该窗真实最大 S（中位数 / 最大）： " + "；".join(
                  f"{label} {np.median(gap):.2f} / {max(gap):.2f}"
                  for role,label in (("development","开发"),("calibration","噪声"))
                  for gap in [[x["upper"]-x["score"] for x in cases if x["role"]==role]])+"。",
              "", "## 成本与判断", "",
              f"实验 CPU 墙钟 {wall:.1f} s，{jobs} 个文件 worker。分项为 worker 累计："
              f"读入/校验/白化 {total(cases,'io_whiten_s'):.1f} s，"
              f"密集半段谐波 {total(cases,'dense_s'):.1f} s，上界表及穷举打分 "
              f"{total(cases,'bound_s'):.1f} s。单 worker 最大 RSS "
              f"{max(x['worker_max_rss_mib'] for x in cases)/1024:.2f} GiB。"
              "这些不是 CUDA 计时或搜索加速比。",
              "对每个父格固定同一个宽度和相位，再分别取左右子段在格内的最高贡献相加。"
              "父上界低于阈值（保留 1e-6 数值余量）才剪枝；子段从不单独按 S/N 截断。"
              "本实验先穷举子段才得到理想上界，已经支付了细网格成本；"
              "细格访问比例不含建界成本。开发窗口有目标先验，不代表盲搜召回。",
              f"量级检查（估算，非测速）：3600 s、5–30 ms、±500 m/s² 时，均匀频率网格"
              f"每个频点平均约 {fast_ratio:,.0f} 个漂移模板。即使细搜索全部免费，"
              f"若总计要压在零加速度模板运算的 3 倍内，每 {NR*NZ:,} 格窗口的"
              f"平均建界成本也须低于约 {3*NR*NZ/fast_ratio:.2f} 个零加速度频点打分的成本"
              "（只比可变搜索成本，边缘格和固定 FFT 开销未计）。"
              "下一步应在不枚举细格的条件下构造便宜的保守界，"
              "同样工作负载实测相对 z=0 的端到端成本，再决定是否上生产 CUDA。"]
    return "\n".join(lines)+"\n"


def render_saved(out):
    # The CSV is the sole source of numerical report data.
    labels = {"kind","id","role","bank","family","motion_model","manifest_sha256"}
    with (out/"results.csv").open() as f:
        rows = [{k:v if k in labels else json.loads(v) for k,v in row.items() if v}
                for row in csv.DictReader(f)]
    run, = (r for r in rows if r["kind"]=="run")
    windows = {r["id"]:r for r in rows if r["kind"]=="window"}
    for r in rows:
        if r["kind"]=="threshold":
            if bool(r["hits"]) != (windows[r["id"]]["score"] > r["threshold"]):
                raise ValueError("window maximum and hit mask disagree")
            if not (0 <= r["hits"]-r["missed"] <= r["fine"] <= r["valid"]):
                raise ValueError("invalid fine-grid visit count")
    md = report(rows,run["manifest_sha256"],run["wall_seconds"],run["workers"])
    (out/"report.md").write_text(md)
    return md


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","out","library"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    start = perf_counter()
    raw = (a.data/"manifest.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    records = json.loads((a.data/"runs"/"generation.json").read_text())
    if sha != records["manifest_sha256"]:
        raise ValueError("manifest differs from generation record")
    cases = [c for c in json.loads(raw)["cases"] if c["role"] in ("development","calibration")]
    if Counter(c["role"] for c in cases) != {"development":78,"calibration":78}:
        raise ValueError("unexpected split")
    index = {r["id"]:r for r in records["files"]}
    rows = algebra()
    args = [(a.data,a.library.absolute(),c,index[c["id"]]) for c in cases]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(measure,args),1):
            rows.extend(result)
            if i%26==0:
                print(f"completed {i}/{len(args)}",flush=True)
    for r in rows:
        if (r.get("missed",0) or r.get("extra",0) or r.get("width_phase_diff",0)
            or r.get("coeff_error",0)>SLACK or r.get("score_error",0)>SLACK):
            raise AssertionError(r)
    wall = perf_counter()-start
    rows.append(dict(kind="run",manifest_sha256=sha,wall_seconds=wall,workers=a.workers))
    a.out.mkdir(parents=True,exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (a.out/"results.csv").open("w") as f:
        writer = csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)
    print(render_saved(a.out))


if __name__ == "__main__":
    main()
