"""Render the complete report from the one result CSV; no other data exports."""

from pathlib import Path
import csv
import sys

import numpy as np


def render(out):
    labels = {"kind", "id", "role", "bank", "method", "cores", "manifest_sha256", "numpy"}
    with (out/"results.csv").open() as f:
        rows = [{k: v if k in labels else float(v) for k,v in row.items() if v}
                for row in csv.DictReader(f)]
    run, = [r for r in rows if r["kind"] == "run"]
    inputs = [r for r in rows if r["kind"] == "input"]
    workers = [r for r in rows if r["kind"] == "worker"]
    timed = [r for r in rows if r["kind"] == "timing"]
    methods = ("dense", "center", "oracle", "guard")
    names = dict(dense="穷举", center="中心上界", oracle="左右段参照上界", guard="先判别再回退")
    def pick(recs, **labels):
        return [r for r in recs if all(r[k] == v for k,v in labels.items())]
    def total(recs, k):
        return sum(r[k] for r in recs)
    def med(recs, k):
        return np.median([r[k] for r in recs])
    def both(method, k):
        return total(pick(timed, method=method), k)/run["repeats"]
    def first(method):
        return pick(timed, method=method, repeat=1)

    if (len(timed) != 156*2*len(methods) or len(inputs) != 156 or
        len({(r["id"], r["repeat"], r["method"]) for r in timed}) != len(timed)):
        raise ValueError("incomplete paired run")
    common = total(inputs, "shared_s")
    baseline = both("dense", "search_s")
    valid = int(total(inputs, "valid"))
    ncent = int(total(first("center"), "centers"))
    floor = min(r["non_singleton_floor"] for r in first("center"))
    fallback = int(total(first("guard"), "fallback"))
    for r in pick(timed, method="center"):
        if r["min_upper"]+1e-6 < r["non_singleton_floor"] or (
                r["non_singleton_floor"] > 7.000001 and r["fine_scored"] != r["valid"]):
            raise AssertionError(("width-one lower bound disagrees with measured traversal", r["id"]))
    # Same-window pairing, with the injection/noise composition fixed. Not GPU or timing-jitter CI.
    by_case = {(r["id"], m): np.mean([v["search_s"] for v in pick(timed, id=r["id"], method=m)])
               for r in inputs for m in ("dense", "center")}
    rng = np.random.default_rng(2961)
    boot = np.zeros((2000, 2))
    for role in ("development", "calibration"):
        pairs = np.array([[by_case[(r["id"],m)] for m in ("dense","center")] for r in pick(inputs, role=role)])
        boot += pairs[rng.integers(len(pairs), size=(len(boot),len(pairs)))].sum(axis=1)
    lo, hi = np.quantile(boot[:,1]/boot[:,0], [.025, .975])
    rows = ["# 恒加速度相干搜索：中心上界是否省时", "",
            f"冻结的 78 个开发注入、78 个校准噪声；每条序列使用全时长（900/1800/3600 s），"
            f"各测一个 128×64 的局部窗口，共 {valid:,} 个有效细格；有效载荷 "
            f"{4*total(inputs,'nsamples')/2**30:.2f} GiB。开发窗口以注入见证模板为中心，噪声窗口与数据独立。"
            "32 阶复谐波、64 相位、8 个 boxcar 宽度，Δr=1/64、Δz=1/8、"
            "|a|≤500 m/s²、严格 S>7，边界余量 1e-6。未读取盲测/留出观测。",
            "", "## 实测", "",
            "CPU 配对测试，每条白化序列从头独立搜索，每种方法两遍、轮换顺序。表中秒数为两个 worker "
            "各窗口实测墙钟时间之和再取两遍平均，不是并行跑完整作业的墙钟。倍率为本方法耗时/穷举耗时。",
            "", "|方法|搜索 s（两遍分别 s）|耗时倍率|中心数|为建界或搜索而投影的细格|最终打分细格|",
            "|---|---:|---:|---:|---:|---:|"]
    for m in methods:
        a,b = [total(pick(timed, method=m, repeat=i), "search_s") for i in (1,2)]
        rec = first(m)
        rows.append(f"|{names[m]}|{(a+b)/2:.2f}（{a:.2f} / {b:.2f}）|{(a+b)/2/baseline:.3f}×|"
                    f"{int(total(rec,'centers')):,}|{int(total(rec,'fine_projected')):,}|"
                    f"{int(total(rec,'fine_scored')):,}|")
    rows += ["", f"按窗口配对、固定开发/噪声构成的 2,000 次 bootstrap，中心/穷举耗时比的 "
             f"95% 区间 {lo:.3f}–{hi:.3f}。它反映窗口组成，不是跨机器误差。",
             f"共同读盘、SHA-256 校验和 PRESTO 白化实测 {common:.2f} worker-s，只执行一次。"
             "将其计入每种方法的一次流程后，穷举/中心/参照/回退分别为 " +
             " / ".join(f"{common+both(m,'search_s'):.2f}" for m in methods)+" worker-s。",
             "搜索分项（穷举 / 中心）：全时长 Chebyshev 投影及转节点 "
             f"{both('dense','project_s'):.2f} / {both('center','project_s'):.2f} s，"
             f"中心方法另花 {both('center','moments_s'):.2f} s 算绝对矩、"
             f"{both('center','screen_s'):.2f} s 算中心并遍历；"
             f"叶子投影/打分 {both('dense','leaves_s'):.2f} / {both('center','leaves_s'):.2f} s。"
             "参照方法的投影细格计数按坐标计，每个坐标实际计算左右两份振幅。",
             f"本实验穷举耗时的 {100*both('dense','project_s')/baseline:.1f}% 在全时长投影及转节点。"
             f"如果这一步仍须完整执行，即使后续工作全免费，按此 CPU 实测分解，搜索最多约 "
             f"{baseline/both('dense','project_s'):.2f}×。这不是相干搜索算法的普适上限。",
             "", "## 分层", "",
             "|分层|窗|有效格|中心最终打分 %|参照最终打分 %|穷举 s|中心 s|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, key, value in [("开发注入","role","development"), ("校准噪声","role","calibration"),
                              ("5–30 ms","bank","fast"), ("30–500 ms","bank","middle"),
                              ("0.5–20 s","bank","slow")] + [(f"{n} s","duration",n) for n in (900,1800,3600)]:
        sel = {key: value}
        n = total(pick(inputs, **sel), "valid")
        a,b = [total(pick(first(m), **sel), "fine_scored")/n for m in ("center","oracle")]
        d,c = [total(pick(timed, method=m, **sel), "search_s")/2 for m in ("dense","center")]
        rows.append(f"|{label}|{len(pick(inputs,**sel))}|{int(n):,}|{100*a:.2f}|{100*b:.2f}|{d:.2f}|{c:.2f}|")
    rows += ["", "## 正确性与判断", "",
             f"穷举命中 {int(total(first('dense'),'hits')):,} 个格点；开发窗口 "
             f"{sum(r['hits']>0 for r in pick(first('dense'),role='development'))}/78，噪声 "
             f"{sum(r['hits']>0 for r in pick(first('dense'),role='calibration'))}/78。"
             "另三种方法两遍共 936 组独立逐格掩码对照，"
             f"漏 {int(total(timed,'missed'))}、多 {int(total(timed,'extra'))}。"
             f"共同打分格点最大得分差 {max(r['score_error'] for r in timed):.2g}；"
             f"156 个根中心与独立全时域直接求和的最大复系数误差 "
             f"{max(r['root_error'] for r in first('center')):.2g}。输入逐条验哈希，"
             "每窗与历史穷举的命中数、参照上界的叶子访问数一致。",
             f"根上界减真实根最大分的中位数（中心 / 参照）：开发 "
             f"{med(pick(first('center'),role='development'),'root_gap'):,.1f} / "
             f"{med(pick(first('oracle'),role='development'),'root_gap'):.2f}，噪声 "
             f"{med(pick(first('center'),role='calibration'),'root_gap'):,.1f} / "
             f"{med(pick(first('oracle'),role='calibration'),'root_gap'):.2f}。",
             f"中心方法实算 {ncent:,} 个内部中心。宽度 1 的最佳相位得分至少为 0，因此对含至少两个格点的单元，"
             "分析上界本身至少为 K₁ min(M₁Δr/2, M₂Δz/2)，这里 Δr、Δz 是网格步长。"
             f"这个下限在全部序列中的最小值为 {floor:,.1f}，"
             f"实际算出的内部上界最小值为 {min(r['min_upper'] for r in first('center')):,.1f}。"
             f"提前判别有 {fallback}/156 窗直接回退到穷举。"]
    if floor > 8 and total(first("center"),"fine_scored") == valid:
        rows += ["结论：该绝对矩中心上界不能省细格计算；在这些窗口即使把阈值从 7 换为 4–8 "
                 "中的其他值，它也不能排除任何含两个不同格点的单元（这个判断来自下限，只有 7 实际计时）。"
                 "它丢弃了时间序列的符号和复相位抵消；继续优化遍历不能解决。"
                 "现阶段使用密集批量计算，不移植此上界到 GPU。下一步应先争取跳过或跨窗口复用昂贵的全时长投影；"
                 "若设计前置上界，需保留相干段贡献，只对小的剩余误差取绝对值，再以相同成本口径验证。"]
    rows += [f"环境：81 主机 Xeon Silver 4314；两个 worker 各绑四个不重叠物理核，OpenMP=4、"
             f"OpenBLAS=2。完整实验墙钟 {run['wall_s']:.2f} s，单 worker 最大 RSS "
             f"{max(r['worker_rss_mib'] for r in workers)/1024:.2f} GiB（含所有方法缓存）。"
             f"各 worker 的一次性静态表准备时间范围：共用细格表 "
             f"{min(r['leaf_setup_s'] for r in workers):.2f}–{max(r['leaf_setup_s'] for r in workers):.2f} s；"
             f"中心表 {min(r['center_setup_s'] for r in workers):.2f}–{max(r['center_setup_s'] for r in workers):.2f} s；"
             "不计入逐窗搜索时间。计时之外执行独立数值对照。"
             "结果只适用于该 CPU 局部网格实现，不是全频带灵敏度、GPU 耗时或相对零加速度 FFT 的速度比。"]
    return "\n".join(rows)+"\n"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    md = render(out)
    (out/"report.md").write_text(md)
    print(md)
