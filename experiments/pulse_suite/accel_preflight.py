"""Write only the frozen design, per-injection predictions and a short report."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from accel_manifest import BANDS, CAP, VERSION, design, evaluate, validate
from accel_response import LIMITS, STEPS


def report(rows):
    cal = [r for r in rows if r["track"] == "calibrated"]
    fixed = [r for r in rows if r["track"] == "fixed"]
    pairs = list(zip(fixed[::2], fixed[1::2]))
    rejected = [p["required_white"] for r in cal for p in r["rejected"]]
    first = [r["rejected"][0]["required_white"] for r in cal if r["rejected"]]
    white = [r["snr"]["white"] for r in cal]
    lines = [
        "# 双星模拟集：信号 S/N 预检",
        "", "585 条计划观测，468 条注入，117 条纯噪声；只生成 manifest，未生成时序或运行盲搜。"
        "未来输入为 29,941,720,200 字节。注入开发/盲测 78/390；噪声校准/留出 78/39。"
        "注入含孤立源 48、恒加速度 168、恒 jerk 144、恒 snap 36、圆轨道 72。",
        "", "参考：32 谐波、64 相位 bin、最大占空比 0.4，取有限网格中频率、恒加速度与恒 jerk 的最高"
        "信号响应；snap 和真轨道仅作诊断。8 是设计中心，不是检测阈值。",
        "", "|预测目标|数量|独立复算范围|初选超 64 条数|最终超限|",
        "|---|---:|---:|---:|---:|",
    ]
    for lo, hi, _ in BANDS:
        records = [r for r in cal if r["band_low"] == lo]
        vals = [r["checked_reference_snr"] for r in records]
        lines.append(f"|{lo}–{hi}|{len(vals)}|{min(vals):.3f}–{max(vals):.3f}|"
                     f"{sum(bool(r['rejected']) for r in records)}|"
                     f"{sum(r['snr']['white'] > CAP for r in records)}|")
    lines += ["", f"亮度上限是同通量、无展宽、单位白噪声的本征 S/N 64。"
              f"初选 {len(first)}/312 条超限，最高 {max(first,default=0):.2f}；"
              f"共拒绝 {len(rejected)} 个传播/背景组合（最高 {max(rejected,default=0):.2f}）。"
              f"保留目标、周期、轮廓和运动重新抽取传播/背景，不截断振幅。"
              f"最终校准组本征 S/N 中位 {np.median(white):.2f}、最大 {max(white):.2f}；"
              f"固定组最大 {max(r['snr']['white'] for r in fixed):.2f}。",
              "", "固定通量组：每对同一振幅、源、观测长度和噪声种子，只改变指定因素。"
              "900 秒无展宽白噪声锚点 8/12/18 各 26 对。",
              "", "|组|条数|最小 / P10 / 中位 / P90 / 最大|<5|5–6|6–8|8–10|10–16|>16|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for label, records in (("A",fixed[::2]),("B",fixed[1::2]),("合计",fixed)):
        vals = np.array([r["checked_reference_snr"] for r in records])
        counts = np.histogram(vals, bins=[-np.inf,5,6,8,10,np.nextafter(16.,np.inf),np.inf])[0]
        quantiles = " / ".join(f"{q:.2f}" for q in np.percentile(vals,[0,10,50,90,100]))
        lines.append(f"|{label}|{len(vals)}|{quantiles}|" + "|".join(map(str,counts))+"|")
    above = Counter(sum(r["checked_reference_snr"] >= 8 for r in pair) for pair in pairs)
    lines += ["", f"以 8 分界：两端均低 {above[0]} 对，跨界 {above[1]} 对，两端均达到 {above[2]} 对。",
              "", "|900 秒本征 S/N|对数|两端合计的 P10 / 中位 / P90|低于 5 条数|达到 8 条数|",
              "|---:|---:|---|---:|---:|"]
    for anchor in sorted({r["anchor_white_900s"] for r in fixed}):
        vals = np.array([r["checked_reference_snr"] for r in fixed if r["anchor_white_900s"] == anchor])
        pct = " / ".join(f"{v:.2f}" for v in np.percentile(vals, [10, 50, 90]))
        lines.append(f"|{anchor:g}|{len(vals)//2}|{pct}|{sum(vals < 5)}|{sum(vals >= 8)}|")
    lines += ["", "|只改变的因素|对数|A 中位|B 中位|配对差 B−A 中位|",
              "|---|---:|---:|---:|---:|"]
    for axis in ("dm","scatter","noise","orbit_phase"):
        a,b = np.array([[r["checked_reference_snr"] for r in pair]
                        for pair in pairs if pair[0]["pair_axis"] == axis]).T
        lines.append(f"|{axis}|{len(a)}|{np.median(a):.2f}|{np.median(b):.2f}|{np.median(b-a):+.3f}|")
    err = max(abs(r["snr"]["jerk"]-r["checked_reference_snr"]) for r in cal+fixed)
    lines += ["", f"验证：468 条参考模板均用直接时间积分、相位直方图及 FFT 独立复算；"
              f"最大绝对差 {err:.5f} S/N。验证容量、区间、振幅上限、配对与集合隔离。",
              "", "限制：这是给定平均通量的无噪声标准化响应。使用已知噪声谱、"
              "谐波中心的传播/红噪声权重和局部离散模板，忽略有限观测窗谱泄漏、"
              "实际 PRESTO 谱估计与频谱插值误差。未测真实噪声、误报或恢复率；"
              "恰好进入目标区间是振幅设计结果，不是算法性能。"]
    return "\n".join(lines)+"\n"


def data_rows(rows):
    for r in rows:
        if not r["source"]:
            continue
        flat = {k:r.get(k) for k in (
            "id","family","role","track","bank","requested_duration","duration","nsamples","tsamp",
            "arm","pair_axis","band_low","band_high","target","anchor_white_900s","mean_flux")}
        flat.update({k:r["source"].get(k) for k in (
            "model","period","duty","shape","phase","second_height","second_phase","dm_trial","dm_true",
            "tau_fraction","knee_hz","pb_s","x_lts","theta_rad")})
        flat.update(r["coordinates"])
        flat.update({f"rho_{k}":v for k,v in r["snr"].items()})
        flat.update(checked_reference_snr=r["checked_reference_snr"],
                    first_required_white=(r["rejected"][0]["required_white"] if r["rejected"] else r["snr"]["white"]),
                    rejected_proposals=len(r["rejected"]))
        yield flat


def run(output, jobs):
    if output.exists():
        raise FileExistsError(f"refusing to replace existing preflight directory: {output}")
    families, nulls = design()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = sorted(nulls+[r for group in pool.map(evaluate, families) for r in group],
                      key=lambda r:r["id"])
    validate(rows)
    manifest = dict(design=VERSION, planned_input_bytes=sum(r["bytes"] for r in rows),
                    band_mhz=[1000,1500], channels=512, spectrum_index=-1.6, scatter_index=4.,
                    psd="1+(knee_hz/f)^2; DC omitted; sample white variance 1",
                    mean_flux_units="source DC flux in per-sample white-noise SD; remove DC on render",
                    phase="midpoint, cycles; subtract source.phase from the motion phase",
                    frame="input period is intrinsic for orbits, midpoint for Taylor series",
                    reference=dict(harmonics=32, duty_max=.4, model="through jerk",
                                   epoch="T/2", grid_origin="r=f_min*T, z=w=q=0",
                                   grid_steps=STEPS, physical_limits=LIMITS,
                                   witness="r,z,w,q; full-window and three local fits, bracketing grid neighbors"),
                    white_snr_cap=CAP, cases=rows)
    blob = json.dumps(manifest, indent=2, allow_nan=False)+"\n"
    # Publish only a complete validated set. No .f32 is created by this command.
    with tempfile.TemporaryDirectory(dir=output.parent) as root:
        staging = Path(root)/"preflight"
        reports = staging/"report"
        reports.mkdir(parents=True)
        (staging/"manifest.json").write_text(blob)
        csv_rows = list(data_rows(rows))
        with (reports/"results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        (reports/"report.md").write_text(report(rows))
        staging.rename(output)
    print(f"manifest sha256={hashlib.sha256(blob.encode()).hexdigest()}  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.output, args.jobs)
