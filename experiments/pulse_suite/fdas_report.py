"""Build the one CSV and one Markdown report from completed raw run records."""

import argparse
import csv
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

import numpy as np


METHODS = ("ref", "g32", "g128")
NAMES = {"ref": "全相干参考", "g32": "FDAS G32", "g128": "FDAS G128"}


def noise_threshold(scores):
    # Exchangeable control-window maxima, conservative one-sided rank cutoff.
    rank = ceil(.95*(len(scores)+1))
    return float(sorted(scores)[rank-1])


def summarize(windows, paired, full_band, tiles, confirm):
    grouped = {m: {r["id"]: r for r in windows if r["method"] == m} for m in METHODS}
    ref = grouped["ref"]
    if (len(windows) != 3*585 or any(set(group) != set(ref) for group in grouped.values())
            or Counter(r["role"] for r in ref.values()) !=
            {"blind": 390, "holdout": 39, "development": 78, "calibration": 78}):
        raise ValueError("incomplete or duplicated suite")
    thresholds = {m: noise_threshold([r["peak"] for r in group.values()
                                      if r["role"] == "calibration"])
                  for m, group in grouped.items()}
    rows = ([dict(kind="window", **r) for r in windows] + list(paired) + list(full_band)
            + list(tiles) + list(confirm))
    lines = ["# 复数 FDAS + 相干谐波搜索（无递推）", "",
             "单 DM，585 条完整模拟时序，29.94 GB，900/1800/3600 s；开发注入/校准噪声 78/78，留出注入/噪声 390/39。"
             f"每条 128 个频率 × 64 个漂移，共 {sum(r['valid'] for r in ref.values()):,} 个有效试探。"
             "步长 Δr=1/64、Δz=1/8，|a|≤500 m/s²。注入窗口以已知恒加速度模板为中心；噪声窗口独立抽取。不是整带盲搜。",
             "同一个 CPU PRESTO 白化复谱、单位方差、32 个复谐波、64 相位及 8 个循环 boxcar。"
             "GPU 按谐波裁谱，两侧各留 G=32 或 128 个 Fourier bin，短逆 FFT 合成带限序列，"
             "独立校正每个漂移并用 Bluestein 卷积读出分数频点。无功率预筛。参考为全时长双精度投影。", "",
             "|方法|开发整窗 >7|留出匹配 >7|留出噪声 >7|校准门槛|留出匹配 @校准|留出噪声 @校准|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for m, group in grouped.items():
        t = thresholds[m]
        def count(role, col, threshold):
            return sum(r[col] > threshold for r in group.values() if r["role"] == role)
        lines.append(f"|{NAMES[m]}|{count('development','peak',7)}/78|"
                     f"{count('blind','associated',7)}/390|{count('holdout','peak',7)}/39|"
                     f"{t:.4f}|{count('blind','associated',t)}/390|"
                     f"{count('holdout','peak',t)}/39|")
        for label, cutoff in (("fixed7", 7.), ("cal95", t)):
            for role in ("development", "blind", "calibration", "holdout"):
                rr = [r for r in group.values() if r["role"] == role]
                col = "peak" if role in ("calibration", "holdout") else "associated"
                rows.append(dict(kind="operating", method=m, point=label, threshold=cutoff,
                                 role=role, total=len(rr), detected=sum(r[col] > cutoff for r in rr),
                                 window_hits=sum(r["peak"] > cutoff for r in rr)))
    lines += ["", "匹配要求阈值以上的试探距注入见证点 |Δr|≤0.5 且 |Δz|≤1；噪声取整个有效窗口最大值。"
              "各方法各取 78 个校准最大值的第 76 小值（目标单窗口误报≤5%，严格大于）。39 个留出噪声不足以标定巡天误报。", "",
              "|留出按预测恒加速度 S/N 分层（校准门槛）|样本|参考|G32|G128|",
              "|---|---:|---:|---:|---:|"]
    for lo, hi, label in [(-np.inf,5,"<5"),(5,7,"5–<7"),(7,9,"7–<9"),(9,np.inf,"≥9")]:
        ids = [i for i,r in ref.items() if r["role"] == "blind" and lo <= r["predicted"] < hi]
        hits = []
        for m in METHODS:
            hit = sum(grouped[m][i]["associated"] > thresholds[m] for i in ids)
            rows.append(dict(kind="stratum", point="cal95", role="blind", method=m, stratum=label,
                             threshold=thresholds[m], total=len(ids), detected=hit))
            hits.append(str(hit))
        lines.append(f"|{label}|{len(ids)}|"+"|".join(hits)+"|")
    spots = [r["spot"] for r in ref.values() if r["spot"] is not None]
    lines += ["", f"验证：输入逐条校验 SHA-256，156 个原有窗口的参考过阈格数全部复现。"
              f"{len(spots)} 个分布在不同文件的参考峰与独立时域直和比较，最大复系数绝对误差 {max(spots):.2g}。", "",
              "|对参考|全部格 >7 漏/多|留出匹配 >7 漏/多|留出匹配 @校准 漏/多|留出匹配分数绝对差 P95 / 最大|",
              "|---|---:|---:|---:|---:|"]
    discordant = set()
    for m in METHODS[1:]:
        group = grouped[m]
        ids = [i for i,r in ref.items() if r["role"] == "blind"]
        diffs = np.asarray([group[i]["associated"]-ref[i]["associated"] for i in ids])
        counts = []
        for fixed in (True, False):
            lhs = np.array([ref[i]["associated"] > (7 if fixed else thresholds["ref"]) for i in ids])
            rhs = np.array([group[i]["associated"] > (7 if fixed else thresholds[m]) for i in ids])
            counts.append(f"{np.sum(lhs & ~rhs)}/{np.sum(rhs & ~lhs)}")
            if not fixed:
                discordant.update(i for i, different in zip(ids, lhs != rhs) if different)
        lines.append(f"|{NAMES[m]}|{sum(r['lost_cells'] for r in group.values())}/"
                     f"{sum(r['extra_cells'] for r in group.values())}|{'|'.join(counts)}|"
                     f"{np.percentile(abs(diffs),95):.4f} / {max(abs(diffs)):.4f}|")
        rows.append(dict(kind="validation", method=m, stratum="held-out association",
                         p95_abs_score=float(np.percentile(abs(diffs),95)),
                         max_abs_score=float(max(abs(diffs)))))
    if 0 < len(discordant) <= 3:
        lines.extend(["", "校准后判决不同的留出源（参考/G32/G128 匹配 S/N）："
                     + "；".join(i+" "+" / ".join(f"{grouped[m][i]['associated']:.4f}"
                                                for m in METHODS) for i in sorted(discordant))+"。"])
    lines += ["", "|同卡配对：周期档 / 网格（频率×漂移）|逐层 FFT (s)|G32 (s)|G128 (s)|逐层 FFT / G128|",
              "|---|---:|---:|---:|---:|"]
    if len(paired) != 36:
        raise ValueError("paired benchmark incomplete")
    for bank, nr, nz in (("slow",128,64),("middle",128,8),("fast",128,8),("middle",8192,8)):
        times = {}
        for m in ("fft","g32","g128"):
            run = [r for r in paired if (r["bank"],r["nr"],r["nz"],r["method"]) == (bank,nr,nz,m)]
            if sorted(r["repeat"] for r in run) != [1,2,3]:
                raise ValueError("missing timing pair")
            times[m] = median(r["search_s"] for r in run)
            rows.append(dict(kind="timing", bank=bank, nr=nr, nz=nz, method=m,
                             search_s=times[m], repeats=3))
        lines.append(f"|{bank} / {nr}×{nz}|{times['fft']:.4f}|{times['g32']:.4f}|"
                     f"{times['g128']:.4f}|{times['fft']/times['g128']:.2f}×|")
    lines += ["", "配对计时：同一 RTX 4090、同一 900 s 文件及网格、同一 boxcar；预热一遍，三遍轮换取中位。"
              "逐层基线对相同 h·z 复用全时长去漂移 FFT，2 倍零填充后用 Kaiser-sinc 读取相同分数频率。"
              "两侧从已就绪的白化设备输入算到 GPU 打分完成，包含同步，不含读盘、白化、结果下载。"
              f"逐层 FFT 在三个 128 频点网格与 CPU 参考最大分数差 "
              f"{max(r['max_score_error'] for r in paired if r['nr']==128 and r['method']=='fft'):.2g}。"]
    if len(full_band) != 30 or len({r["id"] for r in full_band}) != 10:
        raise ValueError("full-band comparison incomplete")
    geom = full_band[0]
    lines += ["", f"独立整带检查：5 条留出注入（固定种子、不同家族）+ 5 条留出噪声，T={geom['duration']:.3f} s，"
              f"从 0.5 到 20 s、±500 m/s²，{geom['nr']:,} 个频点 × {geom['nz']} 层，每条 {geom['valid']:,} 个有效模板。"
              "搜索不读注入坐标，事后才匹配；固定 S>7，不用局部校准门槛推算整带误报。",
              "|整带方法|匹配注入 / 5|有过阈峰的噪声 / 5|单文件中位秒（含分数下载）|",
              "|---|---:|---:|---:|"]
    for m in ("fft","g32","g128"):
        rr = [r for r in full_band if r["method"] == m]
        if len(rr) != 10:
            raise ValueError("missing full-band method")
        inj = sum(r["associated"] > 7 for r in rr if r["role"]=="blind")
        noise = sum(r["peak"] > 7 for r in rr if r["role"]=="holdout")
        sec = median(r["search_s"] for r in rr)
        lines.append(f"|{m}|{inj}|{noise}|{sec:.4f}|")
        rows.append(dict(kind="band_summary", method=m, point="fixed7", search_s=sec,
                         detected=inj, false_alarms=noise, observations=10))
    if len(tiles) != 15:
        raise ValueError("tile benchmark incomplete")
    med = {}
    for tile in (0, 4096, 16384, 32768, 65536):
        rr = [r for r in tiles if r["tile"] == tile]
        if sorted(r["repeat"] for r in rr) != [1,2,3]:
            raise ValueError("missing tile timing")
        med[tile] = median(r["search_s"] for r in rr)
        rows.append(dict(kind="tile_median", method=rr[0]["method"], tile=tile, search_s=med[tile]))
    lines.append("")
    lines.append("独立开发文件整带分块复测（三遍中位）：逐层 FFT "
                 f"{med[0]:.4f} s；G128 的 4096/16384/32768/65536 频点块分别为 "
                 + " / ".join(f"{med[t]:.4f}" for t in (4096,16384,32768,65536))
                 + " s。每个谐波截取块内试探所需频带的并集，块宽也会改变微小截断误差。")
    if len(confirm) != 20:
        raise ValueError("incomplete wide-tile confirmation")
    times_med = []
    found = []
    for m in ("fft","g128"):
        rr = [r for r in confirm if r["method"] == m]
        if ({r["id"] for r in rr} != {r["id"] for r in full_band}
                or (m == "g128" and {r["tile"] for r in rr} != {65536})):
            raise ValueError("confirmation work set changed")
        times_med.append(median(r["search_s"] for r in rr))
        found.append(({r["id"] for r in rr if r["role"] == "blind" and r["associated"] > 7},
                      {r["id"] for r in rr if r["role"] == "holdout" and r["peak"] > 7}))
    lines.append("开发计时后追加：固定 G128 的 65536 频点块，在原 10 条文件轮换顺序重测，"
                 f"逐层 FFT/G128 中位 {times_med[0]:.4f}/{times_med[1]:.4f} s（{times_med[0]/times_med[1]:.2f}×）；"
                 f"匹配注入分别为 {len(found[0][0])}/5、{len(found[1][0])}/5；报出噪声窗分别为 {len(found[0][1])}/5、{len(found[1][1])}/5；"
                 f"两法判决不同的文件 {sum(len(a^b) for a,b in zip(*found))}。不是新的独立留出集。"
                 "43 层时谐波系数单块容量上限从 43 增至 688 MiB，不含 FFT/detection 工作区。")
    times = [sum(r["search_s"] for r in grouped[m].values()) for m in METHODS]
    lines += ["",
              f"585 窗搜索累计（各窗墙钟求和，不是作业墙钟）：CPU 参考 {times[0]:.1f} s，GPU G32 {times[1]:.1f} s，"
              f"G128 {times[2]:.1f} s。共同读入、哈希、参考白化及频谱上传累计 {sum(r['common_s'] for r in ref.values()):.1f} s。",
              "有限频带改变个别分数，不能宣称逐格无损。局部窗口与整带的速度结论需分开；本实验没有测速其他频带的完整巡天或优化的 overlap-save FDAS。"
              "只搜索恒加速度；没有加入 jerk、递推或改动生产代码。"]
    return rows, "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    records = a.root/"runs"
    windows = [r for f in sorted(records.glob("windows*.jsonl"))
               for line in f.read_text().splitlines() for r in json.loads(line)]
    paired = [json.loads(line) for line in (records/"paired.jsonl").read_text().splitlines()]
    full_band = [json.loads(line) for line in (records/"band.jsonl").read_text().splitlines()]
    tiles = [json.loads(line) for line in (records/"tiles.jsonl").read_text().splitlines()]
    confirm = [json.loads(line) for line in (records/"confirm.jsonl").read_text().splitlines()]
    rows, text = summarize(windows, paired, full_band, tiles, confirm)
    out = a.root/"report"
    out.mkdir(exist_ok=True)
    with (out/"results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    (out/"report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
