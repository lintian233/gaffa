"""Plan and verify the injection-only addition to the 10 GB pulse suite."""

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import pulse_suite as suite


DESIGN = "injection-extension-v1"
ROLES = ("injection-calibration", "injection-blind")
# Bank, seconds, paired backgrounds, and independent families per role.
STRATA = (
    ("fast", 900, ("white", "red10"), (8, 16)),
    ("middle", 1800, ("white", "red10"), (24, 64)),
    ("slow", 1800, ("white", "red1", "red10"), (24, 64)),
    ("slow", 3600, ("white", "red1", "red10"), (24, 48)),
)
PERIOD_EDGES = {
    "fast": (.01, .017, .029, .05),
    "middle": (.05, .1, .25, .5),
    "slow": (.5, 2., 5., 20.),
}
DM_LEVELS = ((0, 10, 30, 100), (300, 600, 1000), (1500, 2000, 3000))
DUTY_LEVELS = ((.003, .005, .01), (.03, .05), (.1, .2))
SNR_RANGES = {"faint": (4., 6.), "transition": (6., 12.),
              "moderate": (12., 16.), "bright": (16., 24.)}
MATCH_RATIOS = (1., 2., 3., 4., .5, 1 / 3, .25)


def separated(periods, duration, period_min, period_max):
    """Check intersections of the scorer's actual in-band match windows."""
    halfwidth = .5 / duration
    fmin, fmax = 1 / period_max, 1 / period_min
    occupied = []
    for p in periods:
        windows = [(max(fmin, r / p - halfwidth), min(fmax, r / p + halfwidth))
                   for r in MATCH_RATIOS]
        windows = [(lo, hi) for lo, hi in windows if lo <= hi]
        if any(max(lo, a) <= min(hi, b) for lo, hi in windows for a, b in occupied):
            return False
        occupied.extend(windows)
    return True


def dm_sources(dm, rng):
    step = .5 if dm < 300 else 1. if dm < 1500 else 2.5
    offsets = [0., 0., -.25, .25, -.5, .5]
    offsets = [offset if 0 <= dm + offset * step <= 3000 else -offset for offset in offsets]
    rng.shuffle(offsets)
    return step, offsets


def sources_for(bank, family, duration, dm, rank):
    rng = random.Random(suite.seed("extension-sources", family))
    shapes = ["single"] * 4 + ["double", "interpulse"]
    scatters = [0., 0., .001, .01, .05, (.1, .3)[rank % 2]]
    labels = ["faint", "transition", "transition", "transition", "moderate"]
    rng.shuffle(shapes)
    rng.shuffle(scatters)
    rng.shuffle(labels)
    bright_slot = rng.choice((4, 5)) if bank == "slow" else rng.randrange(6)
    labels.insert(bright_slot, "bright")
    dm_step, offsets = dm_sources(dm, rng)
    edges = PERIOD_EDGES[bank]
    sources = []
    periods = []
    for period_class in range(3):
        # Rotate width slots within each DM group, so two families already
        # cover all nine period-by-width pairs for that DM group.
        widths = [(period_class + rank + j) % 3 for j in range(2)]
        rng.shuffle(widths)
        lo, hi = edges[period_class:period_class + 2]
        for duty_class in widths:
            j = len(sources)
            for _ in range(1000):
                period = lo * (hi / lo) ** rng.random()
                if separated(periods + [period], duration, edges[0], edges[-1]):
                    break
            else:
                raise ValueError(f"could not separate source frequencies in {family}")
            periods.append(period)
            snr_low, snr_high = SNR_RANGES[labels[j]]
            if bank == "slow" and labels[j] == "bright":
                snr_low, snr_high = ((16., 32.), (32., 64.))[rank % 2]
            tau = scatters[j]
            shape = shapes[j]
            sources.append(dict(
                source_index=j, design_id=f"{family}:{j}", period=period,
                period_class=period_class, duty_class=duty_class,
                duty_fwhm=rng.choice(DUTY_LEVELS[duty_class]), phase=rng.random(),
                dm_true=dm + offsets[j] * dm_step, dm_trial=float(dm),
                dm_step=dm_step, dm_offset=offsets[j],
                scatter_seconds=tau * period, scatter_ratio=tau,
                scatter_class=0 if tau == 0 else 1 if tau <= .05 else 2,
                shape=shape, second_height=0. if shape == "single" else rng.choice((.3, .6, .9)),
                second_phase=.5 if shape == "interpulse" else .1 + .2 * rng.random(),
                snr_band=labels[j], snr=rng.uniform(snr_low, snr_high)))
    return sources


def make_plan(baseline):
    suite.validate_plan(baseline)
    base = suite.select_cases(baseline, 10)
    cases = []
    for band_index, (bank, seconds, noises, split_counts) in enumerate(STRATA):
        tsamp = suite.BANKS[bank]["tsamp"]
        duration = suite.smooth_samples(seconds, tsamp) * tsamp
        for split_index, (role, count) in enumerate(zip(ROLES, split_counts)):
            dm_schedule = [list(levels) for levels in DM_LEVELS]
            rng = random.Random(suite.seed("extension-dm", bank, seconds, role))
            for levels in dm_schedule:
                rng.shuffle(levels)
            for i in range(count):
                family = f"ext-{bank}-{seconds}-{role.removeprefix('injection-')}-{i:03}"
                dm_class = (i + band_index + split_index) % len(DM_LEVELS)
                rank = i // len(DM_LEVELS)
                levels = dm_schedule[dm_class]
                dm = levels[rank % len(levels)]
                sources = sources_for(bank, family, duration, dm, rank)
                for noise in noises:
                    cases.append(suite.observation(
                        f"{family}-{noise}", bank, seconds, kind="main", role=role,
                        family_id=family, design_id=family, repeat=0, min_tier=30,
                        noise=noise, knee_hz=suite.NOISES[noise], alpha=2.,
                        white_seed=suite.seed("extension-white", family),
                        red_seed=suite.seed("extension-red", family), dm_trial=float(dm),
                        dm_class=dm_class, sources=sources,
                        normalization="sampled_zero_mean_l2", parent_id="", integration_factor=1))
    plan = dict(version=1, design=DESIGN, band=baseline["band"],
                seed_policy=baseline["seed_policy"], detection_floor=baseline["detection_floor"],
                candidate_tail=baseline["candidate_tail"], cases=cases,
                baseline=dict(manifest_sha256=baseline["sha256"], input_files=len(base),
                              input_bytes=sum(c["bytes"] for c in base),
                              noise_files=sum(not c["sources"] for c in base),
                              noise_bytes=sum(c["bytes"] for c in base if not c["sources"])),
                deferred=["real-background injections", "fixed-amplitude DM and sampling comparisons"])
    plan["sha256"] = suite.digest(plan)
    validate_plan(plan)
    old_streams = {c[k] for c in baseline["cases"] for k in ("white_seed", "red_seed")}
    if any(c[k] in old_streams for c in cases for k in ("white_seed", "red_seed")):
        raise ValueError("extension reuses a baseline noise stream")
    return plan


def coverage(plan):
    families = defaultdict(set)
    for c in plan["cases"]:
        if c["noise"] != "white":
            continue
        for s in c["sources"]:
            key = (c["bank"], c["requested_duration"], c["role"],
                   s["period_class"], c["dm_class"], s["duty_class"])
            families[key].add(c["family_id"])
    result = []
    for bank, seconds, _, _ in STRATA:
        for role, (p, dm, duty) in itertools.product(ROLES, itertools.product(range(3), repeat=3)):
            lo, hi = PERIOD_EDGES[bank][p:p + 2]
            result.append(dict(bank=bank, requested_duration=seconds, role=role,
                               period_low_seconds=lo, period_high_seconds=hi,
                               dm_band=("low", "middle", "high")[dm],
                               duty_band=("narrow", "middle", "wide")[duty],
                               independent_families=len(families[bank, seconds, role, p, dm, duty])))
    return result


def validate_plan(plan):
    if plan.get("version") != 1 or plan.get("design") != DESIGN or plan["sha256"] != suite.digest(plan):
        raise ValueError("invalid extension schema or manifest digest")
    spec = {(bank, seconds): (noises, n) for bank, seconds, noises, n in STRATA}
    expected = Counter({(b, t, r): n for b, t, _, counts in STRATA for r, n in zip(ROLES, counts)})
    ids = set()
    families = defaultdict(list)
    for c in plan["cases"]:
        bank, seconds = c["bank"], c["requested_duration"]
        if (bank, seconds) not in spec or c["role"] not in ROLES:
            raise ValueError("unexpected extension stratum or split")
        if c["id"] in ids or c["input_file"] != f"inputs/{c['id']}.f32":
            raise ValueError("duplicate or invalid extension input path")
        ids.add(c["id"])
        n = suite.smooth_samples(seconds, suite.BANKS[bank]["tsamp"])
        if (any(c[k] != v for k, v in suite.BANKS[bank].items()) or c["nsamples"] != n or
                c["bytes"] != 4 * n or c["duration"] != n * c["tsamp"] or
                c["kind"] != "main" or c["min_tier"] != 30 or c["parent_id"] or
                c["integration_factor"] != 1 or c["normalization"] != "sampled_zero_mean_l2"):
            raise ValueError("invalid extension observation geometry")
        if c["noise"] not in spec[bank, seconds][0] or c["knee_hz"] != suite.NOISES[c["noise"]] or c["alpha"] != 2.:
            raise ValueError("invalid extension background")
        families[c["family_id"]].append(c)

    observed = Counter()
    dm_counts = Counter()
    streams = set()
    for variants in families.values():
        c = variants[0]
        key = (c["bank"], c["requested_duration"], c["role"])
        noises = spec[key[:2]][0]
        paired_fields = ("bank", "requested_duration", "role", "white_seed", "red_seed", "dm_trial", "dm_class", "sources")
        if (Counter(v["noise"] for v in variants) != Counter(noises) or
                any(v[k] != c[k] for v in variants for k in paired_fields)):
            raise ValueError("invalid paired background family")
        observed[key] += 1
        dm_counts[key + (c["dm_class"],)] += 1
        for field in ("white_seed", "red_seed"):
            value = c[field]
            if value in streams:
                raise ValueError("noise seed reused across extension streams")
            streams.add(value)
        sources = c["sources"]
        dm_class = c["dm_class"]
        if (len(sources) != 6 or not 0 <= dm_class < len(DM_LEVELS) or
                c["dm_trial"] not in DM_LEVELS[dm_class] or
                not separated([s["period"] for s in sources], c["duration"], c["period_min"], c["period_max"])):
            raise ValueError("invalid extension sources or overlapping match windows")
        edges = PERIOD_EDGES[c["bank"]]
        for i, s in enumerate(sources):
            p, duty = s["period_class"], s["duty_class"]
            if not (0 <= p < 3 and edges[p] <= s["period"] < edges[p + 1] and
                    0 <= duty < 3 and s["duty_fwhm"] in DUTY_LEVELS[duty] and
                    0 <= s["phase"] < 1 and s["source_index"] == i and
                    s["dm_trial"] == c["dm_trial"] and 0 <= s["dm_true"] <= 3000):
                raise ValueError("invalid extension source coordinates")
            ranges = (16., 64.) if c["bank"] == "slow" and s["snr_band"] == "bright" else SNR_RANGES[s["snr_band"]]
            if not ranges[0] <= s["snr"] <= ranges[1]:
                raise ValueError("invalid extension brightness")
    if observed != expected:
        raise ValueError("extension family counts do not match the planned splits")
    for key in expected:
        counts = [dm_counts[key + (d,)] for d in range(3)]
        if max(counts) - min(counts) > 1:
            raise ValueError("extension DM classes are not balanced")
    if any(row["independent_families"] < (2 if row["role"] == ROLES[1] else 1) for row in coverage(plan)):
        raise ValueError("extension misses required period/DM/width coverage")
    size = plan["baseline"]["input_bytes"] + sum(c["bytes"] for c in plan["cases"])
    if size >= 30_000_000_000 or plan["baseline"]["noise_bytes"] * 5 > size:
        raise ValueError("extension exceeds its byte or pure-noise budget")


def write_plan(directory, plan):
    validate_plan(plan)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("extension directory must be new or empty")
    directory.mkdir(parents=True, exist_ok=True)
    cases = plan["cases"]
    (directory / "manifest.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    suite.write_csv(directory / "manifest.csv", [{k: v for k, v in c.items() if k != "sources"} for c in cases])
    suite.write_csv(directory / "sources.csv", [dict(case_id=c["id"], family_id=c["family_id"], role=c["role"], **s)
                                               for c in cases for s in c["sources"]])
    rows = coverage(plan)
    suite.write_csv(directory / "coverage.csv", rows)
    lines = ["# Injection Extension Coverage", "", f"Manifest SHA-256: {plan['sha256']}", "",
             "Input files are not generated by planning. Counts below are distinct white/red families.", "",
             "| Bank | Requested duration | Role | Covered cells | Minimum independent families per cell |",
             "|---|---:|---|---:|---:|"]
    for bank, seconds, _, _ in STRATA:
        for role in ROLES:
            counts = [r["independent_families"] for r in rows if
                      (r["bank"], r["requested_duration"], r["role"]) == (bank, seconds, role)]
            lines.append(f"| {bank} | {seconds} s | {role} | {sum(x > 0 for x in counts)}/27 | {min(counts)} |")
    lines += ["", "Cells are period subrange x trial-DM category x intrinsic width category.",
              "This is coverage of the requested combinations, not recovery precision.",
              "All 704 planned inputs contain six synthetic sources; no pure-noise additions.",
              "Calibration and blind families have disjoint noise seeds.",
              "Bright 5-20 s controls extend to white-reference SNR 64; this does not guarantee a bracketed SNR50.", ""]
    (directory / "coverage.md").write_text("\n".join(lines))
    print(f"manifest={plan['sha256']} files={len(cases)} input_bytes={sum(c['bytes'] for c in cases)}", flush=True)


def write_probe(directory, plan):
    """Select calibration-only bright examples, never open blind search scores."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    probe = dict(plan)
    probe["design"] = "injection-extension-brightness-probe"
    probe["cases"] = [c for seconds in (1800, 3600) for c in [
        c for c in plan["cases"] if (c["bank"], c["requested_duration"], c["role"], c["noise"]) ==
        ("slow", seconds, ROLES[0], "red10")][:6]]
    probe["sha256"] = suite.digest(probe)
    with path.open("x") as stream:
        json.dump(probe, stream, indent=2, allow_nan=False)
    print(f"brightness_probe_files={len(probe['cases'])}", flush=True)


def manifest_token(manifest):
    token = 14695981039346656037
    for byte in manifest:
        token = ((token ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{token:016x}"


def verify_inputs(directory):
    import numpy as np
    import yaml

    def yaml_file(path):
        with path.open() as stream:
            return yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))

    manifest = (directory / "manifest.json").read_bytes()
    plan = json.loads(manifest)
    validate_plan(plan)
    token = manifest_token(manifest)
    cases = plan["cases"]
    status = yaml_file(directory / "generate-30.yaml")
    if not status["complete"] or status["files"] != len(cases) or status["manifest_token"] != token:
        raise ValueError("extension generation is incomplete or used a different manifest")
    if {p.relative_to(directory).as_posix() for p in (directory / "inputs").glob("*.f32")} != {c["input_file"] for c in cases}:
        raise ValueError("materialized input paths do not match the extension manifest")
    checksums, truth = [], []
    pairs = {}
    for c in cases:
        path = directory / c["input_file"]
        item = yaml_file(directory / "generated" / (c["id"] + ".yaml"))
        if (path.stat().st_size != c["bytes"] or item["case_id"] != c["id"] or
                item["manifest_token"] != token or len(item["source_stats"]) != len(c["sources"])):
            raise ValueError(f"input length or provenance mismatch: {c['id']}")
        if pairs.setdefault(c["family_id"], item["source_stats"]) != item["source_stats"]:
            raise ValueError(f"paired variants used different injection amplitudes: {c['id']}")
        for s, r in zip(c["sources"], item["source_stats"]):
            if (s["source_index"] != r["source_index"] or not r["amplitude"] > 0 or not r["template_energy"] > 0 or
                    not math.isclose(r["expected_white_snr"], s["snr"], rel_tol=1e-12) or
                    not math.isclose(r["amplitude"] * math.sqrt(r["template_energy"]), s["snr"], rel_tol=1e-12)):
                raise ValueError(f"rendered signal normalization mismatch: {c['id']}")
            truth.append(dict(case_id=c["id"], requested_white_snr=s["snr"], **r))
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                sha.update(block)
                if not np.isfinite(np.frombuffer(block, dtype="<f4")).all():
                    raise ValueError(f"nonfinite samples in {c['id']}")
        checksums.append(dict(case_id=c["id"], input_file=c["input_file"], bytes=c["bytes"], sha256=sha.hexdigest()))
        if len(checksums) % 100 == 0:
            print(f"verified={len(checksums)}/{len(cases)}", flush=True)

    suite.write_csv(directory / "checksums.csv", checksums)
    suite.write_csv(directory / "rendered-sources.csv", truth)
    size = sum(c["bytes"] for c in cases)
    baseline = plan["baseline"]
    n_total = len(cases) + baseline["input_files"]
    total_bytes = size + baseline["input_bytes"]
    lines = ["# Verified Injection Extension", "", f"Manifest SHA-256: {plan['sha256']}", "",
             f"Generated and verified {len(cases)} injected time series ({size:,} bytes).",
             f"Generation wall time: {status['seconds']:.2f} s.",
             "Every waveform has the expected byte count and only finite float32 samples.",
             "All source SNR metadata and paired amplitudes agree with the manifest.", "",
             "| Split | Files | Independent background families | Payload GB |", "|---|---:|---:|---:|"]
    for role in ROLES:
        selected = [c for c in cases if c["role"] == role]
        lines.append(f"| {role} | {len(selected)} | {len({c['family_id'] for c in selected})} | "
                     f"{sum(c['bytes'] for c in selected)/1e9:.6f} |")
    lines += ["", f"With the unchanged 10 GB baseline: {n_total} files, {total_bytes/1e9:.6f} GB of waveforms.",
              f"Pure noise: {baseline['noise_files']/n_total:.1%} of files, {baseline['noise_bytes']/total_bytes:.1%} of bytes.",
              "Real backgrounds and fixed-amplitude comparisons are not part of this addition.",
              "Generation only: the full extension has not been searched.", ""]
    (directory / "generation-summary.md").write_text("\n".join(lines))
    print(f"verified_files={len(cases)} input_bytes={size} combined_input_bytes={total_bytes}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", type=Path, help="existing 10 GB dataset directory")
    mode.add_argument("--verify-inputs", action="store_true")
    parser.add_argument("--probe", action="store_true", help="plan only twelve brightness controls")
    args = parser.parse_args()
    if args.verify_inputs:
        if args.probe:
            parser.error("--probe requires a baseline")
        verify_inputs(args.output)
        return
    baseline = json.loads((args.baseline / "manifest.json").read_text())
    for c in suite.select_cases(baseline, 10):
        if (args.baseline / c["input_file"]).stat().st_size != c["bytes"]:
            raise ValueError(f"existing 10 GB baseline is missing or damaged: {c['id']}")
    plan = make_plan(baseline)
    if args.probe:
        write_probe(args.output, plan)
    else:
        write_plan(args.output, plan)


if __name__ == "__main__":
    main()
