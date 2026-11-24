"""Plan the isolated, nested pulse benchmark; planning never creates samples."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


TIERS = {10: 1, 30: 3, 100: 10, 200: 18}
COUNTS = {900: 48, 1800: 24, 3600: 12}
BANKS = {
    "fast": dict(tsamp=98.304e-6, period_min=0.01, period_max=0.05, bins_min=64, bins_max=72),
    "middle": dict(tsamp=196.608e-6, period_min=0.05, period_max=0.5, bins_min=128, bins_max=144),
    "slow": dict(tsamp=512e-6, period_min=0.5, period_max=20.0, bins_min=256, bins_max=288),
}
NOISES = {"white": 0.0, "red1": 1.0, "red10": 10.0}
DMS = [0, 10, 30, 100, 300, 600, 1000, 1500, 2000, 3000]
DM_ORDER = [0, 9, 4, 7, 2, 6, 1, 8, 3, 5]
DUTIES = [0.003, 0.005, 0.01, 0.03, 0.05, 0.1, 0.2]
TAUS = [0.0, 0.001, 0.01, 0.05, 0.1, 0.3]


def seed(*parts):
    value = ":".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")


@lru_cache(maxsize=None)
def smooth_samples(duration, tsamp, multiple=1):
    n = math.ceil(duration / tsamp / multiple) * multiple
    while True:
        remainder = n
        for p in (2, 3, 5, 7):
            while remainder % p == 0:
                remainder //= p
        if remainder == 1:
            return n
        n += multiple


def separated(periods, duration):
    # Reject fundamental and low-order rational confusion BEFORE injecting.
    return all(abs(1 / a - n / (m * b)) > 2 / duration
               for a, b in itertools.combinations(periods, 2)
               for n in range(1, 5) for m in range(1, 5))


def role(index):
    if index < 4:
        return ("calibration", "holdout", "statistical", "diagnostic")[index]
    return ("calibration", "holdout", "statistical", "calibration", "holdout", "diagnostic")[(index - 4) % 6]


def min_tier(index, base):
    return next(t for t, multiplier in TIERS.items() if index < base * multiplier)


def diagnostic_index(index):
    return sum(role(i) == "diagnostic" for i in range(index))


def source_parameters(bank, duration, identity, diagnostic, dm_trial, design_index=0):
    options = BANKS[bank]
    rng = random.Random(seed("sources", identity))
    sources = []
    for j in range(6):
        index = design_index * 6 + j
        pclass = index % 3
        dclass = (index // 3) % 3
        sclass = (index // 9) % 3
        if diagnostic:
            duty = rng.choice(([0.003, 0.005, 0.01], [0.03, 0.05], [0.1, 0.2])[dclass])
            tau = rng.choice(([0.0], [0.001, 0.01, 0.05], [0.1, 0.3])[sclass])
        else:
            duty = rng.choice(DUTIES)
            tau = rng.choice(TAUS)
            dclass = 0 if duty <= 0.01 else 1 if duty <= 0.05 else 2
            sclass = 0 if tau == 0 else 1 if tau <= 0.05 else 2
        for attempt in range(1000):
            position = ((pclass + 0.2 + 0.6 * rng.random()) / 3 if diagnostic
                        else (j + rng.random()) / 6)
            period = options["period_min"] * (options["period_max"] / options["period_min"]) ** position
            if separated([s["period"] for s in sources] + [period], duration):
                break
        else:
            raise ValueError("could not separate injected source frequencies")
        if not diagnostic:
            pclass = min(2, int(position * 3))
        shape = rng.choice(["single", "double", "interpulse"])
        dm_step = 0.5 if dm_trial < 300 else 1.0 if dm_trial < 1500 else 2.5
        offset = rng.choice([0.0, -0.5, -0.25, 0.25, 0.5])
        true_dm = max(0.0, dm_trial + offset * dm_step)
        sources.append(dict(
            source_index=j, period=period, period_class=pclass,
            duty_fwhm=duty, duty_class=dclass, phase=rng.random(),
            dm_true=true_dm, dm_trial=float(dm_trial), dm_step=dm_step,
            dm_offset=(true_dm - dm_trial) / dm_step,
            scatter_seconds=tau * period, scatter_ratio=tau, scatter_class=sclass,
            shape=shape, second_height=0.0 if shape == "single" else rng.choice([0.3, 0.6, 0.9]),
            second_phase=0.5 if shape == "interpulse" else 0.1 + 0.2 * rng.random(),
            snr=4 + 12 * rng.random(), design_id=f"{identity}:{j}"))
    return sources


def observation(identifier, bank, duration, **kwargs):
    config = dict(BANKS[bank])
    config.update(kwargs.pop("config", {}))
    n = kwargs.pop("nsamples", smooth_samples(duration, config["tsamp"]))
    return dict(id=identifier, bank=bank, requested_duration=duration,
                nsamples=n, duration=n * config["tsamp"], bytes=4 * n,
                input_file=f"inputs/{identifier}.f32", **config, **kwargs)


def make_plan():
    cases = []
    for bank in BANKS:
        for duration, count in COUNTS.items():
            family_count = count // 3
            for i in range(family_count * TIERS[200]):
                family = f"{bank}-{duration:04d}-{i:04d}"
                kind = role(i)
                ordinal = diagnostic_index(i) if kind == "diagnostic" else i
                design = f"{bank}-{duration}-design-{ordinal // 2}" if kind == "diagnostic" else family
                # Balance WITHIN each role; using the file index modulo the DM
                # count aliases with the periodic calibration/holdout pattern.
                rank = (ordinal // 2 if kind == "diagnostic" else
                        sum(role(j) == kind for j in range(i)))
                offset = list(COUNTS).index(duration) + 3 * list(BANKS).index(bank)
                dm_index = DM_ORDER[(rank + offset) % len(DMS)]
                dm_trial = DMS[dm_index]
                sources = (source_parameters(bank, duration, design, kind == "diagnostic", dm_trial,
                                             ordinal // 2) if kind in {"diagnostic", "statistical"} else [])
                for noise, knee in NOISES.items():
                    cases.append(observation(
                        f"{family}-{noise}", bank, duration, kind="main", role=kind,
                        family_id=family, design_id=design, repeat=ordinal % 2,
                        min_tier=min_tier(i, family_count), noise=noise, knee_hz=knee, alpha=2.0,
                        white_seed=seed("white", family), red_seed=seed("red", family),
                        dm_trial=float(dm_trial), sources=sources,
                        normalization="sampled_zero_mean_l2", parent_id="", integration_factor=1))
    # Fixed-amplitude references are paired sample integrations, not two
    # independently renormalized injections. Only the selected tier is generated.
    for i in range(TIERS[200]):
        for bank in ("fast", "slow"):
            for noise in ("white", "red1"):
                identity = f"reference-{bank}-{i:02d}-{noise}"
                factor = 4 if bank == "fast" else 8
                fine_dt = BANKS[bank]["tsamp"] / factor
                n = smooth_samples(900, fine_dt, factor)
                sources = source_parameters(bank, 900, f"reference-{bank}-{i}", False, 30.0)
                common = dict(kind="reference", role="reference", family_id=identity,
                              design_id=identity, repeat=i, min_tier=min_tier(i, 1), noise=noise,
                              knee_hz=NOISES[noise], alpha=2.0,
                              white_seed=seed("white", "reference", bank, i),
                              red_seed=seed("red", "reference", bank, i), dm_trial=30.0,
                              sources=sources, normalization="fixed_amplitude")
                fine_id = identity + "-fine"
                cases.append(observation(fine_id, bank, 900, nsamples=n,
                    config=dict(tsamp=fine_dt, bins_min=256 if bank == "fast" else 1024,
                                bins_max=288 if bank == "fast" else 1152),
                    parent_id="", integration_factor=1, **common))
                cases.append(observation(identity + "-coarse", bank, 900, nsamples=n // factor,
                    parent_id=fine_id, integration_factor=factor, **common))
    plan = dict(version=1, seed_policy="sha256 identity -> uint32; mt19937 C++ normals",
                band=dict(low_mhz=1000, high_mhz=1500, channels=512,
                          reference_mhz=1500, spectral_index=-1.6, scatter_index=4),
                detection_floor=5.0, candidate_tail=512,
                deferred=["real-observation backgrounds (no automatic selection)",
                          "additional RFI and red-slope stress recipes; not silently counted as covered"],
                cases=cases)
    plan["sha256"] = digest(plan)
    validate_plan(plan)
    return plan


def digest(plan):
    content = {k: v for k, v in plan.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def select_cases(plan, tier):
    if tier not in TIERS:
        raise ValueError("tier must be 10, 30, 100, or 200")
    return [c for c in plan["cases"] if c["min_tier"] <= tier]


def validate_plan(plan):
    if plan["version"] != 1:
        raise ValueError("unsupported suite version")
    if plan["sha256"] != digest(plan):
        raise ValueError("manifest digest mismatch")
    ids = set()
    families = defaultdict(list)
    for c in plan["cases"]:
        if c["id"] in ids or c["bytes"] != 4 * c["nsamples"]:
            raise ValueError("duplicate id or invalid byte count")
        ids.add(c["id"])
        if not math.isclose(c["duration"], c["tsamp"] * c["nsamples"]):
            raise ValueError("invalid observation coordinates")
        if c["period_min"] < c["tsamp"] * c["bins_min"]:
            raise ValueError("unsearchable period lower bound")
        if len(c["sources"]) not in (0, 6) or not separated([s["period"] for s in c["sources"]], c["duration"]):
            raise ValueError("invalid injected sources")
        if c["min_tier"] not in TIERS or (c["role"] in {"calibration", "holdout"}) != (not c["sources"]):
            raise ValueError("role/source contract mismatch")
        if c["kind"] == "main":
            families[c["family_id"]].append(c)
        for s in c["sources"]:
            if s["dm_trial"] != c["dm_trial"] or not c["period_min"] <= s["period"] <= c["period_max"]:
                raise ValueError("invalid source physical coordinates")
            if not (4 <= s["snr"] <= 16 and s["dm_true"] >= 0 and 0 <= s["phase"] < 1):
                raise ValueError("invalid source brightness, DM or phase")
    by_id = {c["id"]: c for c in plan["cases"]}
    for child in plan["cases"]:
        if child["parent_id"]:
            parent = by_id.get(child["parent_id"])
            factor = child["integration_factor"]
            if (parent is None or factor < 2 or parent["nsamples"] != factor * child["nsamples"] or
                    not math.isclose(child["tsamp"], parent["tsamp"] * factor) or
                    child["sources"] != parent["sources"] or child["min_tier"] != parent["min_tier"]):
                raise ValueError("invalid fixed-amplitude reference pair")
    white_seeds = set()
    for family in families.values():
        if len(family) != 3 or len({c["role"] for c in family}) != 1:
            raise ValueError("invalid paired family")
        if family[0]["white_seed"] in white_seeds:
            raise ValueError("reused noise seed across independent families")
        white_seeds.add(family[0]["white_seed"])
        if any(c["sources"] != family[0]["sources"] for c in family):
            raise ValueError("unpaired source parameters")
    for tier in TIERS:
        if sum(c["bytes"] for c in select_cases(plan, tier)) >= tier * 10**9:
            raise ValueError(f"tier {tier} exceeds byte budget")


def coverage(plan, tier):
    groups = defaultdict(list)
    for c in select_cases(plan, tier):
        if c["kind"] == "main" and c["sources"]:
            groups[c["bank"], c["requested_duration"], c["noise"]].append(c)
    rows = []
    axes = {"period_class": range(3), "duty_class": range(3), "scatter_class": range(3)}
    for key, cases in sorted(groups.items()):
        for name, fields, expected in [
            ("period:duty:scatter", list(axes), set(itertools.product(range(3), repeat=3))),
            ("period:duty", ["period_class", "duty_fwhm"], set(itertools.product(range(3), DUTIES))),
            ("period:scatter", ["period_class", "scatter_ratio"], set(itertools.product(range(3), TAUS))),
            ("period:dm", ["period_class", "dm_trial"], set(itertools.product(range(3), DMS))),
            ("duty:shape", ["duty_fwhm", "shape"], set(itertools.product(DUTIES, ["single", "double", "interpulse"]))),
            ("dm:scatter", ["dm_trial", "scatter_ratio"], set(itertools.product(DMS, TAUS))),
        ]:
            seen = defaultdict(set)
            for c in cases:
                if name == "period:duty:scatter" and c["role"] != "diagnostic":
                    continue
                for source in c["sources"]:
                    seen[tuple(source[f] for f in fields)].add(c["family_id"])
            covered = expected.intersection(seen)
            rows.append(dict(tier=tier, bank=key[0], requested_duration=key[1], noise=key[2],
                             interaction=name, expected=len(expected), covered=len(covered),
                             independent_repeats_min=min((len(seen[x]) for x in expected), default=0)
                             if expected <= seen.keys() else 0,
                             missing=json.dumps(sorted(expected - seen.keys()))))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plan(directory, replace=False):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        if not replace:
            raise FileExistsError("plan directory must be new or empty")
        previous = json.loads((directory / "manifest.json").read_text())
        validate_plan(previous)
        archive = directory / "planning-history" / previous["sha256"]
        archive.mkdir(parents=True, exist_ok=True)
        for path in directory.iterdir():
            if path.is_file() and path.suffix in {".csv", ".json", ".md", ".png", ".yaml"}:
                shutil.copy2(path, archive / path.name)
    plan = make_plan()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    write_csv(directory / "manifest.csv", [{k: v for k, v in c.items() if k != "sources"}
                                          for c in plan["cases"]])
    write_csv(directory / "sources.csv", [dict(case_id=c["id"], family_id=c["family_id"],
              role=c["role"], **s) for c in plan["cases"] for s in c["sources"]])
    write_coverage(directory, plan)
    return plan


def write_coverage(directory, plan):
    coverage_rows = [r for tier in TIERS for r in coverage(plan, tier)]
    write_csv(directory / "coverage.csv", coverage_rows)
    lines = ["# Planned Pulse Suite Coverage", "", "No time-series files are generated by this command.",
             "", f"Manifest SHA-256: {plan['sha256']}", "",
             "| Tier GB | Main files | Reference files | Planned input GB |",
             "|---|---:|---:|---:|"]
    for tier in TIERS:
        cases = select_cases(plan, tier)
        main = sum(c["kind"] == "main" for c in cases)
        lines.append(f"| {tier} | {main} | {len(cases) - main} | {sum(c['bytes'] for c in cases)/1e9:.4f} |")
    lines += ["", "## Required Diagnostic Triples", "",
              "Coarse period x duty x scattering: 27 cells per bank/duration/noise.",
              "Repeats count distinct noise families, not six sources or paired red versions.",
              "Fine-value pair gaps remain explicit in coverage.csv; no full factorial claim.", "",
              "| Tier | Complete triple strata / 27 | Strata with >=2 independent repeats |",
              "|---|---:|---:|"]
    for tier in TIERS:
        values = [r for r in coverage_rows if r["tier"] == tier and r["interaction"] == "period:duty:scatter"]
        lines.append(f"| {tier} | {sum(r['covered']==27 for r in values)} | "
                     f"{sum(r['independent_repeats_min']>=2 for r in values)} |")
    full = [r for r in coverage_rows if r["tier"] == 200 and r["interaction"] == "period:duty:scatter"]
    if any(r["covered"] != 27 or r["independent_repeats_min"] < 2 for r in full):
        raise ValueError("full plan misses required coarse diagnostic triples")
    lines += ["", "## Interpretation", "",
              "The 10 GB layer is a feasibility pilot, NOT precisely calibrated low-FAR sensitivity.",
              "Statistical and hand-designed diagnostic samples must be reported separately.",
              "SNR is sampled-template white-noise reference SNR, not a guaranteed search statistic.",
              "Physical DM/scattering losses are not inferred from the L2-normalized main population.",
              "Fixed-amplitude reference pairs are generated by integer integration of the SAME fine input.",
              "All statistical intervals must resample independent families and recalibrate thresholds.",
              "No source in this suite has acceleration, jerk, or snap.", "",
              "## Deferred", "", *[f"- {x}" for x in plan["deferred"]], ""]
    (directory / "coverage.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--refresh-coverage", action="store_true")
    parser.add_argument("--replace", action="store_true", help="archive and revise metadata in an existing suite")
    args = parser.parse_args()
    if args.verify or args.refresh_coverage:
        plan = json.loads((args.output / "manifest.json").read_text())
        if plan.get("design") == "injection-extension-v1":
            from pulse_suite_extension import validate_plan as validate_extension

            if args.refresh_coverage:
                parser.error("extension coverage is written by plan-pulse-extension")
            validate_extension(plan)
        elif plan.get("design") == "oracle-stratified-v4":
            from oracle_suite import validate_plan as validate_oracle

            if args.refresh_coverage:
                parser.error("oracle coverage is written by plan-pulse-oracle")
            validate_oracle(plan)
        else:
            validate_plan(plan)
            if args.refresh_coverage:
                write_coverage(args.output, plan)
        print("manifest_verified", plan["sha256"])
    else:
        write_plan(args.output, args.replace)
