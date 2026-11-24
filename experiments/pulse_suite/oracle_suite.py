"""Build a 30 GB pulse suite with observable-SNR coverage before generation."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pulse_suite as suite
import pulse_suite_extension as previous_suite


DESIGN = "oracle-stratified-v4"
DRAFT = DESIGN + "-draft"
LIMIT = 30_000_000_000
SLOW_TIMES = (1800, 3600)
NOISE = {"white": 0.0, "red03": 0.3, "red1": 1.0, "red3": 3.0, "red10": 10.0}
RED = ("red03", "red1", "red3")
TARGETS = (6, 8, 10, 12)
WHITE_CAP = 64.0
SCATTER = ((0.0, .001), (.01, .05), (.1, .3))
TRACK_COUNTS = {"retained": 160, "oracle-red": 648, "white-reference": 96,
                "red10-stress": 36, "fixed-fluence": 64, "noise-only": 224}


def noise_strata():
    for bank, duration in (("fast", 900), ("middle", 1800)):
        for noise in ("white", "red10"):
            yield bank, duration, noise
    for duration, noise in itertools.product(SLOW_TIMES, NOISE):
        yield "slow", duration, noise


def observation(family, bank, seconds, noise, track, sources, *, noise_family=None,
                role="injection-blind", **fields):
    noise_family = noise_family or family
    return suite.observation(
        f"{family}-{noise}", bank, seconds, kind="main", role=role, track=track,
        family_id=family, noise_family_id=noise_family, design_id=family, repeat=0,
        min_tier=30, noise=noise, knee_hz=NOISE[noise], alpha=2.0,
        white_seed=suite.seed(DESIGN, "white", noise_family),
        red_seed=suite.seed(DESIGN, "red", noise_family),
        dm_trial=sources[0]["dm_trial"] if sources else 0.0, sources=sources,
        normalization="sampled_zero_mean_l2", parent_id="", integration_factor=1, **fields)


def make_sources(family, seconds, period_class, cells, dm_rank):
    rng = random.Random(suite.seed(DESIGN, "sources", family))
    dt = suite.BANKS["slow"]["tsamp"]
    duration = suite.smooth_samples(seconds, dt) * dt
    edges = previous_suite.PERIOD_EDGES["slow"]
    lo, hi = edges[period_class:period_class + 2]
    dm = suite.DMS[suite.DM_ORDER[dm_rank % len(suite.DMS)]]
    step, offsets = previous_suite.dm_sources(dm, rng)
    sources = []
    for i, (duty_class, scatter_class, target) in enumerate(cells):
        # Leave headroom under the white-equivalent cap for the widest long
        # pulses. Lower target rungs still sample the full 5-20 s interval.
        upper = min(hi, 16.0) if target == 12 else hi
        for _ in range(1000):
            period = lo * (upper / lo) ** rng.random()
            if previous_suite.separated([s["period"] for s in sources] + [period],
                                        duration, edges[0], edges[-1]):
                break
        else:
            raise ValueError("could not separate slow-suite injection frequencies")
        shape = ("single", "double", "interpulse")[(dm_rank + i) % 3]
        tau = rng.choice(SCATTER[scatter_class])
        sources.append(dict(
            source_index=i, design_id=f"{family}:{i}", period=period, period_class=period_class,
            duty_class=duty_class, duty_fwhm=rng.choice(previous_suite.DUTY_LEVELS[duty_class]),
            phase=rng.random(), dm_true=dm + offsets[i] * step, dm_trial=float(dm),
            dm_step=step, dm_offset=offsets[i], scatter_class=scatter_class, scatter_ratio=tau,
            scatter_seconds=tau * period, shape=shape,
            second_height=0.0 if shape == "single" else rng.choice((.3, .6, .9)),
            second_phase=.5 if shape == "interpulse" else .1 + .2 * rng.random(),
            snr=1.0, target_snr=target))
    return sources


def make_draft(previous):
    cells = list(itertools.product(range(3), range(3), TARGETS))
    cases = []
    for seconds, period_class in itertools.product(SLOW_TIMES, range(3)):
        for preferred, rank in itertools.product(range(3), range(len(cells))):
            duty, scatter, target = cells[rank]
            design = [((duty + j) % 3, (scatter + j) % 3,
                       TARGETS[(TARGETS.index(target) + j) % 4]) for j in range(3)]
            family = f"v4-slow-{seconds}-p{period_class}-red{preferred}-{rank:02d}"
            sources = make_sources(family, seconds, period_class, design, rank + preferred + period_class)
            for noise in RED[:preferred + 1]:
                cases.append(observation(family, "slow", seconds, noise, "oracle-red", sources))

        white_cells = cells + [(d, s, t) for d, s, t in itertools.product(range(3), range(2), (4, 16))]
        for rank in range(16):
            family = f"v4-slow-{seconds}-p{period_class}-white-{rank:02d}"
            sources = make_sources(family, seconds, period_class, white_cells[3*rank:3*rank+3], rank)
            cases.append(observation(family, "slow", seconds, "white", "white-reference", sources))

        for rank in range(6):
            family = f"v4-slow-{seconds}-p{period_class}-stress-{rank:02d}"
            sources = make_sources(family, seconds, period_class,
                                   [(j, 2 if j else rank % 3, (10, 20, 40)[(j + rank) % 3])
                                    for j in range(3)], rank + 3*period_class)
            cases.append(observation(family, "slow", seconds, "red10", "red10-stress", sources))

    for seconds, rank in itertools.product(SLOW_TIMES, range(8)):
        pair = f"v4-slow-{seconds}-fluence-{rank:02d}"
        base, = make_sources(pair, seconds, rank % 3, [(rank % 3, 0, 12)], rank)
        for tau in (0.0, .1 if rank % 2 == 0 else .3):
            source = dict(base, scatter_class=0 if not tau else 2, scatter_ratio=tau,
                          scatter_seconds=tau * base["period"])
            family = pair + ("-clear" if not tau else "-scatter")
            for noise in ("white", "red1"):
                cases.append(observation(family, "slow", seconds, noise, "fixed-fluence", [source],
                                         noise_family=pair, fluence_pair_id=pair))
    return with_digest(dict(version=1, design=DRAFT, band=previous["band"],
                            seed_policy=previous["seed_policy"], detection_floor=previous["detection_floor"],
                            candidate_tail=previous["candidate_tail"], cases=cases))


def with_digest(plan):
    return dict(plan, sha256=suite.digest(plan))


def csv_rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def previous_plan(directory):
    raw = (directory / "manifest.json").read_bytes()
    plan = json.loads(raw)
    previous_suite.validate_plan(plan)
    return plan, previous_suite.manifest_token(raw)


def load_scout(directory, draft, token):
    files = sorted(directory.glob("oracle*.csv"))
    expected = {(c["id"], s["source_index"]) for c in draft["cases"] for s in c["sources"]}
    found = {}
    for path in files:
        for row in csv_rows(path):
            key = row["case_id"], int(row["source_index"])
            oracle = float(row["oracle_snr"])
            energy = float(row["template_energy"])
            if (key in found or row["manifest_token"] != token or
                    not math.isclose(float(row["white_snr"]), 1, rel_tol=2e-6) or
                    not 0 < oracle <= 1 + 2e-6 or not 0 < energy < math.inf):
                raise ValueError(f"invalid oracle scout record: {key}")
            found[key] = oracle, energy
    if found.keys() != expected:
        raise ValueError("oracle scout does not cover the complete draft")
    return found


def finalize(draft, scout, previous, previous_token, checksums):
    if draft["design"] != DRAFT or draft["sha256"] != suite.digest(draft):
        raise ValueError("invalid oracle draft")
    families = defaultdict(list)
    clear_energy = {}
    for c in draft["cases"]:
        families[c["family_id"]].append(c)
        if c["track"] == "fixed-fluence" and c["noise"] == "white" and c["sources"][0]["scatter_ratio"] == 0:
            clear_energy[c["fluence_pair_id"]] = scout[c["id"], 0][1]

    def source_scale(c, s):
        unit, energy = scout[c["id"], s["source_index"]]
        target = s["target_snr"]
        if c["track"] == "fixed-fluence":
            white = target * math.sqrt(energy / clear_energy[c["fluence_pair_id"]])
        elif c["track"] == "red10-stress":
            white = float(target)
        else:
            white = target / unit
        return white, dict(source_index=s["source_index"], oracle_snr=white * unit,
                           unit_oracle_snr=unit, template_energy=energy)

    cases = []
    for variants in families.values():
        scales = {c["id"]: [source_scale(c, s) for s in c["sources"]] for c in variants}
        chosen = variants
        if variants[0]["track"] == "oracle-red":
            feasible = [c for c in variants if all(w <= WHITE_CAP for w, _ in scales[c["id"]])]
            if not feasible:
                raise ValueError(f"no informative input within the amplitude cap: {variants[0]['family_id']}")
            chosen = [max(feasible, key=lambda c: c["knee_hz"])]
        for c in chosen:
            sources = [dict(s, snr=w) for s, (w, _) in zip(c["sources"], scales[c["id"]])]
            cases.append(dict(c, sources=sources, oracle_sources=[d for _, d in scales[c["id"]]],
                              noise_fallback=c["knee_hz"] < variants[-1]["knee_hz"]
                              if c["track"] == "oracle-red" else False))

    for bank, seconds, noise in noise_strata():
        for i in range(16):
            role = "calibration" if i < 12 else "holdout"
            family = f"v4-{bank}-{seconds}-null-{noise}-{role}-{i:02d}"
            cases.append(observation(family, bank, seconds, noise, "noise-only", [], role=role))
    for c in previous["cases"]:
        if c["role"] == "injection-blind" and c["bank"] != "slow":
            cases.append(dict(c, track="retained", noise_family_id=c["family_id"],
                              origin_sha256=checksums[c["id"]]))

    # Keep all paired backgrounds together so sharding preserves independence.
    cases.sort(key=lambda c: (c["bank"], c["requested_duration"], c["noise_family_id"], c["family_id"], c["noise"]))
    plan = with_digest(dict(draft, design=DESIGN, cases=cases, previous_manifest_token=previous_token,
                            draft_sha256=draft["sha256"], input_budget_bytes=LIMIT))
    validate_plan(plan)
    old_seeds = {c[k] for c in previous["cases"] for k in ("white_seed", "red_seed")}
    if any(c[k] in old_seeds for c in cases if c["track"] != "retained" for k in ("white_seed", "red_seed")):
        raise ValueError("redesign reuses an existing background seed")
    return plan


def validate_plan(plan):
    if plan["design"] != DESIGN or plan["version"] != 1 or plan["sha256"] != suite.digest(plan):
        raise ValueError("invalid oracle suite schema or digest")
    cases = plan["cases"]
    if Counter(c["track"] for c in cases) != TRACK_COUNTS:
        raise ValueError("oracle suite track counts differ from the design")
    size = sum(c["bytes"] for c in cases)
    nulls = [c for c in cases if c["track"] == "noise-only"]
    if size >= LIMIT or len(nulls) * 5 > len(cases) or sum(c["bytes"] for c in nulls) * 5 > size:
        raise ValueError("oracle suite exceeds its input or pure-noise budget")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate oracle suite identity")
    pools = Counter((c["bank"], c["requested_duration"], c["noise"], c["role"]) for c in nulls)
    if pools != Counter({(*k, role): n for k in noise_strata()
                         for role, n in (("calibration", 12), ("holdout", 4))}):
        raise ValueError("missing independent noise-only calibration or holdout cases")

    streams, family_seeds = {}, {}
    coverage = defaultdict(set)
    strata = set(noise_strata())
    for c in cases:
        sources = c["sources"]
        if (not re.fullmatch(r"[a-z0-9-]+", c["id"]) or c["input_file"] != f"inputs/{c['id']}.f32" or
                (c["bank"], c["requested_duration"], c["noise"]) not in strata or
                c["nsamples"] != suite.smooth_samples(c["requested_duration"], c["tsamp"]) or
                c["bytes"] != 4 * c["nsamples"] or c["duration"] != c["nsamples"] * c["tsamp"] or
                any(c[k] != v for k, v in suite.BANKS[c["bank"]].items()) or
                c["parent_id"] or c["min_tier"] != 30 or
                c["knee_hz"] != NOISE[c["noise"]] or c["alpha"] != 2.0 or
                (c["track"] == "noise-only") != (not sources) or
                not previous_suite.separated([s["period"] for s in sources], c["duration"],
                                             c["period_min"], c["period_max"])):
            raise ValueError("invalid oracle suite observation")
        if sources and c["role"] != "injection-blind":
            raise ValueError("injections must not enter either noise-only split")
        if c["track"] != "retained":
            labels = c.get("oracle_sources", [])
            if len(labels) != len(sources):
                raise ValueError("source and oracle labels differ in count")
            for i, (s, label) in enumerate(zip(sources, labels)):
                unit, energy = label["unit_oracle_snr"], label["template_energy"]
                if (s["source_index"] != i or label["source_index"] != i or
                        not 0 < unit <= 1 + 2e-6 or not 0 < energy < math.inf or
                        not 0 < s["snr"] < math.inf or
                        not math.isclose(s["snr"] * unit, label["oracle_snr"], rel_tol=2e-6)):
                    raise ValueError("invalid sampled waveform label")
        for field in ("white_seed", "red_seed"):
            label = c["noise_family_id"], field, c["role"]
            if (streams.setdefault(c[field], label) != label or
                    family_seeds.setdefault(label, c[field]) != c[field]):
                raise ValueError("background seed leaks across families or changes within a family")
        if c["track"] == "oracle-red":
            if c["noise"] not in RED or len(sources) != 3:
                raise ValueError("invalid number of sources or noise for an oracle case")
            for s, truth in zip(sources, c["oracle_sources"]):
                if (not 0 < s["snr"] <= WHITE_CAP or s["target_snr"] not in TARGETS or
                        not math.isclose(s["target_snr"], truth["oracle_snr"], rel_tol=2e-6)):
                    raise ValueError("oracle target is not covered within the brightness cap")
                key = (c["requested_duration"], s["period_class"], s["duty_class"],
                       s["scatter_class"], s["target_snr"])
                coverage[key].add(c["family_id"])
    required = set(itertools.product(SLOW_TIMES, range(3), range(3), range(3), TARGETS))
    if coverage.keys() != required or any(len(families) != 9 for families in coverage.values()):
        raise ValueError("oracle suite misses independent period/duty/scattering/SNR coverage")
    return coverage


def write_new_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_plan(directory, plan):
    coverage = validate_plan(plan)
    write_new_json(directory / "manifest.json", plan)
    print(f"manifest={plan['sha256']} planned_files={len(plan['cases'])} "
          f"planned_bytes={sum(c['bytes'] for c in plan['cases'])} "
          f"parameter_cells={len(coverage)}", flush=True)


def make_draft_file(directory, previous_directory):
    previous, _ = previous_plan(previous_directory)
    draft = make_draft(previous)
    directory.mkdir(parents=True)
    draft_directory = directory / "draft"
    draft_directory.mkdir()
    write_new_json(draft_directory / "manifest.json", draft)
    print(f"draft_cases={len(draft['cases'])} "
          f"source_estimates={sum(len(c['sources']) for c in draft['cases'])}", flush=True)


def make_plan_file(directory, previous_directory):
    previous, previous_token = previous_plan(previous_directory)
    raw = (directory / "draft" / "manifest.json").read_bytes()
    draft = json.loads(raw)
    scout = load_scout(directory / "draft", draft, previous_suite.manifest_token(raw))
    checksums = {r["case_id"]: r["sha256"] for r in csv_rows(previous_directory / "checksums.csv")}
    write_plan(directory, finalize(draft, scout, previous, previous_token, checksums))


def load_plan(directory):
    raw = (directory / "manifest.json").read_bytes()
    plan = json.loads(raw)
    validate_plan(plan)
    return plan, previous_suite.manifest_token(raw)


def stage_retained(directory, previous_directory):
    from summarize_pulse_suite import read_yaml, sha256

    plan, token = load_plan(directory)
    _, previous_token = previous_plan(previous_directory)
    if plan["previous_manifest_token"] != previous_token:
        raise ValueError("the source manifest has changed")
    inputs, generated = directory / "inputs", directory / "generated"
    inputs.mkdir(exist_ok=True)
    generated.mkdir(exist_ok=True)
    for case in plan["cases"]:
        if case["track"] != "retained":
            continue
        case_id = case["id"]
        metadata_file = generated / f"{case_id}.yaml"
        old = read_yaml(previous_directory / "generated" / metadata_file.name)
        if old["case_id"] != case_id or old["manifest_token"] != previous_token:
            raise ValueError(f"wrong retained input provenance: {case_id}")
        metadata = dict(old, manifest_token=token)
        path = directory / case["input_file"]
        if not path.exists():
            temp = path.with_suffix(".copying")
            shutil.copyfile(previous_directory / case["input_file"], temp)
            temp.rename(path)
        if path.stat().st_size != case["bytes"] or sha256(path) != case["origin_sha256"]:
            raise ValueError(f"copied input differs from the verified original: {case_id}")
        if not metadata_file.exists():
            write_new_json(metadata_file, metadata)
        elif read_yaml(metadata_file) != metadata:
            raise ValueError(f"copied input has mismatched metadata: {case_id}")
    print(f"retained_files={TRACK_COUNTS['retained']}", flush=True)


def check_completion(directory, command, cases, token, shards):
    from summarize_pulse_extension import check_status

    if shards == 1:
        status = check_status(directory / f"{command}-30.yaml", len(cases), token)
        return [status["seconds"]]
    families = {}
    counts = Counter(families.setdefault(c["noise_family_id"], len(families)) % shards for c in cases)
    times = []
    for i in range(shards):
        name = f"{command}-30-shard-{i}-of-{shards}.yaml"
        status = check_status(directory / name, counts[i], token)
        if (status["shard_index"], status["shard_count"]) != (i, shards):
            raise ValueError(f"incorrect shard marker: {name}")
        times.append(status["seconds"])
    return times


def verify_inputs(directory, shards):
    import numpy as np
    from summarize_pulse_suite import read_yaml

    plan, token = load_plan(directory)
    cases = plan["cases"]
    times = check_completion(directory, "generate", cases, token, shards)
    if set((directory / "inputs").glob("*.f32")) != {directory / c["input_file"] for c in cases}:
        raise ValueError("materialized input paths do not match the manifest")
    checksums, amplitude_by_pair = {}, {}
    for case in cases:
        case_id = case["id"]
        path = directory / case["input_file"]
        item = read_yaml(directory / "generated" / f"{case_id}.yaml")
        if (path.stat().st_size != case["bytes"] or item["case_id"] != case_id or
                item["manifest_token"] != token or len(item["source_stats"]) != len(case["sources"])):
            raise ValueError(f"input length or provenance mismatch: {case_id}")
        is_retained = case["track"] == "retained"
        for i, (s, r) in enumerate(zip(case["sources"], item["source_stats"])):
            energy, amplitude = r["template_energy"], r["amplitude"]
            if (s["source_index"] != r["source_index"] or not 0 < energy < math.inf or
                    not 0 < amplitude < math.inf or
                    not math.isclose(r["expected_white_snr"], s["snr"], rel_tol=1e-12) or
                    not math.isclose(amplitude * math.sqrt(energy), s["snr"], rel_tol=1e-12)):
                raise ValueError(f"rendered signal normalization mismatch: {case_id}")
            if not is_retained:
                label = case["oracle_sources"][i]
                # The scout and generator must render the same sampled waveform.
                oracle_snr = amplitude * math.sqrt(label["template_energy"]) * label["unit_oracle_snr"]
                if (not math.isclose(energy, label["template_energy"], rel_tol=2e-6) or
                        not math.isclose(oracle_snr, label["oracle_snr"], rel_tol=2e-6)):
                    raise ValueError(f"rendered waveform differs from the oracle scout: {case_id}")
            if "fluence_pair_id" in case and not math.isclose(
                    amplitude, amplitude_by_pair.setdefault(case["fluence_pair_id"], amplitude), rel_tol=2e-6):
                raise ValueError(f"fixed-fluence pair used different amplitudes: {case_id}")
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                sha.update(block)
                if not np.isfinite(np.frombuffer(block, dtype="<f4")).all():
                    raise ValueError(f"nonfinite samples: {case_id}")
        if is_retained and sha.hexdigest() != case["origin_sha256"]:
            raise ValueError(f"retained input was altered: {case_id}")
        checksums[case_id] = sha.hexdigest()
        if len(checksums) % 100 == 0:
            print(f"verified={len(checksums)}/{len(cases)}", flush=True)
    size = sum(c["bytes"] for c in cases)
    path = directory / "verified-inputs.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(dict(manifest_token=token, input_bytes=size, generation_seconds=times,
                       sha256_by_case=checksums), stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)
    print(f"verified_files={len(cases)} input_bytes={size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("draft", "plan", "stage"):
        phase = commands.add_parser(command)
        phase.add_argument("output", type=Path)
        phase.add_argument("previous", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("output", type=Path)
    verify.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.command == "draft":
        make_draft_file(args.output, args.previous)
    elif args.command == "plan":
        make_plan_file(args.output, args.previous)
    elif args.command == "stage":
        stage_retained(args.output, args.previous)
    elif args.command == "verify":
        if args.shards < 1:
            parser.error("--shards must be positive")
        verify_inputs(args.output, args.shards)


if __name__ == "__main__":
    main()
