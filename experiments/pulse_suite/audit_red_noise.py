"""Assess the useful SNR coverage of the existing injection-only extension."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from pulse_suite_extension import PERIOD_EDGES, ROLES, manifest_token, validate_plan


METHODS = ("riptide", "presto")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def source_key(row):
    return row["case_id"], int(row["source_index"])


def unique_index(records, key):
    index = {}
    for row in records:
        identity = key(row)
        if identity in index:
            raise ValueError(f"duplicate audit record: {identity}")
        index[identity] = row
    return index


def join_oracles(plan, token, scores, rendered, search, budget):
    expected = {
        (case["id"], src["source_index"]): (case, src)
        for case in plan["cases"] if case["role"] == ROLES[1]
        for src in case["sources"]
    }
    oracle = unique_index(scores, source_key)
    originals = unique_index((r for r in rendered if source_key(r) in expected), source_key)
    results = unique_index((r for r in search if float(r["budget_per_observation"]) == budget),
                           lambda r: (*source_key(r), r["method"]))
    expected_results = {(*key, method) for key in expected for method in METHODS}
    if not expected or oracle.keys() != expected.keys() or originals.keys() != expected.keys():
        raise ValueError("oracle audit requires the complete blind suite and rendered metadata")
    if results.keys() != expected_results:
        raise ValueError("search results do not match the blind suite and budget")
    output = []
    for key, (case, source) in sorted(expected.items()):
        row, original = oracle[key], originals[key]
        white, available = float(row["white_snr"]), float(row["oracle_snr"])
        energy = float(row["template_energy"])
        if row["manifest_token"] != token or not (
            0 < available <= white * (1 + 2e-6)
            and math.isclose(white, source["snr"], rel_tol=2e-6)
            and math.isclose(white, float(original["expected_white_snr"]), rel_tol=2e-6)
            and energy > 0
            and math.isclose(energy, float(original["template_energy"]), rel_tol=2e-6)
        ):
            raise ValueError(f"oracle waveform does not match original injection: {key}")
        methods = {}
        for method in METHODS:
            result = results[(*key, method)]
            recovered = int(result["recovered_fundamental"])
            score = float(result["fundamental_snr"]) if result["fundamental_snr"] else None
            cut = float(result["threshold"])
            if (math.isnan(cut) or (score is not None and not math.isfinite(score))
                    or recovered != int(score is not None and score > cut)
                    or result["family_id"] != case["family_id"]
                    or result["noise"] != case["noise"]
                    or float(result["period"]) != source["period"]
                    or float(result["snr"]) != source["snr"]):
                raise ValueError(f"search result does not match injection: {key}, {method}")
            methods.update({f"{method}_hit": recovered, f"{method}_score": score,
                            f"{method}_threshold": cut})
        output.append(dict(case_id=key[0], source_index=key[1], family_id=case["family_id"],
                           bank=case["bank"], duration=case["requested_duration"],
                           noise=case["noise"], period=source["period"],
                           period_class=source["period_class"], duty_fwhm=source["duty_fwhm"],
                           scatter_ratio=source["scatter_ratio"], white_snr=white,
                           oracle_snr=available, white_snr_for_oracle_8=8 * white / available,
                           budget_per_observation=budget, **methods))
    return output


def coverage(records):
    groups = defaultdict(list)
    for row in records:
        bank, noise = row["bank"], row["noise"]
        period_class = row["period_class"]
        lo, hi = PERIOD_EDGES[bank][period_class:period_class + 2]
        scatter = row["scatter_ratio"]
        scatter_band = "<=0.01" if scatter <= 0.01 else "0.01-0.05" if scatter <= 0.05 else ">0.05"
        snr = row["oracle_snr"]
        snr_band = "<5" if snr < 5 else "5-8" if snr < 8 else "8-12" if snr < 12 else "12+"
        for group in (("all", "all"), ("noise", noise), ("bank-noise", f"{bank}:{noise}"),
                      ("period-noise", f"{lo:g}-{hi:g}s:{noise}"),
                      ("bank-noise-scatter", f"{bank}:{noise}:{scatter_band}"),
                      ("noise-oracle", f"{noise}:{snr_band}")):
            groups[group].append(row)
    for (dimension, group), items in sorted(groups.items()):
        pairs = [(r["riptide_hit"], r["presto_hit"]) for r in items]
        missed_available = [r for ab, r in zip(pairs, items)
                            if ab == (0, 0) and r["oracle_snr"] >= 8]
        yield dict(dimension=dimension, group=group, sources=len(items),
                   independent_families=len({r["family_id"] for r in items}),
                   median_oracle_snr=median(r["oracle_snr"] for r in items),
                   median_white_snr_for_oracle_8=median(r["white_snr_for_oracle_8"] for r in items),
                   oracle_lt_5=sum(r["oracle_snr"] < 5 for r in items),
                   oracle_5_to_8=sum(5 <= r["oracle_snr"] < 8 for r in items),
                   oracle_8_to_12=sum(8 <= r["oracle_snr"] < 12 for r in items),
                   oracle_ge_12=sum(r["oracle_snr"] >= 12 for r in items),
                   both=pairs.count((1, 1)), riptide_only=pairs.count((1, 0)),
                   presto_only=pairs.count((0, 1)), neither=pairs.count((0, 0)),
                   neither_with_oracle_lt_5=sum(ab == (0, 0) and r["oracle_snr"] < 5
                                               for ab, r in zip(pairs, items)),
                   neither_with_oracle_ge_8=len(missed_available),
                   neither_ge_8_with_both_scores=sum(r["riptide_score"] is not None
                                                      and r["presto_score"] is not None
                                                      for r in missed_available))


def write_csv(path, contents):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(contents[0]))
        writer.writeheader()
        writer.writerows(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("reports", type=Path, help="directory containing oracle.csv")
    parser.add_argument("--budget", type=float, choices=(0.1, 1.0), default=1.0)
    args = parser.parse_args()
    manifest = (args.suite / "manifest.json").read_bytes()
    plan = json.loads(manifest)
    validate_plan(plan)
    annotated = join_oracles(plan, manifest_token(manifest), rows(args.reports / "oracle.csv"),
                             rows(args.suite / "rendered-sources.csv"),
                             rows(args.suite / "source-results-30.csv"), args.budget)
    table = list(coverage(annotated))
    suffix = format(args.budget, "g")
    write_csv(args.reports / f"oracle-sources-budget-{suffix}.csv", annotated)
    write_csv(args.reports / f"oracle-coverage-budget-{suffix}.csv", table)
    print(f"audited_sources={len(annotated)} target_unmatched_budget={args.budget:g}")


if __name__ == "__main__":
    main()
