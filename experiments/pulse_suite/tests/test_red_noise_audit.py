import importlib
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[1]))
        yield importlib.import_module("audit_red_noise")


def fixture_data():
    case = dict(id="slow-red10", family_id="slow", role="injection-blind",
                noise="red10", bank="slow", requested_duration=1800,
                sources=[dict(source_index=0, snr=32.0, period=10.0, period_class=2,
                              duty_fwhm=0.1, scatter_ratio=0.1)])
    key = dict(case_id="slow-red10", source_index="0")
    scores = [dict(**key, manifest_token="test", white_snr="32", oracle_snr="3.2",
                   template_energy="512")]
    rendered = [dict(**key, expected_white_snr="32", template_energy="512")]
    search = [dict(**key, noise="red10", snr="32", period="10", family_id="slow",
                   method=method, recovered_fundamental="0", budget_per_observation="1.0",
                   fundamental_snr="7.5", threshold="8.0")
              for method in ("riptide", "presto")]
    return dict(cases=[case]), "test", scores, rendered, search, 1.0


def test_joins_existing_results_and_reports_physical_vs_algorithm_misses(audit):
    weak, = audit.join_oracles(*fixture_data())
    assert weak["oracle_snr"] == 3.2
    assert weak["white_snr_for_oracle_8"] == 80.0
    missed = dict(weak, oracle_snr=8.0)
    recovered = dict(weak, oracle_snr=12.0, presto_hit=1)
    group = next(r for r in audit.coverage([weak, missed, recovered]) if r["dimension"] == "all")
    assert group["neither"] == 2
    assert group["presto_only"] == 1
    assert group["oracle_lt_5"] == group["neither_with_oracle_lt_5"] == 1
    assert group["oracle_8_to_12"] == group["neither_with_oracle_ge_8"] == 1
    assert group["neither_ge_8_with_both_scores"] == 1
    assert group["independent_families"] == 1


def test_rejects_wrong_render_and_missing_method(audit):
    plan, token, scores, rendered, search, budget = fixture_data()
    with pytest.raises(ValueError, match="do not match the blind suite"):
        audit.join_oracles(plan, token, scores, rendered, search[:1], budget)
    rendered[0]["template_energy"] = "520"
    with pytest.raises(ValueError, match="does not match original injection"):
        audit.join_oracles(plan, token, scores, rendered, search, budget)


def test_rejects_recovery_flag_that_disagrees_with_the_cut(audit):
    plan, token, scores, rendered, search, budget = fixture_data()
    search[0]["threshold"] = "7.0"
    with pytest.raises(ValueError, match="search result does not match injection"):
        audit.join_oracles(plan, token, scores, rendered, search, budget)
