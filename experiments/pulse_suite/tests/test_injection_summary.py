import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).parents[1] / "summarize_injections.py"
spec = importlib.util.spec_from_file_location("summarize_injections", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_transition_reports_censoring_and_nonmonotonicity():
    assert module.transition([(1, False), (2, True), (4, True)]) == ("bracketed", 1, 2)
    assert module.transition([(1, True), (2, True)]) == ("below_range", 0, 1)
    assert module.transition([(1, False), (2, False)])[0] == "above_range"
    assert module.transition([(1, True), (2, False)])[0] == "nonmonotonic"


def test_paired_results_must_share_input_and_methods():
    a = dict(case_id="0", repeat="0", level="1", method="riptide", amplitude="0.1",
             seed="123", recovered="0")
    b = dict(a, method="presto", recovered="1")
    counts, _ = module.paired_counts([a, b])
    assert counts["presto_only"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        module.paired_counts([a])
    with pytest.raises(ValueError, match="unpaired"):
        module.paired_counts([a, dict(b, seed="124")])
    with pytest.raises(ValueError, match="duplicate"):
        module.paired_counts([a, a, b])


def test_wilson_interval_retains_finite_sample_uncertainty():
    low, high = module.wilson(0, 32)
    assert abs(low) < 1e-12
    assert 0.10 < high < 0.11
    low, high = module.wilson(16, 32)
    assert low < 0.5 < high
