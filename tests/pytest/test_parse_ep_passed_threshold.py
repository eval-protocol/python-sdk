import pytest

from eval_protocol.models import EvaluationThreshold
from eval_protocol.pytest.evaluation_test_utils import parse_ep_passed_threshold
from eval_protocol.pytest.plugin import _build_passed_threshold_env


def test_env_float_overrides_default(monkeypatch):
    monkeypatch.setenv("EP_PASSED_THRESHOLD", _build_passed_threshold_env(0.8, None))

    assert parse_ep_passed_threshold(0.5) == EvaluationThreshold(success=0.8)


def test_env_with_standard_error_is_parsed(monkeypatch):
    # What the plugin writes for: pytest --ep-success-threshold 0.7 --ep-se-threshold 0.05
    monkeypatch.setenv("EP_PASSED_THRESHOLD", _build_passed_threshold_env(0.7, 0.05))

    assert parse_ep_passed_threshold(None) == EvaluationThreshold(success=0.7, standard_error=0.05)


def test_env_with_only_standard_error_is_parsed(monkeypatch):
    # What the plugin writes for: pytest --ep-se-threshold 0.05
    monkeypatch.setenv("EP_PASSED_THRESHOLD", _build_passed_threshold_env(None, 0.05))

    assert parse_ep_passed_threshold(0.9) == EvaluationThreshold(success=0.0, standard_error=0.05)


@pytest.mark.parametrize("raw", ["not-a-number", "[0.5, 0.1]"])
def test_env_unparseable_raises(monkeypatch, raw):
    monkeypatch.setenv("EP_PASSED_THRESHOLD", raw)

    with pytest.raises(ValueError, match="can't be parsed"):
        parse_ep_passed_threshold(None)


def test_no_env_uses_default(monkeypatch):
    monkeypatch.delenv("EP_PASSED_THRESHOLD", raising=False)

    assert parse_ep_passed_threshold({"success": 0.6, "standard_error": 0.02}) == EvaluationThreshold(
        success=0.6, standard_error=0.02
    )
    assert parse_ep_passed_threshold(None) is None
