"""Tests for the stateful compatibility interface."""

import numpy as np
import pytest

from stepy import FitSignal, fit_signal


def _analysis_without_detected_regions():
    """Construct a small analysis whose explicit threshold rejects all steps."""
    generator = np.random.default_rng(8)
    time = np.arange(60.0)
    trace = generator.normal(0.0, 1.0, time.size)
    return FitSignal(time, trace, window_length=10, threshold=np.inf)


def test_historical_class_name_is_a_compatibility_alias():
    assert fit_signal is FitSignal


def test_fit_signal_exposes_detection_results():
    analysis = _analysis_without_detected_regions()

    assert analysis.score.shape == analysis.trace.shape
    assert analysis.pvalue is None
    assert analysis.detection_metric.shape == analysis.trace.shape
    assert analysis.nlp.shape == analysis.trace.shape
    assert analysis.regions.shape == (0, 2)
    assert analysis.changepoints.shape == (0,)
    assert analysis.detection_result.method == "mean_effect"


def test_global_refinement_requires_a_regional_fit():
    analysis = _analysis_without_detected_regions()

    with pytest.raises(RuntimeError, match="fit_regional"):
        analysis.refine_global()


def test_fit_rejects_an_unknown_mode():
    analysis = _analysis_without_detected_regions()

    with pytest.raises(ValueError, match="regional.*global"):
        analysis.fit(mode="unknown")
