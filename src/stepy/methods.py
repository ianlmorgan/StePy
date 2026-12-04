"""High-level orchestration and compatibility interface for StePy.

Algorithm implementations live in focused modules:

``stepy.detection``
    Detection metrics, thresholding, and candidate-region selection.
``stepy.fitting``
    Independent regional fits and continuous global refinement.
``stepy.plotting``
    Visualization of detection and fitting results.

The :class:`FitSignal` class is the convenient stateful interface joining those
components. Its historical ``fit_signal`` name remains as a compatibility alias.
"""

import numpy as np
from lmfit import report_fit

# Re-export established function names from stepy.methods for compatibility.
from .detection import (
    DetectionResult,
    detect_steps,
    otsu_threshold,
    rolling_ttest,
)
from .fitting import (
    RegionalFitResult,
    fit_regions,
    global_objective,
    global_step_model,
    objective,
    refine_global_fit,
    regional_objective,
    step_model,
    summarize_global_fit,
    summarize_regional_fit,
)
from .utils import validate_trajectory


class FitSignal:
    """Detect and fit step changes in a single signal trajectory.

    Detection is performed during construction. Fitting has two explicit
    stages: :meth:`fit_regional` estimates each candidate independently, and
    :meth:`refine_global` uses those estimates to fit one continuous model to
    the complete trajectory.

    Parameters
    ----------
    time, trace : array_like
        One-dimensional coordinate and signal arrays of equal length.
    method : {"mean_effect", "median_effect", "ttest"}, optional
        Detection method passed to :func:`stepy.detection.detect_steps`.
        The default ``"mean_effect"`` reports changes in local noise units.
    window_length : int, optional
        Samples in each rolling comparison window.
    prominence, height : float, optional
        Retained for compatibility with the experimental API. The current
        region-selection algorithm uses ``threshold`` directly.
    threshold : float or {"otsu"}, optional
        Detection-metric threshold. Effect detectors default to ``1.0`` when
        omitted, and the t-test defaults to a fixed ``5.0``. Pass ``"otsu"``
        with any detector to use a per-trace estimate bounded below by the
        method's ``otsu_min_threshold`` evidence floor.
    min_jump : float, optional
        Minimum signed rolling location difference required in a candidate
        region.
    **kwargs
        Additional arguments passed to the selected detector.
    """

    def __init__(
        self,
        time,
        trace,
        method="mean_effect",
        window_length=100,
        prominence=3,
        height=5,
        threshold=None,
        min_jump=-np.inf,
        **kwargs,
    ) -> None:
        self.time, self.trace = validate_trajectory(time, trace)
        self.window_length = window_length
        self.height = height
        self.prominence = prominence

        detection = detect_steps(
            self.trace,
            method=method,
            window_length=window_length,
            threshold=threshold,
            min_jump=min_jump,
            **kwargs,
        )
        self.detection_result = detection

        # Compatibility attributes used by existing notebooks and callers.
        self.score = detection.score
        self.pvalue = detection.pvalue
        self.differences = detection.differences
        self.detection_metric = detection.metric
        self.changepoints = detection.changepoints

        # ``nlp`` is the historical t-test-specific name for the metric.
        self.nlp = detection.metric
        self.threshold = detection.threshold
        self.regions = detection.regions

    def fit(
        self,
        form="linear",
        min_step_size=-np.inf,
        max_step_size=np.inf,
        fixed_start=True,
        fixed_step_width=None,
        max_step_width=None,
        mode="regional",
    ):
        """Fit detected steps regionally or refine them globally.

        ``fit()`` defaults to regional fitting for compatibility. Global mode
        requires an existing regional fit and is equivalent to calling
        :meth:`refine_global`.

        Parameters
        ----------
        form : {"linear", "atan", "erf", "logistic"}, optional
            Step-transition shape.
        min_step_size, max_step_size : float, optional
            Lower and upper fitted-amplitude bounds.
        fixed_start : bool, optional
            Retained for call compatibility. Regional baselines are independent;
            global refinement uses one continuous baseline.
        fixed_step_width : float, optional
            Fixed transition width for every regional fit.
        max_step_width : float, optional
            Upper width bound for regional fits.
        mode : {"regional", "global"}, optional
            Requested fitting stage.

        Returns
        -------
        FitSignal
            This object with updated fit outputs and summary results.
        """
        if mode == "regional":
            return self.fit_regional(
                form=form,
                min_step_size=min_step_size,
                max_step_size=max_step_size,
                fixed_step_width=fixed_step_width,
                max_step_width=max_step_width,
            )
        if mode == "global":
            return self.refine_global(form=form)
        raise ValueError("mode must be 'regional' or 'global'")

    def fit_regional(
        self,
        form="linear",
        min_step_size=-np.inf,
        max_step_size=np.inf,
        fixed_step_width=None,
        max_step_width=None,
    ):
        """Fit each detected transition independently.

        The resulting :class:`~stepy.fitting.RegionalFitResult` is stored as
        ``regional_fit``. Historical convenience attributes such as
        ``regional_outputs``, ``xdata``, and ``ydata`` remain available.
        """
        regional_fit = fit_regions(
            time=self.time,
            trace=self.trace,
            metric=self.detection_metric,
            regions=self.regions,
            form=form,
            min_step_size=min_step_size,
            max_step_size=max_step_size,
            fixed_step_width=fixed_step_width,
            max_step_width=max_step_width,
        )
        self.regional_fit = regional_fit
        self.regional_outputs = regional_fit.outputs
        self.fit_regions = regional_fit.regions
        self.xdata = regional_fit.xdata
        self.ydata = regional_fit.ydata
        self.form = form
        self.nsteps = regional_fit.nsteps
        self.fit_mode = "regional"
        self.output = (
            regional_fit.outputs[0]
            if regional_fit.nsteps == 1
            else regional_fit.outputs
        )
        self.results = summarize_regional_fit(regional_fit)

        # A new regional fit invalidates any previous global refinement.
        if hasattr(self, "global_output"):
            del self.global_output
        return self

    def refine_global(self, form=None):
        """Refine regional fits with a continuous full-trajectory model.

        Parameters
        ----------
        form : str, optional
            Step-transition form. Defaults to the regional fitting form.

        Returns
        -------
        FitSignal
            This object with ``global_output`` and globally refined results.

        Raises
        ------
        RuntimeError
            If no successful regional fits are available for initialization.
        """
        regional_fit = getattr(self, "regional_fit", None)
        if regional_fit is None or regional_fit.nsteps == 0:
            raise RuntimeError("Run fit_regional() before refine_global()")
        if form is None:
            form = regional_fit.form

        output = refine_global_fit(
            self.time,
            self.trace,
            regional_fit,
            form=form,
        )
        self.form = form
        self.global_output = output
        self.output = output
        self.fit_mode = "global"
        self.results = summarize_global_fit(output, regional_fit.nsteps)
        return self

    def plot(self, *, kind="diagnostic", **kwargs):
        """Plot the trajectory and current fit.

        Parameters
        ----------
        kind : {"diagnostic", "fit"}, default="diagnostic"
            ``"diagnostic"`` includes the detection metric and candidate
            regions. ``"fit"`` produces a signal-only figure.
        **kwargs
            Plot controls forwarded to the selected helper. Common options
            include ``figsize=(width, height)``, ``xlabel``, ``ylabel``,
            ``title``, and ``y_tick_interval``.

        Matplotlib is imported only when plotting is requested, so detection
        and fitting remain usable when the optional ``plot`` extra is absent.
        """
        try:
            from .plotting import plot_fit_signal, plot_signal_fit
        except ImportError as error:
            if error.name == "matplotlib":
                raise ImportError(
                    "Plotting requires Matplotlib. Install it with "
                    "`pip install 'stepy[plot]'`."
                ) from error
            raise

        if kind == "diagnostic":
            return plot_fit_signal(self, **kwargs)
        if kind == "fit":
            return plot_signal_fit(self, **kwargs)
        raise ValueError("kind must be 'diagnostic' or 'fit'")

    def print_fit_report(self):
        """Print lmfit reports for the current regional or global result."""
        if hasattr(self, "global_output"):
            report_fit(self.global_output)
            return
        for i, output in enumerate(getattr(self, "regional_outputs", [])):
            if len(self.regional_outputs) > 1:
                print(f"Regional fit {i}")
            report_fit(output)


# Backward-compatible alias for notebooks and callers using the original name.
fit_signal = FitSignal


__all__ = [
    "DetectionResult",
    "FitSignal",
    "RegionalFitResult",
    "detect_steps",
    "fit_signal",
    "global_objective",
    "global_step_model",
    "objective",
    "otsu_threshold",
    "regional_objective",
    "rolling_ttest",
    "step_model",
]
