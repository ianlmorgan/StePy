"""Regional and global fitting for detected step transitions.

Regional fitting estimates each candidate transition independently. Global
refinement then uses those estimates to initialize a continuous additive-step
model of the complete trajectory.
"""

from dataclasses import dataclass

import numpy as np
from lmfit import Parameters, minimize
from lmfit.lineshapes import step

from .utils import finite_pairs


@dataclass
class RegionalFitResult:
    """Collection of independently fitted transition regions.

    Attributes
    ----------
    outputs : list
        One lmfit minimizer result for each usable region.
    regions : numpy.ndarray
        Original half-open index ranges associated with the outputs.
    xdata, ydata : list of numpy.ndarray
        Finite coordinate and signal samples fitted in each region.
    form : str
        lmfit step form shared by the regional models.
    """

    outputs: list
    regions: np.ndarray
    xdata: list
    ydata: list
    form: str

    @property
    def nsteps(self):
        """Number of successfully initialized regional fits."""
        return len(self.outputs)


def step_model(x, baseline, amplitude, center, sigma, form="linear"):
    """Evaluate one step transition on top of a constant baseline."""
    return baseline + step(
        x,
        amplitude=amplitude,
        center=center,
        sigma=sigma,
        form=form,
    )


def regional_objective(params, xdata, ydata, form="linear"):
    """Return residuals for one independently fitted transition region.

    ``params`` must contain ``baseline``, ``amplitude``, ``center``, and
    ``sigma``. Keeping unprefixed names makes every regional result easy to
    inspect without knowing its position in the original trajectory.
    """
    model = step_model(
        xdata,
        baseline=params["baseline"].value,
        amplitude=params["amplitude"].value,
        center=params["center"].value,
        sigma=params["sigma"].value,
        form=form,
    )
    return np.asarray(ydata) - model


def fit_regions(
    time,
    trace,
    metric,
    regions,
    form="linear",
    min_step_size=-np.inf,
    max_step_size=np.inf,
    fixed_step_width=None,
    max_step_width=None,
):
    """Fit each detected transition independently.

    Parameters
    ----------
    time, trace, metric : array_like
        Full trajectory coordinates, values, and detection metric.
    regions : array_like, shape (n_regions, 2)
        Candidate half-open index ranges.
    form : {"linear", "atan", "erf", "logistic"}, optional
        lmfit step-transition form.
    min_step_size, max_step_size : float, optional
        Lower and upper amplitude bounds.
    fixed_step_width : float, optional
        Fixed width for every transition.
    max_step_width : float, optional
        Upper bound for fitted widths.

    Returns
    -------
    RegionalFitResult
        lmfit outputs and the exact finite data fitted in each usable region.
    """
    _validate_fit_bounds(
        min_step_size,
        max_step_size,
        fixed_step_width,
        max_step_width,
    )
    time = np.asarray(time)
    trace = np.asarray(trace)
    metric = np.asarray(metric)

    outputs = []
    fitted_regions = []
    xdata = []
    ydata = []

    for region in np.asarray(regions, dtype=int).reshape(-1, 2):
        region_slice = slice(*region)
        region_time, region_trace, finite = finite_pairs(
            time[region_slice], trace[region_slice]
        )
        region_metric = metric[region_slice][finite]
        if region_time.size < 4:
            continue

        xmin = region_time.min()
        xmax = region_time.max()
        duration = xmax - xmin
        if duration <= 0:
            continue

        peak = _initial_peak_index(region_metric, region_time.size)
        split = int(np.clip(peak, 1, region_time.size - 1))
        baseline_guess = np.nanmedian(region_trace[:split])
        final_guess = np.nanmedian(region_trace[split:])
        amplitude_guess = float(final_guess - baseline_guess)
        amplitude_guess = float(
            np.clip(amplitude_guess, min_step_size, max_step_size)
        )

        params = _regional_parameters(
            baseline_guess=baseline_guess,
            amplitude_guess=amplitude_guess,
            center_guess=region_time[peak],
            xmin=xmin,
            xmax=xmax,
            duration=duration,
            min_step_size=min_step_size,
            max_step_size=max_step_size,
            fixed_step_width=fixed_step_width,
            max_step_width=max_step_width,
        )
        output = minimize(
            regional_objective,
            params,
            args=(region_time, region_trace, form),
        )
        outputs.append(output)
        fitted_regions.append(region)
        xdata.append(region_time)
        ydata.append(region_trace)

    return RegionalFitResult(
        outputs=outputs,
        regions=np.asarray(fitted_regions, dtype=int).reshape(-1, 2),
        xdata=xdata,
        ydata=ydata,
        form=form,
    )


def _regional_parameters(
    baseline_guess,
    amplitude_guess,
    center_guess,
    xmin,
    xmax,
    duration,
    min_step_size,
    max_step_size,
    fixed_step_width,
    max_step_width,
):
    """Construct documented lmfit parameters for one transition."""
    params = Parameters()
    params.add("baseline", value=baseline_guess)
    params.add(
        "amplitude",
        value=amplitude_guess,
        min=min_step_size,
        max=max_step_size,
    )
    params.add("center", value=center_guess, min=xmin, max=xmax)

    if fixed_step_width is not None:
        params.add("sigma", value=fixed_step_width, vary=False)
    else:
        width_max = duration if max_step_width is None else max_step_width
        width_guess = min(duration / 2, width_max)
        params.add("sigma", value=width_guess, min=0, max=width_max)
    return params


def _initial_peak_index(metric, region_size):
    """Choose a finite detection maximum or the center of the region."""
    if np.isfinite(metric).any():
        return int(np.nanargmax(metric))
    return region_size // 2


def _validate_fit_bounds(
    min_step_size,
    max_step_size,
    fixed_step_width,
    max_step_width,
):
    """Validate amplitude and transition-width constraints."""
    if min_step_size >= max_step_size:
        raise ValueError("min_step_size must be less than max_step_size")
    if fixed_step_width is not None and fixed_step_width < 0:
        raise ValueError("fixed_step_width must be non-negative")
    if max_step_width is not None and max_step_width <= 0:
        raise ValueError("max_step_width must be positive")


def global_step_model(x, params, nsteps, form="linear"):
    """Evaluate a continuous trajectory containing additive step changes.

    The parameter collection contains one ``baseline`` plus amplitude, center,
    and sigma values prefixed with ``s{i}_`` for every transition.
    """
    x = np.asarray(x)
    model = np.full(x.shape, params["baseline"].value, dtype=float)
    for i in range(nsteps):
        model += step(
            x,
            amplitude=params[f"s{i}_amplitude"].value,
            center=params[f"s{i}_center"].value,
            sigma=params[f"s{i}_sigma"].value,
            form=form,
        )
    return model


def global_objective(params, xdata, ydata, nsteps, form="linear"):
    """Return full-trajectory residuals for global step refinement."""
    return np.asarray(ydata) - global_step_model(
        xdata,
        params=params,
        nsteps=nsteps,
        form=form,
    )


def refine_global_fit(time, trace, regional_fit, form=None):
    """Refine regional estimates with one continuous full-trace model.

    Parameters
    ----------
    time, trace : array_like
        Full trajectory coordinates and values.
    regional_fit : RegionalFitResult
        Independent fits used for initial values and parameter bounds.
    form : str, optional
        Step-transition form. Defaults to the regional form.

    Returns
    -------
    lmfit.minimizer.MinimizerResult
        Result of fitting the continuous additive-step model.

    Raises
    ------
    ValueError
        If no regional fits are available.
    """
    if regional_fit.nsteps == 0:
        raise ValueError("global refinement requires at least one regional fit")
    if form is None:
        form = regional_fit.form

    fit_time, fit_trace, _ = finite_pairs(time, trace)
    params = Parameters()
    first = regional_fit.outputs[0].params
    params.add("baseline", value=first["baseline"].value)

    for i, output in enumerate(regional_fit.outputs):
        local = output.params
        _copy_parameter(params, f"s{i}_amplitude", local["amplitude"])
        _copy_parameter(params, f"s{i}_center", local["center"])
        _copy_parameter(params, f"s{i}_sigma", local["sigma"])

    return minimize(
        global_objective,
        params,
        args=(fit_time, fit_trace, regional_fit.nsteps, form),
    )


def _copy_parameter(params, name, source):
    """Copy a regional parameter value, bounds, and vary flag."""
    params.add(
        name,
        value=source.value,
        min=source.min,
        max=source.max,
        vary=source.vary,
    )


def summarize_regional_fit(regional_fit):
    """Return uniform result arrays for independent regional fits."""
    amplitudes = np.array(
        [output.params["amplitude"].value for output in regional_fit.outputs]
    )
    centers = np.array(
        [output.params["center"].value for output in regional_fit.outputs]
    )
    widths = np.array(
        [output.params["sigma"].value for output in regional_fit.outputs]
    )
    return _summary_dict(amplitudes, centers, widths)


def summarize_global_fit(output, nsteps):
    """Return uniform result arrays for a globally refined fit."""
    params = output.params
    amplitudes = np.array(
        [params[f"s{i}_amplitude"].value for i in range(nsteps)]
    )
    centers = np.array([params[f"s{i}_center"].value for i in range(nsteps)])
    widths = np.array([params[f"s{i}_sigma"].value for i in range(nsteps)])
    return _summary_dict(amplitudes, centers, widths)


def _summary_dict(amplitudes, centers, widths):
    """Build the stable public results dictionary."""
    if centers.size == 0:
        dwell_times = np.array([])
    else:
        dwell_times = np.append(np.diff(centers), np.nan)
    return {
        "dwell_times": dwell_times,
        "step_sizes": amplitudes,
        "step_starts": centers,
        "step_widths": widths,
    }


def objective(params, xdata, ydata, form="linear"):
    """Compatibility wrapper for :func:`regional_objective`."""
    return regional_objective(params, xdata, ydata, form=form)
