"""Model and residual functions used to fit detected signal changes.

The functions in this module define lmfit-compatible step models and residuals.
High-level fitting orchestration remains in :mod:`stepy.methods` for now.
"""

import numpy as np
from lmfit.lineshapes import step


def objective(params, xdata, ydata, form="linear"):
    """Calculate the combined residual for multiple step-transition regions.

    Parameters
    ----------
    params : lmfit.Parameters
        Fit parameters. Each region uses ``s{i}_c``, ``s{i}_amplitude``,
        ``s{i}_center``, and ``s{i}_sigma`` parameter names.
    xdata, ydata : sequence of array_like
        Coordinates and observed values for each fitted region.
    form : {"linear", "atan", "erf", "logistic"}, optional
        Step profile passed to :func:`lmfit.lineshapes.step`.

    Returns
    -------
    numpy.ndarray
        Residuals for all regions concatenated into one array for lmfit.
    """
    ndata = len(xdata)
    resids = []
    for i in range(ndata):
        c = params[f"s{i}_c"]
        amplitude = params[f"s{i}_amplitude"]
        center = params[f"s{i}_center"]
        sigma = params[f"s{i}_sigma"]
        resids.append(
            ydata[i]
            - c
            - step(
                xdata[i],
                amplitude=amplitude,
                center=center,
                sigma=sigma,
                form=form,
            )
        )
    return np.concatenate(resids)


def objective2(params, xdata, ydata):
    """Calculate residuals for steps parameterized by bounds and plateaus.

    Parameters
    ----------
    params : lmfit.Parameters
        Fit parameters. Each region uses ``s{i}_bottom``, ``s{i}_top``,
        ``s{i}_begin``, and ``s{i}_end`` parameter names.
    xdata, ydata : sequence of array_like
        Coordinates and observed values for each fitted region.

    Returns
    -------
    numpy.ndarray
        Residuals for all regions concatenated into one array for lmfit.

    Notes
    -----
    The current ``fit_signal2.fit`` implementation constructs differently
    named plateau parameters. This function preserves the existing behavior;
    that mismatch should be resolved as a separate behavioral change.
    """
    ndata = len(xdata)
    resids = []
    for i in range(ndata):
        bottom = params[f"s{i}_bottom"]
        top = params[f"s{i}_top"]
        amplitude = top - bottom
        begin = params[f"s{i}_begin"]
        end = params[f"s{i}_end"]
        sigma = end - begin
        center = begin + sigma / 2
        resids.append(
            ydata[i]
            - bottom
            - step(
                xdata[i],
                amplitude=amplitude,
                center=center,
                sigma=sigma,
            )
        )
    return np.concatenate(resids)


def custom_step_func(x, beginning, end, amplitude, c):
    """Evaluate a linear lmfit step from explicit beginning and end values.

    Parameters
    ----------
    x : array_like
        Coordinates at which to evaluate the step.
    beginning, end : float
        Bounds used to derive the step center and width.
    amplitude : float
        Difference between the lower and upper signal levels.
    c : float
        Constant baseline added to the step.

    Returns
    -------
    numpy.ndarray
        Evaluated step values.
    """
    # Calculate center and sigma from beginning and end
    center = (beginning + end) / 2
    sigma = (end - beginning) / 4  # Adjust factor as needed
    # Use lmfit's internal step function
    return step(
        x, amplitude=amplitude, center=center, sigma=sigma, form="linear"
    ) + c
