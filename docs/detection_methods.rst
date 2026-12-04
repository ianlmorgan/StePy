Detection methods
=================

StePy compares adjacent rolling windows to identify candidate state changes.
The default window length is expressed in samples, so it should be chosen in
the context of the sampling interval, expected dwell time, and transition
duration.

Method overview
---------------

.. list-table::
   :header-rows: 1
   :widths: 18 23 26 33

   * - Method
     - Detection metric
     - Best starting use
     - Main tradeoff
   * - ``mean_effect``
     - Mean difference divided by pooled local standard deviation
     - General default; start with ``threshold=1.0``
     - Sensitive to strong outliers or heavy-tailed noise
   * - ``median_effect``
     - Median difference divided by pooled, normally scaled MAD
     - Robust alternative for contaminated trajectories
     - Slower and not clearly better for ordinary Gaussian noise
   * - ``ttest``
     - :math:`-\log_{10}(p)` from adjacent-window t-tests
     - Sensitive detector with fixed or automatic Otsu thresholding
     - Fixed-threshold results can change substantially with the threshold

Mean effect
-----------

``mean_effect`` is the package default. Its score is a signed Cohen's d for
equal-sized adjacent windows. The absolute score is used for detection, so
positive and negative transitions are treated symmetrically. A threshold of
one represents a mean shift of approximately one pooled local noise standard
deviation.

.. code-block:: python

   analysis = FitSignal(
       time,
       trace,
       method="mean_effect",
       window_length=100,
       threshold=1.0,
   )

Median effect
-------------

``median_effect`` replaces the window means and standard deviations with
medians and normally scaled median absolute deviations. It is an effect score,
not a formal hypothesis test. Use it when isolated spikes or heavy-tailed
noise make the local mean and standard deviation unreliable.

.. code-block:: python

   robust_analysis = FitSignal(
       time,
       trace,
       method="median_effect",
       window_length=100,
       threshold=1.0,
       noise_floor=0.1,
   )

The ``noise_floor`` prevents very small local scale estimates from producing
artificially large standardized scores. It is specified in the same units as
the measured signal.

Rolling t-test
--------------

``ttest`` converts each rolling two-sample p-value to
:math:`-\log_{10}(p)`. Higher thresholds are therefore more stringent. For
example, thresholds of 3 and 5 correspond to p-values of :math:`10^{-3}` and
:math:`10^{-5}` before accounting for rolling-window dependence or repeated
comparisons.

When ``threshold`` is omitted, StePy applies Otsu thresholding to the metric of
that trace:

.. code-block:: python

   adaptive_analysis = FitSignal(
       time,
       trace,
       method="ttest",
       window_length=100,
       threshold=None,
   )

Otsu is an adaptive separation rule, not a calibrated significance level. The
current benchmark shows a useful sensitivity/specificity balance when events
are present, but also shows false detections in some noise-only traces.

Thresholds and smoothing
------------------------

For every detector, increasing the threshold makes detection more stringent.
The numeric scales are comparable only within their detector family: effect
thresholds and :math:`-\log_{10}(p)` thresholds have different meanings.

Detection metrics are not smoothed by default. Optional Gaussian smoothing is
specified in samples with ``smooth_sigma``. Smoothing can suppress narrow
metric fluctuations, but it can also reduce temporal resolution and merge
nearby events. It should be treated as an explicit preprocessing choice rather
than an automatic improvement.

See :doc:`benchmarks` for the current simulation-based comparison.
