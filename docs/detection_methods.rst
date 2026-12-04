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
     - Sensitive detector; start with the fixed threshold of 5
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

The default is the fixed threshold :math:`-\log_{10}(p)=5`. Leaving
``threshold`` omitted or setting it to ``None`` selects this default and
provides predictable behavior across traces:

.. code-block:: python

   fixed_analysis = FitSignal(
       time,
       trace,
       method="ttest",
       window_length=100,
   )

Fixed versus guarded Otsu
-------------------------

All three detectors use a fixed threshold by default. Pass
``threshold="otsu"`` with any detector to estimate a threshold separately for
each trace. StePy applies the conservative rule

.. math::

   \text{applied threshold} =
   \max(\text{raw Otsu threshold}, \text{evidence floor}).

The default evidence floor is the method's fixed starting threshold: 1.0 for
``mean_effect`` and ``median_effect``, and 5.0 for ``ttest``. It can be changed
with ``otsu_min_threshold``. Because guarded Otsu never lowers this floor, it
can preserve or remove fixed-threshold detections; it cannot recover an event
missed at the fixed default.

.. code-block:: python

   adaptive_mean = FitSignal(
       time,
       trace,
       method="mean_effect",
       window_length=100,
       threshold="otsu",
   )

   adaptive_ttest = FitSignal(
       time,
       trace,
       method="ttest",
       window_length=100,
       threshold="otsu",
   )

The current Gaussian-noise benchmarks found no change for ``mean_effect`` and
almost no change for ``median_effect`` in the main 100-sample-window scenario
set. In one short-window outlier case, guarded median-effect Otsu preserved
recall while removing 0.133 unmatched regions per trace. For ``ttest``, it
removed 0.095 unmatched regions per outlier-contaminated trace but reduced
gradual-step recall by 4.2--4.8 percentage points and close-pair recall by 14.0
points. The benefit was therefore selective rather than general.

These results may change with correlated, drifting, heteroscedastic, or
heavy-tailed experimental noise; see :doc:`benchmarks` for the tested
conditions, window stress cases, and confidence intervals.

Raw Otsu is an adaptive separation rule, not a calibrated significance level.
It can force even a noise-only metric into two artificial classes. Unguarded
behavior remains available with both ``threshold="otsu"`` and
``otsu_min_threshold=None``, but is not recommended as a general starting
point.

Practical takeaways
~~~~~~~~~~~~~~~~~~~

* Start with the fixed threshold, particularly when comparing multiple
  trajectories or looking for gradual and nearby events.
* Try guarded Otsu with any detector when a trace produces suspicious regions
  around spikes or unusually strong contamination and avoiding false
  candidates is the main priority.
* Compare both policies on representative experimental traces before adopting
  Otsu for a dataset; the benchmark benefit was limited to specific cases.
* Do not use unguarded Otsu as a general no-event detector.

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

Candidate-region splitting
--------------------------

After a broad candidate region passes its detector-specific qualification
threshold, StePy splits it at sufficiently prominent valleys in the detection
metric. This segmentation step is enabled by default for every detector and is
separate from how the metric itself is calculated.

By default, the required valley prominence equals the detector threshold. Use
``valley_prominence`` to change it or ``split_regions=False`` to retain broad
merged regions. A merged region still indicates that the detector found the
signal-change interval, but regional fitting will initially treat that region
as one transition.

The focused simulation benchmark found large improvements in close-step
resolution without extra regions for mean/SD, median/MAD, or guarded Otsu in
the tested conditions. Fixed-threshold t-tests did over-split some traces with
large measurement spikes, so disabling splitting remains useful for strongly
contaminated data.

See :doc:`benchmarks` for the current simulation-based comparison.
