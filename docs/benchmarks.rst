Detector benchmarks
===================

The benchmark is a reproducible comparison of detector behavior under a small
set of controlled simulations. It is intended to expose tradeoffs and guide
starting settings; it is not a claim that one detector is optimal for every
experiment.

Simulation scenarios
--------------------

.. figure:: _static/benchmarks/simulation_examples.png
   :width: 100%
   :alt: Ten simulated trajectories covering noise-only, abrupt, gradual, close, low signal-to-noise, and outlier-contaminated cases.

   One seeded example from each benchmark scenario. The noise-free trajectory
   is shown with the noisy simulated measurement.

The benchmark covers Gaussian noise without events, single and multiple
abrupt steps, gradual transitions, positive-only and mixed-direction steps,
closely spaced steps, a step equal to one noise standard deviation, and sparse
large outliers.

Benchmark design
----------------

The current results use:

* 400 independently seeded traces per scenario;
* 10 seconds per trace with a 0.01-second sampling interval;
* adjacent windows of 100 samples;
* event matching within 0.5 seconds of the known transition time; and
* 1,000 trace-level bootstrap resamples for 95% confidence intervals.

Traces are generated and evaluated one at a time to bound memory use. Recall
measures the fraction of simulated transitions matched by a detection. False
positives per trace count unmatched detections. A noise-only trace has no
defined recall, which is why its recall cells are blank in the figures.

Effect thresholds
-----------------

.. figure:: _static/benchmarks/effect_threshold_sweeps.png
   :width: 100%
   :alt: Recall and false-positive heatmaps for increasing mean effect and median effect thresholds.

   Mean/SD and median/MAD effect thresholds increase from left to right. Cell
   values are point estimates; confidence intervals are retained in the
   benchmark CSV.

At an effect threshold of 1.0, both methods detect the ordinary abrupt steps
reliably and produce no false detections in the Gaussian noise-only scenario.
Median/MAD modestly improves low-signal recall (54.8% versus 46.8%) but does
not resolve the closely spaced pair: both effect detectors recover 50% of
those events. Lower median/MAD thresholds introduce small numbers of false
positives without a consistent recall advantage over mean/SD.

These results support ``mean_effect`` as the general default and
``median_effect`` as an opt-in robust alternative. The outlier simulation is
sparse and should not be interpreted as exhaustive evidence for every type of
experimental contamination.

T-test thresholds
-----------------

.. figure:: _static/benchmarks/ttest_threshold_sweeps.png
   :width: 100%
   :alt: Recall and false-positive heatmaps for increasing fixed t-test thresholds, with automatic Otsu results in a separate column.

   Fixed :math:`-\log_{10}(p)` thresholds increase from left to right. Otsu is
   shown separately because its applied threshold is estimated independently
   for every trace.

The fixed t-test sweep demonstrates a clear threshold tradeoff: permissive
thresholds retain weak events but generate extra detections, while very strict
thresholds lose gradual and low-signal transitions. Automatic Otsu thresholding
recovers 85.6% of the close-step events and all low-signal events in this
benchmark, but it also averages 0.33 false positives per Gaussian noise-only
trace. A no-event safeguard should therefore be investigated before treating
Otsu as a universal automatic default.

Selected results
----------------

The following point estimates use a threshold of 1.0 for both effect methods
and the per-trace Otsu threshold for the t-test.

.. list-table:: Recall by scenario
   :header-rows: 1
   :widths: 34 22 22 22

   * - Scenario
     - Mean effect
     - Median effect
     - T-test with Otsu
   * - Single abrupt step
     - 100.0%
     - 100.0%
     - 100.0%
   * - Multiple gradual up/down steps
     - 95.6%
     - 96.7%
     - 94.6%
   * - Close upward steps
     - 50.0%
     - 50.0%
     - 85.6%
   * - Low signal-to-noise step
     - 46.8%
     - 54.8%
     - 100.0%

The 95% confidence intervals for low-signal recall are 41.8-51.5% for mean
effect and 49.8-59.8% for median effect. The interval for Otsu close-step
recall is 83.4-88.0%. Confidence intervals and the complete threshold results
are written to ``calibrations/detector_benchmarks/benchmark_summary.csv`` by
the benchmark script.

Reproducing the figures
-----------------------

Run the complete benchmark from the repository root with:

.. code-block:: console

   python benchmarks/benchmark_effect_detectors.py

To redraw only the threshold figures from an existing summary CSV without
rerunning simulations or detectors, use:

.. code-block:: console

   python benchmarks/benchmark_effect_detectors.py --plot-only

The documentation images are reviewed snapshots of the generated PNG files.
They should be updated only when the benchmark design or accepted results
change.
