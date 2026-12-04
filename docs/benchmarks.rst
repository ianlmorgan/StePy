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

Valley splitting is enabled for every detector in the threshold sweeps. The
adaptive t-test configuration uses Otsu thresholding with a minimum evidence
floor of :math:`-\log_{10}(p)=5`; the fixed t-test default is evaluated
separately.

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
not fully resolve the closely spaced pair: median/MAD recovers 56.1% of those
events versus 50.0% for mean/SD. Lower median/MAD thresholds introduce small
numbers of false positives without a consistent recall advantage over
mean/SD.

These results support ``mean_effect`` as the general default and
``median_effect`` as an opt-in robust alternative. The outlier simulation is
sparse and should not be interpreted as exhaustive evidence for every type of
experimental contamination.

T-test thresholds
-----------------

.. figure:: _static/benchmarks/ttest_threshold_sweeps.png
   :width: 100%
   :alt: Recall and false-positive heatmaps for increasing fixed t-test thresholds, with guarded Otsu results in a separate column.

   Fixed :math:`-\log_{10}(p)` thresholds increase from left to right. Guarded
   Otsu is shown separately because its applied threshold is estimated
   independently for every trace and then bounded below by 5.

The fixed t-test sweep demonstrates a clear threshold tradeoff: permissive
thresholds retain weak events but generate extra detections, while very strict
thresholds lose gradual and low-signal transitions. Guarded Otsu recovers
85.6% of the close-step events and 99.2% of the low-signal events, with no
false detections among the 400 Gaussian noise-only traces. The evidence floor
therefore avoids forcing noise-only traces into event and non-event classes in
this benchmark while retaining high sensitivity.

Selected results
----------------

The following point estimates use a threshold of 1.0 for both effect methods
and guarded per-trace Otsu thresholding for the t-test. Valley splitting is
enabled for all three configurations.

.. list-table:: Recall by scenario
   :header-rows: 1
   :widths: 34 22 22 22

   * - Scenario
     - Mean effect
     - Median effect
     - T-test with guarded Otsu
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
     - 56.1%
     - 85.6%
   * - Low signal-to-noise step
     - 46.8%
     - 54.8%
     - 99.2%

The 95% confidence intervals for low-signal recall are 41.8-51.5% for mean
effect and 49.8-59.8% for median effect. The interval for Otsu close-step
recall is 83.4-88.0%, and the interval for guarded-Otsu low-signal recall is
98.2-100.0%. Confidence intervals and the complete threshold results are
written to ``benchmarks/results/detector_thresholds/benchmark_summary.csv`` by
the benchmark script.

Adaptive thresholds across detectors
------------------------------------

A separate paired benchmark asks whether guarded per-trace Otsu thresholding
is useful beyond the t-test. Each of 400 seeded traces per condition is scored
once, then evaluated with either the detector's fixed starting threshold or
``max(raw_otsu, evidence_floor)``. The floors are 1.0 for both effect scores
and 5.0 for the t-test. Raw Otsu is retained only as a diagnostic because an
unguarded threshold forces even a noise-only trace into two classes.

.. figure:: _static/benchmarks/adaptive_threshold_examples.png
   :width: 100%
   :alt: Example null, low signal-to-noise, gradual, close-pair, and outlier-contaminated trajectories used in the adaptive-threshold benchmark.

   Representative inputs include conditions where an adaptive threshold
   might plausibly help and conditions where it could suppress real events.

.. figure:: _static/benchmarks/adaptive_threshold_core_differences.png
   :width: 100%
   :alt: Paired changes in recall and unmatched regions for guarded Otsu relative to fixed thresholds across the full 100-sample-window scenario set.

   Guarded Otsu minus the fixed threshold for the full scenario set. Points
   are paired estimates and bars are 95% bootstrap confidence intervals; zero
   means that the policies gave the same result.

For ``mean_effect``, guarded Otsu and the fixed threshold produced identical
detections in every tested condition. ``median_effect`` was also unchanged in
the 100-sample-window scenarios, even when raw Otsu exceeded the floor on many
outlier-contaminated traces. For the t-test, guarded Otsu removed 0.095
unmatched regions per outlier trace, but reduced recall by 4.2-4.8 percentage
points for gradual multi-step traces and by 14.0 points for the close pair.

.. figure:: _static/benchmarks/adaptive_threshold_window_differences.png
   :width: 100%
   :alt: Paired changes in recall and unmatched regions for guarded Otsu in short- and long-window stress cases.

   Short- and long-window stress cases use the same paired comparison. Blank
   recall entries correspond to noise-only traces, where recall is undefined.

The window stress cases show one useful effect-score exception. With a
25-sample window and outliers, guarded Otsu preserved median-effect recall
while reducing unmatched regions by 0.133 per trace. It also reduced unmatched
regions by 0.028 per short-window close-pair trace, with a 0.4-percentage-point
recall decrease. The high absolute false-positive rates for short-window
``median_effect`` remain a warning that adaptation does not rescue a poorly
matched window and detector combination. For the t-test, guarded Otsu removed
0.315 unmatched regions per long-window outlier trace but reduced long-window
close-pair recall by 15.9 percentage points.

.. figure:: _static/benchmarks/adaptive_threshold_diagnostics.png
   :width: 100%
   :alt: Median raw Otsu thresholds, trace intervals, evidence floors, and floor activation fractions for each detector and scenario.

   Raw per-trace Otsu estimates explain when adaptation can change a result.
   Color indicates the fraction of traces on which the evidence floor was
   active; horizontal bars span the central 95% of trace-level estimates.

The evidence floor holds almost every mean-effect estimate at 1.0, so guarded
Otsu generally reduces to the fixed default. Median-effect thresholds exceed
the floor more often under outlier contamination, whereas t-test thresholds
rise well above 5 for strong or extended evidence. These results support a
fixed threshold as the clear default for effect detectors. Guarded Otsu is a
useful optional conservative policy, especially for suppressing outlier-driven
t-test regions, but it should not be described as universally improving
detection.

Valley splitting
----------------

The original detector comparison was partly confounded by segmentation: the
t-test split broad candidate regions at metric valleys while the effect
detectors did not. A focused benchmark therefore calculated every detector
metric once and evaluated the same qualified regions with valley splitting
uniformly disabled and enabled.

.. figure:: _static/benchmarks/valley_splitting_examples.png
   :width: 100%
   :alt: Seeded simulated traces showing four close-step separations and four control scenarios used by the valley-splitting benchmark.

   Example inputs to the focused benchmark. The upper row varies the spacing
   between two abrupt steps from 0.5 to 2 detector window lengths
   (:math:`W=1` second). The lower row shows representative noise-only,
   gradual, low signal-to-noise, and outlier-contaminated controls.

.. figure:: _static/benchmarks/valley_splitting_close_steps.png
   :width: 100%
   :alt: Close-step coverage, individual resolution, and extra candidate regions with valley splitting disabled and enabled for four detector configurations.

   Valley splitting preserves close-event coverage while substantially
   improving individual resolution. ``Extra regions`` are candidate regions
   containing no known simulated transition and therefore represent false
   event candidates.

At a separation of 1.5 window lengths, splitting increased individual
resolution from 2.0% to 88.3% for mean effect and from 49.3% to 96.5% for
median effect. Neither effect detector produced extra regions in the tested
close-pair conditions.

.. figure:: _static/benchmarks/valley_splitting_side_effects.png
   :width: 100%
   :alt: Event coverage, perfect segmentation, and extra candidate regions across null, single-step, gradual, multi-step, low signal-to-noise, and outlier-contaminated scenarios.

   Non-close controls measure whether splitting invents event regions or
   reduces one-region-per-event segmentation quality. On a null trace, every
   candidate region is false.

Splitting added no regions for mean effect or median effect across the tested
null, single, gradual, separated, low-SNR, and outlier scenarios. Guarded Otsu
also showed no splitting-related cost. A fixed t-test threshold of 5 produced
0.10 extra regions per outlier-contaminated trace when splitting was enabled,
so ``split_regions=False`` remains available for such data.

Window length and step separation
---------------------------------

The focused splitting benchmark uses a 100-sample window. A separate
benchmark tests whether close-step outcomes depend only on separation divided
by window length or also on the absolute number of samples in each window. It
compares 25-, 50-, 100-, and 200-sample windows at separation ratios from 0.5
to 2, with valley splitting enabled for every detector. Each combination uses
400 independently seeded traces.

.. figure:: _static/benchmarks/step_separation_examples.png
   :width: 100%
   :alt: Simulated close-step trajectories at one-window separation for four detector window lengths.

   Seeded examples at a separation of one window length. The physical
   separation changes with the window, while step amplitude and per-sample
   Gaussian noise remain fixed.

.. figure:: _static/benchmarks/step_separation_outcomes.png
   :width: 100%
   :alt: Resolved, merged, partially detected, and missed close-step outcomes across window lengths and separation ratios.

   Mutually exclusive pair outcomes. ``Both caught, merged`` means both true
   transitions lie within one candidate region; it is detection without
   individual resolution.

The curves do not collapse to a single function of separation ratio. Mean
effect is comparatively stable: at 1.5 window lengths, individual resolution
ranges from 76.8% for a 25-sample window to 98.0% for a 200-sample window.
Median effect ranges from 88.5% to 99.8% at the same ratio, but at one window
its resolution decreases from 39.5% with 25 samples to 4.5% with 200 samples.

The fixed t-test depends most strongly on window size because its significance
score changes with sample count. At one-window separation, individual
resolution rises from 9.0% with 25 samples to 100% with 200 samples. Guarded
Otsu moderates this dependence but does not remove it. With a 25-sample
window, both t-test configurations also begin losing one or both separated
steps at ratios of 1.5 and 2 because the evidence floor is stringent for the
small sample size.

.. figure:: _static/benchmarks/step_separation_quality.png
   :width: 100%
   :alt: Extra candidate regions and normalized timing error across window lengths and separation ratios.

   Secondary quality measures. Timing error is calculated only for
   individually localized events and divided by the window duration.

Most configurations produced few extra regions. The important exceptions
were median effect with a 25-sample window, which produced approximately
0.44--0.51 extra regions per trace, and the fixed t-test with a 200-sample
window at half-window separation, which produced 0.135 extra regions per
trace. Guarded Otsu avoided the latter over-splitting result. These findings
support treating window length as a detector parameter rather than assuming
that the separation ratio alone determines behavior.

Boundary events
---------------

Rolling detectors have incomplete measured context when a transition occurs
near the beginning or end of a trajectory. The boundary benchmark places one
abrupt two-unit step from 0.25 to 2 detector window lengths from either edge,
with a centered step as a control. It uses 400 seeded traces per position and
the same 100-sample window as the detector comparison.

.. figure:: _static/benchmarks/boundary_event_examples.png
   :width: 100%
   :alt: Simulated abrupt steps placed near the start, center, and end of a trajectory.

   Example boundary-benchmark inputs. The near-edge examples place the step
   only 0.25 window lengths, or 25 samples, from the trajectory boundary.

.. figure:: _static/benchmarks/boundary_event_results.png
   :width: 100%
   :alt: Detector recall, timing error, and unmatched candidate regions versus distance from the start and end boundaries.

   Recall, timing mean absolute error, and unmatched candidate regions as the
   event moves away from either boundary. Timing error is conditional on the
   event being matched.

At 0.25 window lengths from the start, recall was 11.0% for mean effect,
17.0% for median effect, and 86.5% for either t-test configuration. At the
corresponding end position, recall was 13.5%, 17.5%, and 90.2%. T-test timing
error was approximately 0.23--0.24 seconds at this closest position, with
0.08--0.10 unmatched regions per trace. At 0.5 window lengths and farther,
all four configurations reached 100% recall with low timing error in this
simulation.

The near-start and near-end results are similar, and no indexing failure was
observed. The remaining loss within 0.5 window lengths reflects limited
measured context and the detector's minimum region requirements rather than
the earlier out-of-bounds region-expansion bug.

Runtime and memory scaling
--------------------------

The scaling benchmark holds the detector window at 100 samples and increases
trajectory length from 1,000 to 100,000 samples. Each method-length pair runs
in a fresh subprocess with three timed repetitions. The measurements cover
rolling-score calculation only, excluding region selection and fitting.

.. figure:: _static/benchmarks/detector_scaling_examples.png
   :width: 100%
   :alt: Shortest and longest noisy step trajectories used by the detector scaling benchmark.

   The shortest and longest seeded inputs. Both contain Gaussian noise and
   one centered abrupt two-unit step; long traces are downsampled only for
   display.

.. figure:: _static/benchmarks/detector_scaling.png
   :width: 100%
   :alt: Rolling detector runtime and peak traced memory versus trajectory length.

   Median runtime and incremental peak allocations reported by Python's
   ``tracemalloc``. These allocations include NumPy memory visible to that
   allocator but are not total process resident memory.

All cases completed successfully. At 100,000 samples, median runtimes were
0.103 seconds for mean effect, 0.741 seconds for median effect, and 0.335
seconds for the t-test on the benchmark computer. Peak traced allocations
were 81.7, 158.0, and 309.8 MiB, respectively. Runtime values are
hardware-dependent, but the memory result confirms that the current t-test
implementation has the largest resource cost and may require a chunked or
summary-statistic implementation for substantially longer trajectories.

Reproducing the figures
-----------------------

Run the complete benchmark from the repository root with:

.. code-block:: console

   python benchmarks/benchmark_effect_detectors.py

The focused segmentation benchmark can be reproduced with:

.. code-block:: console

   python benchmarks/benchmark_valley_splitting.py

The boundary and scaling checks can be reproduced with:

.. code-block:: console

   python benchmarks/benchmark_boundary_events.py
   python benchmarks/benchmark_detector_scaling.py

The window-length comparison can be reproduced with:

.. code-block:: console

   python benchmarks/benchmark_step_separation.py

Each script supports ``--plot-only`` after its summary CSV has been generated.
For example, to redraw the threshold figures without rerunning simulations or
detectors, use:

.. code-block:: console

   python benchmarks/benchmark_effect_detectors.py --plot-only

The documentation images are reviewed snapshots of the generated PNG files.
They should be updated only when the benchmark design or accepted results
change.
