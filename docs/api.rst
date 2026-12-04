API reference
=============

The objects documented here form StePy's intended user-facing interface.
Lower-level private helpers may change as the algorithms evolve.

High-level analysis
-------------------

.. currentmodule:: stepy

.. autoclass:: FitSignal
   :members:

``fit_signal`` is retained as a compatibility alias for ``FitSignal``. New
code should use the class name.

Detection
---------

.. autoclass:: DetectionResult
   :members:

.. autofunction:: detect_steps

.. autofunction:: detect_mean_effect_steps

.. autofunction:: detect_median_effect_steps

.. autofunction:: detect_ttest_steps

.. autofunction:: rolling_mean_effect

.. autofunction:: rolling_median_effect

.. autofunction:: rolling_ttest

Fitting
-------

.. autoclass:: RegionalFitResult
   :members:

.. autofunction:: fit_regions

.. autofunction:: refine_global_fit

.. autofunction:: step_model

.. autofunction:: global_step_model

.. autofunction:: summarize_regional_fit

.. autofunction:: summarize_global_fit

Example data
------------

.. autofunction:: available_example_data

.. autofunction:: load_example_data

.. autofunction:: available_simulation_examples

.. autofunction:: load_simulation_example

Simulation
----------

.. autoclass:: SimulationResult
   :members:

.. autofunction:: simulate_trace

.. autofunction:: simulate_exponential_steps

Plotting
--------

Plotting requires the optional ``plot`` dependency.

.. currentmodule:: stepy.plotting

.. autofunction:: plot_fit_signal

.. autofunction:: plot_signal_fit

.. autofunction:: plot_fit_comparison
