Getting started
===============

Installation
------------

StePy requires Python 3.10 or newer. From a clone of the repository, install
the package and optional plotting support with:

.. code-block:: console

   python -m pip install ".[plot]"

The plotting dependency is optional. Detection, fitting, example-data
loading, and simulation remain available without Matplotlib.

Detect and fit a trajectory
---------------------------

The high-level :class:`stepy.FitSignal` interface detects candidate changes
during construction. Regional fitting and global refinement are explicit so
that intermediate results can be inspected.

.. code-block:: python

   from stepy import FitSignal, load_example_data

   time, trace = load_example_data("linear")

   analysis = FitSignal(
       time,
       trace,
       method="mean_effect",
       window_length=50,
       threshold=1.0,
   )
   analysis.fit_regional()

   # Optional: co-fit all accepted steps to the complete trajectory.
   analysis.refine_global()

   print(analysis.results["step_sizes"])
   print(analysis.results["step_starts"])
   print(analysis.results["step_widths"])

Regional fitting estimates each candidate transition independently. It is
useful for reviewing individual events and isolating failed fits. Global
refinement uses the successful regional fits as initial estimates for one
continuous additive-step model of the complete trajectory.

Visual inspection
-----------------

The diagnostic plot shows both the signal fit and the detection metric:

.. code-block:: python

   figure, axes = analysis.plot(
       kind="diagnostic",
       figsize=(7.2, 4.5),
       xlabel="Time (s)",
       ylabel=r"Linking-number change, $\Delta Lk$",
       y_tick_interval=1,
   )

A signal-only plot is available with ``kind="fit"``. See
:doc:`detection_methods` before interpreting detector thresholds.

Packaged examples and simulation
--------------------------------

Use :func:`stepy.available_example_data` to list packaged trajectories and
:func:`stepy.load_example_data` to load one. Simulation examples additionally
provide their noise-free trajectory and known transition parameters through
:func:`stepy.load_simulation_example`.

For custom reproducible simulations, use :func:`stepy.simulate_trace` and
provide a NumPy random seed. Simulation is an optional analysis aid; it is not
required for detecting or fitting experimental data.
