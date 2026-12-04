StePy
=====

StePy detects and fits state changes in noisy single-molecule trajectories.
It was developed for topoisomerase-mediated DNA relaxation experiments, but
the same workflow can be applied to other approximately stepwise signals,
including molecular-motor trajectories.

Detection and fitting are deliberately separate. A detector first identifies
candidate transition regions. Each region can then be fitted independently,
followed by optional global refinement of all accepted transitions.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   getting_started
   detection_methods
   benchmarks
   api

StePy is under active development. Detection settings and fit results should
always be reviewed against the raw trajectory and an experiment-appropriate
noise model.
