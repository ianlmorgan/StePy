0.2.0 (unreleased)
* separated detection, fitting, plotting, simulation, dataset, and utility modules
* clarified regional fitting and global refinement
* added reusable packaged simulation examples
* consolidated packaging metadata in pyproject.toml
* added a documented top-level API with `FitSignal` and a `fit_signal` alias
* generalized detection results while preserving the t-test diagnostics
* added explicit detection input and rolling-window validation
* added mean/SD and robust median/MAD effect-size detectors
* changed the default detector from the rolling t-test to mean effect size
* made detection-metric smoothing optional and disabled it by default
* added a GitHub Pages user guide, detector benchmarks, and API reference
* added a minimum evidence floor for automatic Otsu t-test thresholding
* made the fixed t-test threshold of 5 the default and guarded Otsu explicit
* enabled opt-in guarded Otsu thresholding for every detector
* enabled shared valley-based candidate-region splitting for all detectors
* corrected median-guide boundary padding and diagnostic figure margins
* updated the tutorial to compare detectors on an instantaneous step

0.1.0
* switched to new faster fitting method
* updated how step regions are differentiated
* implemented global fits
* updated how initial parameters are chosen for fits
* annotated the code a bit better
0.0.4
* updated default initial guesses to use the first and last regions between the max and minimum thresholds for each step
* updated the fit2 method to fix the starting height of each step to the final height from the previous step
0.0.3
* added a new fitting method that only fits the region around steps
* updated the initial guesses to use the mean of the first and last 10 points rather than the maximum and minimum heights to avoid spikes that can throw off fits
* updated the plotting to include the new fitting method
* updated the results to include the new fitting method
