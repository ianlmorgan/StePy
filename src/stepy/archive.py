"""Archived experimental implementations retained for reference.

Nothing in this module is part of the supported fitting API. The boundary-
parameterized objective and ``fit_signal2`` class are preserved here while the
active package converges on regional fitting followed by global refinement.
"""

import matplotlib.pyplot as plt
import numpy as np
from lmfit import Parameters, minimize
from lmfit.lineshapes import step
from matplotlib.cbook import contiguous_regions
from scipy.ndimage import gaussian_filter1d

from .detection import rolling_ttest


def objective2(params, xdata, ydata):
    """Archived residual using lower/upper plateaus and step boundaries."""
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
    """Archived linear step parameterized by beginning and end values."""
    center = (beginning + end) / 2
    sigma = (end - beginning) / 4
    return step(
        x, amplitude=amplitude, center=center, sigma=sigma, form="linear"
    ) + c


class fit_signal2:
    """Archived boundary-based fitting experiment.

    This class is retained to document the earlier approach. It is not used by
    the active package and may contain unresolved experimental behavior.
    """

    def __init__(
        self,
        time,
        trace,
        method="ttest",
        window_length=500,
        window_length2=200,
        threshold=None,
        threshold2=None,
        **kwargs,
    ) -> None:
        time = np.asarray(time)
        trace = np.asarray(trace)
        self.time = time
        self.trace = trace
        self.threshold = threshold
        self.window_length = window_length
        if method == "ttest":
            self.score, self.pvalue, _ = rolling_ttest(
                trace, window_length, equal_var=True, **kwargs
            )
        else:
            raise UserWarning
        self.nlp = -np.log10(self.pvalue)
        self.nlp = gaussian_filter1d(self.nlp, 10)
        self.regions = contiguous_regions(self.nlp > threshold)
        if threshold2 is not None:
            regions = []
            for region in self.regions:
                region_slice = slice(region[0], region[1])
                _, pvalue, _ = rolling_ttest(
                    trace[region_slice],
                    window_length2,
                    equal_var=True,
                    **kwargs,
                )
                nlp = -np.log10(pvalue)
                for inner_region in contiguous_regions(nlp > threshold2):
                    regions.append(inner_region)
            self.regions = regions

    def plot(self):
        fig, ax = plt.subplots(
            2,
            2,
            sharex="col",
            sharey="row",
            figsize=(12, 4),
            gridspec_kw={
                "hspace": 0.1,
                "height_ratios": [1, 3],
                "width_ratios": [3, 1],
                "wspace": 0,
            },
        )
        mask = list(range(self.regions[0][0], self.regions[-1][-1]))
        ax[0, 0].plot(self.time[mask], self.nlp[mask])
        ax[0, 0].axhline(self.threshold, ls="--")
        ax[1, 0].plot(
            self.time[mask], self.trace[mask], "o", markevery=5, alpha=0.6
        )
        ax[1, 1].hist(
            self.trace[mask], orientation="horizontal", bins=50, alpha=0.5
        )

        xfit = np.array([])
        yfit = np.array([])
        if hasattr(self, "output"):
            params = self.output.params
            for i in range(self.nsteps + 1):
                c = params[f"s{i}_c"]
                amplitude = params[f"s{i}_amplitude"]
                begin = params[f"s{i}_begin"]
                end = params[f"s{i}_end"]
                sigma = end - begin
                center = begin + sigma / 2

                ax[0, 0].axvspan(begin, end, facecolor="red", alpha=0.2)
                ax[1, 0].axvspan(begin, end, facecolor="red", alpha=0.2)
                fitted = c + step(
                    self.xdata[i],
                    amplitude,
                    center,
                    sigma,
                    form=self.form,
                )
                xfit = np.append(xfit, self.xdata[i])
                yfit = np.append(yfit, fitted)
            ax[1, 0].plot(xfit, yfit, color="k")
        ax[0, 1].set_axis_off()
        ax[1, 0].set_xlabel("Time")
        ax[0, 0].set_ylabel("-$\\log_{10}(p)$")
        ax[1, 0].set_ylabel("Signal")
        fig.align_labels()
        return fig, ax

    def fit(
        self,
        form="linear",
        min_step_size=-np.inf,
        max_step_size=np.inf,
        fixed_start=True,
        fixed_step_width=None,
        max_step_width=None,
    ):
        self.form = form
        params = Parameters()
        xdata, ydata = [], []
        nregions = len(self.regions)
        if nregions == 0:
            return self
        nsteps = 0
        for i, region in enumerate(self.regions):
            stime = self.time[slice(*region)]
            strace = self.trace[slice(*region)]
            snlp = self.nlp[slice(*region)]
            peak = np.argmax(snlp)
            xmin = stime.min()
            xmax = stime.max()
            sigma = xmax - xmin
            ymin = np.nanmedian(strace[:peak])
            ymax = np.nanmedian(strace[peak:])
            if ymax - ymin < min_step_size:
                continue
            if i != 0:
                nsteps += 1

            xdata.append(stime[~np.isnan(stime)])
            ydata.append(strace[~np.isnan(strace)])
            params.add(f"s{nsteps}_c", value=ymin)
            params.add(f"s{nsteps}_amplitude", value=ymax - ymin)
            params.add(
                f"s{nsteps}_begin",
                value=xmin + sigma / 4,
                min=xmin,
                max=xmax,
            )
            params.add(
                f"s{nsteps}_end",
                value=xmax - sigma / 4,
                min=xmin,
                max=xmax,
            )
        self.nsteps = nsteps
        self.xdata = xdata
        self.ydata = ydata
        self.output = minimize(objective2, params, args=(xdata, ydata))

        values = self.output.params.valuesdict()
        results = {
            "dwell_times": [],
            "step_sizes": [],
            "step_widths": [],
            "bind_times": [],
        }
        for i in range(nsteps + 1):
            step_size = values[f"s{i}_amplitude"]
            step_start = values[f"s{i}_begin"]
            step_end = values[f"s{i}_end"]
            results["step_sizes"].append(step_size)
            results["step_widths"].append(step_end - step_start)
            if i == 0:
                results["bind_times"].append(step_start)
            else:
                results["dwell_times"].append(
                    step_start - values[f"s{i - 1}_end"]
                )
        self.results = {key: np.array(value) for key, value in results.items()}
        return self
