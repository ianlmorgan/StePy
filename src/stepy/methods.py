import copy
import matplotlib.pyplot as plt
import numpy as np

from lmfit import minimize, Parameters, report_fit
from matplotlib.cbook import contiguous_regions
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.ndimage import gaussian_filter1d

from lmfit.lineshapes import step

from .detection import otsu_threshold, rolling_ttest
from .fitting import custom_step_func, objective, objective2

# set tiny to a small number
tiny = 1.0e-15


class fit_signal:
    def __init__(self,
                 time,
                 trace,
                 # dt=1,
                 method='ttest',
                 window_length=100,
                 prominence=3,
                 height=5,
                 threshold=None,
                 min_jump=-np.inf,
                 **kwargs) -> None:
        """Calculate fit signal

        Args:
            trace (array-like): Time series of measurement values.
            dt (int, optional): Time step between measurement values. Defaults to 1.
            window_length (int, optional): Length of window to use. Defaults to 100.
            method (str, optional): Method to identify steps. Defaults to 'ttest'.
            min_threshold (float, optional): Minimum pvalue threshold. Defaults to 0.005.
            max_threshold (float, optional): Maximum pvalue threshold. Defaults to 0.05.
        """
        # Save initial parameters to use later
        time = np.asarray(time)
        trace = np.asarray(trace)
        self.trace = trace
        # self.dt = dt
        self.window_length = window_length
        # time = np.arange(dt, trace.size*dt+dt, dt)
        self.time = time
        self.height = height
        self.prominence = prominence
        # Leaving this here in case I want to add other methods in later
        if method == 'ttest':
            self.score, self.pvalue, diffs = rolling_ttest(trace,
                                                           window_length,
                                                           equal_var=True,
                                                           **kwargs)
        else:
            raise UserWarning
        # Use the negative log likelihood (p-value)
        self.nlp = -np.log10(self.pvalue)
        self.nlp = gaussian_filter1d(self.nlp, 10)
        if threshold is None:
            threshold = otsu_threshold(self.nlp)
        self.threshold = threshold
        # regions = contiguous_regions(self.nlp > threshold/2)
        regions = contiguous_regions(self.nlp > 1)
        regions2 = []
        for r in regions:
            region_length = r[-1]-r[0]
            if region_length < window_length/2:
                continue
            if not (self.nlp[slice(*r)] > threshold).sum() > 5:
                continue
            if not (diffs[slice(*r)] > min_jump).sum() > 5:
                continue
            peaks, _ = find_peaks(-self.nlp[slice(*r)],
                                  prominence=threshold)
            peaks = np.insert(peaks, 0, 0)
            peaks = np.append(peaks, region_length)
            peaks += r[0]
            for i in range(len(peaks)-1):
                regions2.append((peaks[i], peaks[i+1]))
        self.regions = np.array(regions2)

    def plot(self):
        fig, ax = plt.subplots(2, sharex=True,
                               figsize=(12, 4),
                               gridspec_kw={'hspace': 0.1,
                                            'height_ratios': [1, 3]})
        ax[0].plot(self.time, self.nlp)
        ax[0].axhline(self.threshold, ls='--')
        # ax[0].axhline(self.height, ls='--')
        # ax[0].axhline(self.prominence, ls='--')
        ax[1].plot(self.time, self.trace, alpha=0.6)
        # ax[1].plot(self.time, gaussian_filter1d(self.trace, 100), alpha=0.6)
        y2 = savgol_filter(self.trace, self.window_length, 2)
        ax[1].plot(self.time, y2, zorder=9)

        stime2 = np.array([])
        xfit2 = np.array([])
        yfit2 = np.array([])
        for i, r in enumerate(self.regions):
            stime = self.time[slice(*r)]
            strace = self.trace[slice(*r)]
            stime2 = np.append(stime2, stime)
            # strace2 = np.append(strace2, strace)
            ax[0].plot(self.time[slice(*r)], self.nlp[slice(*r)])
            ax[1].plot(stime, strace, alpha=0.6)
        if hasattr(self, 'output'):
            params = self.output.params
            for i in range(self.nsteps+1):
                ax[0].axvline(params[f's{i}_center'].value, ls='--', color='k')
                ax[1].axvline(params[f's{i}_center'].value, ls='--', color='k')
                ax[0].axvline(
                    params[f's{i}_center'].value + params[f's{i}_sigma'], ls='--', color='k')
                ax[1].axvline(
                    params[f's{i}_center'].value + params[f's{i}_sigma'], ls='--', color='k')
                ax[1].axvspan(params[f's{i}_center'].value,
                              params[f's{i}_center'].value +
                              params[f's{i}_sigma'],
                              facecolor='red',
                              alpha=0.2)
                yfit = params[f's{i}_c'] + step(self.xdata[i],
                                                params[f's{i}_amplitude'],
                                                params[f's{i}_center'],
                                                params[f's{i}_sigma'],
                                                form=self.form)
                xfit2 = np.append(xfit2, self.xdata[i])
                yfit2 = np.append(yfit2, yfit)
                # ax[1].plot(stime, yfit, lw=2)

            # strace2 = strace2 + self.output.residual
            ax[1].plot(xfit2, yfit2, color='k')
        ax[1].set_xlabel("Time")
        ax[0].set_ylabel("-$\log_{10}(p)$")
        ax[1].set_ylabel("Signal")
        fig.align_labels()
        return fig, ax

    def fit(self,
            form='linear',
            min_step_size=-np.inf,
            max_step_size=np.inf,
            fixed_start=True,
            fixed_step_width=None,
            max_step_width=None):
        self.form = form
        params = Parameters()
        xdata, ydata = [], []
        nregions = len(self.regions)
        if nregions == 0:
            return self
        nsteps = 0
        for i, r in enumerate(self.regions):
            stime = self.time[slice(*r)]
            strace = self.trace[slice(*r)]
            snlp = self.nlp[slice(*r)]
            # peak = self.peaks[i] - r[0]
            peak = np.argmax(snlp)
            xmin = stime.min()
            xmax = stime.max()
            sigma = xmax-xmin
            ymin = np.nanmedian(strace[:peak])
            ymax = np.nanmedian(strace[peak:])
            if ymax-ymin < min_step_size:
                continue
            elif i == 0:
                pass
            else:
                nsteps += 1
            # Collect data and parameters
            xdata.append(stime[~np.isnan(stime)])
            ydata.append(strace[~np.isnan(strace)])
            # Use data before region to find ymin
            # Assign starting yvalue for fit
            if (fixed_start) & (i != 0):
                # Use previous regions ending position as starting yvalue
                params.add(f"s{nsteps}_c",
                           expr=f"s{nsteps-1}_c+s{nsteps-1}_amplitude",
                           vary=False)
            elif (fixed_start) & (i == 0):
                if r[0] == 0:
                    start = self.trace[r[0]]
                else:
                    start = np.nanmedian(self.trace[:r[0]])
                params.add(f"s{nsteps}_c",
                           value=start)
            else:
                params.add(f"s{nsteps}_c", value=ymin)
            # Assign amplitude initial value
            if i != nregions:
                params.add(f"s{nsteps}_amplitude",
                           value=ymax-ymin)
            else:
                params.add(f"s{nsteps}_amplitude",
                           value=np.nanmedian(self.trace[r[1]:])-params.values[f's{nsteps}_c'])
            params.add(f"s{nsteps}_center",
                       value=stime[peak],
                       min=xmin,
                       max=xmax)
            # Assign step widths
            if fixed_step_width is not None:
                params.add(f"s{nsteps}_sigma",
                           value=fixed_step_width,
                           vary=False)
            elif max_step_width is not None:
                params.add(f"s{nsteps}_sigma",
                           value=sigma/2,
                           min=0,
                           max=max_step_width)
            else:
                params.add(f"s{nsteps}_sigma",
                           value=sigma/2,
                           min=0,
                           max=sigma)
        output = minimize(objective, params, args=(xdata, ydata, form))
        self.output = output
        # Get parameters from fit
        params = self.output.params.valuesdict()
        # Save parameters to dictionary
        results = {'dwell_times': [],
                   'step_sizes': [],
                   'step_starts': []}
        for i in range(nsteps+1):
            step_size = params[f"s{i}_amplitude"]
            step_start = params[f"s{i}_center"]
            results['step_sizes'].append(step_size)
            results['step_starts'].append(step_start)
            if i == nsteps:
                results['dwell_times'].append(np.nan)
                pass
            else:
                results['dwell_times'].append(
                    params[f"s{i+1}_center"]-params[f"s{i}_center"]-params[f"s{i}_sigma"])
        results = {k: np.array(v) for k, v in results.items()}
        self.results = results
        self.xdata = xdata
        self.ydata = ydata
        self.nsteps = nsteps
        return self

    def print_fit_report(self):
        if hasattr(self, "output"):
            report_fit(self.output)
class fit_signal2:
    def __init__(self,
                 time,
                 trace,
                 method='ttest',
                 window_length = 500,
                 window_length2 = 200,
                 threshold=None,
                 threshold2=None,
                 **kwargs) -> None:
        """Calculate fit signal

        Args:
            trace (array-like): Time series of measurement values.
            dt (int, optional): Time step between measurement values. Defaults to 1.
            window_length (int, optional): Length of window to use. Defaults to 100.
            method (str, optional): Method to identify steps. Defaults to 'ttest'.
            min_threshold (float, optional): Minimum pvalue threshold. Defaults to 0.005.
            max_threshold (float, optional): Maximum pvalue threshold. Defaults to 0.05.
        """
        # Save initial parameters to use later
        time = np.asarray(time)
        trace = np.asarray(trace)
        self.time = time
        self.trace = trace
        self.threshold = threshold
        self.window_length = window_length
        # Leaving this here in case I want to add other methods in later
        if method == 'ttest':
            self.score, self.pvalue, _ = rolling_ttest(trace,
                                                           window_length,
                                                           equal_var=True,
                                                           **kwargs)
        else:
            raise UserWarning
        # Use the negative log likelihood (p-value)
        self.nlp = -np.log10(self.pvalue)
        self.nlp = gaussian_filter1d(self.nlp, 10)
        self.regions = contiguous_regions(self.nlp > threshold)
        if threshold2 is not None:
            regions = []
            for r in self.regions:
                msk = slice(r[0],r[1])
                _, pvalue, _ = rolling_ttest(trace[msk],
                                                window_length2,
                                                equal_var=True,
                                                **kwargs)
                nlp = -np.log10(pvalue)
                for r2 in contiguous_regions(nlp>threshold2):
                    regions.append(r2)
            self.regions = regions
        
    def plot(self):
        fig, ax = plt.subplots(2,2,sharex='col',sharey='row',
                               figsize=(12, 4),
                               gridspec_kw={'hspace': 0.1,
                                            'height_ratios': [1, 3],
                                            'width_ratios':[3,1],
                                            'wspace':0},
                                            )
        msk = list(range(self.regions[0][0],self.regions[-1][-1]))
        ax[0,0].plot(self.time[msk], self.nlp[msk])
        ax[0,0].axhline(self.threshold, ls='--')
        
        ax[1,0].plot(self.time[msk], self.trace[msk],
                   'o', markevery=5, alpha=0.6)
        ax[1,1].hist(self.trace[msk],orientation='horizontal',bins=50,alpha=0.5)
        stime2 = np.array([])
        xfit2 = np.array([])
        yfit2 = np.array([])
        if hasattr(self, 'output'):
            params = self.output.params
            for i in range(self.nsteps+1):
                c = params[f's{i}_c']
                amplitude = params[f's{i}_amplitude']
                begin = params[f's{i}_begin']
                end = params[f's{i}_end']
                sigma = end - begin
                center = begin + sigma/2

                ax[0,0].axvspan(begin,
                              end,
                              facecolor='red',
                              alpha=0.2)
                ax[1,0].axvspan(begin,
                              end,
                              facecolor='red',
                              alpha=0.2)
                yfit = c + step(self.xdata[i],
                                                amplitude,
                                                center,
                                                sigma,
                                                form=self.form)
                xfit2 = np.append(xfit2, self.xdata[i])
                yfit2 = np.append(yfit2, yfit)
            ax[1,0].plot(xfit2, yfit2, color='k')
        ax[0,1].set_axis_off()
        ax[1,0].set_xlabel("Time")
        ax[0,0].set_ylabel("-$\log_{10}(p)$")
        ax[1,0].set_ylabel("Signal")
        fig.align_labels()
        return fig,ax
    def fit(self,
            form = 'linear',
            min_step_size=-np.inf,
            max_step_size=np.inf,
            fixed_start=True,
            fixed_step_width=None,
            max_step_width=None):
        
        self.form = form
        params = Parameters()
        xdata, ydata = [], []
        nregions = len(self.regions)
        if nregions == 0:
            return self
        nsteps = 0
        for i, r in enumerate(self.regions):
            stime = self.time[slice(*r)]
            strace = self.trace[slice(*r)]
            snlp = self.nlp[slice(*r)]
            peak = np.argmax(snlp)
            xmin = stime.min()
            xmax = stime.max()
            sigma = (xmax-xmin)
            center = xmin + sigma/2
            ymin = np.nanmedian(strace[:peak])
            ymax = np.nanmedian(strace[peak:])
            if ymax-ymin < min_step_size:
                continue
            elif i == 0:
                pass
            else:
                nsteps += 1
            # Collect data and parameters
            xdata.append(stime[~np.isnan(stime)])
            ydata.append(strace[~np.isnan(strace)])
            # Use data before region to find ymin
            # Assign starting yvalue for fit
            params.add(f"s{nsteps}_c", value=ymin)
            # Assign amplitude initial value
            if i != nregions:
                params.add(f"s{nsteps}_amplitude",
                           value=ymax-ymin)
            else:
                params.add(f"s{nsteps}_amplitude",
                           value=np.nanmedian(strace[-10:])-params.values[f's{nsteps}_c'])
            # Assign step widths
            params.add(f"s{nsteps}_begin",
                       value = xmin + sigma/4,
                       min=xmin,
                       max=xmax)
            params.add(f"s{nsteps}_end",
                       value = xmax - sigma/4,
                       min=xmin,
                       max=xmax)
        self.nsteps = nsteps
        self.xdata = xdata
        self.ydata = ydata
        output = minimize(objective2, params, 
                          args=(xdata, ydata))
        self.output = output
        # Get parameters from fit
        params = self.output.params.valuesdict()
        # Save parameters to dictionary
        results = {'dwell_times': [],
                   'step_sizes': [],
                   'step_widths': [],
                   'bind_times': []}
        for i in range(nsteps+1):
            step_size = params[f"s{i}_amplitude"]
            step_start = params[f"s{i}_begin"]
            step_end = params[f"s{i}_end"]
            results['step_sizes'].append(step_size)
            results['step_widths'].append(step_end-step_start)
            
            if i == 0:
                results['bind_times'].append(step_start)
            else:                
                results['dwell_times'].append(step_start - params[f"s{i-1}_end"])
        results = {k: np.array(v) for k, v in results.items()}
        self.results = results
        self.xdata = xdata
        self.ydata = ydata
        self.nsteps = nsteps
        return self

def original_fit(self,
                 form='linear',
                 min_step_size=-np.inf,
                 max_step_size=np.inf,
                 fixed_step_width=None,
                 max_step_width=np.inf):
    """Fit the trace based on identified step regions.

    Args:
        form (str, optional): Type of step function to send to lmfits StepModel.
        Options are 'linear', 'atan', 'erf', and 'logistic'. Defaults to 'linear'.
        min_step_size (float, optional): Minimum step size when fitting. Default is -inf.
        max_step_size (number, optional): Maximum step size when fitting. Default is inf.
        fixed_step_width (float, optional): Fixed step width when fitting. Default is None.
        max_step_width (float, optional): Maximum step width when fitting. Default is None.
    """
    self.form = form
    params = Parameters()
    xdata = []
    ydata = []
    for i, r in enumerate(self.regions):
        stime = self.time[slice(*r)]
        strace = self.trace[slice(*r)]
        xdata.append(stime)
        ydata.append(strace)
        regions = contiguous_regions(
            self.pvalue[r[0]:r[1]] > self.min_threshold)
        xmin = stime[regions[0][-1]]
        xmax = stime[regions[-1][0]]
        ymin = np.median(strace[slice(*regions[0])])
        ymax = np.median(strace[slice(*regions[-1])])
        sigma = (xmax-xmin)/2
        if i == 0:
            params.add(f"s{i}_c", value=ymin)
        step = StepModel(prefix=f"s{i}_", form=form)
        params.add(f"s{i}_amplitude",
                   value=ymax-ymin,
                   min=min_step_size,
                   max=max_step_size)
        params.add(f"s{i}_center", value=xmin + sigma)
        if fixed_step_width is not None:
            params.add(f"s{i}_sigma",
                       value=fixed_step_width,
                       vary=False)
        elif max_step_width is not None:
            params.add(f"s{i}_sigma",
                       value=sigma,
                       min=0,
                       max=max_step_width)
        else:
            params.add(f"s{i}_sigma",
                       value=sigma/2,
                       min=0,
                       max=2*sigma)
        model += step
    self.output = model.fit(self.trace, params, x=self.time)
    return self


""" old code not used 
params = self.output.params.valuesdict()
results = {"step_height": [], "step_width": [], "dwell_time": [],
            "step_rate": [], "step_start": []}
for i, _ in enumerate(self.regions):
    results["step_height"].append(params[f"s{i}_amplitude"])
    results["step_width"].append(params[f"s{i}_sigma"])
    if i == 0:
        results["dwell_time"].append(0)
    else:
        dwell_time = params[f"s{i}_center"] -  \
            params[f"s{i-1}_center"] - \
            params[f"s{i-1}_sigma"]
        results["dwell_time"].append(dwell_time)
    results["step_rate"].append(params[f"s{i}_amplitude"] /
                                params[f"s{i}_sigma"])
    results["step_start"].append(params[f"s{i}_center"])
return results
"""
