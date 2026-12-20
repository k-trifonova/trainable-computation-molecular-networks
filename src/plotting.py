"""Shared helpers for the figure notebooks: fonts, saving figures, the loss used in the paper,
loss plots, and saving/loading the results of training runs.

Paths are relative to the repository root, so the notebooks run from any clone:
    figures/<folder>/<name>.png and .pdf      saved plots
    data/results/<folder>/<name>.pkl          saved training runs (see save_run / load_run)

Loss used throughout the main text: the root-mean-square over training points of the natural-log
ratio between the free-phase (sleep) output and its target,
    L = sqrt( mean_k [ ln(output_k / target_k) ]^2 ).
"""
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES = REPO_ROOT / 'figures'
RESULTS = REPO_ROOT / 'data' / 'results'
PARAMETERS = REPO_ROOT / 'data' / 'parameters'

YLO = 7e-4  # default lower y-limit of log-scale loss plots, so that the 1e-3 crossing is visible


# ---------------------------------------------------------------- fonts and saving

def setup_fonts():
    """Helvetica Neue for all text, including math text (falls back to the matplotlib default if it is not installed),
    and editable TrueType text in PDFs. (Only the regular face of the macOS font collection is available to
    matplotlib, so text requested in bold is drawn in the regular face, as in the published panels.)"""
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    plt.rcParams['font.family'] = 'Helvetica Neue'
    plt.rcParams['mathtext.fontset'] = 'custom'
    for k in ('rm', 'it', 'bf', 'sf'):
        plt.rcParams[f'mathtext.{k}'] = 'Helvetica Neue'
    plt.rcParams['axes.unicode_minus'] = False


def match_label_sizes(fig):
    """Set every axis label (including colorbar labels) to the font size of that axis's major tick labels."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_ticklabels(which='major')
            if ticks and axis.label.get_text():
                size = ticks[0].get_fontsize()
                if size > 0:
                    axis.label.set_fontsize(size)


def save(name, folder, fig=None, match_labels=True):
    """Save a figure (default: the current one) as figures/<folder>/<name>.png (300 dpi) and .pdf,
    with a transparent background.

    match_labels=True sets axis-label font sizes equal to the tick-label sizes (paper style). Pass False to save a plot exactly as drawn."""
    fig = fig or plt.gcf()
    out = FIGURES / folder
    out.mkdir(parents=True, exist_ok=True)
    if match_labels:
        match_label_sizes(fig)
    fig.savefig(out / f'{name}.png', bbox_inches='tight', dpi=300, transparent=True)
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight', transparent=True)


# ---------------------------------------------------------------- loss

def rms_log_ratio(outputs_hist, targets):
    """Loss at each epoch: RMS over training points of ln(output / target).

    outputs_hist : array, shape (n_epochs, n_training_points) (or (n_epochs,) for one point)
        Free-phase output at each epoch.
    targets : array, shape (n_training_points,)
    """
    outputs = np.asarray(outputs_hist, float).reshape(len(outputs_hist), -1)
    log_ratio = np.log(outputs / np.asarray(targets, float).reshape(1, -1))
    return np.sqrt((log_ratio ** 2).mean(axis=1))


def first_reach(L, thr=1e-3):
    """1-based index of the first entry of L that is <= thr (None if it never is).
    For loss arrays indexed from epoch 1, this is the first epoch at which the loss is <= thr."""
    i = np.where(np.asarray(L) <= thr)[0]
    return int(i[0]) + 1 if len(i) else None


# ---------------------------------------------------------------- loss plots

def style_log_loss(ax, ytop, xticks, xminor, xend, labelsize=30, ylo=YLO):
    """Log-scale loss axis with decade ticks, thick spines and ticks (paper style)."""
    ax.set_yscale('log')
    ax.set_ylim(ylo, ytop)
    lo, hi = int(np.floor(np.log10(ylo))), int(np.floor(np.log10(ytop)))
    ax.yaxis.set_major_locator(mt.FixedLocator([10.0 ** e for e in range(lo, hi + 1)]))
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: r'$10^{%d}$' % round(np.log10(v))))
    if hi - lo <= 5:
        ax.yaxis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10), numticks=40))
    else:
        ax.yaxis.set_minor_locator(mt.NullLocator())
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlim(0, xend)
    ax.xaxis.set_major_locator(mt.FixedLocator(xticks))
    ax.xaxis.set_minor_locator(mt.MultipleLocator(xminor))
    ax.tick_params(axis='both', which='major', length=8, width=3.5)
    ax.tick_params(axis='both', which='minor', length=6, width=3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(3.5)
    ax.spines['bottom'].set_linewidth(3.5)
    ax.tick_params(axis='both', labelsize=labelsize)


def loss_plot_single(L, xticks, xminor, name, folder, log=True, labelsize=30, fontsize=25,
                     epochs=None, xlim=None, markersize=None, markevery=1):
    """Plot one loss curve (Figs. 2b, 3a-c), save it with save(), and save the plotted numbers
    to figures/<folder>/<name>_data.npz (arrays 'epoch' and 'loss').

    log        : log-scale y-axis (default). log=False gives the linear axis used for Fig. 3c
                 (y from 1.4 to 3.6, the range of that loss curve)
    epochs     : x values (default 1 ... len(L))
    xlim       : (lo, hi) x-range (default (0, last epoch))
    markersize : if given, draw a point at every computed epoch (every `markevery`-th)
    """
    L = np.asarray(L)
    ep = np.arange(1, len(L) + 1) if epochs is None else np.asarray(epochs)
    fig, ax = plt.subplots(figsize=(5, 5))
    if markersize:
        ax.plot(ep, L, lw=5, marker='o', markersize=markersize, markevery=markevery, clip_on=False, zorder=5)
    else:
        ax.plot(ep, L, lw=5)
    ax.set_ylabel('Loss', fontsize=fontsize)
    ax.set_xlabel('Training epoch', fontsize=fontsize)
    if log:
        # keep every computed point inside the axes
        style_log_loss(ax, L.max() * 1.6, xticks, xminor, ep[-1], labelsize, ylo=min(YLO, L.min() * 0.6))
        if xlim:
            ax.set_xlim(*xlim)
    else:
        ax.set_ylim(1.4, 3.6)
        ax.yaxis.set_major_locator(mt.FixedLocator([1.5, 2.0, 2.5, 3.0, 3.5]))
        ax.yaxis.set_minor_locator(mt.MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(mt.FormatStrFormatter('%.1f'))
        ax.set_xlim(*(xlim or (0, ep[-1])))
        ax.xaxis.set_major_locator(mt.FixedLocator(xticks))
        ax.xaxis.set_minor_locator(mt.MultipleLocator(xminor))
        ax.tick_params(axis='both', which='major', length=8, width=3.5)
        ax.tick_params(axis='both', which='minor', length=6, width=3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(3.5)
        ax.spines['bottom'].set_linewidth(3.5)
        ax.tick_params(axis='both', labelsize=labelsize)
    save(name, folder, fig)
    np.savez(FIGURES / folder / f'{name}_data.npz', epoch=ep, loss=L)
    plt.show()


def loss_plot_multi(curves, colors, xticks, xminor, name, folder, labels=None, legend_kw=None,
                    lw=4.5, labelsize=24, fontsize=26):
    """Plot several loss curves (Figs. 6a(i), 6b). Curves are indexed from epoch 1.

    Each curve is drawn up to the first epoch at which it reaches loss <= 1e-3. Curves that never
    reach it are drawn up to the x-range end, which is the slowest curve that does reach it.
    Saves the figure and figures/<folder>/<name>_data.npz ('loss' padded with NaN, and
    'first_epoch_reaching_1e3', -1 where never reached). Returns a summary dict."""
    reach = [first_reach(c) for c in curves]
    ok = [r for r in reach if r]
    x_end = max(ok) if ok else len(curves[0])
    fig, ax = plt.subplots(figsize=(5, 5))
    ytop = 0
    for c, r, col in zip(curves, reach, colors):
        e = r if r else x_end
        ax.plot(np.arange(1, e + 1), np.asarray(c)[:e], lw=lw, color=col)
        ytop = max(ytop, np.max(c[:e]))
    ax.set_xlabel('Training epoch', fontsize=fontsize)
    ax.set_ylabel('Loss', fontsize=fontsize)
    style_log_loss(ax, ytop * 1.6, xticks, xminor, x_end, labelsize)
    if labels:
        ax.legend(labels, **(legend_kw or {}))
    save(name, folder, fig)
    n_max = max(len(x) for x in curves)
    padded = np.array([np.pad(np.asarray(c, float), (0, n_max - len(c)), constant_values=np.nan) for c in curves])
    np.savez(FIGURES / folder / f'{name}_data.npz', loss=padded,
             first_epoch_reaching_1e3=np.array([r or -1 for r in reach]))
    plt.show()
    return dict(x_end=x_end, n_reach=len(ok), n=len(curves))


# ---------------------------------------------------------------- saved training runs

def save_run(path, ns, names, info=''):
    """Pickle the variables `names` from the namespace `ns` (pass the notebook's globals()) to `path`,
    together with a one-line description `info`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out, skipped = {}, []
    for k in names:
        if k not in ns:
            continue
        try:
            pickle.dumps(ns[k])
            out[k] = ns[k]
        except Exception:
            skipped.append(k)
    with open(path, 'wb') as f:
        pickle.dump({'vars': out, 'info': info}, f)
    print(f'saved training results -> {_rel(path)} ({len(out)} variables'
          + (f'; not picklable, skipped: {skipped}' if skipped else '') + ')')


def load_run(path, ns):
    """Load the variables saved by save_run into the namespace `ns` (pass the notebook's globals())."""
    with open(path, 'rb') as f:
        d = pickle.load(f)
    ns.update(d['vars'])
    print(f'loaded saved training results <- {_rel(path)} ({len(d["vars"])} variables). '
          'Set RETRAIN = True in the setup cell to rerun training.')
    if d.get('info'):
        print(d['info'])


def _rel(path):
    try:
        return Path(path).resolve().relative_to(REPO_ROOT)
    except ValueError:
        return path
