"""
Figures and tables of paper.tex, called from sections 6-7 of ``Benchmark.ipynb``;
``put_table`` writes tables to tables/ and, if present, into paper.tex. ``oracle_qini`` recomputes the
oracle Qini (no fitting), which the results CSV does not store.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.image import AxesImage
from matplotlib.ticker import FixedLocator, NullLocator


# cal_point of a constant predictor on the synthetic DGP.
CONSTANT_CAL_POINT = 1.42

# Background tint of good / bad regions.
GOOD_COLOR, BAD_COLOR = '#2ca02c', '#d62728'


def _goodness(ax, good: str, ref: float, axis: str, n: int) -> np.ndarray:
    """Goodness in -1 (bad) .. 1 (good) along one axis, in axes coordinates
    (index 0 = bottom / left); 0 at ``ref``, +-1 at the axis edges."""
    i = 1 if axis == 'y' else 0
    r = 0.5
    if ref is not None:
        pt = (ax.get_xlim()[0], ref) if axis == 'y' else (ref, ax.get_ylim()[0])
        r = float(np.clip((ax.transData + ax.transAxes.inverted()).transform(pt)[i], 0, 1))
    t = np.linspace(0, 1, n)
    v = np.where(t >= r, (t - r) / max(1 - r, 1e-9), (t - r) / max(r, 1e-9))  # signed, -1 .. 1
    return {'up': v, 'down': -v, 'center': 1 - 2 * np.abs(v)}[good]


def _paint(ax, s: np.ndarray, alpha) -> None:
    """Draw a goodness grid ``s`` (rows top -> bottom) as the axes background.
    ``alpha``: one value, or a (good, bad) pair."""
    a_good, a_bad = alpha if isinstance(alpha, tuple) else (alpha, alpha)
    rgba = np.zeros(s.shape + (4,))
    rgba[..., :3] = np.where(s[..., None] > 0, to_rgb(GOOD_COLOR), to_rgb(BAD_COLOR))
    rgba[..., 3] = np.where(s > 0, a_good, a_bad) * np.abs(s) ** 0.8
    img = AxesImage(ax, extent=(0, 1, 0, 1), transform=ax.transAxes, interpolation='bilinear', zorder=0)
    img.set_data(rgba)
    ax.add_image(img)


def _shade(ax, good: str, ref: float = None, axis: str = 'y', alpha: float = 0.08, n: int = 256) -> None:
    """Background gradient, neutral at ``ref`` (None: axis middle), green towards the
    ``good`` side ('up' / 'down' / 'center') and red towards the bad one. Call after
    the limits are final."""
    v = _goodness(ax, good, ref, axis, n)
    _paint(ax, v[::-1, None] if axis == 'y' else v[None], alpha)


def _shade_2d(ax, x_good: str, x_ref: float, y_good: str, y_ref: float,
              alpha=0.08, n: int = 256) -> None:
    """``_shade`` on both axes at once: a point is only as good as its worse axis,
    so green appears only where both metrics are good."""
    gx, gy = _goodness(ax, x_good, x_ref, 'x', n), _goodness(ax, y_good, y_ref, 'y', n)
    _paint(ax, np.minimum(gx[None, :], gy[::-1, None]), alpha)


# --- Synthetic part (results_synthetic.csv) ----------------------------------

def _add_cell(df: pd.DataFrame) -> pd.DataFrame:
    parts = df['dataset'].str.rsplit('_', n=2, expand=True)
    return df.assign(cvr=parts[1].astype(float), conv=parts[2].astype(int))


def _cvr_label(cvr: float) -> str:
    return f'{cvr:.1%}'.replace('.0%', '%')


def load_synthetic(path: str = 'results/results_synthetic.csv') -> pd.DataFrame:
    """Valid result rows (``error`` empty) with ``cvr`` and ``conv`` columns."""
    df = pd.read_csv(path)
    return _add_cell(df[df['error'].isna()])


def _style_conv_axis(ax, convs):
    ax.set_xscale('log')
    ax.set_xticks(convs)
    ax.set_xticklabels([f'{c}' if c < 1000 else f'{c / 1000:g}k' for c in convs],
                       rotation=45, fontsize=8)
    ax.minorticks_off()
    ax.grid(True, color='0.92', lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)


def _style_cal_axis(ax, ylim, ref: float = CONSTANT_CAL_POINT):
    """Log axis for cal_*; ``ref`` = dotted reference line (default: constant
    predictor on the synthetic DGP; None on real data, where no such value exists)."""
    ax.set_yscale('log')
    if ylim is not None:
        ax.set_ylim(*ylim)
    fine = ax.get_ylim()[1] < 10  # call after plotting: fine ticks only on a narrow range
    ticks = [1.2, ref, 2, 3, 4] if ref is not None else [1, 1.1, 1.2, 1.5, 2, 3, 4, 6, 9]
    ax.yaxis.set_major_locator(FixedLocator(ticks if fine else 10.0 ** np.arange(8)))
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_minor_locator(NullLocator())
    if ref is not None:
        ax.axhline(ref, color='0.45', lw=1, ls=':')


# Learner families of the overview figures, keyed by the untuned name ('<l>_tuned' -> '<l>');
# marker = second encoding because the hues cannot all be told apart in a scatter.
LEARNER_FAMILY = {
    'S': 'plug-in', 'S-Qini': 'plug-in', 'T': 'plug-in',
    'Q': 'Q family', 'Q-Simple': 'Q family', 'Q-Simple-Qini': 'Q family', 'Q-Qini': 'Q family',
    'X': 'difference', 'R': 'difference', 'DR': 'difference',
    'DR-S': 'DR direct', 'DR-T': 'DR direct', 'DR-Q': 'DR direct', 'DR-Q-Simple': 'DR direct',
    'DR-S log': 'DR log', 'DR-T log': 'DR log', 'DR-Q log': 'DR log', 'DR-Q-Simple log': 'DR log',
    'EP': 'EP',
}

FAMILY_STYLE = {'plug-in': ('#2a78d6', 'o'), 'Q family': ('#eb6834', 's'), 'DR direct': ('#1baf7a', 'D'),
                'difference': ('#e34948', '^'), 'DR log': ('#6250d6', 'v'), 'EP': ('#c2378f', 'P')}

# All tuned learners (tuned_params rows), EP included.
LEARNERS_TUNED = tuple(l + '_tuned' for l in LEARNER_FAMILY)


def _base(learner: str) -> str:
    return learner.removesuffix('_tuned')


def _panel_data(df: pd.DataFrame, panels: tuple, cvrs: tuple, learners: tuple) -> pd.DataFrame:
    """Rows of ``learners`` with a ``panel`` column: the converter count where the data have
    ``cvr``/``conv`` (synthetic), else the dataset (one CVR, cvr = 0)."""
    d = df[df['learner'].isin(learners)]
    d = d.assign(panel=d['conv']) if 'cvr' in d else d.assign(panel=d['dataset'], cvr=0.0)
    if cvrs is not None:
        d = d[d['cvr'].isin(cvrs)]
    return d[d['panel'].isin(panels)]


def _panel_grid(n: int, ncols: int, figsize: tuple, sharey: bool = True):
    """Shared-x grid with ``n`` panels (unused slots hidden); returns fig, list of axes."""
    ncols = min(n, ncols)
    fig, axes = plt.subplots(-(-n // ncols), ncols, figsize=figsize, sharex=True, sharey=sharey, squeeze=False)
    axes = list(axes.flat)
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def _panel_title(panel, cvrs: list) -> str:
    if not isinstance(panel, (int, np.integer)):
        return str(panel)
    span = _cvr_label(cvrs[0]) + ('' if len(cvrs) == 1 else f' to {_cvr_label(cvrs[-1])}')
    return f'{panel:,} training converters (CVR {span})'


def plot_bias_vs_error(df: pd.DataFrame, panels: tuple = (200, 3200), cvrs: tuple = (0.002, 0.01, 0.05, 0.2),
                       learners: tuple = LEARNERS_TUNED, cal: str = 'cal_point',
                       label: tuple = ('S', 'Q-Simple', 'T', 'X', 'R', 'DR', 'DR-T', 'DR-S', 'DR-Q',
                                       'DR-T log', 'EP'),
                       err_max: float = 2, x_range: tuple = (-1, 0.5), err_min: float = None,
                       cal_ref: float = CONSTANT_CAL_POINT, ncols: int = 3, figsize: tuple = (11, 4.4)) -> plt.Figure:
    """Two ways to lose calibration: per learner and panel (converter count, or dataset
    without a ``cvr`` column), median level bias (x, column ``cal`` with 'cal' -> 'bias')
    against median mean |log error| (y, log). y = |x| is the floor (level error only).
    Points above ``err_max`` or outside ``x_range`` are pinned to the edge as open markers;
    ``err_min``: lower y limit (None: from the data); only ``label`` (untuned names) gets
    text; ``cal_ref``: constant-predictor line (None: none)."""
    d = _panel_data(df, panels, cvrs, learners)
    d = d.assign(e=np.log(d[cal]), b=d[cal.replace('cal', 'bias', 1)])
    g = d.groupby(['learner', 'panel']).agg(b=('b', 'median'), e=('e', 'median')).reset_index()
    fig, axes = _panel_grid(len(panels), ncols, figsize)
    for ax, panel in zip(axes, panels):
        xs = np.linspace(*x_range, 401)
        ax.plot(xs, np.abs(xs), color='0.45', lw=1, ls=':')
        if cal_ref is not None:
            ax.axhline(np.log(cal_ref), color='0.75', lw=0.8, ls='--')
            ax.text(x_range[0], np.log(cal_ref) * 1.08, 'constant predictor', fontsize=7, color='0.45')
        for _, r in g[g['panel'] == panel].iterrows():
            color, marker = FAMILY_STYLE[LEARNER_FAMILY[_base(r['learner'])]]
            off = not (r['e'] <= err_max and x_range[0] <= r['b'] <= x_range[1])
            x = np.clip(r['b'], *x_range) if np.isfinite(r['b']) else x_range[1]
            y = err_max if off else r['e']
            ax.scatter(x, y, s=36, marker=marker, zorder=3, linewidths=1.2,
                       facecolors='none' if off else color, edgecolors=color)
            if _base(r['learner']) in label:
                ax.annotate(_base(r['learner']), (x, y), xytext=(4, 2), textcoords='offset points',
                            fontsize=7, color='0.25')
        ax.set_yscale('log')
        ax.set_ylim(err_min or g['e'][g['e'] > 0].min() / 1.5, err_max * 1.6)
        ax.set_xlim(x_range[0] - 0.05 * np.ptp(x_range), x_range[1] + 0.15 * np.ptp(x_range))
        ax.set_title(_panel_title(panel, sorted(d.loc[d['panel'] == panel, 'cvr'].unique())), fontsize=10)
        ax.set_xlabel(r'level bias: median of mean $\Delta$')
        ax.grid(True, color='0.92', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        _shade(ax, 'down', None if cal_ref is None else np.log(cal_ref))
    axes[0].set_ylabel(r'error: median of mean $|\Delta|$ (log)')
    shown = {LEARNER_FAMILY[_base(l)] for l in g['learner']}
    fams = [f for f in FAMILY_STYLE if f in shown]
    for fam in fams:
        axes[0].scatter([], [], color=FAMILY_STYLE[fam][0], marker=FAMILY_STYLE[fam][1], label=fam)
    axes[0].scatter([], [], facecolors='none', edgecolors='0.4', marker='o', label='off scale (pinned)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=len(fams) + 1,
               frameon=False, bbox_to_anchor=(0.5, 1 + 0.13 / figsize[1]), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.31 / figsize[1]))  # legend band of constant height
    return fig


# Plug-in and Q-family learners, grey in plot_syn_learners (no difference-to-ratio recovery).
GREY_LEARNERS = ('S', 'S-Qini', 'T', 'Q', 'Q-Simple', 'Q-Simple-Qini', 'Q-Qini', 'DR-Q-Simple', 'DR-Q-Simple log')


# Per-learner (colour, line style) of plot_syn_learners, keyed by the untuned name:
# family hue, shade + style tell the members apart.
LEARNER_STYLE = {
    'S': ('0.2', '-'), 'S-Qini': ('0.2', ':'), 'T': ('0.45', '--'), 'Q': ('0.6', ':'), 'Q-Simple': ('0.6', '-'),
    'Q-Simple-Qini': ('0.6', '--'), 'Q-Qini': ('0.75', '--'),
    'DR-Q-Simple': ('0.35', '-.'), 'DR-Q-Simple log': ('0.5', (0, (1, 1))),
    'X': ('#e34948', '-'), 'R': ('#a32524', '--'), 'DR': ('#f29a99', ':'),
    'DR-S': ('#1baf7a', '-'), 'DR-T': ('#0d6e4b', '--'), 'DR-Q': ('#6fd8af', ':'),
    'DR-S log': ('#6250d6', '-'), 'DR-T log': ('#36289a', '--'), 'DR-Q log': ('#a59bec', ':'),
    'EP': ('#c2378f', '-'),
}

# Line colour and legend text (if more than three members are shown) per colour group.
GROUP_STYLE = {'grey': ('0.45', 'S, T, Q family'), 'difference': ('#e34948', 'X, R, AIPW-DR'),
               'DR direct': ('#1baf7a', 'DR-S/T/Q direct'), 'DR log': ('#6250d6', 'DR-S/T/Q log'),
               'EP': ('#c2378f', 'EP')}

# Hand-placed label offsets (points[, horizontal alignment]) where default labels collide,
# keyed by (panel, untuned name); to be set from the tuned figures.
LABEL_OFFSET = {}

# Default learners of plot_syn_learners: every tuned learner except the Qini-tuned ones.
LEARNERS_DEFAULT = tuple(l for l in LEARNERS_TUNED if 'Qini' not in l)

# Main-text subset: S, T, Q-Simple, one member per other family, and EP.
LEARNERS_MAIN = ('S_tuned', 'T_tuned', 'Q-Simple_tuned', 'X_tuned', 'DR-S_tuned', 'DR-S log_tuned', 'EP_tuned')

# Qini at which the background of plot_syn_learners turns from red to green: half the oracle's 0.83.
LEARNERS_QINI_REF = 0.83 / 2

# x ticks of plot_syn_learners, in cal_point units.
LEARNERS_TICKS = (1.02, 1.05, 1.1, 1.2, 1.3, 1.5, 2, 3, 5, 10, 100, 1e4)


def plot_syn_learners(df: pd.DataFrame, panels: tuple = (200, 3200), cvrs: tuple = None,
                      learners: tuple = LEARNERS_DEFAULT, label: dict = None, qini: str = 'qini_ratio',
                      cal: str = 'cal_point', cal_ref: float = CONSTANT_CAL_POINT,
                      qini_ref: float = LEARNERS_QINI_REF, xlim: tuple = (None, 2), ylim: tuple = (0.3, None),
                      sharey: bool = True, ncols: int = 3, figsize: tuple = (11, 4.4)) -> plt.Figure:
    """Mean ``qini`` (y) against the geometric-mean ``cal`` (x, double log), one panel per
    converter count (or per dataset if ``df`` has no ``cvr`` column: one point per learner),
    one line per learner through its CVRs, open marker at the lowest. ``xlim`` (cal units)
    and ``ylim``: axis limits (None: from the data); values beyond are pinned to the edge
    ('>' right, 'v' bottom, '^' top). ``label``: panel -> learners named at their lowest-CVR marker
    (default all); ``cal_ref``/``qini_ref``: constant-predictor line and background (None: none)."""
    d = _panel_data(df, panels, cvrs, learners)
    label = label or {p: learners for p in panels}
    g = (d.assign(lc=np.log(d[cal])).groupby(['learner', 'panel', 'cvr'])
         .agg(q=(qini, 'mean'), c=('lc', 'mean')).reset_index())  # c = log of the geometric mean
    fin = g['c'][np.isfinite(g['c'])]
    lo = np.log(xlim[0]) if xlim[0] else min(np.log(1.15), fin.min() / 1.15)
    hi = np.log(xlim[1]) if xlim[1] else 1.3 * fin.max()
    ylo, yhi = ylim
    fig, axes = _panel_grid(len(panels), ncols, figsize, sharey)
    for ax, panel in zip(axes, panels):
        part = g[g['panel'] == panel]
        for learner, p in part.groupby('learner'):
            p = p.sort_values('cvr')
            base = _base(learner)
            color, ls = LEARNER_STYLE[base]
            z = 2 if base in GREY_LEARNERS else 3
            x, y = p['c'].clip(upper=hi), p['q'].clip(ylo, yhi)  # pinned to the edges
            ax.plot(x, y, color=color, ls=ls, lw=1.8, zorder=z)
            ax.plot(x.iloc[0], y.iloc[0], 'o', color=color, ms=7, mfc='white', mew=1.4, zorder=z + 2)
            for m, out in (('>', p['c'] > hi), ('v', p['q'] < (ylo if ylo is not None else -np.inf)),
                           ('^', p['q'] > (yhi if yhi is not None else np.inf))):
                if out.any():  # (an empty unclipped line would break tight_layout)
                    ax.plot(x[out], y[out], m, color=color, ms=6, zorder=z + 3, clip_on=False)
            if learner in label.get(panel, ()):
                off = LABEL_OFFSET.get((panel, base), (5, -3))
                ax.annotate(base, (x.iloc[0], y.iloc[0]), xytext=off[:2], textcoords='offset points',
                            fontsize=7, color=color if z == 3 else '0.25', va='top',
                            ha=off[2] if len(off) > 2 else 'left')
        if cal_ref is not None:
            ax.axvline(np.log(cal_ref), color='0.45', lw=1, ls=':')
            ax.text(np.log(cal_ref), 0.02, ' constant', fontsize=7.5, color='0.45',
                    transform=ax.get_xaxis_transform())
        ax.set_xscale('log')
        ticks = [t for t in LEARNERS_TICKS if lo <= np.log(t) <= hi]
        ax.set_xticks([np.log(t) for t in ticks], [f'{t:g}' if t < 1e3 else f'$10^{{{np.log10(t):.0f}}}$' for t in ticks])
        ax.minorticks_off()
        ax.set_title(_panel_title(panel, sorted(part['cvr'].unique())), fontsize=10)
        ax.set_xlabel('calibration error (geometric mean)')
        ax.grid(True, color='0.92', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes:
        ax.set_xlim(lo, hi * 1.04)
        ax.set_ylim(None if ylo is None else ylo - 0.015, None if yhi is None else yhi + 0.015)
    if cal_ref is not None and qini_ref is not None:
        for ax in axes:
            _shade_2d(ax, 'down', np.log(cal_ref), 'up', qini_ref, alpha=(0.25, 0.08))
    for ax in axes[:-1]:  # x label only on the lowest panel of each column
        if any(b.get_position().x0 == ax.get_position().x0 and b.get_position().y0 < ax.get_position().y0
               for b in axes):
            ax.set_xlabel('')
    axes[0].set_ylabel('Qini (mean)')
    groups = {}  # colour group -> members shown
    for b in (_base(l) for l in learners if l in set(g['learner'])):
        groups.setdefault('grey' if b in GREY_LEARNERS else LEARNER_FAMILY[b], []).append(b)
    handles = [plt.Line2D([], [], color=c, lw=2, label=', '.join('AIPW-DR' if m == 'DR' else m for m in groups[k])
                          if len(groups[k]) <= 3 else name)
               for k, (c, name) in GROUP_STYLE.items() if k in groups]
    handles += [plt.Line2D([], [], color='0.3', marker='o', mfc='white', ls='', ms=7, label='lowest CVR'),
                plt.Line2D([], [], color='0.3', marker='>', ls='', ms=5, label='off scale (pinned)')]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1 + 0.18 / figsize[1]), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.31 / figsize[1]))  # legend band of constant height
    return fig


# (learner, colour, marker, legend label) of the tuning figures: all solid; untuned S as grey
# reference; S variants told apart by lightness and marker (palette checked for CVD).
TUNING_MAIN = (('S', '0.55', 'o', 'S untuned'), ('S_tuned', '#6aa3e8', 'o', 'S log-loss'),
               ('S-Qini_tuned', '#1d4f91', '^', 'S Qini'), ('T_tuned', '#1baf7a', 's', 'T log-loss'),
               ('Q-Simple_tuned', '#eb6834', 'D', 'Q-Simple log-loss'))
# Same with Q in place of Q-Simple (unknown propensity, synthconf).
TUNING_CONF = tuple((l.replace('Q-Simple', 'Q'), c, m, n.replace('Q-Simple', 'Q')) for l, c, m, n in TUNING_MAIN)


def _tuning_lines(axes, df: pd.DataFrame, cols: tuple, corridor: tuple, lines: tuple = TUNING_MAIN):
    """The ``TUNING_MAIN`` lines in three axes against ``conv``: mean Qini, geometric-mean
    calibration error and share of runs whose slope lies in ``corridor`` (``cols`` = the
    three columns). Learners without rows are skipped; untuned lines thinner and lighter."""
    q, c, s = cols
    for learner, color, marker, name in lines:
        p = df[df['learner'] == learner]
        if p.empty:
            continue
        series = (p.groupby('conv')[q].mean(), np.exp(np.log(p[c]).groupby(p['conv']).mean()),
                  p[s].between(*corridor).groupby(p['conv']).mean())
        faint = dict(lw=1.2) if 'untuned' in name else dict(lw=1.8)
        for ax, v in zip(axes, series):
            ax.plot(v.index, v.values, color=color, marker=marker, ms=5, label=name, **faint)


def _tuning_legend(fig, ax, top: float, rename: tuple = None, lines: tuple = TUNING_MAIN):
    """Legend of the ``lines`` in ``ax``, one row in their order. ``rename`` = (old, new)
    substring of the labels."""
    handles, labels = ax.get_legend_handles_labels()
    names = [t[3] for t in lines]
    pairs = sorted((names.index(l), h, l) for h, l in zip(handles, labels) if l in names)
    labels = [l.replace(*rename) if rename else l for _, _, l in pairs]
    fig.legend([h for _, h, _ in pairs], labels, loc='upper center', ncol=len(pairs),
               frameon=False, bbox_to_anchor=(0.5, top), handlelength=2.5, fontsize=8.5)


def plot_syn_tuning_main(df: pd.DataFrame, oracle: pd.DataFrame = None, corridor: tuple = (0.8, 1.25),
                         figsize: tuple = (11.5, 4), lines: tuple = TUNING_MAIN,
                         cal_ylim: tuple = (1.05, 3.2)) -> plt.Figure:
    """S, T and Q-Simple (``lines``) x {untuned, log-loss, Qini}, pooled over CVRs: mean Qini,
    geometric-mean cal_point and share of runs with slope_point in ``corridor``
    (no SE bands: learners share every split, differences need paired tests)."""
    convs = sorted(df['conv'].unique())
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    _tuning_lines(axes, df, ('qini_ratio', 'cal_point', 'slope_point'), corridor, lines)
    if oracle is not None:
        o = oracle.groupby('conv')['qini_ratio'].mean()
        axes[0].plot(o.index, o.values, color='0.45', lw=1, ls='--')
        axes[0].text(convs[0], o.iloc[0] + 0.02, 'oracle', fontsize=7.5, color='0.45')
    axes[0].axhline(0, color='0.45', lw=0.8)
    _style_cal_axis(axes[1], cal_ylim)
    axes[1].text(convs[-1], CONSTANT_CAL_POINT * 0.985, 'constant', fontsize=7.5, color='0.45', ha='right', va='top')
    axes[2].set_ylim(-0.03, 1.03)
    titles = ('Ranking', 'Calibration error', f'Right spread: slope in [{corridor[0]:g}, {corridor[1]:g}]')
    ylabels = ('Qini (mean)', r'cal$_\mathrm{point}$ (geometric mean, log)', 'share of runs')
    for ax, title, ylabel in zip(axes, titles, ylabels):
        _style_conv_axis(ax, convs)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
    _shade(axes[0], 'up', LEARNERS_QINI_REF)
    _shade(axes[1], 'down', CONSTANT_CAL_POINT)
    _shade(axes[2], 'up', 0.5)
    _tuning_legend(fig, axes[0], 1.0, lines=lines)
    fig.supxlabel('training converters', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# (name, colour, marker, tuned learners) of the spread figure; palette checked for CVD
# (one pair in the 6-8 band -> markers and direct labels as second encoding).
SPREAD_GROUPS = (
    ('Q-Simple, Q, T, EP', '#eb6834', 'D', ('Q-Simple_tuned', 'Q_tuned', 'T_tuned', 'EP_tuned')),
    ('S log-loss', '#6aa3e8', 'o', ('S_tuned',)),
    ('Qini-tuned', '#1d4f91', '^', ('S-Qini_tuned', 'Q-Simple-Qini_tuned')),
    ('X, R, AIPW-DR', '#e34948', 'v', ('X_tuned', 'R_tuned', 'DR_tuned')),
    ('DR direct', '#1baf7a', 's', ('DR-S_tuned', 'DR-T_tuned', 'DR-Q_tuned', 'DR-Q-Simple_tuned')),
    ('DR log', '#6250d6', 'P', ('DR-S log_tuned', 'DR-T log_tuned', 'DR-Q log_tuned', 'DR-Q-Simple log_tuned')))


def plot_syn_spread(df: pd.DataFrame, style: str = 'lines', corridor: tuple = (0.8, 1.25),
                    figsize: tuple = (11, 4.2)) -> plt.Figure:
    """Share of runs with slope_point in ``corridor`` against ``conv``, pooled over CVRs.
    ``style`` 'lines': one line per learner in its group colour (members by line style,
    legend: one column per group); 'band': group mean with min-max band over its members."""
    convs = sorted(df['conv'].unique())
    share = df['slope_point'].between(*corridor).groupby([df['learner'], df['conv']]).mean()
    rows = max(len(g[3]) for g in SPREAD_GROUPS) if style == 'lines' else 1
    fig, ax = plt.subplots(figsize=figsize)
    handles = []
    for name, color, marker, members in SPREAD_GROUPS:
        m = [l for l in members if l in share.index.get_level_values(0)]
        w = share.loc[m].unstack(0).reindex(convs)
        if style == 'band':
            ax.fill_between(convs, w.min(axis=1), w.max(axis=1), color=color, alpha=0.15, lw=0)
            handles += ax.plot(convs, w.mean(axis=1), color=color, marker=marker, ms=6, lw=2, label=name)
            continue
        for k, l in enumerate(m):
            handles += ax.plot(convs, w[l], color=color, marker=marker, ms=5, lw=1.6,
                               ls=('-', '--', ':', '-.')[k], label=TABLE_NAMES.get(l, _base(l)))
        handles += [plt.Line2D([], [], ls='', label=' ')] * (rows - len(m))  # pad the column
    _style_conv_axis(ax, convs)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel(f'share of runs with slope in [{corridor[0]:g}, {corridor[1]:g}]')
    ax.set_xlabel('training converters')
    _shade(ax, 'up', 0.5)
    top = 1 - (0.12 + 0.2 * rows) / figsize[1]
    fig.legend(handles=handles, loc='upper center', ncol=len(SPREAD_GROUPS), frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, top))
    return fig


# --- Real data: shared helpers ----------------------------------------------

def _tuning_dataset_lines(row, df: pd.DataFrame, by: str, names: list, cols: tuple, corridor: tuple,
                          cal_max: float = None, starred: set = (), qini_ref: float = 0, lines: tuple = TUNING_MAIN):
    """``lines`` over the datasets ``names`` (equidistant, '*' for ``starred``): mean
    ``cols[0]``, geometric mean ``cols[1]`` (pinned to ``cal_max`` as open marker) and
    share of runs with ``cols[2]`` in ``corridor``."""
    q, c, s = cols
    for learner, color, marker, name in lines:
        p = df[df['learner'] == learner]
        if p.empty:
            continue
        g = p[by].astype(str)
        share = p[s].between(*corridor).groupby(g).mean().where(p[s].notna().groupby(g).any())
        series = (p.groupby(g)[q].mean(), np.exp(np.log(p[c]).groupby(g).mean()), share)
        x = np.arange(len(names))
        lw = 1.2 if 'untuned' in name else 1.8
        for k, (ax, v) in enumerate(zip(row, series)):
            y = v.reindex(names).to_numpy()
            over = np.zeros(len(y), bool)
            if k == 1 and cal_max is not None:
                over = y > cal_max
                y = np.minimum(y, cal_max)
            ax.plot(x, y, color=color, lw=lw, marker=marker, ms=5, markevery=list(np.flatnonzero(~over)),
                    label=name)
            ax.plot(x[over], y[over], ls='none', marker=marker, ms=6, mfc='white', mec=color)
    for ax in row:
        ax.set_xticks(range(len(names)), [f'{n}{"*" if n in starred else ""}' for n in names], fontsize=7.5)
        ax.set_xlim(-0.4, len(names) - 0.6)
        ax.grid(True, axis='y', color='0.92', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
    row[0].axhline(0, color='0.45', lw=0.8)
    _style_cal_axis(row[1], None if cal_max is None else (None, cal_max * 1.04), ref=None)
    row[2].set_ylim(-0.03, 1.03)
    _shade(row[0], 'up', qini_ref)
    _shade(row[1], 'down')
    _shade(row[2], 'up', 0.5)


def _tuning_titles(axes, corridor: tuple):
    for ax, title in zip(axes, ('Ranking', 'Calibration error',
                                f'Right spread: slope in [{corridor[0]:g}, {corridor[1]:g}]')):
        ax.set_title(title, fontsize=10)


# --- Randomized part (results_rct.csv) ---------------------------------------
# Seeds share test units (and, on pool-sized cells, training rows) -> corrected
# resampled t-test, factor rho / (1 - rho) from the s_test diagnostic (stest.py),
# else the classic Nadeau-Bengio factor n_test / n_train = 0.25.

RCT_NB = 0.25
STEST_SUMMARY = 'results/stest_summary.csv'
_STEST_METRIC = {('qini_ratio', False): 'qini_ratio', ('cal_binned', True): 'log_cal_binned'}


def nb_factors(metric: str, log: bool, path: str = STEST_SUMMARY) -> dict:
    """{dataset: rho / (1 - rho)} from the s_test diagnostic (stest.py), the
    largest over the learner pairs; uncovered cells (pool-sized ``*_all``) are
    missing (``table_full`` then uses ``RCT_NB``)."""
    if not os.path.exists(path) or (metric, log) not in _STEST_METRIC:
        return {}
    s = pd.read_csv(path)
    return s[s['metric'] == _STEST_METRIC[(metric, log)]].groupby('dataset')['nb_factor'].max().to_dict()


# Display order of the randomized datasets: ascending test-set converters.
RCT_ORDER = ['H(Conv)', 'Twins', 'H(Vis)', 'Lenta', 'Criteo', 'MegaFon', 'X5']


def _add_rct_cell(df: pd.DataFrame) -> pd.DataFrame:
    from datasets import _RCT_POOL_CONVERTERS
    base, lvl = df['dataset'].str.rsplit('_', n=1, expand=True).T.to_numpy()
    conv = [_RCT_POOL_CONVERTERS[b] if l == 'all' else int(l) for b, l in zip(base, lvl)]
    return df.assign(base=pd.Categorical(base, RCT_ORDER, ordered=True), lvl=lvl, conv=conv)


def load_rct(path: str = 'results/results_rct.csv') -> pd.DataFrame:
    """Valid result rows (``error`` empty) with ``base``, ``lvl`` ('12800' or
    'all' = whole pool) and ``conv`` columns."""
    df = pd.read_csv(path)
    return _add_rct_cell(df[df['error'].isna()])


def _bases(df: pd.DataFrame) -> list:
    return [b for b in df['base'].cat.categories if b in set(df['base'])]


def rct_factors(df: pd.DataFrame, metric: str, log: bool) -> dict:
    """{base: rho / (1 - rho)} from ``nb_factors``; uncovered bases are missing (``table_full`` then uses ``RCT_NB``)."""
    f = nb_factors(metric, log)
    cell = df.groupby('base', observed=True)['dataset'].first()
    return {str(b): f[ds] for b, ds in cell.items() if ds in f}


# (learner, colour, marker, legend label) of the RCT figure (palette checked for CVD).
RCT_LINES = (('S-Qini_tuned', '#257de0', '^', 'S Qini'), ('R_tuned', '#e6aa00', 'v', 'R'),
             ('Q-Simple_tuned', '#eb6834', 'D', 'Q-Simple'), ('T_tuned', '#1baf7a', 's', 'T'),
             ('EP_tuned', '#c2378f', 'P', 'EP'))


def plot_rct_tuning(df: pd.DataFrame, corridor: tuple = (0.8, 1.25), cal_max: float = 2.0,
                    figsize: tuple = (11.5, 3.8), lines: tuple = RCT_LINES) -> plt.Figure:
    """``lines`` as in ``plot_syn_tuning_main`` on the randomized datasets (whole pool starred),
    in ``RCT_ORDER``; Qini as a share of the best learner's mean Qini shown on that dataset."""
    df = df[df['learner'].isin([t[0] for t in lines])]
    names = [str(b) for b in _bases(df)]
    best = df.groupby(['base', 'learner'], observed=True)['qini_ratio'].mean().groupby('base', observed=True).max()
    df = df.assign(qini_share=df['qini_ratio'] / df['base'].map(best).astype(float))
    starred = set(df.loc[df['lvl'] == 'all', 'base'].astype(str))
    fig, row = plt.subplots(1, 3, figsize=figsize)
    _tuning_dataset_lines(row, df, 'base', names, ('qini_share', 'cal_binned', 'slope_binned'),
                          corridor, cal_max, starred, qini_ref=0.5, lines=lines)
    _tuning_titles(row, corridor)
    for ax, ylabel in zip(row, ('Qini / best variant shown', r'cal$_\mathrm{binned}$ (geometric mean, log)',
                                'share of seeds')):
        ax.set_ylabel(ylabel)
    _tuning_legend(fig, row[0], 1.0, lines=lines)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


# --- Observational part (results_obs.csv) -----------------------------------
# The *_ipw columns reweight with 1/e_hat (same LightGBM nuisance as the
# learners); train overlap across seeds -> factor 0.25.

def load_obs(path: str = 'results/results_obs.csv') -> pd.DataFrame:
    """Valid result rows (``error`` empty)."""
    df = pd.read_csv(path)
    return df[df['error'].isna()]


# --- Appendix tables ----------------------------------------------------------
# Learner groups of the untuned tables: plug-in, Q family, difference-based,
# direct-scale and log-scale augmentations, EP.
UNTUNED_GROUPS = (('S', 'T'), ('Q', 'Q-Simple'), ('X', 'R', 'DR'),
                  ('DR-S', 'DR-T', 'DR-Q', 'DR-Q-Simple'), ('DR-S log', 'DR-T log', 'DR-Q log', 'DR-Q-Simple log'),
                  ('EP',))
# Main tables: every tuned learner, same groups (S and Q family also tuned on Qini).
TABLE_GROUPS = ((('S_tuned', 'S-Qini_tuned', 'T_tuned'),
                 ('Q-Simple_tuned', 'Q-Simple-Qini_tuned', 'Q_tuned', 'Q-Qini_tuned'))
                + tuple(tuple(l + '_tuned' for l in g) for g in UNTUNED_GROUPS[2:]))
TABLE_NAMES = {'S_tuned': 'S (log-loss)', 'S-Qini_tuned': 'S (Qini)', 'Q-Simple_tuned': 'Q-Simple (log-loss)',
               'Q-Simple-Qini_tuned': 'Q-Simple (Qini)', 'Q_tuned': 'Q (log-loss)', 'Q-Qini_tuned': 'Q (Qini)'}
# Untuned tables: dagger = differs from its (log-loss) tuned version.
TUNED_OF = {l: l + '_tuned' for g in UNTUNED_GROUPS for l in g}


def _name(learner: str) -> str:
    return TABLE_NAMES.get(learner) or {'DR': 'AIPW-DR'}.get(_base(learner), _base(learner))


def _fmt_cal(v: float) -> str:
    if not np.isfinite(v):
        return r'$\infty$'
    if v >= 1000:
        return r'$10^{%d}$' % round(np.log10(v))
    return f'{v:.2f}'


def table_full(df: pd.DataFrame, by: str, cols: list, metric: str, log: bool = False,
               slope: str = None, factors: dict = None, corridor: tuple = (0.8, 1.25),
               groups: tuple = TABLE_GROUPS, ref: dict = None) -> str:
    """LaTeX tabular: one row per learner (``groups``), one column per ``cols`` value of ``by``.
    Mean ``metric`` (geometric if ``log``); below it the corrected SE, or with ``slope`` the
    share of seeds in ``corridor``. Bold: the best and every learner not significantly worse;
    dagger: differs from ``ref[learner]``. Significant: paired over (dataset, seed),
    |t| > 2 with Var = s^2 (1/J + f), f from ``factors`` or RCT_NB."""
    ref = ref or {}
    shown = [l for g in groups for l in g]
    df = df[df['learner'].isin(shown + [ref[l] for l in shown if l in ref])]  # refs: daggers only
    key = df[by].astype(str)
    v = (np.log(df[metric]) if log else df[metric]).replace(-np.inf, np.nan)
    g = v.groupby([df['learner'], key])
    mean = g.mean().unstack()
    f = pd.Series({c: (factors or {}).get(c, RCT_NB) for c in cols})
    if slope:
        s = df[slope]
        second = s.between(*corridor).groupby([df['learner'], key]).mean().where(
            s.notna().groupby([df['learner'], key]).any()).unstack()
    else:
        second = g.std().unstack() * np.sqrt(1 / g.count().unstack() + f)
    wide = v.groupby([df['learner'], key, df['dataset'], df['seed']]).first().unstack('learner')
    present = [l for l in shown if l in mean.index]
    finite = mean.loc[present].where(np.isfinite(mean.loc[present]))
    best = finite.idxmin() if log else finite.idxmax()

    def sig(a, b, c):  # paired difference of a and b significant in column c
        d = (wide[a] - wide[b]).xs(c, level=0).replace([np.inf, -np.inf], np.nan).dropna()
        return len(d) > 1 and abs(d.mean()) > 2 * d.std() * np.sqrt(1 / len(d) + f[c])

    lines = [r'\begin{tabular}{l|' + 'r' * len(cols) + '}', r'\hline',
             'Learner & ' + ' & '.join(cols) + r' \\']
    for group in groups:
        group = [l for l in group if l in present]
        if group:
            lines.append(r'\hline')
        for l in group:
            main, small = [], []
            for c in cols:
                m = mean.loc[l].get(c, np.nan)
                if np.isnan(m):
                    main.append('--')
                    small.append('')
                    continue
                txt = _fmt_cal(np.exp(m)) if log else f'{m:.3f}'.replace('-', '$-$')
                b = best.get(c)
                worse = isinstance(b, str) and (m > mean.loc[b, c] if log else m < mean.loc[b, c])
                if np.isfinite(m) and isinstance(b, str) and not (worse and sig(l, b, c)):
                    txt = r'\textbf{' + txt + '}'
                if l in ref and ref[l] in wide.columns and sig(l, ref[l], c):
                    txt += r'$^\dagger$'
                main.append(txt)
                x = second.loc[l].get(c, np.nan)
                small.append('--' if np.isnan(x) else (f'{x:.0%}'.replace('%', r'\%') if slope else f'({x:.3f})'))
            lines.append(_name(l) + ' & ' + ' & '.join(main) + r' \\')
            lines.append(' & ' + ' & '.join(r'\scriptsize ' + t for t in small) + r' \\[2pt]')
    return '\n'.join(lines + [r'\hline', r'\end{tabular}'])


def put_table(tabular: str, label: str, tex_path: str = 'paper.tex', out_dir: str = 'tables') -> None:
    r"""Write ``tabular`` to ``out_dir/<label>.tex`` (':' -> '_'); if ``tex_path``
    exists and has ``\label{label}``, also replace the ``tabular`` after it
    (caption, label and size commands stay as written; line endings kept)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, label.replace(':', '_') + '.tex'), 'w', encoding='utf-8') as f:
        f.write(tabular + '\n')
    if not os.path.exists(tex_path):
        return
    with open(tex_path, encoding='utf-8', newline='') as f:
        s = f.read()
    if r'\label{%s}' % label not in s:
        return
    start = s.index(r'\begin{tabular}', s.index(r'\label{%s}' % label))
    end = s.index(r'\end{tabular}', start) + len(r'\end{tabular}')
    nl = '\r\n' if '\r\n' in s else '\n'
    with open(tex_path, 'w', encoding='utf-8', newline='') as f:
        f.write(s[:start] + tabular.replace('\n', nl) + s[end:])


# --- Dataset and search-space tables (Sec. 5.1, Appendix B) -------------------

DATASET_INFO = {  # table label, domain
    'H(Conv)': (r'H(Conv) \citep{hillstrom2008}', 'Email'),
    'Twins': (r'Twins$^\dagger$ \citep{louizos2017}', 'Neonatal'),
    'Criteo': (r'Criteo \citep{diemert2018}', 'E-commerce'),
    'Lenta': (r'Lenta \citeyearpar{lenta2021}', 'Grocery'),
    'H(Vis)': (r'H(Vis) \citep{hillstrom2008}', 'Email'),
    'MegaFon': (r'MegaFon \citeyearpar{megafon2019}', 'Telecom'),
    'X5': (r'X5 Retail \citeyearpar{x5retail2020}', 'Retail'),
    'Cattaneo': (r'Cattaneo \citep{cattaneo2010}', 'Birthweight'),
    'NHEFS': (r'NHEFS \citep{hernan2020}', 'Smoking'),
    'JTPA': (r'JTPA$^\dagger$ \citep{abadie2002}', 'Job training'),
    'RHC': (r'RHC \citep{connors1996rhc}', 'Medical'),
}


def dataset_stats(names: list, seeds: list) -> pd.DataFrame:
    """Size, conversion rate and treated share of the full data. Twins
    simulates W per seed -> mean over ``seeds``; the other datasets do not
    depend on the seed."""
    from datasets import get_dataset
    rows = []
    for name in names:
        ds = [get_dataset(name, random_state=s) for s in (seeds if name == 'Twins' else seeds[:1])]
        rows.append(dict(dataset=name, n=len(ds[0].Y), cvr=np.mean([d.Y.mean() for d in ds]),
                         treat=np.mean([d.W.mean() for d in ds])))
    return pd.DataFrame(rows).set_index('dataset')


def _fmt_n(n: int) -> str:
    return f'{n / 1e6:.1f}M' if n >= 1e6 else f'{n / 1e3:.0f}k' if n >= 1e4 else f'{n / 1e3:.1f}k'


def table_datasets(stats: pd.DataFrame, converters: dict = None, test_cap: int = None) -> str:
    """Dataset table: n, conversion rate, treated share, training-pool converters
    (if given), expected test-set converters (if ``test_cap``: 20% split capped at
    ``test_cap`` units), domain; rows in the order of ``stats``."""
    fmt = lambda v: f'{v:,}'.replace(',', '{,}')
    head = ['Dataset', '$n$', 'CVR', 'Treat.'] + (['Converters'] if converters else []) \
        + (['Test'] if test_cap else []) + ['Domain']
    lines = [r'\begin{tabular}{lrrr%sl}' % ('r' * (bool(converters) + bool(test_cap))), r'\toprule',
             ' & '.join(head) + r' \\', r'\midrule']
    for name, r in stats.iterrows():
        label, domain = DATASET_INFO[name]
        cells = [label, _fmt_n(r['n']), f"{100 * r['cvr']:.1f}\\%", f"{100 * r['treat']:.1f}\\%"]
        if converters:
            cells.append(fmt(converters[name]))
        if test_cap:
            cells.append(fmt(int(round(min(round(0.2 * r['n']), test_cap) * r['cvr']))))
        lines.append(' & '.join(cells + [domain]) + r' \\')
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}'])


def _fmt_bound(v: float) -> str:
    e = np.log10(v)
    return '$10^{%d}$' % round(e) if v < 1 and abs(e - round(e)) < 1e-9 else f'${v:g}$'


def table_search_space() -> str:
    """Search-space table from ``tune.SEARCH_SPACE``."""
    from tune import SEARCH_SPACE
    lines = [r'\begin{tabular}{ll}', r'\toprule', r'Hyperparameter & Range \\', r'\midrule']
    for name, (_, lo, hi, log) in SEARCH_SPACE.items():
        rng = f'{_fmt_bound(lo)}--{_fmt_bound(hi)}' + (r' ($\log$)' if log else '')
        lines.append(r'\texttt{%s} & %s \\' % (name.replace('_', r'\_'), rng))
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}'])


def _tuning_rows(learner: str, dataset: str) -> tuple:
    """(own, reused) tuned-params rows of a tuned learner on ``dataset``."""
    from benchmark import STAGE2, needs_ep_e
    e = ['Q'] if needs_ep_e(dataset) else []
    if learner in STAGE2:
        own = ['X1', 'X0'] if learner == 'X' else [learner]
        return own, [r for r in STAGE2[learner].values() if r not in own and (r != 'Q' or e)]
    return {'T': (['T1', 'T0'], []), 'Q': (['Q'], ['Q-Simple']), 'Q-Qini': (['Q-Qini'], ['Q', 'Q-Simple']),
            'EP': (['EP'], ['T1', 'T0'] + e)}.get(learner, ([learner], []))


def table_tuning_hours(parts: dict, path: str = 'results/tuned_params.csv') -> str:
    """Tuning hours per tuned learner, summed over each part's datasets (``parts``:
    column name -> datasets): own models, and with the reused tuned nuisance models."""
    t = pd.read_csv(path).set_index(['learner', 'dataset'])['seconds'] / 3600
    lines = [r'\begin{tabular}{l' + 'rr' * len(parts) + '}', r'\toprule',
             ' & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % p for p in parts) + r' \\',
             'Learner' + ' & own & total' * len(parts) + r' \\', r'\midrule']
    for group in TABLE_GROUPS:
        for l in group:
            cells = []
            for ds in parts.values():
                own, total = 0.0, 0.0
                for d in ds:
                    o, r = _tuning_rows(_base(l), d)
                    if not all((x, d) in t.index for x in o + r):
                        own = total = np.nan
                        break
                    own += sum(t[(x, d)] for x in o)
                    total += sum(t[(x, d)] for x in o + r)
                cells += ['--', '--'] if np.isnan(own) else [f'{own:.1f}', f'{total:.1f}']
            if set(cells) != {'--'}:
                lines.append(_name(l) + ' & ' + ' & '.join(cells) + r' \\')
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}'])


# --- Recomputation helper (not stored in results_synthetic.csv) --------------

def _oracle_one(dataset: str, seed: int) -> dict:
    from datasets import get_dataset
    from metrics import qini_coefficient_ratio
    data = get_dataset(dataset, random_state=seed)
    q = qini_coefficient_ratio(data.tau_true_test, data.W_test, data.Y_test,
                               data.mu0_true_test, data.tau_true_test)
    return dict(dataset=dataset, learner='oracle', seed=seed, qini_ratio=q)


def oracle_qini(datasets: list, seeds: list, n_jobs: int = 1) -> pd.DataFrame:
    """Oracle Qini (true tau as prediction) per (dataset, seed), same seeds and
    test splits as the benchmark. Loads data only, fits nothing."""
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=n_jobs)(delayed(_oracle_one)(d, s) for d in datasets for s in seeds)
    return _add_cell(pd.DataFrame(rows))
