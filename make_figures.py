"""Draw Fig1.pdf ... Fig5.pdf of the paper from results/*.json.

    python make_figures.py [output directory]        (default: figures/)

The figures use Arial when it is installed (or when HQP_FONTS names a directory
with its .ttf files) and DejaVu Sans otherwise.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figures')
WIDTH = 119 / 25.4                          # journal column, inches

BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID, PALE = '#191919', '#5f5f5f', '#e3e3e3', '#eaf2fc'
DARK, LIGHT = '#134a8a', '#8fbcf0'          # other shades of the blue of the plaquettes

for path in glob.glob(os.path.join(os.environ.get('HQP_FONTS', ''), '*.ttf')) \
        if os.environ.get('HQP_FONTS') else []:
    font_manager.fontManager.addfont(path)
FONT = 'Arial' if any(f.name == 'Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({
    'font.family': FONT, 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': 0.6, 'lines.linewidth': 1.4,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.5, 'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
    'mathtext.bf': FONT + ':bold', 'mathtext.cal': FONT + ':italic', 'mathtext.fallback': 'stixsans',
})


def load(name):
    with open(os.path.join(HERE, 'results', name + '.json')) as fh:
        return json.load(fh)


def save(fig, k):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f'Fig{k}.pdf'))
    fig.savefig(os.path.join(OUT, f'Fig{k}.png'), dpi=200)
    plt.close(fig)
    print(f'Fig{k}')


def panel(ax, letter, dx=-0.02, dy=1.03):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=9, ha='right',
            va='bottom')


def canvas(height):
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis('off')
    return fig, ax


def rounded(ax, x, y, w, h, fc, ec=MUTED, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05',
                                fc=fc, ec=ec, lw=lw))


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=0.9, color=INK,
                                 shrinkA=0, shrinkB=0, **kw))


# --------------------------------------------------------------------------- #
def fig1_workflow():
    """Modules of the hybrid workflow and the data passed between them."""
    H = 1.72
    fig, ax = canvas(H)
    w, gap, top, h = 0.97, 0.255, H - 0.03, 0.92
    xs = [0.02 + k * (w + gap) for k in range(4)]
    text = [('M1  Data', 'closing prices\ndaily returns', 'white'),
            ('M2  Model', 'four moments\nbits per asset\nplaquettes', 'white'),
            ('M3  Sampling', 'QAOA circuit\none qubit per\ndecision bit', PALE),
            ('M4  Decision', 'budget filter\nbest utility\nimprovement', 'white')]
    for x, (title, body, fc) in zip(xs, text):
        rounded(ax, x, top - h, w, h, fc, BLUE if fc == PALE else MUTED, 1.3 if fc == PALE else 0.8)
        ax.text(x + w / 2, top - 0.09, title, fontweight='bold', ha='center', va='top')
        ax.text(x + w / 2, top - 0.31, body, ha='center', va='top', linespacing=1.35)
    mid = top - h / 2
    for k in range(3):
        arrow(ax, (xs[k] + w + 0.02, mid), (xs[k + 1] - 0.02, mid))
    # classical training loop below M3
    y = top - h - 0.53
    rounded(ax, xs[2], y, w, 0.3, 'white')
    ax.text(xs[2] + w / 2, y + 0.15, 'angle training', ha='center', va='center')
    arrow(ax, (xs[2] + 0.3, top - h - 0.02), (xs[2] + 0.3, y + 0.32))
    arrow(ax, (xs[2] + w - 0.3, y + 0.32), (xs[2] + w - 0.3, top - h - 0.02))
    # utility used twice
    low = y - 0.17
    ax.plot([xs[1] + w / 2] * 2, [top - h - 0.02, low], color=INK, lw=0.9, ls='--')
    ax.plot([xs[1] + w / 2, xs[3] + w / 2], [low, low], color=INK, lw=0.9, ls='--')
    arrow(ax, (xs[3] + w / 2, low), (xs[3] + w / 2, top - h - 0.02))
    ax.text(xs[1] + w / 2 - 0.08, y + 0.2, 'same utility', ha='right', va='center')
    save(fig, 1)


# --------------------------------------------------------------------------- #
def cnot(ax, x, control, target, r=0.05):
    ax.plot([x, x], [control, target - r * np.sign(control - target)], color=INK, lw=0.7)
    ax.plot(x, control, 'o', color=INK, ms=3)
    ax.add_patch(Circle((x, target), r, fc='white', ec=INK, lw=0.7))
    ax.plot([x - r, x + r], [target] * 2, color=INK, lw=0.7)
    ax.plot([x, x], [target - r, target + r], color=INK, lw=0.7)


def plaquette(ax, x, y, s, labels, new=None):
    """Square with a label per edge (top, right, bottom, left). The new edge is orange."""
    ax.add_patch(Polygon([(x, y), (x + s, y), (x + s, y + s), (x, y + s)], fc=PALE, ec=BLUE, lw=2))
    corners = ((x, y + s), (x + s, y + s), (x + s, y), (x, y), (x, y + s))
    places = ((x + s / 2, y + s + 0.1), (x + s + 0.12, y + s / 2), (x + s / 2, y - 0.12),
              (x - 0.12, y + s / 2))
    for k, (place, label) in enumerate(zip(places, labels)):
        ax.text(*place, f'${label}$', ha='center', va='center')
        if k == new:
            ax.plot(*zip(*corners[k:k + 2]), color=ORANGE, lw=2.6, solid_capstyle='butt')


def fig2_plaquettes():
    """A term as a plaquette, its circuit, and the walk from plaquette to plaquette."""
    H = 3.0
    fig, ax = canvas(H)
    ax.set_aspect('equal')
    for x, y, s in ((0.02, H - 0.02, 'a'), (1.55, H - 0.02, 'b'), (0.02, 1.28, 'c')):
        ax.text(x, y, s, fontweight='bold', fontsize=9, va='top')
    # a: plaquette
    x0, y0, s = 0.38, 1.88, 0.72
    plaquette(ax, x0, y0, s, ('y_1', 'y_2', 'y_3', 'y_4'))
    ax.text(x0 + s / 2, y0 + s / 2, '$J_{1234}$', ha='center', va='center')
    ax.text(x0 + s / 2, 1.5, 'one term of the cost', ha='center', color=MUTED)
    # b: circuit
    ys = [2.72 - 0.27 * k for k in range(4)]
    left, right = 1.95, 3.95
    for k, y in enumerate(ys):
        ax.plot([left, right], [y, y], color=INK, lw=0.7)
        ax.text(left - 0.05, y, f'$q_{k + 1}$', ha='right', va='center')
    for k in range(3):
        cnot(ax, 2.12 + 0.22 * k, ys[k], ys[k + 1])
        cnot(ax, 3.78 - 0.22 * k, ys[k], ys[k + 1])
    ax.text(2.95, ys[3], '$R_Z$', ha='center', va='center', zorder=5,
            bbox=dict(boxstyle='square,pad=0.35', fc=PALE, ec=BLUE, lw=0.9))
    ax.text((left + right) / 2, 1.5, 'its circuit on the qubits of its own bits', ha='center',
            color=MUTED)
    # c: walk
    s, y0 = 0.62, 0.42
    x = [0.38, 1.92, 3.46]
    for k, (x0, edge) in enumerate(zip(x, ('y_3', 'y_4', 'y_5'))):
        plaquette(ax, x0, y0, s, ('y_1', edge, 'y_8', 'y_2'), new=1 if k else None)
    for k, text in enumerate(('$y_3+y_4$', '$y_4+y_5$')):
        a, b = x[k] + s + 0.3, x[k + 1] - 0.27
        arrow(ax, (a, y0 + s / 2), (b, y0 + s / 2))
        ax.text((a + b) / 2, y0 + s / 2 + 0.07, text, ha='center', va='bottom', fontsize=7)
        ax.text((a + b) / 2, y0 + s / 2 - 0.07, 'one\nCNOT', ha='center', va='top', fontsize=7,
                linespacing=1.1)
    ax.text(WIDTH / 2, 0.04, 'consecutive plaquettes share three edges', ha='center', color=MUTED)
    save(fig, 2)


# --------------------------------------------------------------------------- #
# representation: color, marker, line, marker face, label
FORMS = {'one_by_one': (BLUE, 'o', '-', BLUE, 'plaquettes, sequential'),
         'halves': (BLUE, 's', ':', 'white', 'plaquettes, parallel'),
         'quadratized': (ORANGE, '^', '--', ORANGE, 'quadratized')}


def fig3_scaling():
    d = load('scaling')
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 3.9))
    ax = ax.ravel()
    for a, key, lab, s in zip(ax, ('qubits', 'cnot', 'depth'),
                              ('qubits', 'CNOT gates', 'two-qubit depth'), 'abc'):
        for form, (c, m, ls, face, _) in FORMS.items():
            if key == 'qubits' and form == 'halves':
                continue
            a.plot([r['n'] for r in d['dense']], [r[form][key] for r in d['dense']], m + ls, color=c,
                   ms=4, mfc=face, mew=0.8)
        for form, c, m in (('one_by_one', BLUE, 'D'), ('quadratized', ORANGE, 'v')):
            rows = [r for r in d['portfolios'] if r['one_by_one']['qubits'] >= 6]
            if (key, form) != ('qubits', 'one_by_one'):     # these are on the line
                a.plot([r['one_by_one']['qubits'] for r in rows], [r[form][key] for r in rows], m,
                       color=c, ms=3.5, mfc='white', mew=0.8)
        a.set_xscale('log')
        a.set_yscale('log')
        a.set_xticks([6, 12, 24, 48])
        a.set_xticklabels([6, 12, 24, 48])
        a.minorticks_off()
        a.set_xlabel('decision bits $n$')
        a.set_ylabel(lab)
        panel(a, s, dx=-0.12)
    ax[3].axis('off')
    handles = [Line2D([], [], color=c, ls=ls, marker=m, ms=4, mfc=face, mew=0.8, label=label)
               for c, m, ls, face, label in FORMS.values()]
    handles += [Line2D([], [], color=BLUE, marker='D', ls='', ms=3.5, mfc='white', mew=0.8,
                       label='sequential, 10% of\nthe co-moments'),
                Line2D([], [], color=ORANGE, marker='v', ls='', ms=3.5, mfc='white', mew=0.8,
                       label='quadratized, 10% of\nthe co-moments')]
    ax[3].legend(handles=handles, loc='center', labelspacing=0.8)
    fig.tight_layout(w_pad=1.5, h_pad=1.0)
    save(fig, 3)


# --------------------------------------------------------------------------- #
METHODS = [('uniform', 'random strings, 256'), ('annealing_256', 'annealing, 256'),
           ('annealing_1024', 'annealing, 1024'), ('annealing_4096', 'annealing, 4096'),
           ('greedy', 'greedy heuristic'), ('qaoa', 'QAOA, $p$ = 4, 256')]
# set of universes: marker, face, label
SIZES = {'r4': ('o', BLUE, '4 assets'), 'r5': ('o', 'white', '5 assets'),
         'r6': ('D', DARK, '6 assets')}


def value(s, method, key):
    return s['full']['4'][key] if method == 'qaoa' else s[method][key]


def fig4_quality():
    d = load('quality')
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6), width_ratios=[1.45, 1])
    y = np.arange(len(METHODS))[::-1]
    for name, off in (('r4', 0.24), ('r5', 0.0), ('r6', -0.24)):
        m, face, label = SIZES[name]
        color, size = (DARK, 3.5) if name == 'r6' else (BLUE, 4.5)
        for yi, (method, _) in zip(y, METHODS):
            v, e = value(d[name]['summary'], method, 'utility')
            ax[0].errorbar(v, yi + off, xerr=e, fmt=m, ms=size, mfc=face, color=color,
                           elinewidth=0.9, capsize=2, label=label if method == 'qaoa' else None)
        if name != 'r6':
            curve = d[name]['summary']['full']
            v = np.array([curve[p]['utility'] for p in curve])
            ax[1].errorbar([int(p) for p in curve], v[:, 0], yerr=v[:, 1], fmt=m + '-', ms=size,
                           mfc=face, color=color, elinewidth=0.9, capsize=2)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([t for _, t in METHODS])
    ax[0].set_xlabel('utility ratio of the best sample')
    ax[0].set_xlim(right=1.02)
    ax[0].grid(axis='y', visible=False)
    ax[1].set_xticks([1, 2, 3, 4, 6])
    ax[1].set_xlabel('QAOA layers $p$')
    ax[1].set_ylabel('utility ratio')
    ax[1].set_ylim(top=1.03)
    ax[1].set_yticks([0.85, 0.9, 0.95, 1.0])
    panel(ax[0], 'a')
    panel(ax[1], 'b')
    fig.tight_layout(w_pad=1.0, rect=(0, 0.08, 1, 1))
    handles = [Line2D([], [], color=DARK if k == 'r6' else BLUE, marker=m, ls='', mfc=face,
                      ms=3.5 if k == 'r6' else 4.5, label=label)
               for k, (m, face, label) in SIZES.items()]
    fig.legend(handles=handles, loc='lower center', ncol=3)
    save(fig, 4)


# --------------------------------------------------------------------------- #
def fig5_rule():
    d = load('rules')
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.45), width_ratios=[1.15, 1, 1])
    forms = [('plaquettes', 'plaquettes', BLUE, 'o', '-', 4),
             ('marks', 'marked assets', GREEN, 's', ':', 4),
             ('quadratized', 'quadratized', ORANGE, '^', '--', 8),
             ('base', 'no rule', MUTED, 'v', '-', 4), ('random', 'random strings', MUTED, '', ':', 4)]
    for tag, _, c, m, ls, _ in forms:
        x = d['growth'][tag]
        v = np.array([x[r]['satisfied'] for r in x])
        ax[0].errorbar([int(r) for r in x], 100 * v[:, 0], yerr=100 * v[:, 1], fmt=m + ls, color=c,
                       ms=4 if m != '^' else 5, mec='white', mew=0.5, elinewidth=0.9, capsize=2)
    ax[0].set_ylim(0, 104)
    ax[0].set_xticks([4, 5, 6, 7, 8])
    ax[0].set_ylabel('samples that satisfy\nthe rule (%)')
    rows = d['resources']
    for a, key, lab in ((ax[1], 'qubits', 'qubits'), (ax[2], 'cnot', 'CNOT gates')):
        for tag, _, c, m, ls, size in (forms[2], forms[1], forms[0]):
            a.plot([x['r'] for x in rows], [x[tag][key] for x in rows], m + ls, color=c, ms=size,
                   mec='white', mew=0.5)
        a.set_xticks([4, 12, 24])
        a.set_ylim(bottom=0)
        a.set_ylabel(lab)
    for a, letter in zip(ax, 'abc'):
        a.set_xlabel('assets')
        panel(a, letter, dx=-0.04)
    handles = [Line2D([], [], color=c, marker=m, ls=ls, ms=size, mec='white', mew=0.5, label=t)
               for _, t, c, m, ls, size in forms]
    fig.tight_layout(w_pad=0.8, rect=(0, 0.16, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=3, columnspacing=1.6)
    save(fig, 5)


if __name__ == '__main__':
    fig1_workflow()
    fig2_plaquettes()
    fig3_scaling()
    fig4_quality()
    fig5_rule()
