"""Render publication tables and vector figures from a Phase 7C archive."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from synthetic_reconstruction.workshop import MARGIN

LABELS = {
    'raw_support_shift': 'Raw: shifted − same support',
    'emitted_support_shift': 'Emitted: shifted − same support',
    'emitted_readout_family': 'Emitted, same support: linear − ReLU',
}
COLORS = ('#40718A', '#D89540', '#744D75')


def save(fig, base):
    for extension in ('pdf', 'svg'):
        fig.savefig(base.with_suffix('.'+extension), bbox_inches='tight')
    plt.close(fig)


def render(run, output):
    report = json.loads((run/'report.json').read_text())
    with (run/'scores.csv').open(newline='') as stream:
        scores = list(csv.DictReader(stream))
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    primary = report['primary']
    fig, ax = plt.subplots(figsize=(7.8, 2.75), layout='constrained')
    ax.axvspan(-MARGIN*1000, MARGIN*1000, facecolor='#eaf1f3', zorder=0)
    ax.axvline(0, color='#303030', linewidth=.8)
    for y, values in enumerate(primary.values()):
        replicates = np.array(list(values['by_generator'].values()))*1000
        ax.scatter(replicates, y+np.linspace(-.12, .12, len(replicates)),
                   s=11, color='#7393A5', alpha=.65)
        ax.hlines(y, values['lower']*1000, values['upper']*1000, lw=2.4, color='#24354A')
        ax.scatter(values['mean']*1000, y, marker='D', s=33, color='#24354A', zorder=3)
    ax.set_yticks(range(len(primary)), [LABELS[k] for k in primary])
    ax.invert_yaxis()
    ax.set(xlabel='Paired difference in excess Brier (× 10⁻³)',
           title='Matched contrasts across 20 independent generator replicates')
    save(fig, output/'paired_contrasts')

    table = []
    for masked in ('False', 'True'):
        for interface in ('raw', 'emitted'):
            for family in ('linear', 'relu'):
                for arm in ('same', 'shifted'):
                    subset = [r for r in scores if (r['masked'],r['interface'],r['family'],r['arm'])
                              == (masked,interface,family,arm)]
                    metrics = {key: float(np.mean([float(r[key]) for r in subset]))
                               for key in ('raw_oracle', 'information_loss', 'excess_readout', 'readout')}
                    table.append(dict(visibility='masked' if masked=='True' else 'clean',
                                      interface=interface, family=family, arm=arm, **metrics))
    with (output/'decomposition_table.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    with (output/'decomposition_table.tex').open('x') as stream:
        lines = [r'\begin{tabular}{llllrrrr}', r'\toprule',
                 r'Visibility & Interface & Family & Support & Raw oracle & Loss & Excess & Total \\',
                 r'\midrule']
        for row in table:
            labels = [row[k].capitalize() for k in ('visibility', 'interface', 'family', 'arm')]
            numbers = [f'{row[k]:.6f}' for k in ('raw_oracle', 'information_loss', 'excess_readout', 'readout')]
            lines.append(' & '.join(labels + numbers) + r' \\')
        lines.extend([r'\bottomrule', r'\end{tabular}'])
        stream.write('\n'.join(lines)+'\n')

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.25), sharey=True, layout='constrained')
    for ax, visibility in zip(axes, ('clean', 'masked')):
        subset = [r for r in table if r['visibility']==visibility and r['family']=='relu']
        names = [f'{r["interface"].capitalize()}\n{r["arm"]}' for r in subset]
        bottom = np.zeros(len(names))
        for key, label, color in zip(('raw_oracle', 'information_loss', 'excess_readout'),
                                     ('Raw oracle', 'Information loss', 'Readout excess'), COLORS):
            values = np.array([r[key] for r in subset])
            ax.bar(names, values, bottom=bottom, label=label, color=color, width=.68)
            bottom += values
        ax.set_title(visibility.capitalize())
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Macro binary Brier')
    axes[1].legend(loc='upper left', frameon=False, fontsize=8)
    save(fig, output/'risk_components')

    with (output/'primary_contrasts.tex').open('x') as stream:
        lines = [r'\begin{tabular}{lrrrl}', r'\toprule',
                 r'Contrast & Mean & Lower & Upper & Practical size \\', r'\midrule']
        for key, v in primary.items():
            label = LABELS[key].replace('−', 'minus')
            lines.append(f"{label} & {v['mean']:.6f} & {v['lower']:.6f} & "
                         f"{v['upper']:.6f} & {v['practical'].capitalize()} " + r'\\')
        lines.extend([r'\bottomrule', r'\end{tabular}'])
        stream.write('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.run, args.output)
