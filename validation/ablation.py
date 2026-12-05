#!/usr/bin/env python3
"""
Camera-image ablation: how much does FCalibNet use the camera image?

Runs one validation pass per mode, on the same samples and the same LiDAR depth
images, changing only the camera image the network sees:

    none     the real image (baseline)
    shuffle  the image of another sample, from a different sequence when the index has one
             (else at least --min-gap frames away), so the scene does not match the LiDAR
    zero     an all-zero input tensor, i.e. the ImageNet mean colour everywhere: no image content

For each mode and each axis it reports how the prediction follows the true
de-calibration, from a least-squares fit  predicted = slope * true + offset:
    slope  1 = the network corrects the whole error, 0 = it does not respond to it
    corr   correlation between predicted and true values
and the mean absolute error left after the pass.

If an axis keeps its slope without a real image, the network reads that axis from
the LiDAR depth image alone (for example the tilt of the ground plane for pitch
and roll) and does not match the two modalities for it.

Outputs, in --out (default validation/results/<checkpoint name>-ablation):
    summary.md / summary.csv  slope, correlation and error per axis and mode
    per_sample.csv            true and predicted angles / translations of every sample and mode
    ablation_response.png     slope per axis and mode
    ablation_errors.png       rotation error per axis after the pass, per mode

Run it in the container, from the repo root:
    make ablation DATASET_ROOT=/mnt/external_data
    make ablation DATASET_ROOT=/mnt/external_data ARGS="--modes none shuffle --max-samples 1000"
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate import (REPO_ROOT, GRID, TEXT, TEXT2, best_checkpoint, config, dataLoader,  # noqa: E402
                      inv_tf, load_model, plt, run_pass, style_axis)

MODES = ('none', 'shuffle', 'zero')
MODE_LABEL = {'none': 'Real image', 'shuffle': 'Shuffled image', 'zero': 'No image (zeros)'}
# Categorical slots 1-3 (validated for all pairs), in fixed order per mode
MODE_COLOUR = {'none': '#257de0', 'shuffle': '#f47230', 'zero': '#00b894'}

# (key, label, unit): signed per-axis components of a transform, camera frame (x right, y down, z forward)
AXES = [('rx', 'Rotation x (pitch)', 'deg'), ('ry', 'Rotation y (yaw)', 'deg'), ('rz', 'Rotation z (roll)', 'deg'),
        ('tx', 'Translation x', 'cm'), ('ty', 'Translation y', 'cm'), ('tz', 'Translation z', 'cm')]


class AblatedImages(Dataset):
    """The validation samples with the camera image replaced according to the mode."""

    def __init__(self, base, mode, donors):
        self.base, self.mode, self.donors = base, mode, donors

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        colorImage, *rest = self.base[i]
        if self.mode == 'zero':
            colorImage = torch.zeros_like(colorImage)
        elif self.mode == 'shuffle':
            donor = self.base.data[self.donors[i]]
            image, _ = self.base.readColorImage(os.path.join(self.base.dataRoot, donor['leftImageFP']))
            colorImage = self.base.imgTensorPreProc(np.array(image, dtype=np.float32) / 255)
        return (colorImage, *rest)


def pick_donors(samples, min_gap, seed):
    """For every sample, a sample from another sequence (or >= min_gap frames away) to take the image from."""
    rng = np.random.default_rng(seed)
    scenes = np.array([s['scene'] for s in samples])
    frames = np.array([int(s['frame']) for s in samples])
    donors = np.empty(len(samples), dtype=int)
    for i in range(len(samples)):
        other = np.flatnonzero(scenes != scenes[i])
        if other.size == 0:
            other = np.flatnonzero(np.abs(frames - frames[i]) >= min_gap)
        if other.size == 0:
            sys.exit(f'No sample in another sequence or at least {min_gap} frames from {samples[i]["scene"]} '
                     f'{samples[i]["frame"]}; lower --min-gap')
        donors[i] = rng.choice(other)
    return donors


def components(T):
    """Signed Euler angles (deg) and translation (cm) of transforms (N, 4, 4)."""
    euler = Rotation.from_matrix(T[:, :3, :3]).as_euler('xyz', degrees=True)
    t = T[:, :3, 3] * 100
    return {'rx': euler[:, 0], 'ry': euler[:, 1], 'rz': euler[:, 2], 'tx': t[:, 0], 'ty': t[:, 1], 'tz': t[:, 2]}


def response(true, pred):
    slope, offset = np.polyfit(true, pred, 1)
    corr = np.corrcoef(true, pred)[0, 1] if pred.std() > 0 else 0.0
    return slope, offset, corr


def write_tables(out, samples, results, meta):
    modes = list(results)
    rows = []
    for key, label, unit in AXES:
        for mode in modes:
            r = results[mode]
            slope, offset, corr = response(r['true'][key], r['pred'][key])
            rows.append(dict(axis=label, unit=unit, mode=mode, slope=slope, offset=offset, corr=corr,
                             error=np.abs(r['res'][key]).mean(), initial=np.abs(r['true'][key]).mean()))
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    with open(os.path.join(out, 'per_sample.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'scene', 'frame'] + [f'true_{k}' for k, _, _ in AXES] +
                   [f'{m}_pred_{k}' for m in modes for k, _, _ in AXES])
        first = results[modes[0]]
        for i, s in enumerate(samples):
            w.writerow([i, s['scene'], s['frame']] + [f'{first["true"][k][i]:.4f}' for k, _, _ in AXES] +
                       [f'{results[m]["pred"][k][i]:.4f}' for m in modes for k, _, _ in AXES])

    lines = ['# FCalibNet camera-image ablation', '']
    lines += [f'- **{k}**: {v}' for k, v in meta.items()]
    lines += ['', 'One validation pass per mode, on the same samples and LiDAR depth images; only the camera image '
              'changes. Fit per axis: predicted = slope × true + offset (slope 1 = full correction, 0 = no '
              'response). Error = mean absolute error left after the pass. Camera frame: x right, y down, '
              'z forward.', '',
              '| Axis | Unit | Initial error | ' + ' | '.join(f'{MODE_LABEL[m]}: slope / corr / error' for m in modes)
              + ' |', '|---|---|--:|' + '--:|' * len(modes)]
    for i in range(0, len(rows), len(modes)):
        group = rows[i:i + len(modes)]
        lines.append(f'| {group[0]["axis"]} | {group[0]["unit"]} | {group[0]["initial"]:.2f} | ' +
                     ' | '.join(f'{r["slope"]:.2f} / {r["corr"]:.2f} / {r["error"]:.2f}' for r in group) + ' |')
    if 'none' in modes and len(modes) > 1:
        lines += ['', '## Share of the baseline response kept without the real image', '',
                  '| Axis | ' + ' | '.join(MODE_LABEL[m] for m in modes if m != 'none') + ' |',
                  '|---|' + '--:|' * (len(modes) - 1)]
        for i in range(0, len(rows), len(modes)):
            group = {r['mode']: r for r in rows[i:i + len(modes)]}
            base = group['none']['slope']
            lines.append(f'| {group["none"]["axis"]} | ' + ' | '.join(
                (f'{100 * group[m]["slope"] / base:.0f}%' if abs(base) > 0.05 else 'n/a (baseline slope ~0)')
                for m in modes if m != 'none') + ' |')
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write(text)
    return text


def plot_response(out, results):
    modes = list(results)
    width = 0.8 / len(modes)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, keys, title in ((axes[0], ['rx', 'ry', 'rz'], 'Rotation'), (axes[1], ['tx', 'ty', 'tz'], 'Translation')):
        x = np.arange(len(keys))
        for j, mode in enumerate(modes):
            r = results[mode]
            slopes = [response(r['true'][k], r['pred'][k])[0] for k in keys]
            pos = x + (j - (len(modes) - 1) / 2) * width
            ax.bar(pos, slopes, width * 0.92, color=MODE_COLOUR[mode], label=MODE_LABEL[mode])
            for p, s in zip(pos, slopes):
                ax.annotate(f'{0.0 if abs(s) < 0.005 else s:.2f}', (p, max(s, 0)), xytext=(0, 3), textcoords='offset points',
                            ha='center', fontsize=8, color=TEXT2)
        ax.axhline(1, color=TEXT2, linewidth=1, linestyle='--')
        ax.axhline(0, color=GRID, linewidth=1)
        ax.set_xticks(x, [next(l for kk, l, _ in AXES if kk == k).split(' ', 1)[1] for k in keys])
        ax.set_ylim(min(-0.1, ax.get_ylim()[0]), max(1.25, ax.get_ylim()[1]))
        style_axis(ax, f'{title}: response to the true de-calibration', 'Slope (1 = full correction)')
    fig.suptitle('Camera-image ablation', color=TEXT, x=0.01, ha='left')
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, labelcolor=TEXT, loc='upper right',
               ncol=len(modes), bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, 'ablation_response.png'), dpi=150)
    plt.close(fig)


def plot_errors(out, results):
    modes = list(results)
    keys = ['rx', 'ry', 'rz']
    width = 0.8 / len(modes)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, mode in enumerate(modes):
        c = MODE_COLOUR[mode]
        pos = np.arange(len(keys)) + (j - (len(modes) - 1) / 2) * width
        ax.boxplot([np.abs(results[mode]['res'][k]) for k in keys], positions=pos, widths=width * 0.85,
                   patch_artist=True, medianprops=dict(color=TEXT, linewidth=2),
                   boxprops=dict(facecolor=c, edgecolor=c), whiskerprops=dict(color=c, linewidth=1.5),
                   capprops=dict(color=c, linewidth=1.5),
                   flierprops=dict(marker='o', markersize=3, markerfacecolor=c, markeredgecolor='none', alpha=0.3))
        ax.plot([], [], 's', color=c, label=MODE_LABEL[mode])
    ax.set_xticks(range(len(keys)), ['x (pitch)', 'y (yaw)', 'z (roll)'])
    style_axis(ax, 'Rotation error after one pass', 'Absolute error (deg)')
    fig.legend(frameon=False, labelcolor=TEXT, loc='upper right', ncol=len(modes), bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, 'ablation_errors.png'), dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Camera-image ablation for FCalibNet.',
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('-c', '--checkpoint', help='checkpoint (default: the *Inference.pth with the lowest ED '
                                              f'under {config.checkpointDir})')
    p.add_argument('-m', '--modes', nargs='+', choices=MODES, default=list(MODES),
                   help='image modes to run (default: all)')
    p.add_argument('-i', '--index', default=config.valDatasetFile,
                   help=f'validation index (default: {config.valDatasetFile})')
    p.add_argument('--split', default='val', help="split of the index to use (default: val; 'whole' = all)")
    p.add_argument('-o', '--out', help='output folder (default: validation/results/<checkpoint name>-ablation)')
    p.add_argument('-b', '--batch-size', type=int, default=8)
    p.add_argument('-w', '--workers', type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument('--max-samples', type=int, help='use N samples spread evenly over the index (quick check)')
    p.add_argument('--min-gap', type=int, default=200,
                   help='shuffle with one sequence only: minimum frame distance to the donor image (default 200)')
    p.add_argument('--seed', type=int, default=0, help='seed for picking the shuffled images (default 0)')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    checkpoint = os.path.abspath(args.checkpoint or best_checkpoint())
    name = os.path.basename(checkpoint).rsplit('.', 1)[0] + '-ablation'
    out = os.path.abspath(args.out or os.path.join(REPO_ROOT, 'validation', 'results', name))
    os.makedirs(out, exist_ok=True)
    device = torch.device(args.device)

    dataset = dataLoader(args.index, mode=args.split)
    if args.max_samples and args.max_samples < len(dataset):
        # Spread over the whole index so every sequence is represented
        keep = np.linspace(0, len(dataset) - 1, args.max_samples).round().astype(int)
        dataset.data = [dataset.data[i] for i in keep]
    if not len(dataset):
        sys.exit(f'No samples in split {args.split!r} of {args.index}')
    samples = dataset.data
    donors = pick_donors(samples, args.min_gap, args.seed) if 'shuffle' in args.modes else None
    with open(args.index) as f:
        index_meta = json.load(f).get('meta', {})

    print(f'Checkpoint: {checkpoint}\nModes: {", ".join(args.modes)}\n'
          f'Index: {args.index} ({len(samples)} samples)\nOutput: {out}')
    model, epoch = load_model(checkpoint, device)
    T_decalib = np.array([s['deAlignTransMat'] for s in samples], dtype=np.float64)
    true = components(T_decalib)
    results = {}
    for mode in args.modes:
        T_pred, _, _ = run_pass(model, AblatedImages(dataset, mode, donors), device, args.batch_size,
                                args.workers, f'{MODE_LABEL[mode]}')
        results[mode] = {'true': true, 'pred': components(T_pred), 'res': components(inv_tf(T_pred) @ T_decalib)}
        ry = response(true['ry'], results[mode]['pred']['ry'])
        print(f'{MODE_LABEL[mode]}: yaw slope {ry[0]:.2f}, corr {ry[2]:.2f}')
    # Per mode: (N, 6) predicted rx, ry, rz (deg), tx, ty, tz (cm); donors: shuffled image source per sample
    np.savez(os.path.join(out, 'predictions.npz'), donors=donors if donors is not None else np.array([]),
             **{m: np.stack([results[m]['pred'][k] for k, _, _ in AXES], axis=1) for m in results})

    meta = {
        'Checkpoint': f'`{os.path.relpath(checkpoint, REPO_ROOT)}` (epoch {epoch})',
        'Index': f'`{os.path.relpath(os.path.abspath(args.index), REPO_ROOT)}`, split `{args.split}`',
        'Camera': index_meta.get('camera', 'image_2'),
        'Sequences': ', '.join(sorted({s['scene'] for s in samples})),
        'Samples': len(samples),
        'Shuffle': 'image from a different sequence' if len({s['scene'] for s in samples}) > 1
                   else f'image at least {args.min_gap} frames away',
    }
    report = write_tables(out, samples, results, meta)
    plot_response(out, results)
    plot_errors(out, results)
    print('\n' + report.split('\n\n', 2)[2])
    print(f'Results written to {out}')


if __name__ == '__main__':
    main()
