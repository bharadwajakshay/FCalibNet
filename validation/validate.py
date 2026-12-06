#!/usr/bin/env python3
"""
Validate a trained FCalibNet checkpoint on the validation index, with iterative refinement.

Pass 1 is the usual single prediction: the network sees the camera image and the
LiDAR depth image rendered with the de-calibrated extrinsic, and predicts the
de-calibration. Each further pass re-renders the depth image with the extrinsic
corrected so far and lets the network predict what is left:

    T_res_0 = T_decalib                                (de-calibration given to pass 1)
    pass k: depth image from T_res_{k-1} @ T_gt  ->  network  ->  T_pred_k
            T_res_k = inv(T_pred_k) @ T_res_{k-1}       (error left after pass k)

    corrected extrinsic after pass k = T_res_k @ T_gt
                                     = inv(T_pred_k) @ ... @ inv(T_pred_1) @ T_decalib @ T_gt

Every pass can use the same checkpoint or its own (--checkpoint a.pth b.pth: pass
1 uses a.pth, passes 2.. use b.pth), e.g. a model trained on small de-calibrations
for the later passes.

Errors are reported in the camera frame (x right, y down, z forward), for the
de-calibration given to the network ('initial') and after each pass:
    rotation     geodesic angle, and the absolute Euler angles about x (pitch),
                 y (yaw) and z (roll), in degrees
    translation  norm and absolute x / y / z, in centimetres
    points       mean distance between the corrected and the ground-truth LiDAR
                 points (config.lossPoints points per sample), in centimetres

Outputs, in --out (default validation/results/<checkpoint name>[-<N>pass]):
    per_sample.csv           every error of every sample, initial and after each pass
    summary.csv / summary.md mean of each error per pass, and the full statistics (mean, median,
                             std, RMSE, 95th percentile, max) after the last pass, for all samples
                             and per sequence
    boxplot_errors.png       per-axis rotation and translation errors after the last pass
    boxplot_passes.png       rotation, translation and point errors: initial and after each pass
    images/<seq>_<frame>.png overlays: de-calibrated input, each pass, ground truth
    overlays.png             all overlays stacked
    predictions.npy          (passes, samples, 4, 4) network prediction of each pass

Run it in the container (it has the model's dependencies), from the repo root:
    make validate DATASET_ROOT=/mnt/external_data
    make validate DATASET_ROOT=/mnt/external_data ARGS="--passes 5 --num-vis 10"
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src', 'dataprep', 'tests'))

import config                                                         # noqa: E402
from common.pytorch3D import quaternion_to_matrix                     # noqa: E402
from dataLoader import dataLoader                                     # noqa: E402
from model.model import fCalibNet                                     # noqa: E402
from verifyIndex import draw_overlay, load_points, project, stack     # noqa: E402

import matplotlib                                                     # noqa: E402
matplotlib.use('Agg')
from matplotlib import pyplot as plt                                  # noqa: E402

# Error columns: (key, label, unit)
METRICS = [
    ('rot',      'Rotation (geodesic)', 'deg'),
    ('rot_x',    'Rotation x (pitch)',  'deg'),
    ('rot_y',    'Rotation y (yaw)',    'deg'),
    ('rot_z',    'Rotation z (roll)',   'deg'),
    ('trans',    'Translation (norm)',  'cm'),
    ('trans_x',  'Translation x',       'cm'),
    ('trans_y',  'Translation y',       'cm'),
    ('trans_z',  'Translation z',       'cm'),
    ('pts',      'Mean point distance', 'cm'),
]
SHORT = {'rot': 'geodesic', 'rot_x': 'x (pitch)', 'rot_y': 'y (yaw)', 'rot_z': 'z (roll)',
         'trans': 'norm', 'trans_x': 'x', 'trans_y': 'y', 'trans_z': 'z'}
STATS = ('mean', 'median', 'std', 'rmse', 'p95', 'max')

# Chart tokens: the passes are ordered, so they take one blue ramp from light to dark (ordinal,
# lightest step 250); the initial de-calibration is a recessive grey
BLUE_RAMP = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96']
INITIAL = '#9c9c9c'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e7e7e7'


def stage_names(passes):
    return ['initial'] + [f'pass{k}' for k in range(1, passes + 1)]


def stage_label(stage):
    return 'Initial\n(de-calibrated)' if stage == 'initial' else f'Pass {stage[4:]}'


def pass_colours(passes):
    idx = np.linspace(0, len(BLUE_RAMP) - 1, passes).round().astype(int) if passes > 1 else [4]
    return [BLUE_RAMP[i] for i in idx]


# --------------------------------------------------------------------------- #
# Checkpoint and model
# --------------------------------------------------------------------------- #
def best_checkpoint():
    """The current run's (config.name) *Inference.pth with the lowest validation distance (ED) under
    config.checkpointDir. Checkpoints of other architectures do not load into the current model."""
    paths = glob.glob(os.path.join(config.checkpointDir, '**', f'{config.name}-*-ED-*-Inference.pth'), recursive=True)
    if not paths:
        sys.exit(f'No {config.name}-*Inference.pth checkpoints under {config.checkpointDir}; pass --checkpoint')
    return min(paths, key=lambda p: float(os.path.basename(p).rsplit('-ED-', 1)[1].split('-')[0]))


def checkpoint_fusion(checkpoint):
    """Fusion module of a checkpoint: stored since the cost-volume option, else from the weight names."""
    if checkpoint.get('fusion'):
        return checkpoint['fusion']
    keys = checkpoint['model_state_dict']
    return 'costVolume' if any(k.startswith('featureAnalysis.projLidar') for k in keys) else 'crossAttention'


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    fusion = checkpoint_fusion(checkpoint)
    model = fCalibNet(fusion=fusion)
    print(f'Fusion: {fusion}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    return model, checkpoint.get('epoch')


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
def inv_tf(T):
    Ti = np.tile(np.eye(4), (len(T), 1, 1))
    Rt = np.transpose(T[:, :3, :3], (0, 2, 1))
    Ti[:, :3, :3] = Rt
    Ti[:, :3, 3] = -np.einsum('nij,nj->ni', Rt, T[:, :3, 3])
    return Ti


def transform_errors(T):
    """Rotation (deg) and translation (cm) errors of a batch of residual transforms (N, 4, 4)."""
    R = T[:, :3, :3]
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    euler = np.abs(Rotation.from_matrix(R).as_euler('xyz', degrees=True))
    t = T[:, :3, 3] * 100
    return {'rot': np.degrees(np.arccos(cos)), 'rot_x': euler[:, 0], 'rot_y': euler[:, 1], 'rot_z': euler[:, 2],
            'trans': np.linalg.norm(t, axis=1), 'trans_x': np.abs(t[:, 0]), 'trans_y': np.abs(t[:, 1]),
            'trans_z': np.abs(t[:, 2])}


def all_errors(T_res, points, T_gt):
    """Every metric of the residual transforms T_res (N, 4, 4), on LiDAR points (N, P, 3)."""
    errors = transform_errors(T_res)
    gt = np.einsum('nij,nkj->nki', T_gt[:, :3, :3], points) + T_gt[:, None, :3, 3]
    moved = np.einsum('nij,nkj->nki', T_res[:, :3, :3], gt) + T_res[:, None, :3, 3]
    errors['pts'] = np.linalg.norm(moved - gt, axis=2).mean(axis=1) * 100
    return errors


@torch.no_grad()
def run_pass(model, dataset, device, batch_size, workers, desc):
    """
    One pass over the dataset. The dataset's deAlignTransMat is the residual left by the previous
    pass, so the depth image the network sees is rendered with it. Returns the predictions and,
    for the residual before and after this pass, every metric.
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=workers, pin_memory=device.type == 'cuda')
    T_pred, before, after = [], [], []
    for colorImage, depthImage, lidarPoints, T_in, align, *_ in tqdm(loader, desc=desc):
        predRot, predTrans = model(colorImage.to(device), depthImage.to(device))
        T = np.tile(np.eye(4), (len(predRot), 1, 1))
        T[:, :3, :3] = quaternion_to_matrix(predRot).double().cpu().numpy()
        T[:, :3, 3] = predTrans.double().cpu().numpy()

        points, align = lidarPoints.double().numpy(), align.double().numpy()
        T_in = T_in.double().numpy()
        before.append(all_errors(T_in, points, align))
        after.append(all_errors(inv_tf(T) @ T_in, points, align))
        T_pred.append(T)
    join = lambda parts: {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return np.concatenate(T_pred), join(before), join(after)


def run_passes(checkpoints, dataset, passes, device, batch_size, workers):
    """Iterative refinement. Returns predictions (passes, N, 4, 4), errors[stage][metric], epochs."""
    samples = dataset.data
    T_res = np.array([s['deAlignTransMat'] for s in samples], dtype=np.float64)
    T_pred_all, errors, epochs, timing = [], {}, [], []
    model, loaded = None, None
    for k in range(passes):
        path = checkpoints[min(k, len(checkpoints) - 1)]
        if path != loaded:
            del model
            torch.cuda.empty_cache()
            model, epoch = load_model(path, device)
            loaded = path
        epochs.append(epoch)

        # The loader renders the depth image with deAlignTransMat @ alignTransMat: give it the current residual
        dataset.data = [dict(s, deAlignTransMat=T.tolist()) for s, T in zip(samples, T_res)]
        t0 = time.time()
        T_pred, before, after = run_pass(model, dataset, device, batch_size, workers, f'Pass {k + 1}/{passes}')
        timing.append(time.time() - t0)
        if k == 0:
            errors['initial'] = before
        errors[f'pass{k + 1}'] = after
        T_res = inv_tf(T_pred) @ T_res
        T_pred_all.append(T_pred)
        print(f'Pass {k + 1}: rotation {after["rot"].mean():.3f} deg, translation {after["trans"].mean():.3f} cm, '
              f'points {after["pts"].mean():.2f} cm (mean)')
    dataset.data = samples
    del model
    torch.cuda.empty_cache()
    return np.stack(T_pred_all), errors, epochs, timing


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def statistics(values):
    return {'mean': values.mean(), 'median': np.median(values), 'std': values.std(),
            'rmse': np.sqrt(np.mean(values ** 2)), 'p95': np.percentile(values, 95), 'max': values.max()}


def write_per_sample(path, samples, errors):
    stages = list(errors)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'scene', 'frame', 'image'] +
                   [f'{stage}_{k}_{unit}' for stage in stages for k, _, unit in METRICS])
        for i, s in enumerate(samples):
            w.writerow([i, s['scene'], s['frame'], s['leftImageFP']] +
                       [f'{errors[stage][k][i]:.4f}' for stage in stages for k, _, _ in METRICS])


def write_summary(out, samples, errors, meta):
    stages = list(errors)
    last = stages[-1]
    groups = {'all': np.ones(len(samples), bool)}
    for scene in sorted({s['scene'] for s in samples}):
        groups[scene] = np.array([s['scene'] == scene for s in samples])

    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subset', 'samples', 'metric', 'unit', 'stage', *STATS])
        for name, mask in groups.items():
            for k, label, unit in METRICS:
                for stage in stages:
                    st = statistics(errors[stage][k][mask])
                    w.writerow([name, int(mask.sum()), label, unit, stage, *(f'{st[s]:.4f}' for s in STATS)])

    pass_cols = [stage_label(s).replace('\n', ' ') for s in stages]
    lines = ['# FCalibNet validation', '']
    lines += [f'- **{k}**: {v}' for k, v in meta.items()]
    lines += ['', 'Each pass re-renders the LiDAR depth image with the extrinsic corrected so far and applies the '
              "network's new prediction on top. Errors are the residual transform left after each pass; "
              '"Initial" is the de-calibration given to pass 1. Camera frame: x right, y down, z forward.', '']
    for name, mask in groups.items():
        title = 'All samples' if name == 'all' else name
        lines += [f'## {title} ({int(mask.sum())} samples)', '', '### Mean error per pass', '',
                  '| Error | Unit | ' + ' | '.join(pass_cols) + ' |',
                  '|---|---|' + '--:|' * len(stages)]
        for k, label, unit in METRICS:
            lines.append(f'| {label} | {unit} | ' +
                         ' | '.join(f'{errors[s][k][mask].mean():.3f}' for s in stages) + ' |')
        lines += ['', f'### After {stage_label(last)}', '',
                  '| Error | Unit | Mean | Median | Std | RMSE | p95 | Max |', '|---|---|--:|--:|--:|--:|--:|--:|']
        for k, label, unit in METRICS:
            st = statistics(errors[last][k][mask])
            lines.append(f'| {label} | {unit} | ' + ' | '.join(f'{st[s]:.3f}' for s in STATS) + ' |')
        lines.append('')
    text = '\n'.join(lines)
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write(text)
    return text


# --------------------------------------------------------------------------- #
# Box plots
# --------------------------------------------------------------------------- #
def style_axis(ax, title, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc='left')
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)


def boxes(ax, data, positions, colours, width=0.6):
    for d, x, c in zip(data, positions, colours):
        ax.boxplot([d], positions=[x], widths=width, patch_artist=True, showfliers=True,
                   medianprops=dict(color=TEXT, linewidth=2),
                   boxprops=dict(facecolor=c, edgecolor=c),
                   whiskerprops=dict(color=c, linewidth=1.5), capprops=dict(color=c, linewidth=1.5),
                   flierprops=dict(marker='o', markersize=3, markerfacecolor=c, markeredgecolor='none', alpha=0.35))


def plot_final(errors, path, n):
    last = list(errors)[-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, keys, title, unit in (
            (axes[0], ['rot', 'rot_x', 'rot_y', 'rot_z'], 'Rotation error', 'deg'),
            (axes[1], ['trans', 'trans_x', 'trans_y', 'trans_z'], 'Translation error', 'cm')):
        boxes(ax, [errors[last][k] for k in keys], range(len(keys)), [BLUE_RAMP[4]] * len(keys))
        ax.set_xticks(range(len(keys)), [SHORT[k] for k in keys])
        style_axis(ax, f'{title} after {stage_label(last).lower()}', f'Absolute error ({unit})')
    fig.suptitle(f'FCalibNet validation: {n} samples', color=TEXT, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_passes(errors, path):
    stages = list(errors)
    colours = [INITIAL] + pass_colours(len(stages) - 1)
    keys = ['rot', 'trans', 'pts']
    fig, axes = plt.subplots(1, 3, figsize=(max(13, 3 * len(stages) + 4), 4.8))
    for ax, k in zip(axes, keys):
        label, unit = next((l, u) for m, l, u in METRICS if m == k)
        boxes(ax, [errors[s][k] for s in stages], range(len(stages)), colours)
        ax.set_xticks(range(len(stages)), [stage_label(s) for s in stages])
        style_axis(ax, label, f'Error ({unit})')
    fig.suptitle('Error after each refinement pass', color=TEXT, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Overlays
# --------------------------------------------------------------------------- #
def save_overlays(out, dataset, picks, T_pred, errors):
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    stages = list(errors)
    panels = []
    for i in picks:
        s = dataset.data[i]
        image = cv2.imread(os.path.join(dataset.dataRoot, s['leftImageFP']), cv2.IMREAD_COLOR)
        if image is None:
            print(f'Skipping overlay {s["scene"]} {s["frame"]}: image not found')
            continue
        h, w = image.shape[:2]
        points = load_points(s, dataset.dataRoot)
        max_range = s.get('lidar', {}).get('maxRange', 80.0)
        P = np.array(s['leftProjMat'])
        T_gt = np.array(s['alignTransMat'])
        T_res = np.array(s['deAlignTransMat'])
        label = f'{s["scene"]} {s["frame"]}'
        views = []
        for k, stage in enumerate(stages):
            if k:
                T_res = inv_tf(T_pred[k - 1, i:i + 1])[0] @ T_res
            title = 'input (de-calibrated)' if stage == 'initial' else f'after pass {k}'
            title = f'{label}  {title}: {errors[stage]["rot"][i]:.2f} deg, {errors[stage]["trans"][i]:.1f} cm'
            uv, depth, _ = project(points, T_res @ T_gt, P, w, h, max_range)
            views.append(draw_overlay(image, uv, depth, max_range, title))
        uv, depth, _ = project(points, T_gt, P, w, h, max_range)
        views.append(draw_overlay(image, uv, depth, max_range, f'{label}  ground truth'))
        panel = stack(views, width=w)
        name = f'{s["scene"].split("/", 1)[1]}_{s["frame"]}_p{s.get("perturbation", 0)}.png'
        cv2.imwrite(os.path.join(out, 'images', name), panel)
        panels.append(panel)
    if panels:
        cv2.imwrite(os.path.join(out, 'overlays.png'), stack(panels))


def pick_visualizations(errors, n):
    """Evenly spread over the samples sorted by final rotation error: best, typical and worst cases."""
    if n <= 0:
        return []
    order = np.argsort(errors[list(errors)[-1]]['rot'])
    return sorted({int(order[j]) for j in np.linspace(0, len(order) - 1, n).round().astype(int)})


# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Validate an FCalibNet checkpoint with iterative refinement.',
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('-c', '--checkpoint', nargs='+',
                   help='checkpoint, or one per pass (the last one is reused for the remaining passes); '
                        f'default: the *Inference.pth with the lowest ED under {config.checkpointDir}')
    p.add_argument('-p', '--passes', type=int, default=3, help='refinement passes (default 3; 1 = single shot)')
    p.add_argument('-i', '--index', default=config.valDatasetFile,
                   help=f'validation index (default: {config.valDatasetFile})')
    p.add_argument('--split', default='val', help="split of the index to use (default: val; 'whole' = all)")
    p.add_argument('-o', '--out', help='output folder (default: validation/results/<checkpoint name>-<N>pass)')
    p.add_argument('-b', '--batch-size', type=int, default=8)
    p.add_argument('-w', '--workers', type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument('-n', '--num-vis', type=int, default=8, help='samples to save overlays for (default 8)')
    p.add_argument('--max-samples', type=int, help='validate only the first N samples (quick check)')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)
    if args.passes < 1:
        p.error('--passes must be at least 1')
    return args


def main(argv=None):
    args = parse_args(argv)
    checkpoints = [os.path.abspath(c) for c in (args.checkpoint or [best_checkpoint()])]
    name = os.path.basename(checkpoints[0]).rsplit('.', 1)[0] + f'-{args.passes}pass'
    out = os.path.abspath(args.out or os.path.join(REPO_ROOT, 'validation', 'results', name))
    os.makedirs(out, exist_ok=True)
    device = torch.device(args.device)

    dataset = dataLoader(args.index, mode=args.split)
    if args.max_samples:
        dataset.data = dataset.data[:args.max_samples]
    if not len(dataset):
        sys.exit(f'No samples in split {args.split!r} of {args.index}')
    with open(args.index) as f:
        index_meta = json.load(f).get('meta', {})

    print(f'Checkpoint(s): {", ".join(checkpoints)}\nPasses: {args.passes}\n'
          f'Index: {args.index} ({len(dataset)} samples)\nOutput: {out}')
    T_pred, errors, epochs, timing = run_passes(checkpoints, dataset, args.passes, device,
                                                args.batch_size, args.workers)

    samples = dataset.data
    write_per_sample(os.path.join(out, 'per_sample.csv'), samples, errors)
    np.save(os.path.join(out, 'predictions.npy'), T_pred)
    used = [checkpoints[min(k, len(checkpoints) - 1)] for k in range(args.passes)]
    meta = {
        'Checkpoint': '; '.join(sorted({f'`{os.path.relpath(c, REPO_ROOT)}` (epoch {e}, pass '
                                        + ', '.join(str(k + 1) for k, u in enumerate(used) if u == c) + ')'
                                        for c, e in zip(used, epochs)})),
        'Passes': args.passes,
        'Index': f'`{os.path.relpath(os.path.abspath(args.index), REPO_ROOT)}`, split `{args.split}`',
        'Camera': index_meta.get('camera', 'image_2'),
        'Sequences': ', '.join(sorted({s['scene'] for s in samples})),
        'Samples': len(samples),
        'De-calibration range': f'±{index_meta.get("anglimDeg", "?")} deg, ±{index_meta.get("translimM", "?")} m per axis',
        'Inference time': f'{sum(timing):.0f} s ({1000 * sum(timing) / len(samples):.1f} ms per sample for all '
                          'passes, incl. loading)',
    }
    report = write_summary(out, samples, errors, meta)
    plot_final(errors, os.path.join(out, 'boxplot_errors.png'), len(samples))
    plot_passes(errors, os.path.join(out, 'boxplot_passes.png'))
    save_overlays(out, dataset, pick_visualizations(errors, args.num_vis), T_pred, errors)

    print(report.split('\n## ', 2)[1] if '\n## ' in report else report)
    print(f'\nResults written to {out}')


if __name__ == '__main__':
    main()
