"""Detect dance onset from human motion; evaluate matched reference suffixes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HUMAN = ROOT / 'src/holosoma_retargeting/holosoma_retargeting/demo_data/lafan_dance_tests/dance1_subject1_f0_n300.npy'
REFERENCE_ROOT = ROOT / 'converted_results/dance1_subject1_3945'


def detect_onset(points, fps=30., baseline_s=2., smooth_s=.1, sustained_s=.2):
    if points.ndim != 3 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite human positions [frames,joints,3] in metres')
    speed = np.sqrt(np.mean(np.sum((np.diff(points, axis=0) * fps) ** 2, axis=-1), axis=-1))
    window = max(1, round(smooth_s * fps))
    smooth = np.sqrt(np.convolve(speed ** 2, np.ones(window) / window, mode='valid'))
    times = (np.arange(len(smooth)) + window) / fps
    baseline = smooth[times <= baseline_s]
    if not len(baseline):
        raise ValueError('Human motion too short for onset baseline')
    median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - median)))
    threshold = max(.05, median + 6 * 1.4826 * mad)
    sustain = max(1, round(sustained_s * fps))
    counts = np.convolve((smooth >= threshold).astype(int), np.ones(sustain, int), mode='valid')
    candidates = np.flatnonzero((counts >= sustain) & (times[:len(counts)] >= baseline_s))
    if not len(candidates):
        raise ValueError('No sustained motion onset detected; choose an explicit start time')
    i = int(candidates[0])
    result = dict(human_frame=i + window, human_time_s=float(times[i]), human_fps=fps,
                  threshold_m_s=threshold, baseline_median_m_s=median, baseline_mad_m_s=mad,
                  smoothing_s=smooth_s, sustained_s=sustained_s,
                  rule='First trailing RMS human joint speed >= max(0.05 m/s, baseline median+6*1.4826*MAD) for >=0.2 s after first 2 s; no policy/reset outcome used')
    return result, times, smooth


def prepare(output, start_time=None):
    report, times, speed = detect_onset(np.load(HUMAN, allow_pickle=False))
    report.update(human_file=str(HUMAN), human_sha256=hashlib.sha256(HUMAN.read_bytes()).hexdigest())
    refs = output / 'references'
    sources, fps_values, lengths = {}, [], []
    for method in ('omni_original', 'current_pipeline'):
        path = REFERENCE_ROOT / method / 'dance1_subject1.npz'
        with np.load(path, allow_pickle=False) as data:
            sources[method] = {k: data[k].copy() for k in data.files}
        fps_values.append(float(sources[method]['fps'].item()))
        lengths.append(len(sources[method]['joint_pos']))
    if fps_values[0] != fps_values[1] or lengths[0] != lengths[1]:
        raise ValueError('Reference time grids differ')
    fps = fps_values[0]
    start = round((report['human_time_s'] if start_time is None else start_time) * fps)
    if not 0 <= start < lengths[0] - 1:
        raise ValueError('Start time outside reference')
    report.update(selection='human-onset detector' if start_time is None else 'explicit user start time',
                  start_frame_50hz=start, start_time_s=start / fps, reference_fps=fps,
                  original_frames=lengths[0], suffix_frames=lengths[0] - start,
                  suffix_duration_s=(lengths[0] - start - 1) / fps,
                  meaning='Suffix completion from reinitialized reference pose at onset; not full-clip completion from frame zero',
                  references={})
    metadata = {'fps', 'body_names', 'joint_names'}
    for method, data in sources.items():
        cropped = {k: (v[start:].copy() if k not in metadata and v.ndim and v.shape[0] == lengths[0] else v)
                   for k, v in data.items()}
        target = refs / method / 'dance1_subject1.npz'
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            with np.load(target, allow_pickle=False) as existing:
                if set(existing.files) != set(cropped) or any(not np.array_equal(existing[k], v) for k, v in cropped.items()):
                    raise ValueError(f'Prepared reference changed; choose a new output directory: {target}')
        else:
            np.savez_compressed(target, **cropped)
        report['references'][method] = dict(source=str(REFERENCE_ROOT / method / 'dance1_subject1.npz'),
                                            cropped=str(target),
                                            source_sha256=hashlib.sha256((REFERENCE_ROOT / method / 'dance1_subject1.npz').read_bytes()).hexdigest(),
                                            cropped_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (output / 'onset_analysis.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.plot(times, speed, label='Human joint speed RMS (0.1 s trailing window)')
    ax.axhline(report['threshold_m_s'], color='grey', linestyle='--', label='Onset threshold')
    ax.axvline(start / fps, color='red', label=f'Evaluation starts at {start / fps:.2f}s (50 Hz frame {start})')
    ax.set(xlabel='Original motion time (s)', ylabel='RMS joint speed (m/s)', xlim=(0, min(10, times[-1])))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    for suffix in ('pdf', 'png'):
        fig.savefig(output / f'onset_analysis.{suffix}', dpi=180)
    plt.close(fig)
    return refs, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--start-time', type=float, help='Optional explicit time in original motion, seconds')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_results/dance1_subject1_16000_mujoco_onset_5runs')
    args = parser.parse_args()
    if args.trials < 1 or args.workers < 1 or (args.start_time is not None and args.start_time < 0):
        parser.error('Invalid trial/worker count or start time')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    refs, onset = prepare(output, args.start_time)
    print(f'Human onset={onset["human_time_s"]:.4f}s; reference start frame={onset["start_frame_50hz"]}, '
          f'time={onset["start_time_s"]:.2f}s; suffix={onset["suffix_duration_s"]:.2f}s', flush=True)
    if args.prepare_only:
        return
    command = [sys.executable, str(ROOT / 'scripts/evaluate_dance_trials.py'), '--trials', str(args.trials),
               '--workers', str(args.workers), '--start-seed', '1', '--resume', '--motion-root', str(refs),
               '--output-dir', str(output)]
    if args.aggregate_only:
        command.append('--aggregate-only')
    subprocess.run(command, cwd=ROOT, check=True)
    # Reuse CI calculation, but clearly relabel this cropped evaluation.
    from evaluate_mujoco_50runs import confidence_report
    confidence_report(output, 1, args.trials)
    from plot_completion_rate import main as plot_completion
    original_args = sys.argv
    try:
        sys.argv = ['plot_completion_rate.py', '--input-dir', str(output)]
        plot_completion()
    finally:
        sys.argv = original_args


if __name__ == '__main__':
    main()
