"""Convert one AMASS SMPL-X clip to Omni's 22-joint input without changing its world motion."""
import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True, help='SMPLX_NEUTRAL.npz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f'SMPL-X body model required: {args.model}')
    import torch
    import smplx
    with np.load(args.input, allow_pickle=False) as source:
        rate = float(source['mocap_frame_rate'])
        stride = round(rate / args.fps)
        if stride < 1 or not np.isclose(rate, args.fps * stride):
            raise ValueError('Output FPS must divide input FPS exactly')
        if str(source['gender'].item()) != 'neutral':
            raise ValueError('This converter requires a neutral source and neutral model')
        beta = np.asarray(source['betas'], dtype=np.float32).reshape(1, -1)
        values = {k: np.asarray(source[k][::stride], dtype=np.float32) for k in
                  ('trans', 'root_orient', 'pose_body', 'pose_hand', 'pose_jaw', 'pose_eye')}
    if not all(np.isfinite(v).all() for v in values.values()) or not np.isfinite(beta).all():
        raise ValueError('Nonfinite source parameters')
    model = smplx.SMPLX(model_path=str(args.model), gender='neutral', num_betas=beta.shape[1],
                        use_pca=False, flat_hand_mean=True, batch_size=1).eval()
    joints = []
    with torch.no_grad():
        betas = torch.from_numpy(beta)
        # Height in rest pose uses SMPL-X's native Y-up body convention.
        rest = model(betas=betas)
        height = float(rest.vertices[0, :, 1].max() - rest.vertices[0, :, 1].min())
        for start in range(0, len(values['trans']), 32):
            v = {k: torch.from_numpy(a[start:start + 32]) for k, a in values.items()}
            count = len(v['trans'])
            out = model(betas=betas.expand(count, -1), transl=v['trans'], global_orient=v['root_orient'],
                        body_pose=v['pose_body'], expression=torch.zeros(count, model.num_expression_coeffs),
                        left_hand_pose=v['pose_hand'][:, :45],
                        right_hand_pose=v['pose_hand'][:, 45:], jaw_pose=v['pose_jaw'],
                        leye_pose=v['pose_eye'][:, :3], reye_pose=v['pose_eye'][:, 3:])
            joints.append(out.joints[:, :22].cpu().numpy())
    positions = np.concatenate(joints)
    if height <= 0 or not np.isfinite(positions).all():
        raise ValueError('Invalid SMPL-X FK result')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, global_joint_positions=positions, height=height, fps=args.fps,
             source_file=str(args.input.resolve()), source_fps=rate)
    print(f'Saved {args.output}: {len(positions)} frames at {args.fps} Hz, height={height:.4f} m')

if __name__ == '__main__':
    main()
