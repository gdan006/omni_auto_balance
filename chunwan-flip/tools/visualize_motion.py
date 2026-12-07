"""
Visualize Unitree G1 mimic motion (NPZ) as a 3D point-cloud animation.

Saves as GIF or opens an interactive matplotlib window.
Does NOT require Isaac Sim — only numpy + matplotlib + pillow.

NPZ format expected (produced by csv_to_npz.py):
    body_pos_w  : (T, B, 3)   world-frame body positions, Z-up
    fps         : scalar or (1,)

Body index convention (G1 29DOF, Isaac DFS order):
    0           pelvis (root)
    1-6         left  leg  (hip_pitch → hip_roll → hip_yaw → knee → ankle_pitch → ankle_roll)
    7-12        right leg
    13-15       waist chain (yaw → roll → pitch/torso)
    16-22       left  arm  (shoulder × 3 → elbow → wrist × 3)
    23-29       right arm

Usage
-----
    # Save GIF
    python visualize_motion.py -f motion.npz

    # Custom output path
    python visualize_motion.py -f motion.npz -o /tmp/dance.gif

    # Interactive window
    python visualize_motion.py -f motion.npz --show

    # Tune camera
    python visualize_motion.py -f motion.npz --elev 20 --azim -45

    # Batch: all NPZ in a folder → GIF next to each file
    for f in motions/*.npz; do
        python visualize_motion.py -f "$f" -o "${f%.npz}.gif"
    done
"""

import argparse
import numpy as np

# Body indices highlighted in the animation
_FEET_IDX  = (6, 12)   # left/right ankle_roll_link  → red
_HANDS_IDX = (22, 29)  # left/right wrist_yaw_link   → green


def parse_args():
    p = argparse.ArgumentParser(description="Visualize G1 mimic NPZ as 3D GIF.")
    p.add_argument("-f", "--file",   type=str,   required=True,
                   help="Path to .npz file containing body_pos_w")
    p.add_argument("-o", "--output", type=str,   default=None,
                   help="Output GIF path (default: /tmp/<stem>.gif)")
    p.add_argument("--show",  action="store_true",
                   help="Open interactive matplotlib window instead of saving")
    p.add_argument("--fps",   type=int,   default=None,
                   help="Playback fps override (default: read from NPZ, fallback 30)")
    p.add_argument("--xlim",  type=float, nargs=2, default=[-2, 2],  metavar=("X0", "X1"))
    p.add_argument("--ylim",  type=float, nargs=2, default=[-2, 2],  metavar=("Y0", "Y1"))
    p.add_argument("--zlim",  type=float, nargs=2, default=[0, 2],   metavar=("Z0", "Z1"))
    p.add_argument("--elev",  type=float, default=15,
                   help="Camera elevation in degrees (default 15)")
    p.add_argument("--azim",  type=float, default=-60,
                   help="Camera azimuth in degrees (default -60)")
    return p.parse_args()


def _draw_floor(ax, xlim, ylim, z=0.0, alpha=0.08):
    """Translucent ground plane at z."""
    xx, yy = np.meshgrid(xlim, ylim)
    zz = np.full_like(xx, z, dtype=float)
    ax.plot_surface(xx, yy, zz, alpha=alpha, color="gray", zorder=0)


def main():
    args = parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    # ── load ──────────────────────────────────────────────────────────────
    d = np.load(args.file)
    if "body_pos_w" not in d:
        raise KeyError(
            f"'body_pos_w' not found in {args.file}.\n"
            f"Available keys: {list(d.keys())}\n"
            "Generate it with csv_to_npz.py first."
        )

    pos = np.asarray(d["body_pos_w"], dtype=np.float32)   # (T, B, 3)
    fps = args.fps or (int(d["fps"][0]) if "fps" in d else 30)
    T, B, _ = pos.shape
    print(f"Loaded: {args.file}")
    print(f"  Frames={T}  Bodies={B}  FPS={fps}")

    feet  = [k for k in _FEET_IDX  if k < B]
    hands = [k for k in _HANDS_IDX if k < B]
    stem  = args.file.rsplit("/", 1)[-1].removesuffix(".npz")
    out   = args.output or f"/tmp/{stem}.gif"

    # ── figure ────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(6, 8))
    ax  = fig.add_subplot(111, projection="3d")

    def update(frame):
        ax.cla()
        p = pos[frame]                             # (B, 3)

        _draw_floor(ax, args.xlim, args.ylim)

        # All body points — steelblue
        ax.scatter(p[:, 0], p[:, 1], p[:, 2],
                   c="steelblue", s=30, depthshade=True, zorder=3)

        # Feet — red
        for k in feet:
            ax.scatter(p[k, 0], p[k, 1], p[k, 2], c="red", s=55, zorder=5)

        # Hands — green
        for k in hands:
            ax.scatter(p[k, 0], p[k, 1], p[k, 2], c="limegreen", s=40, zorder=5)

        ax.set_xlim(*args.xlim)
        ax.set_ylim(*args.ylim)
        ax.set_zlim(*args.zlim)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z (up)")
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.set_title(f"{stem}   {frame + 1}/{T}   {fps} fps")

    ani = animation.FuncAnimation(
        fig, update, frames=T, interval=max(1, 1000 // fps), repeat=True
    )

    if args.show:
        plt.show()
    else:
        ani.save(out, writer="pillow", fps=fps)
        print(f"Saved → {out}")


if __name__ == "__main__":
    main()
