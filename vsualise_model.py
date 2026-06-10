"""
visualize_agent.py
------------------
Load a saved PPO or SAC checkpoint and record video trials.

Usage examples
--------------
# SAC – 3 trials, save to ./videos/
python visualize_agent.py --model_path sac_latent_agent_exp2.zip --agent_type sac

# PPO – 5 trials, custom output dir
python visualize_agent.py --model_path ppo_model_checkpoint_10000_steps.zip \
                          --agent_type ppo --n_trials 5 --output_dir ./results/

# Explicit VAE path, CPU-only
python visualize_agent.py --model_path sac_latent_agent_exp2.zip \
                          --agent_type sac --vae_path ./encoder_vae.pth \
                          --device cpu
"""

import argparse
import os
import sys

import numpy as np
import torch

# ── Optional: imageio for MP4 export ─────────────────────────────────────────
try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False

# ── Optional: cv2 fallback ────────────────────────────────────────────────────
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from stable_baselines3 import PPO, SAC

# Local modules (same directory as this script)
from homework2 import Hw2Env, ContinuousHw2Env, GymLatentHw2Env


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def tensor_to_uint8(pixel_tensor):
    """Convert a (C, H, W) float tensor in [0,1] → (H, W, C) uint8 array."""
    return (pixel_tensor * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)


def save_video_imageio(frames, path, fps):
    """Write frames to an MP4 file via imageio (requires imageio-ffmpeg)."""
    try:
        imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    except Exception as e:
        # Fallback: try without macro_block_size (older imageio versions)
        imageio.mimsave(path, frames, fps=fps)


def save_video_cv2(frames, path, fps):
    """Write frames to an MP4 file via OpenCV."""
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for frame in frames:
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()


def save_video(frames, path, fps):
    """Dispatch to whichever video-writing backend is available."""
    if IMAGEIO_AVAILABLE:
        save_video_imageio(frames, path, fps)
    elif CV2_AVAILABLE:
        save_video_cv2(frames, path, fps)
    else:
        raise RuntimeError(
            "No video backend found. Install imageio + imageio-ffmpeg:\n"
            "  pip install imageio imageio-ffmpeg\n"
            "or OpenCV:\n"
            "  pip install opencv-python"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Core logic
# ─────────────────────────────────────────────────────────────────────────────

def run_trial(gym_env, base_env, model, max_steps=300):
    """
    Run one episode and collect rendered frames.

    Returns
    -------
    frames       : list of (H, W, 3) uint8 arrays
    total_reward : float
    n_steps      : int
    success      : bool  – True if terminal (goal reached), False if truncated
    """
    obs, _ = gym_env.reset()

    frames = []
    total_reward = 0.0
    n_steps = 0
    success = False
    done = False

    while not done:
        # Capture the current visual state BEFORE acting so the video starts
        # from the initial configuration and ends on the final frame.
        pixel_tensor = base_env.state()          # (C, H, W) float [0,1]
        frames.append(tensor_to_uint8(pixel_tensor))

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminal, truncated, _ = gym_env.step(action)

        total_reward += reward
        n_steps += 1
        done = terminal or truncated

        if terminal:
            success = True

    # Append the very last frame so the viewer sees the terminal state
    frames.append(tensor_to_uint8(base_env.state()))

    return frames, total_reward, n_steps, success


def build_environments(agent_type, vae_path, device, with_sae, is_continuous):
    """Instantiate the base env and its Gym wrapper."""
    if agent_type == "ppo":
        if is_continuous:
            base_env = ContinuousHw2Env(render_mode="offscreen")
        else:
            base_env = Hw2Env(n_actions=8, render_mode="offscreen")

        gym_env = GymLatentHw2Env(base_env, vae_path=vae_path, device=device, model="PPO", with_vae=with_sae,
                                  is_continuous=is_continuous)
    else:  # sac
        base_env = ContinuousHw2Env(render_mode="offscreen")
        gym_env  = GymLatentHw2Env(base_env, vae_path=vae_path, device=device, model="SAC", with_vae=with_sae, is_continuous=True)
    return base_env, gym_env


def load_model(agent_type, model_path, gym_env, device):
    """Load the SB3 checkpoint."""
    cls = PPO if agent_type == "ppo" else SAC
    print(f"Loading {agent_type.upper()} model from: {model_path}")
    return cls.load(model_path, env=gym_env, device=device)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = {}
    p["model_path"] = "C:\\Users\\ast12\\PycharmProjects\\CMPE591-Proj\\ppo_tensorboard_exp3\\ppo_model_checkpoint_500000_steps.zip"
    p["agent_type"] = "PPO"
    p["n_trials"] = 5
    p["with_vae"]= False
    p["vae_path"] = "C:\\Users\\ast12\\PycharmProjects\\CMPE591-Proj\\encoder_vae.pth"
    p["output_dir"] = "C:\\Users\\ast12\\PycharmProjects\\CMPE591-Proj\\output_vids\\PPO_conts_with_SAC\\"
    p["fps"] = 30
    p["device"] = "cpu"
    p["is_continuous"] = True  # Set to True if visualizing a Continuous PPO run!

    return p


def main():
    args = parse_args()

    # ── Resolve device ────────────────────────────────────────────────────────
    device = args["device"]
    print(f"Using device: {device}")

    # ── Sanity-check paths ────────────────────────────────────────────────────
    if not os.path.exists(args["vae_path"]):
        sys.exit(f"[ERROR] VAE weights not found: {args['vae_path']}")

    # SB3 adds .zip automatically; accept both styles from the user
    model_file = args["model_path"] if args["model_path"].endswith(".zip") else args["model_path"] + ".zip"
    if not os.path.exists(model_file):
        sys.exit(f"[ERROR] Model file not found: {model_file}")

    os.makedirs(args["output_dir"], exist_ok=True)

    # ── Build environments and load model ─────────────────────────────────────
    agent_type = args["agent_type"].lower()
    base_env, gym_env = build_environments(agent_type, args["vae_path"], device, args['with_vae'], args['is_continuous'])
    model = load_model(agent_type, args["model_path"], gym_env, device)

    model_stem = os.path.splitext(os.path.basename(args["model_path"]))[0]

    # ── Run trials ────────────────────────────────────────────────────────────
    results = []
    print(f"\nRunning {args['n_trials']} trial(s)…\n{'─' * 50}")

    for i in range(args['n_trials']):
        print(f"Trial {i + 1}/{args['n_trials']}", end="  ", flush=True)

        frames, total_reward, n_steps, success = run_trial(
            gym_env, base_env, model, max_steps=base_env._max_timesteps
        )

        status = "success" if success else "failed"
        print(f"→  {status.upper():7s} | steps: {n_steps:4d} | reward: {total_reward:8.2f}")

        video_name = f"{model_stem}_trial{i + 1:02d}_{status}.mp4"
        video_path = os.path.join(args['output_dir'], video_name)
        save_video(frames, video_path, args["fps"])
        print(f"            Saved: {video_path}")

        results.append({"trial": i + 1, "success": success,
                         "steps": n_steps, "reward": total_reward})

    # ── Summary ───────────────────────────────────────────────────────────────
    n_success   = sum(r["success"] for r in results)
    avg_reward  = np.mean([r["reward"] for r in results])
    avg_steps   = np.mean([r["steps"]  for r in results])

    print(f"\n{'─' * 50}")
    print(f"Summary  ({agent_type.upper()} · {model_stem})")
    print(f"  Trials   : {args['n_trials']}")
    print(f"  Successes: {n_success}/{args['n_trials']}  "
          f"({100 * n_success / args['n_trials']:.0f} %)")
    print(f"  Avg steps : {avg_steps:.1f}")
    print(f"  Avg reward: {avg_reward:.2f}")
    print(f"  Videos saved to: {os.path.abspath(args['output_dir'])}/")


if __name__ == "__main__":
    main()