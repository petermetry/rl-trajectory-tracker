import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from env import TrajectoryTrackingEnv


def run_episode(model, env, seed, frames=None):
    obs, _ = env.reset(seed=seed)
    ee, target, err = [], [], []
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        ee.append(info["ee_true"])          # noise-free end-effector position
        target.append(obs[17:20])           # current target point
        err.append(info["dist"])
        if frames is not None:
            frames.append(env.render())
        if terminated or truncated:
            break
    return np.array(ee), np.array(target), np.array(err), bool(terminated)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained tracking policy")
    parser.add_argument("--model", default="models/best_model")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--noise", type=float, default=0.005, help="end-effector observation noise std (m)")
    parser.add_argument("--gui", action="store_true", help="watch one episode in the PyBullet GUI")
    parser.add_argument("--gif", action="store_true", help="also render results/tracking.gif")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    if not os.path.exists(args.model + ".zip"):
        print("Trained model not found. Run train.py first.")
        return
    model = PPO.load(args.model)
    os.makedirs(args.out, exist_ok=True)

    if args.gui:
        env = TrajectoryTrackingEnv(render_mode="human", noise_std=args.noise)
        run_episode(model, env, seed=0)
        env.close()
        return

    # Metrics over several noisy episodes (the noise is the only source of randomness)
    env = TrajectoryTrackingEnv(render_mode=None, noise_std=args.noise)
    episodes = [run_episode(model, env, seed=s) for s in range(args.episodes)]
    env.close()

    all_err = np.concatenate([e[2] for e in episodes])
    settled = np.concatenate([e[2][40:] for e in episodes])  # after the first 2 s (initial approach)
    metrics = {
        "episodes": args.episodes,
        "observation_noise_m": args.noise,
        "episodes_completed": int(sum(not e[3] for e in episodes)),
        "mean_error_cm": float(100 * all_err.mean()),
        "rms_error_cm": float(100 * np.sqrt((all_err ** 2).mean())),
        "max_error_cm": float(100 * all_err.max()),
        "mean_error_after_2s_cm": float(100 * settled.mean()),
        "p95_error_after_2s_cm": float(100 * np.percentile(settled, 95)),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}" if k == "observation_noise_m" else (f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}"))

    # Figure: 3D path and error over time for the first episode
    ee, target, err, _ = episodes[0]
    t = np.arange(1, len(err) + 1) * 0.05
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(*target.T, "--", color="#1f5fbf", label="Target path")
    ax.plot(*ee.T, color="#d62728", lw=2, label="End-effector")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("End-effector vs target (episode 1)")
    ax.legend(loc="upper left")
    ax2 = fig.add_subplot(1, 2, 2)
    for _, _, e, _ in episodes:
        ax2.plot(np.arange(1, len(e) + 1) * 0.05, 100 * e, color="0.75", lw=0.8)
    ax2.plot(t, 100 * err, color="#d62728", lw=1.5, label="Episode 1")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Tracking error (cm)")
    ax2.set_title(f"Tracking error, {args.episodes} episodes with {1000 * args.noise:.0f} mm sensor noise")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "tracking_result.png"), dpi=130)
    print(f"Saved {args.out}/metrics.json and {args.out}/tracking_result.png")

    if args.gif:
        import imageio.v2 as imageio

        env = TrajectoryTrackingEnv(render_mode="rgb_array", noise_std=args.noise)
        frames = []
        run_episode(model, env, seed=0, frames=frames)
        env.close()
        imageio.mimsave(os.path.join(args.out, "tracking.gif"), frames[::2], duration=0.1, loop=0)
        print(f"Saved {args.out}/tracking.gif")


if __name__ == "__main__":
    main()
