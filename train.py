import argparse
import os

import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from env import TrajectoryTrackingEnv


def main():
    parser = argparse.ArgumentParser(description="Train a PPO policy for 3D end-effector tracking")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", type=float, default=0.005, help="end-effector observation noise std (m)")
    args = parser.parse_args()
    torch.set_num_threads(1)  # a small MLP trains faster single-threaded on CPU

    models_dir = "models"
    logs_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    env = Monitor(TrajectoryTrackingEnv(render_mode=None, noise_std=args.noise))
    check_env(env.unwrapped)  # validate the Gymnasium API

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        seed=args.seed,
        tensorboard_log=logs_dir,
    )

    # Separate evaluation env (its own PyBullet client); saves the best policy
    eval_env = Monitor(TrajectoryTrackingEnv(render_mode=None, noise_std=args.noise))
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=logs_dir,
        eval_freq=10_000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    print("Starting training...")
    model.learn(total_timesteps=args.timesteps, callback=eval_callback)
    model.save(f"{models_dir}/final_model")
    print("Training complete.")


if __name__ == "__main__":
    main()
