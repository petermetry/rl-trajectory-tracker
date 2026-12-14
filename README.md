# 3D end-effector tracking with reinforcement learning

A PPO agent drives the seven joints of a simulated Franka Panda arm in PyBullet so that its end-effector
follows a moving 3D figure-eight. The agent sees the joint states, a noisy end-effector position and the
next points of the path, and it is rewarded for staying close while moving smoothly and economically.

![The trained policy tracking the moving target (blue)](results/tracking.gif)

## Results

The best checkpoint (380k of 1M training steps) was evaluated on 20 ten-second episodes with 5 mm of
noise on the measured end-effector position. The error is the true, noise-free distance between the
end-effector and the target.

| Metric | Value |
|---|---|
| Episodes completed without losing the target | 20 / 20 |
| Mean tracking error, whole episode | 2.6 cm |
| Mean tracking error after the first 2 s | 2.1 cm |
| 95th percentile after the first 2 s | 7.7 cm |
| Largest error (first step, arm starts 29 cm from the path) | 24 cm |

![End-effector path vs target, and tracking error over time](results/tracking_result.png)

The error is not uniform along the path: every episode has a bump to about 10 cm near t = 7 s, on the same
stretch of the figure-eight, which points to a configuration the policy handles poorly rather than to
sensor noise. Numbers are in [`results/metrics.json`](results/metrics.json).

## How it works

| | |
|---|---|
| **Observation (29)** | 7 joint angles, 7 joint velocities, noisy end-effector position (σ = 5 mm), current target and 3 look-ahead targets |
| **Action (7)** | joint-velocity commands, scaled to ±2 rad/s |
| **Timing** | 0.05 s per step (12 physics sub-steps), 200 steps per episode |
| **Reward** | exp(−10·d) − 0.1·‖Δa‖ − 0.01·‖a‖, where d is the true tracking error, and −10 if the arm drifts more than 0.5 m away (episode ends) |
| **Training** | PPO (Stable-Baselines3), 1M steps, best model kept by periodic evaluation; about 22 minutes on a 2-core CPU |

## Quick start

```bash
git clone https://github.com/petermetry/rl-trajectory-tracker.git
cd rl-trajectory-tracker
pip install -r requirements.txt

python train.py --timesteps 1000000        # saves models/best_model.zip
python evaluate.py --episodes 20 --gif     # writes results/metrics.json, tracking_result.png, tracking.gif
python evaluate.py --gui                   # watch one episode in the PyBullet window
```

The trained policy is included as `models/best_model.zip`, so `evaluate.py` runs without training first.

## Files

| File | Contents |
|---|---|
| `env.py` | Gymnasium environment: Franka Panda in PyBullet, figure-eight target, reward and termination |
| `train.py` | PPO training with a separate evaluation environment |
| `evaluate.py` | Headless metrics over several noisy episodes, plots, GIF, or a live GUI run |

## Fixes in December 2026

The first version did not learn to track. These changes made it work:

- **Separate physics clients.** Every PyBullet call now passes the environment's own client id. Before,
  the evaluation environment reset the training simulation in the middle of its rollouts.
- **One clock.** A step now advances the physics by the same 0.05 s as the target. Before, the target moved
  12 times faster than the arm could.
- **Failure penalty.** Losing the target now costs −10. Before, the per-step reward was mostly negative
  while exploring, so ending episodes early paid off and PPO learned to do exactly that.
- **Reward on the true error.** Noise now affects only what the policy observes, not the reward.
- **Evaluation.** Headless by default, with metrics over 20 episodes, the noise-free error and a GIF.

## Limitations

- Simulation only, with one fixed trajectory: the policy is not tested on paths it has not seen.
- Joint-velocity control with no model of motor dynamics or delays.
- The arm reaches the path in about 0.3 s from a fixed home pose; other starting poses are not tested.
