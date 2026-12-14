import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np


class TrajectoryTrackingEnv(gym.Env):
    """Franka Panda end-effector tracking a moving 3D figure-eight in PyBullet.

    Every PyBullet call passes this env's own physicsClientId, so a training env
    and an evaluation env can run side by side without resetting each other.
    One env step is `dt` seconds of simulated time, split into `n_substeps`
    physics steps, so the arm and the target trajectory share the same clock.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, render_mode=None, noise_std=0.005, n_substeps=12):
        super().__init__()
        self.render_mode = render_mode
        self.noise_std = noise_std

        # Simulation timing: one env step = dt seconds = n_substeps physics steps
        self.dt = 0.05
        self.n_substeps = n_substeps

        # Setup PyBullet (one client per env)
        self.cid = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)

        # Action space: 7 DoF joint velocities
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        # Observation space:
        # 7 (q) + 7 (dq) + 3 (ee_pos) + 3 (target) + 9 (3 future targets) = 29
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(29,), dtype=np.float32)

        self.robot = None
        self.num_joints = 7
        self.ee_link_idx = 11  # Franka hand (grasp target)
        self.t = 0.0
        self.prev_action = np.zeros(7)
        self.ee_true = np.zeros(3)  # noise-free end-effector position, for metrics

        self._load_world()

    def _load_world(self):
        p.resetSimulation(physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(self.dt / self.n_substeps, physicsClientId=self.cid)
        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.cid)
        self.robot = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, physicsClientId=self.cid)

        for j in range(self.num_joints):
            p.changeDynamics(self.robot, j, linearDamping=0, angularDamping=0, physicsClientId=self.cid)

        # Visual-only marker for the moving target (no collision), shown when rendering
        self.marker = None
        if self.render_mode is not None:
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.02, rgbaColor=[0.1, 0.4, 1.0, 1.0],
                                      physicsClientId=self.cid)
            self.marker = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                                            basePosition=self._get_trajectory_point(0.0).tolist(),
                                            physicsClientId=self.cid)

    def _get_trajectory_point(self, t):
        # 3D figure-eight (Lissajous) in front of the robot
        x = 0.5 + 0.15 * np.sin(2 * t)
        y = 0.2 * np.cos(t)
        z = 0.4 + 0.15 * np.sin(t)
        return np.array([x, y, z])

    def _get_obs(self):
        joint_states = p.getJointStates(self.robot, range(self.num_joints), physicsClientId=self.cid)
        q = np.array([state[0] for state in joint_states])
        dq = np.array([state[1] for state in joint_states])

        ee_state = p.getLinkState(self.robot, self.ee_link_idx, physicsClientId=self.cid)
        self.ee_true = np.array(ee_state[0])

        # Observation uncertainty: the policy only sees a noisy end-effector position
        ee_obs = self.ee_true + self.np_random.normal(0, self.noise_std, size=3)

        # Current target plus 3 look-ahead targets (t, t+dt, t+2dt, t+3dt)
        targets = [self._get_trajectory_point(self.t + i * self.dt) for i in range(4)]

        obs = np.concatenate([q, dq, ee_obs] + targets)
        return np.clip(obs, -5.0, 5.0).astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        scaled_action = action * 2.0  # rad/s

        p.setJointMotorControlArray(
            self.robot,
            range(self.num_joints),
            p.VELOCITY_CONTROL,
            targetVelocities=scaled_action,
            physicsClientId=self.cid,
        )
        for _ in range(self.n_substeps):
            p.stepSimulation(physicsClientId=self.cid)
        self.t += self.dt

        obs = self._get_obs()
        target_pos = obs[17:20]
        if self.marker is not None:
            p.resetBasePositionAndOrientation(self.marker, target_pos.tolist(), [0, 0, 0, 1],
                                              physicsClientId=self.cid)

        # Reward uses the true tracking error; noise only affects what the policy observes
        dist = float(np.linalg.norm(self.ee_true - target_pos))
        r_dist = np.exp(-10.0 * dist)
        r_smooth = -0.1 * np.linalg.norm(action - self.prev_action)
        r_energy = -0.01 * np.linalg.norm(action)

        terminated = bool(dist > 0.5)   # arm has lost the target
        # Losing the target costs more than any run of bad steps, so ending an episode early never pays
        r_fail = -10.0 if terminated else 0.0

        reward = float(r_dist + r_smooth + r_energy + r_fail)
        self.prev_action = action.copy()

        truncated = bool(self.t >= 10.0 - 1e-9)  # 200 steps

        return obs, reward, terminated, truncated, {"dist": dist, "ee_true": self.ee_true.copy()}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0.0
        self.prev_action = np.zeros(7)
        # Reuse the loaded world: resetting the joints is enough and avoids reloading the URDF every episode
        if self.marker is not None:
            p.resetBasePositionAndOrientation(self.marker, self._get_trajectory_point(0.0).tolist(),
                                              [0, 0, 0, 1], physicsClientId=self.cid)

        home_q = [0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4]
        for j in range(self.num_joints):
            p.resetJointState(self.robot, j, home_q[j], targetVelocity=0.0, physicsClientId=self.cid)
        # Clear the previous episode's velocity commands
        p.setJointMotorControlArray(self.robot, range(self.num_joints), p.VELOCITY_CONTROL,
                                    targetVelocities=[0.0] * self.num_joints, physicsClientId=self.cid)

        return self._get_obs(), {}

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        view = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=[0.35, 0.0, 0.4], distance=1.45,
                                                   yaw=40, pitch=-20, roll=0, upAxisIndex=2)
        proj = p.computeProjectionMatrixFOV(fov=50, aspect=4 / 3, nearVal=0.05, farVal=5.0)
        w, h, rgb, _, _ = p.getCameraImage(480, 360, view, proj, renderer=p.ER_TINY_RENDERER,
                                           physicsClientId=self.cid)
        return np.reshape(np.asarray(rgb, dtype=np.uint8), (h, w, 4))[:, :, :3]

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)
