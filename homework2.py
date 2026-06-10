import json

import mujoco
import torch
import torchvision.transforms as transforms
import numpy as np
import environment

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

from VAE_image_generate import StateVAE

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback


class Hw2Env(environment.BaseEnv):

    def __init__(self, n_actions=8, **kwargs) -> None:
        super().__init__(**kwargs)
        self._n_actions = n_actions
        self._delta = 0.05

        theta = np.linspace(0, 2 * np.pi, n_actions, endpoint=False)
        actions = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        self._actions = {i: action for i, action in enumerate(actions)}

        self._goal_thresh = 0.075  # INCREASED: Easier goal detection
        self._max_timesteps = 300  # INCREASED: Give agent time to maneuver
        self._prev_obj_pos = None  # NEW: Track pure object movement

    def _create_scene(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        scene = environment.create_tabletop_scene()
        obj_pos = [np.random.uniform(0.25, 0.75),
                   np.random.uniform(-0.3, 0.3),
                   1.5]
        goal_pos = [np.random.uniform(0.25, 0.75),
                    np.random.uniform(-0.3, 0.3),
                    1.025]
        environment.create_object(scene, "box", pos=obj_pos, quat=[0, 0, 0, 1],
                                  size=[0.03, 0.03, 0.03], rgba=[0.8, 0.2, 0.2, 1],
                                  name="obj1")
        environment.create_visual(scene, "cylinder", pos=goal_pos, quat=[0, 0, 0, 1],
                                  size=[0.05, 0.005], rgba=[0.2, 1.0, 0.2, 1],
                                  name="goal")
        return scene

    def reset(self):
        # Call the parent class reset to handle MuJoCo initialization
        super().reset()
        # Reset the state vector for the new episode's coordinates
        if hasattr(self, '_ee_site'):
            self._prev_obj_pos = self.high_level_state()[2:4]

    def state(self):
        if self._render_mode == "offscreen":
            self.viewer.update_scene(self.data, camera="topdown")
            pixels = torch.tensor(self.viewer.render().copy(), dtype=torch.uint8).permute(2, 0, 1)
        else:
            width, height = self.viewer.viewport.width, self.viewer.viewport.height
            rect = mujoco.MjrRect(0, 0, width, height)

            rgb = np.zeros((height, width, 3), dtype=np.uint8)

            mujoco.mjr_readPixels(rgb, None, rect, self.viewer.ctx)

            pixels = torch.tensor(np.flipud(rgb).copy(), dtype=torch.uint8).permute(2, 0, 1)
            pixels = transforms.functional.center_crop(pixels, min(pixels.shape[1:]))
            pixels = transforms.functional.resize(pixels, (128, 128))
        return pixels / 255.0

    def high_level_state(self):
        ee_pos = self.data.site(self._ee_site).xpos[:2]
        obj_pos = self.data.body("obj1").xpos[:2]
        goal_pos = self.data.site("goal").xpos[:2]
        d1 = ee_pos-obj_pos
        d2 = obj_pos-goal_pos
        return np.concatenate([ee_pos, obj_pos, goal_pos, d1, d2, [np.arctan2(d1[1], d1[0]), np.arctan2(d2[1], d2[0])]])

    def reward(self):
        state = self.high_level_state()
        ee_pos = state[:2]
        obj_pos = state[2:4]
        goal_pos = state[4:6]

        d_ee_to_obj = np.linalg.norm(ee_pos - obj_pos)
        d_obj_to_goal = np.linalg.norm(obj_pos - goal_pos)

        # 1. Distance-based penalties (Note: moving object is weighted 2x heavier than arm distance)
        r_ee_to_obj = -0.1 * d_ee_to_obj
        r_obj_to_goal = -0.2 * d_obj_to_goal

        # 2. Directional push bonus (Cosine Similarity)
        obj_movement = obj_pos - self._prev_obj_pos
        dir_to_goal = (goal_pos - obj_pos) / (np.linalg.norm(goal_pos - obj_pos) + 1e-8)

        # Only reward if the object moved, and if it moved in the direction of the goal
        r_direction = 0.5 * max(0, np.dot(obj_movement / (np.linalg.norm(obj_movement) + 1e-8), dir_to_goal))
        if np.linalg.norm(obj_movement) < 1e-6:
            r_direction = 0.0

        # 3. Time penalty to force fast execution
        r_step = -1

        # Update tracker for the next step
        self._prev_obj_pos = obj_pos.copy()

        return float(r_ee_to_obj + r_direction + r_step) # r_obj_to_goal +

    def is_terminal(self):
        obj_pos = self.data.body("obj1").xpos[:2]
        goal_pos = self.data.site("goal").xpos[:2]
        return np.linalg.norm(obj_pos - goal_pos) < self._goal_thresh

    def is_truncated(self):
        return self._t >= self._max_timesteps

    def step(self, action_id):
        action = self._actions[int(action_id)] * self._delta
        ee_pos = self.data.site(self._ee_site).xpos[:2]
        target_pos = np.concatenate([ee_pos, [1.06]])
        target_pos[:2] = np.clip(target_pos[:2] + action, [0.25, -0.3], [0.75, 0.3])
        success = self._set_ee_in_cartesian(target_pos, rotation=[-90, 0, 180], n_splits=5, threshold=0.04, max_iters=100)
        self._t += 1

        state = self.high_level_state()
        reward = self.reward()
        terminal = self.is_terminal()

        truncated = self.is_truncated()

        return state, reward, terminal, truncated


class ContinuousHw2Env(Hw2Env):
    def step(self, action):
        # Action is expected to be a 2D continuous vector [dx, dy] in range [-1, 1]
        scaled_action = action * self._delta
        ee_pos = self.data.site(self._ee_site).xpos[:2]

        target_pos = np.concatenate([ee_pos, [1.06]])
        target_pos[:2] = np.clip(target_pos[:2] + scaled_action, [0.25, -0.3], [0.75, 0.3])

        success = self._set_ee_in_cartesian(target_pos, rotation=[-90, 0, 180], n_splits=5, threshold=0.04, max_iters=100)
        self._t += 1

        state = self.high_level_state()
        reward = self.reward()
        terminal = self.is_terminal()
        truncated = self.is_truncated()

        return state, reward, terminal, truncated


# --- UPDATED: Gymnasium Wrapper with Combined State ---
class GymLatentHw2Env(gym.Env):
    def __init__(self, base_env, vae_path="encoder_vae.pth", device="cuda", model="PPO", is_continuous=True, with_vae = False):
        super().__init__()
        self.base_env = base_env
        self.device = device
        self.with_vae = with_vae

        self.vae = StateVAE(latent_dim=64).to(device)
        self.vae.load_state_dict(torch.load(vae_path, map_location=device))
        self.vae.eval()

        #for PPO
        if not is_continuous:
            self.action_space = spaces.Discrete(8)
        # for SAC
        else:
            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(2,),
                dtype=np.float32
            )

        # observation space is now 64 (VAE) + 12 (High Level State) = 76
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(76,) if with_vae else (12,), # (76,),
            dtype=np.float32
        )

    def _get_combined_state(self):
        # 1. Extract Visual Latent (64-D)
        if self.with_vae:
            pixels = self.base_env.state().unsqueeze(0).to(self.device)
            with torch.no_grad():
                x = self.vae.encoder(pixels)
                x = x.view(x.size(0), -1)
                mu = self.vae.fc_mu(x)
            latent_vec = mu.squeeze(0).cpu().numpy().astype(np.float32)

        # 2. Extract Explicit High-Level State (12-D)
        hl_state = self.base_env.high_level_state().astype(np.float32)

        if self.with_vae:
            # 3. Fuse them together (76-D)
            return np.concatenate([latent_vec, hl_state]) #
        else:
            return np.concatenate([hl_state])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.base_env.reset()
        return self._get_combined_state(), {}

    def step(self, action):
        _, reward, is_terminal, is_truncated = self.base_env.step(action)

        # Add termination jackpot
        #if is_terminal:
            #reward += 50.0

        return self._get_combined_state(), float(reward), bool(is_terminal), bool(is_truncated), {}


# --- NEW: SB3 PPO Training Loop ---
def train_sb3_ppo(config, with_vae, cont_action):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    #base_env = Hw2Env(n_actions=config["N_ACTIONS"], render_mode="offscreen")
    base_env = ContinuousHw2Env(render_mode="offscreen") if cont_action else Hw2Env(n_actions=config["N_ACTIONS"],
                                                                                    render_mode="offscreen")
    env = GymLatentHw2Env(base_env, vae_path="encoder_vae.pth", device=device, with_vae= with_vae, model="PPO", is_continuous=cont_action)

    tb_log_dir = f"./ppo_tensorboard_exp{config['NO_EXP']}/"

    checkpoint_callback = CheckpointCallback(
        save_freq=config.get("LOG_FREQ", 2048),  # Save frequency in timesteps
        save_path=tb_log_dir,
        name_prefix="ppo_model_checkpoint"
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config["LEARNING_RATE"],
        n_steps=2048,
        batch_size=64,
        gamma=config["GAMMA"],
        verbose=1,
        tensorboard_log=tb_log_dir
    )

    print(f"Starting PPO Training... Logging to {tb_log_dir}")
    model.learn(total_timesteps=config["TOTAL_TIMESTEPS"], callback=checkpoint_callback, progress_bar=True)

    save_path = f"ppo_latent_agent_exp{config['NO_EXP']}"
    model.save(save_path)
    print(f"Training complete. Model saved to {save_path}.zip")

def train_sb3_sac(config):
    device =  "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize the continuous environments
    base_env = ContinuousHw2Env(render_mode="offscreen")
    env = GymLatentHw2Env(base_env, vae_path="encoder_vae.pth", device=device, model="SAC", is_continuous=True)

    tb_log_dir = f"./sac_tensorboard_exp{config['NO_EXP']}/"

    # Setup the callback to save the model periodically in the tensorboard directory
    checkpoint_callback = CheckpointCallback(
        save_freq=config.get("LOG_FREQ", 2048), # Save frequency in timesteps
        save_path=tb_log_dir,
        name_prefix=f"sac_model_checkpoint_{config['NO_EXP']}"
    )

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=config["LEARNING_RATE"],
        buffer_size=100000,   # Standard replay buffer size for SAC
        batch_size=256,       # Standard batch size for SAC
        gamma=config["GAMMA"],
        verbose=1,
        tensorboard_log=tb_log_dir
    )

    print(f"Starting SAC Training... Logging to {tb_log_dir}")
    model.learn(
        total_timesteps=config["TOTAL_TIMESTEPS"],
        callback=checkpoint_callback,
        progress_bar=True
    )

    save_path = f"sac_latent_agent_exp{config['NO_EXP']}"
    model.save(save_path)
    print(f"Training complete. Final model saved to {save_path}.zip")

if __name__ == "__main__":
    config = {
        "GAMMA": 0.99,
        "LEARNING_RATE": 0.0003, # PPO standard LR
        "N_ACTIONS": 8,
        "TOTAL_TIMESTEPS": 500000, # 500k steps is standard for this complexity
        "NO_EXP": 3,
        "LOG_FREQ": 5000
    }

    with open(f"config_exp_{config['NO_EXP']}.json", "w") as f:
        json.dump(config, f)

    #train_sb3_sac(config)
    train_sb3_ppo(config, with_vae=False, cont_action=True)
