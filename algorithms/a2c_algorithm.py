"""
a2c_algorithm.py - Advantage Actor Critic implementation
"""
from typing import Dict, Any, Optional, Tuple
import numpy as np
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from algorithms.base_algorithm import BaseRLAlgorithm
import time


class A2CAlgorithm(BaseRLAlgorithm):
    """A2C Algorithm implementation using Stable Baselines3"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None,
        n_envs: int = 4
    ):
        """
        Initialize A2C algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: A2C-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
            n_envs: Number of parallel environments
        """
        self.n_envs = n_envs
        super().__init__(env_id, config, seed, device, log_dir)
        self.build_model()
    
    def _create_environments(self):
        """Create vectorized environments for A2C with constraint wrapper support"""
        import gymnasium as gym
        from pathlib import Path
        import sys
        
        # Add project root to path for importing env_wrappers
        project_root = Path(__file__).parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        
        try:
            from env_wrappers import make_constrained_halfcheetah
        except ImportError:
            make_constrained_halfcheetah = None
        
        # Get environment config and constraint type
        env_config = self.config.get("environment", {}) if isinstance(self.config, dict) else {}
        constraint_type = env_config.get("constraint_type", None)
        
        def make_env(rank: int):
            def _init():
                # Use constraint wrapper if specified
                if (make_constrained_halfcheetah is not None and 
                    "HalfCheetah" in self.env_id and 
                    constraint_type in ["forward", "strict"]):
                    
                    # Extract constraint parameters (same as base_algorithm)
                    constraint_params = {}
                    if constraint_type == "forward":
                        constraint_params = {
                            "max_distance": env_config.get("max_distance", 100.0),
                            "max_y_distance": env_config.get("max_y_distance", 10.0),
                            "min_z_height": env_config.get("min_z_height", 0.5),
                            "check_3d_bounds": env_config.get("check_3d_bounds", True),
                            "check_upside_down": env_config.get("check_upside_down", True),
                            "max_tilt_angle": env_config.get("max_tilt_angle", 1.5),
                            "exploration_steps": env_config.get("exploration_steps", 50),
                            "backward_penalty": env_config.get("backward_penalty", 0.5),  # Legacy, not used
                            "forward_bonus": env_config.get("forward_bonus", 1.0),  # Legacy, not used
                            "forward_velocity_scale": env_config.get("forward_velocity_scale", 0.1),
                            "backward_penalty_scale": env_config.get("backward_penalty_scale", 0.1)
                        }
                    elif constraint_type == "strict":
                        constraint_params = {
                            "backward_threshold": env_config.get("backward_threshold", -0.1),
                            "backward_penalty": env_config.get("backward_penalty", 10.0),
                            "max_steps_backward": env_config.get("max_steps_backward", 50)
                        }
                    
                    env = make_constrained_halfcheetah(
                        env_id=self.env_id,
                        constraint_type=constraint_type,
                        **constraint_params
                    )
                else:
                    env = gym.make(self.env_id)
                env.reset(seed=self.seed + rank)
                return env
            return _init
        
        # Create vectorized training environment
        if self.n_envs > 1:
            self.env = SubprocVecEnv([make_env(i) for i in range(self.n_envs)])
        else:
            self.env = DummyVecEnv([make_env(0)])
        
        # Create single evaluation environment (with constraint wrapper if needed)
        if (make_constrained_halfcheetah is not None and 
            "HalfCheetah" in self.env_id and 
            constraint_type in ["forward", "strict"]):
            
            constraint_params = {}
            if constraint_type == "forward":
                constraint_params = {
                    "max_distance": env_config.get("max_distance", 100.0),
                    "max_y_distance": env_config.get("max_y_distance", 10.0),
                    "min_z_height": env_config.get("min_z_height", 0.5),
                    "check_3d_bounds": env_config.get("check_3d_bounds", True),
                    "check_upside_down": env_config.get("check_upside_down", True),
                    "max_tilt_angle": env_config.get("max_tilt_angle", 1.5),
                    "exploration_steps": env_config.get("exploration_steps", 50),
                    "backward_penalty": env_config.get("backward_penalty", 0.5),  # Legacy, not used
                    "forward_bonus": env_config.get("forward_bonus", 1.0)  # Legacy, not used
                }
            elif constraint_type == "strict":
                constraint_params = {
                    "backward_threshold": env_config.get("backward_threshold", -0.1),
                    "backward_penalty": env_config.get("backward_penalty", 10.0),
                    "max_steps_backward": env_config.get("max_steps_backward", 50)
                }
            
            self.eval_env = make_constrained_halfcheetah(
                env_id=self.env_id,
                constraint_type=constraint_type,
                **constraint_params
            )
        else:
            self.eval_env = gym.make(self.env_id)
        self.eval_env.reset(seed=self.seed + 100)
        
        # Get environment information
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        
        # Determine if environment is continuous or discrete
        import gymnasium as gym
        self.is_continuous = isinstance(self.action_space, gym.spaces.Box)
    
    def build_model(self) -> A2C:
        """Build the A2C model"""
        self.model = A2C(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self.config.get("learning_rate", 0.0007),
            n_steps=self.config.get("n_steps", 5),
            gamma=self.config.get("gamma", 0.99),
            gae_lambda=self.config.get("gae_lambda", 1.0),
            ent_coef=self.config.get("ent_coef", 0.01),
            vf_coef=self.config.get("vf_coef", 0.5),
            max_grad_norm=self.config.get("max_grad_norm", 0.5),
            use_rms_prop=self.config.get("use_rms_prop", True),
            normalize_advantage=self.config.get("normalize_advantage", False),
            tensorboard_log=self.log_dir,
            device=self.device,
            verbose=1,
            seed=self.seed
        )
        return self.model
    
    def train(
        self,
        total_timesteps: int,
        callback: Optional[Any] = None,
        eval_freq: int = 10000,
        n_eval_episodes: int = 10
    ) -> Dict[str, Any]:
        """
        Train the A2C model
        
        Args:
            total_timesteps: Total timesteps for training
            callback: Optional callback
            eval_freq: Evaluation frequency
            n_eval_episodes: Number of evaluation episodes
            
        Returns:
            Training statistics
        """
        # Create evaluation callback
        eval_callback = EvalCallback(
            self.eval_env,
            best_model_save_path=f"{self.log_dir}/best_model",
            log_path=self.log_dir,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            render=False
        )
        
        # Create checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=f"{self.log_dir}/checkpoints",
            name_prefix="a2c_model"
        )
        
        # Combine callbacks
        callbacks = [eval_callback, checkpoint_callback]
        if callback is not None:
            callbacks.append(callback)
        
        # Train the model
        start_time = time.time()
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
        training_time = time.time() - start_time
        
        # Update training statistics
        self.training_stats["training_times"].append(training_time)
        
        return {
            "training_time": training_time,
            "total_timesteps": total_timesteps,
            "algorithm": "A2C"
        }
    
    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> Tuple[np.ndarray, Any]:
        """
        Predict action using the trained model
        
        Args:
            observation: Current observation
            deterministic: Use deterministic policy
            
        Returns:
            Tuple of (action, _states)
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        action, _states = self.model.predict(
            observation,
            deterministic=deterministic
        )
        return action, _states
    
    def _save_model(self, path: str):
        """Save the A2C model"""
        if self.model is not None:
            self.model.save(path)
    
    def _load_model(self, path: str):
        """Load the A2C model"""
        self.model = A2C.load(path, env=self.env, device=self.device)
