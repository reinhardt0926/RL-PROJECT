"""
ppo_algorithm.py - Proximal Policy Optimization implementation
"""
from typing import Dict, Any, Optional, Tuple
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from algorithms.base_algorithm import BaseRLAlgorithm
import time


class PPOAlgorithm(BaseRLAlgorithm):
    """PPO Algorithm implementation using Stable Baselines3"""
    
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
        Initialize PPO algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: PPO-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
            n_envs: Number of parallel environments
        """
        self.n_envs = n_envs
        super().__init__(env_id, config, seed, device, log_dir)
        self.build_model()
    
    def _create_environments(self):
        """Create vectorized environments for PPO"""
        import gymnasium as gym
        
        def make_env(rank: int):
            def _init():
                env = gym.make(self.env_id)
                env.reset(seed=self.seed + rank)
                return env
            return _init
        
        # Create vectorized training environment
        if self.n_envs > 1:
            self.env = SubprocVecEnv([make_env(i) for i in range(self.n_envs)])
        else:
            self.env = DummyVecEnv([make_env(0)])
        
        # Create single evaluation environment
        self.eval_env = gym.make(self.env_id)
        self.eval_env.reset(seed=self.seed + 100)
        
        # Get environment information
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        
        # Determine if environment is continuous or discrete
        import gymnasium as gym
        self.is_continuous = isinstance(self.action_space, gym.spaces.Box)
    
    def build_model(self) -> PPO:
        """Build the PPO model"""
        self.model = PPO(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self.config.get("learning_rate", 0.0003),
            n_steps=self.config.get("n_steps", 2048),
            batch_size=self.config.get("batch_size", 64),
            n_epochs=self.config.get("n_epochs", 10),
            gamma=self.config.get("gamma", 0.99),
            gae_lambda=self.config.get("gae_lambda", 0.95),
            clip_range=self.config.get("clip_range", 0.2),
            clip_range_vf=self.config.get("clip_range_vf", None),
            ent_coef=self.config.get("ent_coef", 0.0),
            vf_coef=self.config.get("vf_coef", 0.5),
            max_grad_norm=self.config.get("max_grad_norm", 0.5),
            target_kl=self.config.get("target_kl", None),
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
        Train the PPO model
        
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
            name_prefix="ppo_model"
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
            "algorithm": "PPO"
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
        """Save the PPO model"""
        if self.model is not None:
            self.model.save(path)
    
    def _load_model(self, path: str):
        """Load the PPO model"""
        self.model = PPO.load(path, env=self.env, device=self.device)
