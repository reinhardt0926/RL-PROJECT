"""
ddpg_algorithm.py - Deep Deterministic Policy Gradient implementation
"""
from typing import Dict, Any, Optional, Tuple
import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from algorithms.base_algorithm import BaseRLAlgorithm
import gymnasium as gym
import time


class DDPGAlgorithm(BaseRLAlgorithm):
    """DDPG Algorithm implementation using Stable Baselines3"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize DDPG algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: DDPG-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
        """
        super().__init__(env_id, config, seed, device, log_dir)
        
        # DDPG is only for continuous action spaces
        if not self.is_continuous:
            raise ValueError("DDPG only works with continuous action spaces")
        
        self.build_model()
    
    def _create_action_noise(self) -> Optional[Any]:
        """Create action noise for exploration"""
        noise_type = self.config.get("action_noise", "normal")
        noise_std = self.config.get("noise_std", 0.1)
        
        if noise_type == "normal":
            n_actions = self.action_space.shape[0]
            action_noise = NormalActionNoise(
                mean=np.zeros(n_actions),
                sigma=noise_std * np.ones(n_actions)
            )
        elif noise_type == "ornstein":
            n_actions = self.action_space.shape[0]
            action_noise = OrnsteinUhlenbeckActionNoise(
                mean=np.zeros(n_actions),
                sigma=noise_std * np.ones(n_actions)
            )
        else:
            action_noise = None
        
        return action_noise
    
    def build_model(self) -> DDPG:
        """Build the DDPG model"""
        action_noise = self._create_action_noise()
        
        self.model = DDPG(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self.config.get("learning_rate", 0.001),
            buffer_size=self.config.get("buffer_size", 1000000),
            learning_starts=self.config.get("learning_starts", 100),
            batch_size=self.config.get("batch_size", 100),
            tau=self.config.get("tau", 0.005),
            gamma=self.config.get("gamma", 0.99),
            train_freq=self.config.get("train_freq", 1),
            gradient_steps=self.config.get("gradient_steps", 1),
            action_noise=action_noise,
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
        Train the DDPG model
        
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
            name_prefix="ddpg_model"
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
            "algorithm": "DDPG"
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
        """Save the DDPG model"""
        if self.model is not None:
            self.model.save(path)
    
    def _load_model(self, path: str):
        """Load the DDPG model"""
        self.model = DDPG.load(path, env=self.env, device=self.device)
