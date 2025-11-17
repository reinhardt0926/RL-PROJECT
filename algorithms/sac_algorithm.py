"""
sac_algorithm.py - Soft Actor-Critic implementation
"""
from typing import Dict, Any, Optional, Tuple
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from algorithms.base_algorithm import BaseRLAlgorithm
import gymnasium as gym
import time


class SACAlgorithm(BaseRLAlgorithm):
    """SAC Algorithm implementation using Stable Baselines3"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize SAC algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: SAC-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
        """
        super().__init__(env_id, config, seed, device, log_dir)
        
        # SAC is only for continuous action spaces
        if not self.is_continuous:
            raise ValueError("SAC only works with continuous action spaces")
        
        self.build_model()
    
    def build_model(self) -> SAC:
        """Build the SAC model"""
        self.model = SAC(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self.config.get("learning_rate", 0.0003),
            buffer_size=self.config.get("buffer_size", 1000000),
            learning_starts=self.config.get("learning_starts", 100),
            batch_size=self.config.get("batch_size", 256),
            tau=self.config.get("tau", 0.005),
            gamma=self.config.get("gamma", 0.99),
            train_freq=self.config.get("train_freq", 1),
            gradient_steps=self.config.get("gradient_steps", 1),
            ent_coef=self.config.get("ent_coef", "auto"),
            target_update_interval=self.config.get("target_update_interval", 1),
            target_entropy=self.config.get("target_entropy", "auto"),
            use_sde=self.config.get("use_sde", False),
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
        Train the SAC model
        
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
            name_prefix="sac_model"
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
            "algorithm": "SAC"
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
        """Save the SAC model"""
        if self.model is not None:
            self.model.save(path)
    
    def _load_model(self, path: str):
        """Load the SAC model"""
        self.model = SAC.load(path, env=self.env, device=self.device)
