"""
dqn_algorithm.py - Deep Q-Network implementation
"""
from typing import Dict, Any, Optional, Tuple
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from algorithms.base_algorithm import BaseRLAlgorithm
import gymnasium as gym
import time


class DQNAlgorithm(BaseRLAlgorithm):
    """DQN Algorithm implementation using Stable Baselines3"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize DQN algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: DQN-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
        """
        super().__init__(env_id, config, seed, device, log_dir)
        
        # DQN only works with discrete action spaces
        if self.is_continuous:
            raise ValueError("DQN only works with discrete action spaces. Use CartPole-v1 or similar.")
        
        self.build_model()
    
    def build_model(self) -> DQN:
        """Build the DQN model"""
        self.model = DQN(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self.config.get("learning_rate", 0.0001),
            buffer_size=self.config.get("buffer_size", 100000),
            learning_starts=self.config.get("learning_starts", 50000),
            batch_size=self.config.get("batch_size", 32),
            tau=self.config.get("tau", 0.005),
            gamma=self.config.get("gamma", 0.99),
            train_freq=self.config.get("train_freq", 4),
            gradient_steps=self.config.get("gradient_steps", 1),
            target_update_interval=self.config.get("target_update_interval", 10000),
            exploration_fraction=self.config.get("exploration_fraction", 0.1),
            exploration_initial_eps=self.config.get("exploration_initial_eps", 1.0),
            exploration_final_eps=self.config.get("exploration_final_eps", 0.05),
            max_grad_norm=self.config.get("max_grad_norm", 10),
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
        Train the DQN model
        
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
            name_prefix="dqn_model"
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
            "algorithm": "DQN"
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
        """Save the DQN model"""
        if self.model is not None:
            self.model.save(path)
    
    def _load_model(self, path: str):
        """Load the DQN model"""
        self.model = DQN.load(path, env=self.env, device=self.device)
