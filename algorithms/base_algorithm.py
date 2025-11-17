"""
base_algorithm.py - Base class for all RL algorithms
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import gymnasium as gym
import numpy as np
import torch
from datetime import datetime
import os
import json
from pathlib import Path
import sys

# Add project root to path for importing env_wrappers
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from env_wrappers import make_constrained_halfcheetah
except ImportError:
    # If wrapper not available, use regular gym.make
    make_constrained_halfcheetah = None


class BaseRLAlgorithm(ABC):
    """Base class for all RL algorithms"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize the base RL algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: Algorithm-specific configuration
            seed: Random seed for reproducibility
            device: Device to use for training ("cpu", "cuda", or "auto")
            log_dir: Directory for logging
        """
        self.env_id = env_id
        self.config = config
        self.seed = seed
        self.device = self._get_device(device)
        
        # Set up logging
        self.log_dir = log_dir or f"./logs/{self.__class__.__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        
        # Training statistics
        self.training_stats = {
            "episode_rewards": [],
            "episode_lengths": [],
            "training_times": [],
            "evaluation_rewards": [],
            "evaluation_lengths": [],
            "losses": []
        }
        
        # Set random seeds
        self._set_seeds()
        
        # Initialize environment
        self.env = None
        self.eval_env = None
        self._create_environments()
        
        # Model will be initialized in child classes
        self.model = None
        
    def _get_device(self, device: str) -> str:
        """Get the device to use for training"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def _set_seeds(self):
        """Set random seeds for reproducibility"""
        import random
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
    
    def _create_environments(self):
        """Create training and evaluation environments with optional constraints"""
        # Check if constraints are configured (for HalfCheetah)
        constraint_type = self.config.get("constraint_type") if isinstance(self.config, dict) else None
        env_config = self.config.get("environment", {}) if isinstance(self.config, dict) else {}
        
        # Use constraint wrapper if specified and available
        if (make_constrained_halfcheetah is not None and 
            "HalfCheetah" in self.env_id and 
            constraint_type in ["forward", "strict"]):
            
            # Extract constraint parameters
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
            
            self.env = make_constrained_halfcheetah(
                env_id=self.env_id,
                constraint_type=constraint_type,
                **constraint_params
            )
            self.env.reset(seed=self.seed)
            
            self.eval_env = make_constrained_halfcheetah(
                env_id=self.env_id,
                constraint_type=constraint_type,
                **constraint_params
            )
            self.eval_env.reset(seed=self.seed + 1)
        else:
            # Regular environment creation
            self.env = gym.make(self.env_id)
            self.env.reset(seed=self.seed)
            
            self.eval_env = gym.make(self.env_id)
            self.eval_env.reset(seed=self.seed + 1)
        
        # Get environment information
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        
        # Determine if environment is continuous or discrete
        self.is_continuous = isinstance(self.action_space, gym.spaces.Box)
        
    @abstractmethod
    def build_model(self) -> Any:
        """Build the model for the algorithm"""
        pass
    
    @abstractmethod
    def train(self, total_timesteps: int, callback: Optional[Any] = None) -> Dict[str, Any]:
        """
        Train the model
        
        Args:
            total_timesteps: Total number of timesteps to train
            callback: Optional callback for training
            
        Returns:
            Training statistics
        """
        pass
    
    @abstractmethod
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, Any]:
        """
        Predict action given observation
        
        Args:
            observation: Current observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Tuple of (action, additional_info)
        """
        pass
    
    def evaluate(
        self,
        n_episodes: int = 10,
        deterministic: bool = True,
        render: bool = False
    ) -> Dict[str, float]:
        """
        Evaluate the trained model
        
        Args:
            n_episodes: Number of episodes to evaluate
            deterministic: Whether to use deterministic policy
            render: Whether to render the environment
            
        Returns:
            Evaluation statistics
        """
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action, _ = self.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                
                if render:
                    self.eval_env.render()
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        eval_stats = {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "std_length": np.std(episode_lengths),
            "min_reward": np.min(episode_rewards),
            "max_reward": np.max(episode_rewards)
        }
        
        # Update training statistics
        self.training_stats["evaluation_rewards"].extend(episode_rewards)
        self.training_stats["evaluation_lengths"].extend(episode_lengths)
        
        return eval_stats
    
    def save(self, path: str):
        """
        Save the model and training statistics
        
        Args:
            path: Path to save the model
        """
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model (implementation in child classes)
        self._save_model(save_dir / "model.pth")
        
        # Save training statistics
        with open(save_dir / "training_stats.json", "w") as f:
            json.dump(self.training_stats, f, indent=2)
        
        # Save configuration (include environment info)
        config_to_save = {
            **self.config,
            "env_id": self.env_id  # Add environment ID for visualization
        }
        with open(save_dir / "config.json", "w") as f:
            json.dump(config_to_save, f, indent=2)
        
        print(f"Model saved to {save_dir}")
    
    @abstractmethod
    def _save_model(self, path: str):
        """Save the model weights"""
        pass
    
    def load(self, path: str):
        """
        Load the model and training statistics
        
        Args:
            path: Path to load the model from
        """
        load_dir = Path(path)
        
        # Load model (implementation in child classes)
        self._load_model(load_dir / "model.pth")
        
        # Load training statistics
        if (load_dir / "training_stats.json").exists():
            with open(load_dir / "training_stats.json", "r") as f:
                self.training_stats = json.load(f)
        
        # Load configuration
        if (load_dir / "config.json").exists():
            with open(load_dir / "config.json", "r") as f:
                loaded_config = json.load(f)
                self.config.update(loaded_config)
        
        print(f"Model loaded from {load_dir}")
    
    @abstractmethod
    def _load_model(self, path: str):
        """Load the model weights"""
        pass
    
    def close(self):
        """Close the environments"""
        if self.env is not None:
            self.env.close()
        if self.eval_env is not None:
            self.eval_env.close()
    
    def get_algorithm_name(self) -> str:
        """Get the name of the algorithm"""
        return self.__class__.__name__.replace("Algorithm", "")
