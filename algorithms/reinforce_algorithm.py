"""
reinforce_algorithm.py - REINFORCE (Monte Carlo Policy Gradient) implementation
"""
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
import gymnasium as gym
from algorithms.base_algorithm import BaseRLAlgorithm
import time


class PolicyNetwork(nn.Module):
    """Policy network for REINFORCE"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, 
                 continuous: bool = False):
        super(PolicyNetwork, self).__init__()
        self.continuous = continuous
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        if continuous:
            # For continuous actions: output mean and log_std
            self.fc_mean = nn.Linear(hidden_dim, output_dim)
            self.fc_log_std = nn.Linear(hidden_dim, output_dim)
        else:
            # For discrete actions: output action probabilities
            self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        if self.continuous:
            mean = self.fc_mean(x)
            log_std = self.fc_log_std(x)
            log_std = torch.clamp(log_std, -20, 2)  # Stability
            return mean, log_std
        else:
            return F.softmax(self.fc3(x), dim=-1)


class REINFORCEAlgorithm(BaseRLAlgorithm):
    """REINFORCE Algorithm implementation"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize REINFORCE algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: REINFORCE-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
        """
        super().__init__(env_id, config, seed, device, log_dir)
        self.build_model()
    
    def build_model(self):
        """Build the REINFORCE model"""
        # Get dimensions
        if isinstance(self.observation_space, gym.spaces.Box):
            input_dim = self.observation_space.shape[0]
        else:
            input_dim = self.observation_space.n
        
        if self.is_continuous:
            output_dim = self.action_space.shape[0]
        else:
            output_dim = self.action_space.n
        
        # Create policy network
        self.policy_network = PolicyNetwork(
            input_dim,
            output_dim,
            hidden_dim=self.config.get("hidden_dim", 128),
            continuous=self.is_continuous
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=self.config.get("learning_rate", 0.001)
        )
        
        self.model = self.policy_network  # For compatibility
        
        return self.model
    
    def select_action(self, state: np.ndarray, deterministic: bool = False):
        """Select action from policy"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        if self.is_continuous:
            mean, log_std = self.policy_network(state_tensor)
            std = log_std.exp()
            dist = Normal(mean, std)
            
            if deterministic:
                action_tensor = mean
                action = mean.squeeze(0).detach().cpu().numpy()
            else:
                action_tensor = dist.sample()
                action = action_tensor.squeeze(0).detach().cpu().numpy()
            
            # Always compute log_prob for training (needed for REINFORCE)
            log_prob = dist.log_prob(action_tensor).sum(dim=-1)
        else:
            probs = self.policy_network(state_tensor)
            
            if deterministic:
                action = probs.argmax(1).item()
                log_prob = torch.log(probs.squeeze(0)[action])
            else:
                dist = Categorical(probs)
                action_tensor = dist.sample()
                action = action_tensor.item()
                log_prob = dist.log_prob(action_tensor)
        
        return action, log_prob
    
    def compute_returns(self, rewards: List[float], gamma: float = 0.99) -> List[float]:
        """Compute discounted returns"""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        
        # Normalize returns (helps with stability)
        returns = torch.tensor(returns, dtype=torch.float32)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        return returns
    
    def train_episode(self, max_steps: int = 1000) -> Dict[str, float]:
        """Train for one episode"""
        obs, _ = self.env.reset()
        
        log_probs = []
        rewards = []
        
        done = False
        step = 0
        
        # Collect episode
        while not done and step < max_steps:
            action, log_prob = self.select_action(obs)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            
            log_probs.append(log_prob)
            rewards.append(reward)
            
            obs = next_obs
            step += 1
        
        # Compute returns
        returns = self.compute_returns(rewards, self.config.get("gamma", 0.99))
        returns = returns.to(self.device)
        
        # Compute loss
        policy_loss = []
        for log_prob, R in zip(log_probs, returns):
            policy_loss.append(-log_prob * R)
        
        if len(policy_loss) > 0:
            loss = torch.stack(policy_loss).sum()
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy_network.parameters(),
                self.config.get("max_grad_norm", 0.5)
            )
            self.optimizer.step()
            
            return {
                "episode_reward": sum(rewards),
                "episode_length": len(rewards),
                "loss": loss.item()
            }
        
        return {
            "episode_reward": sum(rewards),
            "episode_length": len(rewards),
            "loss": 0.0
        }
    
    def train(
        self,
        total_timesteps: int,
        callback: Optional[Any] = None,
        eval_freq: int = 10000,
        n_eval_episodes: int = 10
    ) -> Dict[str, Any]:
        """
        Train the REINFORCE model
        
        Args:
            total_timesteps: Total timesteps for training
            callback: Optional callback
            eval_freq: Evaluation frequency
            n_eval_episodes: Number of evaluation episodes
            
        Returns:
            Training statistics
        """
        start_time = time.time()
        
        timesteps = 0
        episode_count = 0
        eval_count = 0
        
        while timesteps < total_timesteps:
            # Train one episode
            episode_stats = self.train_episode()
            
            timesteps += episode_stats["episode_length"]
            episode_count += 1
            
            # Store statistics
            self.training_stats["episode_rewards"].append(episode_stats["episode_reward"])
            self.training_stats["episode_lengths"].append(episode_stats["episode_length"])
            self.training_stats["losses"].append(episode_stats["loss"])
            
            # Evaluation
            if timesteps >= eval_count * eval_freq:
                eval_stats = self.evaluate(n_episodes=n_eval_episodes, deterministic=True)
                print(f"Timesteps {timesteps}/{total_timesteps} - "
                      f"Eval reward: {eval_stats['mean_reward']:.2f} - "
                      f"Episodes: {episode_count}")
                eval_count += 1
        
        training_time = time.time() - start_time
        self.training_stats["training_times"].append(training_time)
        
        return {
            "training_time": training_time,
            "total_timesteps": timesteps,
            "algorithm": "REINFORCE",
            "episodes": episode_count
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
            Tuple of (action, None)
        """
        action, _ = self.select_action(observation, deterministic=deterministic)
        if not self.is_continuous:
            action = np.array(action)
        return action, None
    
    def _save_model(self, path: str):
        """Save the REINFORCE model"""
        torch.save({
            'policy_network_state_dict': self.policy_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def _load_model(self, path: str):
        """Load the REINFORCE model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
