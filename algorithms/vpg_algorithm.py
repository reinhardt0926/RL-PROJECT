"""
vpg_algorithm.py - Vanilla Policy Gradient implementation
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


class PolicyValueNetwork(nn.Module):
    """Policy and Value network for VPG"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, 
                 continuous: bool = False):
        super(PolicyValueNetwork, self).__init__()
        self.continuous = continuous
        
        # Shared layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Policy head
        if continuous:
            self.policy_mean = nn.Linear(hidden_dim, output_dim)
            self.policy_log_std = nn.Linear(hidden_dim, output_dim)
        else:
            self.policy = nn.Linear(hidden_dim, output_dim)
        
        # Value head
        self.value = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        features = F.relu(self.fc2(x))
        
        # Value output
        value = self.value(features)
        
        # Policy output
        if self.continuous:
            mean = self.policy_mean(features)
            log_std = self.policy_log_std(features)
            log_std = torch.clamp(log_std, -20, 2)
            return mean, log_std, value
        else:
            logits = self.policy(features)
            return F.softmax(logits, dim=-1), value


class VPGAlgorithm(BaseRLAlgorithm):
    """Vanilla Policy Gradient Algorithm implementation with baseline"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize VPG algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: VPG-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
        """
        super().__init__(env_id, config, seed, device, log_dir)
        self.build_model()
    
    def build_model(self):
        """Build the VPG model"""
        # Get dimensions
        if isinstance(self.observation_space, gym.spaces.Box):
            input_dim = self.observation_space.shape[0]
        else:
            input_dim = self.observation_space.n
        
        if self.is_continuous:
            output_dim = self.action_space.shape[0]
        else:
            output_dim = self.action_space.n
        
        # Create policy-value network
        self.network = PolicyValueNetwork(
            input_dim,
            output_dim,
            hidden_dim=self.config.get("hidden_dim", 128),
            continuous=self.is_continuous
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.config.get("learning_rate", 0.001)
        )
        
        self.model = self.network  # For compatibility
        
        return self.model
    
    def select_action(self, state: np.ndarray, deterministic: bool = False):
        """Select action from policy"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if self.is_continuous:
                mean, log_std, value = self.network(state_tensor)
                std = log_std.exp()
                
                if deterministic:
                    action = mean.squeeze(0).cpu().numpy()
                    action_tensor = mean
                else:
                    dist = Normal(mean, std)
                    action_tensor = dist.sample()
                    action = action_tensor.squeeze(0).cpu().numpy()
            else:
                probs, value = self.network(state_tensor)
                
                if deterministic:
                    action = probs.argmax(1).item()
                else:
                    dist = Categorical(probs)
                    action_tensor = dist.sample()
                    action = action_tensor.item()
        
        return action, value.item()
    
    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        next_value: float,
        gamma: float = 0.99,
        lam: float = 0.95
    ) -> Tuple[List[float], List[float]]:
        """Compute Generalized Advantage Estimation"""
        advantages = []
        returns = []
        
        gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                delta = rewards[t] + gamma * next_value - values[t]
            else:
                delta = rewards[t] + gamma * values[t + 1] - values[t]
            
            gae = delta + gamma * lam * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        # Normalize advantages
        advantages = torch.tensor(advantages, dtype=torch.float32)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def collect_trajectories(self, n_steps: int = 2048):
        """Collect trajectories for training"""
        obs, _ = self.env.reset()
        
        states = []
        actions = []
        rewards = []
        values = []
        log_probs = []
        dones = []
        
        for _ in range(n_steps):
            # Convert state
            state_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            
            # Get action and value
            with torch.no_grad():
                if self.is_continuous:
                    mean, log_std, value = self.network(state_tensor)
                    std = log_std.exp()
                    dist = Normal(mean, std)
                    action_tensor = dist.sample()
                    action = action_tensor.squeeze(0).cpu().numpy()
                    log_prob = dist.log_prob(action_tensor).sum(dim=-1)
                else:
                    probs, value = self.network(state_tensor)
                    dist = Categorical(probs)
                    action_tensor = dist.sample()
                    action = action_tensor.item()
                    log_prob = dist.log_prob(action_tensor)
            
            # Step environment
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            
            # Store data
            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            values.append(value.item())
            log_probs.append(log_prob)
            dones.append(done)
            
            obs = next_obs
            
            if done:
                obs, _ = self.env.reset()
        
        # Get last value for GAE computation
        with torch.no_grad():
            state_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            if self.is_continuous:
                _, _, last_value = self.network(state_tensor)
            else:
                _, last_value = self.network(state_tensor)
            last_value = last_value.item()
        
        return {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'values': values,
            'log_probs': log_probs,
            'dones': dones,
            'last_value': last_value
        }
    
    def train_on_batch(self, trajectories: Dict):
        """Train on collected trajectories"""
        # Compute advantages and returns
        advantages, returns = self.compute_gae(
            trajectories['rewards'],
            trajectories['values'],
            trajectories['last_value'],
            gamma=self.config.get("gamma", 0.99),
            lam=self.config.get("gae_lambda", 0.95)
        )
        
        # Convert to tensors
        states = torch.FloatTensor(trajectories['states']).to(self.device)
        actions = torch.tensor(trajectories['actions']).to(self.device)
        old_log_probs = torch.stack(trajectories['log_probs']).to(self.device)
        advantages = advantages.to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Forward pass
        if self.is_continuous:
            mean, log_std, values = self.network(states)
            std = log_std.exp()
            dist = Normal(mean, std)
            
            if actions.dim() == 1:
                actions = actions.unsqueeze(1)
            log_probs = dist.log_prob(actions).sum(dim=-1)
        else:
            probs, values = self.network(states)
            dist = Categorical(probs)
            log_probs = dist.log_prob(actions)
        
        # Policy loss (with importance sampling ratio for stability)
        ratio = torch.exp(log_probs - old_log_probs)
        policy_loss = -(ratio * advantages).mean()
        
        # Value loss
        value_loss = F.mse_loss(values.squeeze(), returns)
        
        # Entropy bonus for exploration
        entropy = dist.entropy().mean()
        
        # Total loss
        loss = (policy_loss + 
                self.config.get("vf_coef", 0.5) * value_loss - 
                self.config.get("ent_coef", 0.01) * entropy)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.network.parameters(),
            self.config.get("max_grad_norm", 0.5)
        )
        self.optimizer.step()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item(),
            'total_loss': loss.item()
        }
    
    def train(
        self,
        total_timesteps: int,
        callback: Optional[Any] = None,
        eval_freq: int = 10000,
        n_eval_episodes: int = 10
    ) -> Dict[str, Any]:
        """
        Train the VPG model
        
        Args:
            total_timesteps: Total timesteps for training
            callback: Optional callback
            eval_freq: Evaluation frequency
            n_eval_episodes: Number of evaluation episodes
            
        Returns:
            Training statistics
        """
        start_time = time.time()
        
        n_steps = self.config.get("n_steps", 2048)
        timesteps = 0
        iteration = 0
        eval_count = 0
        
        while timesteps < total_timesteps:
            # Collect trajectories
            trajectories = self.collect_trajectories(n_steps)
            timesteps += n_steps
            iteration += 1
            
            # Train on batch
            train_stats = self.train_on_batch(trajectories)
            
            # Store statistics
            episode_rewards = []
            episode_reward = 0
            for reward, done in zip(trajectories['rewards'], trajectories['dones']):
                episode_reward += reward
                if done:
                    episode_rewards.append(episode_reward)
                    episode_reward = 0
            
            if episode_rewards:
                self.training_stats["episode_rewards"].extend(episode_rewards)
            self.training_stats["losses"].append(train_stats['total_loss'])
            
            # Evaluation
            if timesteps >= eval_count * eval_freq:
                eval_stats = self.evaluate(n_episodes=n_eval_episodes, deterministic=True)
                print(f"Timesteps {timesteps}/{total_timesteps} - "
                      f"Eval reward: {eval_stats['mean_reward']:.2f} - "
                      f"Policy loss: {train_stats['policy_loss']:.4f} - "
                      f"Value loss: {train_stats['value_loss']:.4f}")
                eval_count += 1
        
        training_time = time.time() - start_time
        self.training_stats["training_times"].append(training_time)
        
        return {
            "training_time": training_time,
            "total_timesteps": timesteps,
            "algorithm": "VPG",
            "iterations": iteration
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
            Tuple of (action, value)
        """
        action, value = self.select_action(observation, deterministic=deterministic)
        if not self.is_continuous:
            action = np.array(action)
        return action, value
    
    def _save_model(self, path: str):
        """Save the VPG model"""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def _load_model(self, path: str):
        """Load the VPG model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
