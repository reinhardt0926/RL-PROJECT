"""
ddqn_algorithm.py - Double Deep Q-Network implementation
"""
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import gymnasium as gym
from algorithms.base_algorithm import BaseRLAlgorithm
import time


class ReplayBuffer:
    """Experience replay buffer for DDQN"""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            np.array(state),
            np.array(action),
            np.array(reward, dtype=np.float32),
            np.array(next_state),
            np.array(done, dtype=np.float32)
        )
    
    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    """Neural network for Q-value approximation"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DDQNAlgorithm(BaseRLAlgorithm):
    """Double DQN Algorithm implementation"""
    
    def __init__(
        self,
        env_id: str,
        config: Dict[str, Any],
        seed: int = 42,
        device: str = "auto",
        log_dir: Optional[str] = None
    ):
        """
        Initialize DDQN algorithm
        
        Args:
            env_id: Gymnasium environment ID
            config: DDQN-specific configuration
            seed: Random seed
            device: Device for training
            log_dir: Logging directory
        """
        super().__init__(env_id, config, seed, device, log_dir)
        
        # DDQN only works with discrete action spaces
        if self.is_continuous:
            raise ValueError("DDQN only works with discrete action spaces")
        
        self.build_model()
        
        # Training parameters
        self.epsilon = self.config.get("exploration_initial_eps", 1.0)
        self.epsilon_min = self.config.get("exploration_final_eps", 0.01)
        self.epsilon_decay = self.config.get("epsilon_decay", 0.995)
        self.target_update_freq = self.config.get("target_update_interval", 1000)
        self.steps_done = 0
    
    def build_model(self):
        """Build the DDQN model"""
        # Get dimensions
        if isinstance(self.observation_space, gym.spaces.Box):
            input_dim = self.observation_space.shape[0]
        else:
            input_dim = self.observation_space.n
        
        output_dim = self.action_space.n
        
        # Create Q-networks
        self.q_network = QNetwork(
            input_dim, 
            output_dim,
            hidden_dim=self.config.get("hidden_dim", 128)
        ).to(self.device)
        
        self.target_network = QNetwork(
            input_dim, 
            output_dim,
            hidden_dim=self.config.get("hidden_dim", 128)
        ).to(self.device)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=self.config.get("learning_rate", 0.001)
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            self.config.get("buffer_size", 100000)
        )
        
        self.model = self.q_network  # For compatibility
        
        return self.model
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Select action using epsilon-greedy policy"""
        if deterministic or random.random() > self.epsilon:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                action = q_values.argmax(1).item()
        else:
            action = self.action_space.sample()
        
        return action
    
    def update_target_network(self):
        """Update target network with current Q-network weights"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def train_step(self, batch_size: int = 32):
        """Perform one training step"""
        if len(self.replay_buffer) < batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # DDQN: Use online network to select action, target network to evaluate
        with torch.no_grad():
            # Select best action using online network
            next_actions = self.q_network(next_states).argmax(1).unsqueeze(1)
            # Evaluate using target network
            next_q_values = self.target_network(next_states).gather(1, next_actions).squeeze(1)
            target_q_values = rewards + (1 - dones) * self.config.get("gamma", 0.99) * next_q_values
        
        # Compute loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 
                                       self.config.get("max_grad_norm", 10))
        self.optimizer.step()
        
        return loss.item()
    
    def train(
        self,
        total_timesteps: int,
        callback: Optional[Any] = None,
        eval_freq: int = 10000,
        n_eval_episodes: int = 10
    ) -> Dict[str, Any]:
        """
        Train the DDQN model
        
        Args:
            total_timesteps: Total timesteps for training
            callback: Optional callback
            eval_freq: Evaluation frequency
            n_eval_episodes: Number of evaluation episodes
            
        Returns:
            Training statistics
        """
        start_time = time.time()
        
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_length = 0
        episode_count = 0
        losses = []
        
        for step in range(total_timesteps):
            # Select and perform action
            action = self.select_action(obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Store transition
            self.replay_buffer.push(obs, action, reward, next_obs, done)
            
            # Update state
            obs = next_obs
            episode_reward += reward
            episode_length += 1
            
            # Train
            if step > self.config.get("learning_starts", 1000):
                if step % self.config.get("train_freq", 4) == 0:
                    loss = self.train_step(self.config.get("batch_size", 32))
                    if loss is not None:
                        losses.append(loss)
                
                # Update epsilon
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            # Update target network
            if step % self.target_update_freq == 0:
                self.update_target_network()
            
            # Episode ended
            if done:
                obs, _ = self.env.reset()
                self.training_stats["episode_rewards"].append(episode_reward)
                self.training_stats["episode_lengths"].append(episode_length)
                episode_count += 1
                episode_reward = 0
                episode_length = 0
            
            # Evaluation
            if step % eval_freq == 0 and step > 0:
                eval_stats = self.evaluate(n_episodes=n_eval_episodes, deterministic=True)
                print(f"Step {step}/{total_timesteps} - Eval reward: {eval_stats['mean_reward']:.2f}")
            
            self.steps_done = step
        
        training_time = time.time() - start_time
        self.training_stats["training_times"].append(training_time)
        self.training_stats["losses"] = losses
        
        return {
            "training_time": training_time,
            "total_timesteps": total_timesteps,
            "algorithm": "DDQN",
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
        action = self.select_action(observation, deterministic=deterministic)
        return np.array(action), None
    
    def _save_model(self, path: str):
        """Save the DDQN model"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done
        }, path)
    
    def _load_model(self, path: str):
        """Load the DDQN model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
