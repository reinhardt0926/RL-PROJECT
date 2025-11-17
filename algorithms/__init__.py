"""
algorithms/__init__.py - Algorithm module initialization
"""
from .base_algorithm import BaseRLAlgorithm
from .ppo_algorithm import PPOAlgorithm
from .a2c_algorithm import A2CAlgorithm
from .sac_algorithm import SACAlgorithm
from .ddpg_algorithm import DDPGAlgorithm
from .dqn_algorithm import DQNAlgorithm
from .ddqn_algorithm import DDQNAlgorithm
from .reinforce_algorithm import REINFORCEAlgorithm
from .vpg_algorithm import VPGAlgorithm

# Algorithm registry
ALGORITHMS = {
    "PPO": PPOAlgorithm,
    "A2C": A2CAlgorithm,
    "SAC": SACAlgorithm,
    "DDPG": DDPGAlgorithm,
    "DQN": DQNAlgorithm,
    "DDQN": DDQNAlgorithm,
    "REINFORCE": REINFORCEAlgorithm,
    "VPG": VPGAlgorithm,
}

def get_algorithm(name: str):
    """
    Get algorithm class by name
    
    Args:
        name: Algorithm name
        
    Returns:
        Algorithm class
    """
    if name not in ALGORITHMS:
        raise ValueError(f"Algorithm {name} not found. Available: {list(ALGORITHMS.keys())}")
    return ALGORITHMS[name]

__all__ = [
    "BaseRLAlgorithm",
    "PPOAlgorithm",
    "A2CAlgorithm",
    "SACAlgorithm",
    "DDPGAlgorithm",
    "DQNAlgorithm",
    "DDQNAlgorithm",
    "REINFORCEAlgorithm",
    "VPGAlgorithm",
    "get_algorithm",
    "ALGORITHMS"
]
