"""
env_wrappers.py - Custom environment wrappers for adding constraints
"""
import gymnasium as gym
from gymnasium import Wrapper
import numpy as np
from typing import Any, Dict, Tuple, Optional


class HalfCheetahForwardConstraint(Wrapper):
    """
    Wrapper for HalfCheetah-v4 that adds forward direction constraint
    and position bounds to encourage proper forward locomotion.
    
    Changes:
    1. Penalizes backward movement (negative x-velocity)
    2. Adds position bounds (terminates if too far from origin)
    3. Rewards forward movement more strongly
    """
    
    def __init__(
        self,
        env: gym.Env,
        max_distance: float = 100.0,
        backward_penalty: float = 0.5,
        forward_bonus: float = 1.0,
        max_y_distance: float = 10.0,  # Maximum lateral (y-axis) distance
        min_z_height: float = 0.5,  # Minimum height (z-axis) - increased from 0.3
        check_3d_bounds: bool = True,  # Check 3D bounds or just x-axis
        check_upside_down: bool = True,  # Check if robot is upside down
        max_tilt_angle: float = 1.5,  # Maximum tilt angle in radians (about 86 degrees) - more lenient
        exploration_steps: int = 50,  # Steps to allow exploration before strict constraints
        forward_velocity_scale: float = 0.1,  # Scale for forward velocity bonus
        backward_penalty_scale: float = 0.1  # Scale for backward velocity penalty
    ):
        """
        Initialize the wrapper
        
        Args:
            env: Gymnasium environment (HalfCheetah-v4)
            max_distance: Maximum x-axis distance from origin before termination
            backward_penalty: Penalty multiplier for backward movement
            forward_bonus: Bonus multiplier for forward movement
            max_y_distance: Maximum lateral (y-axis) distance from origin
            min_z_height: Minimum height (z-axis) - if below, considered fallen
            check_3d_bounds: If True, check x, y, z bounds; if False, only x-axis
        """
        super().__init__(env)
        self.max_distance = max_distance
        self.max_y_distance = max_y_distance
        self.min_z_height = min_z_height
        self.backward_penalty = backward_penalty
        self.forward_bonus = forward_bonus
        self.check_3d_bounds = check_3d_bounds
        self.check_upside_down = check_upside_down
        self.max_tilt_angle = max_tilt_angle
        self.exploration_steps = exploration_steps
        self.forward_velocity_scale = forward_velocity_scale
        self.backward_penalty_scale = backward_penalty_scale
        self.initial_pos = None  # [x, y, z]
        self.initial_orientation = None  # For checking orientation
        self.step_count = 0  # Track steps to allow initial exploration
        self.initial_quat_w = None  # Initial quaternion w for relative comparison
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and track initial position and orientation"""
        obs, info = self.env.reset(seed=seed, options=options)
        # Track initial position [x, y, z]
        # HalfCheetah observation: [root_x, root_y, root_z, ...]
        self.initial_pos = np.array([
            obs[0] if len(obs) > 0 else 0.0,  # x
            obs[1] if len(obs) > 1 else 0.0,  # y
            obs[2] if len(obs) > 2 else 0.0   # z
        ])
        
        # Try to get orientation from MuJoCo environment if available
        # HalfCheetah body orientation can be checked via body COM or quaternion
        if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'data'):
            # MuJoCo environment: get body quaternion
            try:
                # Get root body orientation (quaternion: [w, x, y, z])
                if hasattr(self.env.unwrapped.data, 'qpos'):
                    # qpos typically has [x, y, z, quat_w, quat_x, quat_y, quat_z, ...]
                    # For HalfCheetah, qpos[3:7] might be quaternion
                    if len(self.env.unwrapped.data.qpos) >= 7:
                        self.initial_orientation = self.env.unwrapped.data.qpos[3:7]
                        self.initial_quat_w = self.env.unwrapped.data.qpos[3]  # Store initial quat_w
                    else:
                        self.initial_orientation = None
                        self.initial_quat_w = None
            except:
                self.initial_orientation = None
                self.initial_quat_w = None
        else:
            self.initial_orientation = None
            self.initial_quat_w = None
        
        self.step_count = 0  # Reset step counter
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Step environment with forward constraint modifications
        
        Modifies reward to:
        - Penalize backward movement
        - Bonus for forward movement
        - Terminate if too far from origin
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_count += 1
        
        # Allow initial exploration phase - be more lenient
        exploration_phase = self.step_count < self.exploration_steps
        
        # Get position and velocity from observation
        # HalfCheetah observation structure:
        # - qpos (9): [root_x, root_y, root_z, joint1, joint2, ..., joint6]
        # - qvel (9): [root_x_vel, root_y_vel, root_z_vel, joint1_vel, ..., joint6_vel]
        # For HalfCheetah-v4, observation is typically 17 or 18 dims
        # x-position is at index 0, y at 1, z at 2
        # x-velocity is at index 9, y at 10, z at 11
        current_pos = np.array([
            obs[0] if len(obs) > 0 else 0.0,  # x
            obs[1] if len(obs) > 1 else 0.0,  # y
            obs[2] if len(obs) > 2 else 0.0   # z
        ])
        x_velocity = obs[9] if len(obs) > 9 else 0.0
        
        # If observation structure is different, try to get from info
        if 'x_velocity' in info:
            x_velocity = info['x_velocity']
        if 'x_position' in info:
            current_pos[0] = info['x_position']
        
        # Modify reward based on forward direction
        # IMPORTANT: Add to reward instead of multiplying to preserve original reward structure
        # HalfCheetah reward = forward_reward - control_cost
        # We add small bonuses/penalties instead of modifying the structure
        if x_velocity < 0:
            # Backward movement: penalty proportional to backward speed
            reward = reward - abs(x_velocity) * self.backward_penalty_scale
        elif x_velocity > 0:
            # Forward movement: bonus proportional to forward speed
            reward = reward + x_velocity * self.forward_velocity_scale
        
        # Check 3D position bounds
        out_of_bounds = False
        bounds_info = {}
        
        if self.check_3d_bounds:
            # Check x-axis distance (forward/backward)
            x_distance = abs(current_pos[0] - self.initial_pos[0])
            if x_distance > self.max_distance:
                out_of_bounds = True
                bounds_info["axis"] = "x"
                bounds_info["distance"] = x_distance
                bounds_info["limit"] = self.max_distance
            
            # Check y-axis distance (lateral/left-right)
            y_distance = abs(current_pos[1] - self.initial_pos[1])
            if y_distance > self.max_y_distance:
                out_of_bounds = True
                bounds_info["axis"] = "y"
                bounds_info["distance"] = y_distance
                bounds_info["limit"] = self.max_y_distance
            
            # Check z-axis height (fallen/too low)
            z_height = current_pos[2] - self.initial_pos[2]
            if z_height < -self.min_z_height:  # Negative means fallen
                out_of_bounds = True
                bounds_info["axis"] = "z"
                bounds_info["height"] = z_height
                bounds_info["limit"] = -self.min_z_height
            
            # Check if robot is upside down or tilted too much
            # IMPORTANT: Compare relative to initial orientation, not absolute
            if self.check_upside_down and not exploration_phase:  # Skip during exploration
                is_upside_down = False
                tilt_info = {}
                
                # Method 1: Try to get orientation from MuJoCo
                if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'data'):
                    try:
                        if hasattr(self.env.unwrapped.data, 'qpos') and len(self.env.unwrapped.data.qpos) >= 7:
                            # Get current quaternion [w, x, y, z]
                            current_quat = self.env.unwrapped.data.qpos[3:7]
                            quat_w = current_quat[0]
                            
                            # Compare relative to initial orientation
                            # If initial quat_w is available, check relative change
                            if self.initial_quat_w is not None:
                                # Check if significantly more tilted than initial
                                quat_w_diff = abs(quat_w - self.initial_quat_w)
                                # If quat_w decreased significantly (more tilted), it's a problem
                                # Initial HalfCheetah is already tilted, so we check relative change
                                if quat_w < self.initial_quat_w - 0.3:  # Significantly more tilted
                                    is_upside_down = True
                                    tilt_info["method"] = "quaternion_relative"
                                    tilt_info["quat_w"] = quat_w
                                    tilt_info["initial_quat_w"] = self.initial_quat_w
                                    tilt_info["difference"] = quat_w_diff
                            else:
                                # Fallback: absolute check with more lenient threshold
                                cos_threshold = np.cos(self.max_tilt_angle / 2.0) * 0.7  # More lenient
                                if quat_w < cos_threshold:
                                    is_upside_down = True
                                    tilt_info["method"] = "quaternion_absolute"
                                    tilt_info["quat_w"] = quat_w
                                    tilt_info["threshold"] = cos_threshold
                    except:
                        pass
                
                # Method 2: Fallback - check if body center is below feet/joints
                # Only check if significantly lower than initial (relative)
                if not is_upside_down and z_height < -0.8:  # More lenient: 0.8 instead of 0.5
                    # Additional check: if moving but body is very low, might be upside down
                    if abs(x_velocity) > 0.5:  # Moving faster (more lenient)
                        is_upside_down = True
                        tilt_info["method"] = "height_heuristic"
                        tilt_info["height"] = z_height
                        tilt_info["velocity"] = x_velocity
                
                if is_upside_down:
                    out_of_bounds = True
                    bounds_info["axis"] = "orientation"
                    bounds_info["upside_down"] = True
                    bounds_info["tilt_info"] = tilt_info
                    info["upside_down"] = True
                else:
                    info["upside_down"] = False
            elif self.check_upside_down:
                # Exploration phase: don't check
                info["upside_down"] = False
        else:
            # Only check x-axis (original behavior)
            x_distance = abs(current_pos[0] - self.initial_pos[0])
            if x_distance > self.max_distance:
                out_of_bounds = True
                bounds_info["axis"] = "x"
                bounds_info["distance"] = x_distance
        
        # Terminate if out of bounds (but be more lenient during exploration)
        if out_of_bounds:
            if exploration_phase:
                # During exploration: smaller penalty, don't terminate
                reward -= 10.0  # Smaller penalty
                info["out_of_bounds"] = True
                info["bounds_info"] = bounds_info
                info["exploration_phase"] = True
            else:
                # After exploration: full penalty and terminate
                truncated = True
                reward -= 50.0  # Reduced from 100.0 to be less harsh
                info["out_of_bounds"] = True
                info["bounds_info"] = bounds_info
                info["exploration_phase"] = False
        else:
            info["out_of_bounds"] = False
            info["exploration_phase"] = exploration_phase
        
        # Store additional info
        info["x_velocity"] = x_velocity
        info["x_position"] = current_pos[0]
        info["y_position"] = current_pos[1]
        info["z_position"] = current_pos[2]
        info["distance_from_origin"] = {
            "x": abs(current_pos[0] - self.initial_pos[0]),
            "y": abs(current_pos[1] - self.initial_pos[1]),
            "z": abs(current_pos[2] - self.initial_pos[2])
        }
        info["forward_reward_multiplier"] = 1.0 + self.forward_bonus if x_velocity > 0 else self.backward_penalty
        
        return obs, reward, terminated, truncated, info


class HalfCheetahStrictForward(Wrapper):
    """
    Strict forward constraint wrapper that heavily penalizes backward movement
    and terminates episodes that don't move forward.
    """
    
    def __init__(
        self,
        env: gym.Env,
        backward_threshold: float = -0.1,  # Velocity threshold for backward
        backward_penalty: float = 10.0,
        max_steps_backward: int = 50  # Max consecutive backward steps
    ):
        """
        Initialize strict forward wrapper
        
        Args:
            env: Gymnasium environment
            backward_threshold: Velocity below this is considered backward
            backward_penalty: Penalty for backward movement
            max_steps_backward: Max consecutive backward steps before termination
        """
        super().__init__(env)
        self.backward_threshold = backward_threshold
        self.backward_penalty = backward_penalty
        self.max_steps_backward = max_steps_backward
        self.consecutive_backward_steps = 0
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment"""
        obs, info = self.env.reset(seed=seed, options=options)
        self.consecutive_backward_steps = 0
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step with strict forward constraint"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Get x-velocity
        x_velocity = obs[9] if len(obs) > 9 else 0.0
        
        # Check if moving backward
        if x_velocity < self.backward_threshold:
            self.consecutive_backward_steps += 1
            # Heavy penalty for backward movement
            reward -= self.backward_penalty
            
            # Terminate if too many consecutive backward steps
            if self.consecutive_backward_steps >= self.max_steps_backward:
                truncated = True
                reward -= 100.0
                info["terminated_backward"] = True
        else:
            self.consecutive_backward_steps = 0
            info["terminated_backward"] = False
        
        info["x_velocity"] = x_velocity
        info["consecutive_backward_steps"] = self.consecutive_backward_steps
        
        return obs, reward, terminated, truncated, info


def make_constrained_halfcheetah(
    env_id: str = "HalfCheetah-v4",
    constraint_type: str = "forward",
    **kwargs
) -> gym.Env:
    """
    Factory function to create HalfCheetah environment with constraints
    
    Args:
        env_id: Environment ID
        constraint_type: Type of constraint ("forward", "strict", or None)
        **kwargs: Additional arguments for wrapper
        
    Returns:
        Wrapped environment
    """
    env = gym.make(env_id)
    
    if constraint_type == "forward":
        return HalfCheetahForwardConstraint(env, **kwargs)
    elif constraint_type == "strict":
        return HalfCheetahStrictForward(env, **kwargs)
    else:
        return env

