"""
visualize.py - Visualization script for trained RL models
"""
import os
import sys

# Set MuJoCo rendering backend BEFORE importing gymnasium
# This must be done before any mujoco imports
# Critical: Environment variables must be set before importing gymnasium
if sys.platform.startswith('linux'):
    if 'DISPLAY' not in os.environ:
        # Headless Linux: try multiple backends in order of preference
        if "MUJOCO_GL" not in os.environ:
            # Try egl first (if GPU available, faster), fallback to osmesa
            # EGL requires PYOPENGL_PLATFORM to be set BEFORE importing gymnasium
            os.environ["MUJOCO_GL"] = "egl"
            os.environ["PYOPENGL_PLATFORM"] = "egl"
    else:
        # Linux with display: use glfw
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "glfw"
elif sys.platform.startswith('win'):
    # Windows: use glfw (requires OpenGL 1.5+)
    # If OpenGL error occurs, will fallback to rgb_array mode
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "glfw"

import json
import argparse
import numpy as np
import gymnasium as gym
from pathlib import Path
from typing import Optional, Dict, Any
import imageio
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time

from algorithms import get_algorithm


def check_display_available() -> bool:
    """
    Check if display is available (for Linux systems)
    Returns True if display is available, False otherwise
    """
    # Check if running on Linux
    if sys.platform.startswith('linux'):
        # Check DISPLAY environment variable
        if 'DISPLAY' not in os.environ:
            return False
        # Check if X11 is available
        try:
            import subprocess
            result = subprocess.run(['xdpyinfo'], 
                                  capture_output=True, 
                                  timeout=1)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
            return False
    return True  # Windows/Mac usually have display


class ModelVisualizer:
    """Visualizer for trained RL models"""
    
    def __init__(self, experiment_dir: str):
        """
        Initialize the visualizer
        
        Args:
            experiment_dir: Directory containing experiment results
        """
        self.experiment_dir = Path(experiment_dir)
        
        # Load results
        results_file = self.experiment_dir / "results.json"
        if not results_file.exists():
            raise FileNotFoundError(f"Results file not found: {results_file}")
        
        with open(results_file, 'r') as f:
            self.results = json.load(f)
        
        # Get environment name from results or config
        self.env_id = "HalfCheetah-v4"  # Default
        
        # Try to get env_id from results.json metadata
        if "metadata" in self.results and "env_id" in self.results["metadata"]:
            self.env_id = self.results["metadata"]["env_id"]
        else:
            # Try to get from config file
            first_algo = list(self.results.keys())[0]
            if first_algo in self.results and "model_path" in self.results[first_algo]:
                model_dir = Path(self.results[first_algo]["model_path"]).parent
                config_file = model_dir / "config.json"
                
                if config_file.exists():
                    with open(config_file, 'r') as f:
                        config = json.load(f)
                        # Try to get env_id from different possible locations
                        if "env_id" in config:
                            self.env_id = config["env_id"]
                        elif "environment" in config and "name" in config["environment"]:
                            self.env_id = config["environment"]["name"]
        
        print(f"Using environment: {self.env_id}")
    
    def _print_no_sudo_solutions(self, algorithm_name: str):
        """Print solutions for environments without sudo access"""
        if sys.platform.startswith('linux'):
            print("\n   🔧 sudo 권한 없이 해결하는 방법:")
            print("   1. conda/mamba를 통한 설치 (권장):")
            print("      conda install -c conda-forge osmesa")
            print("      # 또는")
            print("      mamba install -c conda-forge osmesa")
            print("\n   2. EGL 사용 (GPU가 있는 경우):")
            print("      export MUJOCO_GL=egl")
            print("      export PYOPENGL_PLATFORM=egl  # EGL 사용 시 필수")
            print(f"      python visualize.py --experiment-dir {self.experiment_dir} --algorithm {algorithm_name}")
            print("\n   3. 환경 변수만으로 시도 (라이브러리가 이미 있을 수 있음):")
            print("      export MUJOCO_GL=osmesa")
            print(f"      python visualize.py --experiment-dir {self.experiment_dir} --algorithm {algorithm_name}")
            print("\n   4. 렌더링 없이 평가만 수행:")
            print("      # visualize.py 대신 학습 통계만 확인")
            print(f"      python -c \"import json; print(open('{self.experiment_dir}/results.json').read())\"")
            print("\n   💡 sudo 권한이 있는 경우:")
            print("      sudo apt-get install libosmesa6-dev")
        elif sys.platform.startswith('win'):
            print("   1. GPU 드라이버 업데이트")
            print("   2. OpenGL 버전 확인")
            print("   3. conda를 통한 설치:")
            print("      conda install -c conda-forge osmesa")
    
    def visualize_algorithm(
        self,
        algorithm_name: str,
        n_episodes: int = 3,
        render_mode: str = "human",
        record_video: bool = False,
        video_path: Optional[str] = None,
        deterministic: bool = True
    ):
        """
        Visualize a trained algorithm
        
        Args:
            algorithm_name: Name of the algorithm to visualize
            n_episodes: Number of episodes to run
            render_mode: Rendering mode ("human" or "rgb_array")
            record_video: Whether to record video
            video_path: Path to save video
            deterministic: Use deterministic policy
        """
        if algorithm_name not in self.results:
            print(f"Algorithm {algorithm_name} not found in results")
            print(f"Available algorithms: {list(self.results.keys())}")
            return
        
        if "error" in self.results[algorithm_name]:
            print(f"Algorithm {algorithm_name} had training error: {self.results[algorithm_name]['error']}")
            return
        
        print(f"\n{'='*50}")
        print(f"Visualizing {algorithm_name}")
        print(f"{'='*50}")
        
        # Check display availability (Linux headless server issue)
        auto_save_video = False
        if render_mode == "human" and not check_display_available():
            print("⚠️  Warning: No display available (Linux headless server detected)")
            print("   Switching to 'rgb_array' mode.")
            print("   Video/images will be automatically saved for viewing.")
            render_mode = "rgb_array"
            auto_save_video = True  # Auto-save video when no display
        elif render_mode == "rgb_array" and not check_display_available():
            # Even if user explicitly set rgb_array, auto-save if no display
            auto_save_video = True
            print("   Video will be automatically saved (no display available)")
        
        # Note: MUJOCO_GL is already set at module import time
        # Additional check for MuJoCo environments
        if "mujoco" in self.env_id.lower() and not check_display_available():
            current_backend = os.environ.get("MUJOCO_GL", "unknown")
            print(f"   Using MuJoCo backend: {current_backend}")
        
        # Get model path
        model_path = Path(self.results[algorithm_name]["model_path"])
        
        # Create environment with error handling and multiple backend attempts
        env = None
        backends_tried = []
        
        # Try creating environment, with fallback backends if needed
        for attempt in range(3):
            try:
                env = gym.make(self.env_id, render_mode=render_mode)
                break  # Success
            except Exception as e:
                error_msg = str(e)
                # OpenGL/MuJoCo rendering errors
                # Also catch DependencyNotInstalled errors for EGL
                if any(keyword in error_msg for keyword in ["OpenGL", "glGetError", "gladLoadGL", "FatalError", "DependencyNotInstalled", "PYOPENGL_PLATFORM"]):
                    current_backend = os.environ.get("MUJOCO_GL", "unknown")
                    backends_tried.append(current_backend)
                    
                    # Try different backends (Linux headless only)
                    # Note: Cannot switch between egl and osmesa at runtime because PyOpenGL
                    # is already initialized. Must set PYOPENGL_PLATFORM before import.
                    if sys.platform.startswith('linux') and 'DISPLAY' not in os.environ:
                        if attempt == 0 and current_backend == "egl":
                            # EGL failed, try switching to rgb_array directly
                            # (Cannot switch to osmesa at runtime - PyOpenGL already initialized)
                            print(f"   ⚠️  egl 실패, rgb_array 모드로 전환...")
                            render_mode = "rgb_array"
                            auto_save_video = True
                            # Clear PYOPENGL_PLATFORM when not using egl
                            if "PYOPENGL_PLATFORM" in os.environ:
                                del os.environ["PYOPENGL_PLATFORM"]
                            continue
                    
                    # If all attempts failed or not Linux headless
                    if attempt == 2 or not (sys.platform.startswith('linux') and 'DISPLAY' not in os.environ):
                        print(f"\n❌ OpenGL/MuJoCo rendering error detected")
                        print(f"   Error: {error_msg[:200]}...")
                        print(f"   시도한 백엔드: {', '.join(backends_tried)}")
                        
                        # Try to automatically fix by switching to rgb_array
                        if render_mode != "rgb_array":
                            print("\n   🔧 Attempting automatic fix: switching to rgb_array mode...")
                            try:
                                env = gym.make(self.env_id, render_mode="rgb_array")
                                render_mode = "rgb_array"
                                auto_save_video = True
                                print("   ✅ Successfully switched to rgb_array mode")
                                break
                            except Exception as e2:
                                print(f"   ❌ Failed to switch to rgb_array: {e2}")
                                self._print_no_sudo_solutions(algorithm_name)
                                return
                        else:
                            # Already in rgb_array but still error
                            print("\n   rgb_array 모드에서도 오류 발생.")
                            self._print_no_sudo_solutions(algorithm_name)
                            return
                else:
                    raise  # 다른 에러는 그대로 전파
        
        if env is None:
            print("\n❌ 환경 생성 실패")
            self._print_no_sudo_solutions(algorithm_name)
            return
        
        # Load the model
        AlgorithmClass = get_algorithm(algorithm_name)
        
        # Create algorithm instance (for loading)
        if algorithm_name in ["PPO", "A2C"]:
            algorithm = AlgorithmClass(
                env_id=self.env_id,
                config=self.results[algorithm_name]["config"],
                n_envs=1  # Single env for visualization
            )
        else:
            algorithm = AlgorithmClass(
                env_id=self.env_id,
                config=self.results[algorithm_name]["config"]
            )
        
        # Load the trained model
        algorithm.load(str(model_path))
        
        # Video recording setup
        frames = []
        
        # Run episodes
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            episode_frames = []
            
            print(f"\nEpisode {episode + 1}/{n_episodes}")
            
            while not done:
                # Predict action
                action, _ = algorithm.predict(obs, deterministic=deterministic)
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                
                # Record frame if needed (always record when rgb_array mode)
                if render_mode == "rgb_array":
                    frame = env.render()
                    if frame is not None:
                        episode_frames.append(frame)
                    elif len(episode_frames) == 0 and episode_length == 1:
                        # First step, frame is None - this might be a rendering issue
                        print(f"   ⚠️  Warning: env.render() returned None (first step)")
                
                # Show progress
                if episode_length % 100 == 0:
                    print(f"  Step {episode_length}: Reward = {episode_reward:.2f}")
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            frames.extend(episode_frames)
            
            print(f"  Episode finished:")
            print(f"    Total Reward: {episode_reward:.2f}")
            print(f"    Episode Length: {episode_length}")
            if render_mode == "rgb_array":
                print(f"    Frames collected: {len(episode_frames)}")
        
        # Print summary
        print(f"\n{'='*50}")
        print(f"Visualization Summary - {algorithm_name}")
        print(f"{'='*50}")
        print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Mean Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
        print(f"Min Reward: {np.min(episode_rewards):.2f}")
        print(f"Max Reward: {np.max(episode_rewards):.2f}")
        
        # Save video if requested or auto-save (when no display or rgb_array mode)
        should_save = (record_video or auto_save_video) and frames
        if should_save:
            if video_path is None:
                video_dir = self.experiment_dir / "videos"
                video_dir.mkdir(exist_ok=True)
                video_path = video_dir / f"{algorithm_name}_visualization.mp4"
            
            print(f"\n💾 Saving video to: {video_path}")
            print(f"   Total frames: {len(frames)}")
            try:
                imageio.mimsave(str(video_path), frames, fps=30)
                print(f"✅ Video saved successfully!")
                print(f"   Location: {video_path}")
                print(f"   You can view it with: vlc {video_path}  # or any video player")
            except Exception as e:
                print(f"⚠️  Error saving video: {e}")
                # Save individual frames as images instead
                frames_dir = self.experiment_dir / "frames" / algorithm_name
                frames_dir.mkdir(parents=True, exist_ok=True)
                print(f"   Saving frames as images to: {frames_dir}")
                for i, frame in enumerate(frames[::10]):  # Save every 10th frame
                    plt.imsave(frames_dir / f"frame_{i:04d}.png", frame)
                print(f"   Saved {len(frames[::10])} frame images")
        elif render_mode == "rgb_array" and not frames:
            print(f"\n⚠️  Warning: rgb_array mode but no frames collected.")
            print(f"   This may indicate a rendering issue.")
        
        # Clean up
        env.close()
        algorithm.close()
    
    def visualize_all(
        self,
        n_episodes: int = 1,
        render_mode: str = "rgb_array",
        record_video: bool = True
    ):
        """
        Visualize all trained algorithms
        
        Args:
            n_episodes: Number of episodes per algorithm
            render_mode: Rendering mode
            record_video: Whether to record videos
        """
        for algorithm_name in self.results.keys():
            if "error" not in self.results[algorithm_name]:
                self.visualize_algorithm(
                    algorithm_name=algorithm_name,
                    n_episodes=n_episodes,
                    render_mode=render_mode,
                    record_video=record_video
                )
                time.sleep(1)  # Brief pause between algorithms
    
    def create_performance_video_comparison(self):
        """Create a side-by-side video comparison of all algorithms"""
        print("\n" + "="*50)
        print("Creating Performance Video Comparison")
        print("="*50)
        
        # This is a simplified version - for full implementation,
        # you would need to synchronize videos from all algorithms
        print("Note: For side-by-side comparison, run visualize_all() first")
        print("Then use video editing software to combine the videos")
        
    def plot_learning_curves(self):
        """Plot learning curves from training logs"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        for idx, (algo_name, result) in enumerate(self.results.items()):
            if "error" in result:
                continue
            
            # Load evaluation logs if available
            log_dir = Path(result["model_path"]).parent
            eval_log = log_dir / "evaluations.npz"
            
            if eval_log.exists():
                data = np.load(eval_log)
                timesteps = data['timesteps']
                results = data['results']
                
                # Plot on appropriate subplot
                ax_idx = idx % 4
                ax = axes[ax_idx // 2, ax_idx % 2]
                
                mean_rewards = np.mean(results, axis=1)
                std_rewards = np.std(results, axis=1)
                
                ax.plot(timesteps, mean_rewards, label=algo_name)
                ax.fill_between(
                    timesteps,
                    mean_rewards - std_rewards,
                    mean_rewards + std_rewards,
                    alpha=0.3
                )
                
                ax.set_xlabel("Timesteps")
                ax.set_ylabel("Mean Reward")
                ax.set_title(f"{algo_name} Learning Curve")
                ax.grid(True, alpha=0.3)
                ax.legend()
        
        plt.suptitle("Learning Curves Comparison", fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        plot_path = self.experiment_dir / "learning_curves.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Learning curves saved to: {plot_path}")


def main():
    """Main function"""
    # MuJoCo rendering backend is already set at module import time
    # Print current setting for debugging
    mujoco_backend = os.environ.get("MUJOCO_GL", "not set")
    if sys.platform.startswith('linux') and 'DISPLAY' not in os.environ:
        print(f"MuJoCo backend: {mujoco_backend} (headless mode)")
    
    parser = argparse.ArgumentParser(description="Visualize trained RL models")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        required=True,
        help="Path to experiment directory"
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default=None,
        help="Specific algorithm to visualize (default: all)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes to run"
    )
    parser.add_argument(
        "--render-mode",
        type=str,
        default=None,  # Auto-detect based on display availability
        choices=["human", "rgb_array"],
        help="Rendering mode (default: auto-detect, 'rgb_array' if no display)"
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record video of episodes"
    )
    parser.add_argument(
        "--learning-curves",
        action="store_true",
        help="Plot learning curves"
    )
    
    args = parser.parse_args()
    
    # Auto-detect render mode if not specified
    if args.render_mode is None:
        if check_display_available():
            args.render_mode = "human"
            print("Display detected: using 'human' render mode")
        else:
            args.render_mode = "rgb_array"
            print("No display detected (Linux headless): using 'rgb_array' render mode")
    
    # Create visualizer
    visualizer = ModelVisualizer(args.experiment_dir)
    
    # Plot learning curves if requested
    if args.learning_curves:
        visualizer.plot_learning_curves()
    
    # Visualize specific algorithm or all
    if args.algorithm:
        visualizer.visualize_algorithm(
            algorithm_name=args.algorithm,
            n_episodes=args.episodes,
            render_mode=args.render_mode,
            record_video=args.record_video
        )
    else:
        # Visualize all algorithms
        visualizer.visualize_all(
            n_episodes=args.episodes,
            render_mode=args.render_mode,
            record_video=args.record_video
        )


if __name__ == "__main__":
    main()
