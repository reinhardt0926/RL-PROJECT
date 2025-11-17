"""
train_compare.py - Main script for training and comparing RL algorithms
"""
import os
import sys

# Set MuJoCo rendering backend BEFORE importing gymnasium (via algorithms)
# This must be done before any mujoco imports
if sys.platform.startswith('linux'):
    if 'DISPLAY' not in os.environ:
        # Headless Linux: use osmesa (software rendering, no GPU needed)
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "osmesa"
    else:
        # Linux with display: use glfw
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "glfw"
elif sys.platform.startswith('win'):
    # Windows: use glfw (requires OpenGL 1.5+)
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "glfw"

import yaml
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import time

# Add project root to Python path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from algorithms import get_algorithm, ALGORITHMS


class RLExperimentRunner:
    """Runner for RL experiments and comparisons"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the experiment runner
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.env_id = self.config['environment']['name']
        self.results_dir = Path(self.config['logging']['results_dir'])
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Create experiment timestamp
        self.experiment_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.experiment_dir = self.results_dir / f"experiment_{self.experiment_id}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.results = {}
    
    def train_algorithm(
        self,
        algorithm_name: str,
        config_override: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Train a single algorithm
        
        Args:
            algorithm_name: Name of the algorithm
            config_override: Optional config overrides
            
        Returns:
            Training results
        """
        print(f"\n{'='*50}")
        print(f"Training {algorithm_name}")
        print(f"{'='*50}")
        
        # Get algorithm configuration
        algo_config = self.config['algorithms'].get(
            algorithm_name.lower(),
            {}
        )
        
        # Add environment configuration (including constraints) to algorithm config
        # 알고리즘별 environment 설정이 있으면 우선 사용, 없으면 기본 environment 사용
        base_env_config = self.config.get('environment', {})
        algo_env_config = algo_config.get('environment', {})
        
        # 알고리즘별 설정과 기본 설정 병합 (알고리즘별 설정이 우선)
        merged_env_config = {**base_env_config, **algo_env_config}
        algo_config['environment'] = merged_env_config
        algo_config['constraint_type'] = merged_env_config.get('constraint_type', None)
        
        # Override config if provided
        if config_override:
            algo_config.update(config_override)
        
        # Create algorithm instance
        AlgorithmClass = get_algorithm(algorithm_name)
        
        # Set up logging directory
        log_dir = self.experiment_dir / algorithm_name
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize algorithm
        if algorithm_name in ["PPO", "A2C"]:
            # These algorithms use vectorized environments
            algorithm = AlgorithmClass(
                env_id=self.env_id,
                config=algo_config,
                seed=self.config['training']['seed'],
                device=self.config['training']['device'],
                log_dir=str(log_dir),
                n_envs=self.config['environment']['n_envs']
            )
        else:
            # Single environment algorithms
            algorithm = AlgorithmClass(
                env_id=self.env_id,
                config=algo_config,
                seed=self.config['training']['seed'],
                device=self.config['training']['device'],
                log_dir=str(log_dir)
            )
        
        # Train the algorithm
        train_results = algorithm.train(
            total_timesteps=self.config['training']['total_timesteps'],
            eval_freq=self.config['training']['eval_freq'],
            n_eval_episodes=self.config['training']['n_eval_episodes']
        )
        
        # Evaluate the trained model
        print(f"\nEvaluating {algorithm_name}...")
        eval_results = algorithm.evaluate(
            n_episodes=20,
            deterministic=True,
            render=False
        )
        
        # Save the model
        model_path = log_dir / "final_model"
        algorithm.save(str(model_path))
        
        # Compile results
        results = {
            "algorithm": algorithm_name,
            "training_time": train_results["training_time"],
            "total_timesteps": train_results["total_timesteps"],
            "eval_mean_reward": eval_results["mean_reward"],
            "eval_std_reward": eval_results["std_reward"],
            "eval_min_reward": eval_results["min_reward"],
            "eval_max_reward": eval_results["max_reward"],
            "eval_mean_length": eval_results["mean_length"],
            "config": algo_config,
            "model_path": str(model_path)
        }
        
        # Clean up
        algorithm.close()
        
        return results
    
    def train_all_algorithms(
        self,
        algorithms: List[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train all specified algorithms
        
        Args:
            algorithms: List of algorithm names to train
            
        Returns:
            Dictionary of results for all algorithms
        """
        if algorithms is None:
            algorithms = list(ALGORITHMS.keys())
        
        results = {}
        
        for algo_name in algorithms:
            try:
                algo_results = self.train_algorithm(algo_name)
                results[algo_name] = algo_results
                
                # Save intermediate results
                self._save_results(results)
                
            except Exception as e:
                print(f"Error training {algo_name}: {str(e)}")
                results[algo_name] = {"error": str(e)}
        
        self.results = results
        return results
    
    def _save_results(self, results: Dict[str, Any]):
        """Save results to JSON file"""
        results_file = self.experiment_dir / "results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def create_comparison_plots(self):
        """Create comparison plots for all algorithms"""
        if not self.results:
            print("No results to plot. Run train_all_algorithms() first.")
            return
        
        # Prepare data for plotting
        data = []
        for algo_name, result in self.results.items():
            if "error" not in result:
                data.append({
                    "Algorithm": algo_name,
                    "Mean Reward": result["eval_mean_reward"],
                    "Std Reward": result["eval_std_reward"],
                    "Training Time (s)": result["training_time"],
                    "Episode Length": result["eval_mean_length"]
                })
        
        df = pd.DataFrame(data)
        
        # Check if DataFrame is empty (all algorithms failed)
        if df.empty:
            print("⚠️  No successful algorithm results to plot.")
            print("   All algorithms either failed or had errors.")
            print("   Check the training logs for error details.")
            return
        
        # Set up the plot style
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Mean Reward Comparison
        ax1 = axes[0, 0]
        bars1 = ax1.bar(df["Algorithm"], df["Mean Reward"])
        ax1.errorbar(df["Algorithm"], df["Mean Reward"], yerr=df["Std Reward"], 
                     fmt='none', color='black', capsize=5)
        ax1.set_title("Mean Reward Comparison", fontsize=14, fontweight='bold')
        ax1.set_xlabel("Algorithm")
        ax1.set_ylabel("Mean Reward")
        ax1.grid(True, alpha=0.3)
        
        # Color bars based on performance
        max_reward = df["Mean Reward"].max()
        for bar, reward in zip(bars1, df["Mean Reward"]):
            bar.set_color(plt.cm.viridis(reward / max_reward))
        
        # 2. Training Time Comparison
        ax2 = axes[0, 1]
        bars2 = ax2.bar(df["Algorithm"], df["Training Time (s)"])
        ax2.set_title("Training Time Comparison", fontsize=14, fontweight='bold')
        ax2.set_xlabel("Algorithm")
        ax2.set_ylabel("Training Time (seconds)")
        ax2.grid(True, alpha=0.3)
        
        # 3. Reward Distribution (Box Plot)
        ax3 = axes[1, 0]
        reward_data = []
        labels = []
        for algo_name, result in self.results.items():
            if "error" not in result:
                # Simulate distribution based on mean and std
                mean = result["eval_mean_reward"]
                std = result["eval_std_reward"]
                simulated_rewards = np.random.normal(mean, std, 100)
                reward_data.append(simulated_rewards)
                labels.append(algo_name)
        
        bp = ax3.boxplot(reward_data, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], plt.cm.Set3.colors):
            patch.set_facecolor(color)
        ax3.set_title("Reward Distribution", fontsize=14, fontweight='bold')
        ax3.set_xlabel("Algorithm")
        ax3.set_ylabel("Reward")
        ax3.grid(True, alpha=0.3)
        
        # 4. Efficiency Plot (Reward per Second)
        ax4 = axes[1, 1]
        df["Efficiency"] = df["Mean Reward"] / df["Training Time (s)"]
        bars4 = ax4.bar(df["Algorithm"], df["Efficiency"])
        ax4.set_title("Training Efficiency (Reward/Time)", fontsize=14, fontweight='bold')
        ax4.set_xlabel("Algorithm")
        ax4.set_ylabel("Reward per Second")
        ax4.grid(True, alpha=0.3)
        
        # Color bars based on efficiency
        max_eff = df["Efficiency"].max()
        for bar, eff in zip(bars4, df["Efficiency"]):
            bar.set_color(plt.cm.plasma(eff / max_eff))
        
        plt.suptitle(f"RL Algorithms Comparison - {self.env_id}", 
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save the plot
        plot_path = self.experiment_dir / "comparison_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Plots saved to: {plot_path}")
    
    def create_summary_table(self):
        """Create a summary table of results"""
        if not self.results:
            print("No results to summarize. Run train_all_algorithms() first.")
            return
        
        # Create summary dataframe
        summary_data = []
        for algo_name, result in self.results.items():
            if "error" not in result:
                summary_data.append({
                    "Algorithm": algo_name,
                    "Mean Reward": f"{result['eval_mean_reward']:.2f}",
                    "Std Reward": f"{result['eval_std_reward']:.2f}",
                    "Min Reward": f"{result['eval_min_reward']:.2f}",
                    "Max Reward": f"{result['eval_max_reward']:.2f}",
                    "Training Time": f"{result['training_time']:.2f}s",
                    "Episode Length": f"{result['eval_mean_length']:.2f}"
                })
        
        df = pd.DataFrame(summary_data)
        
        # Save to CSV
        csv_path = self.experiment_dir / "summary_table.csv"
        df.to_csv(csv_path, index=False)
        
        # Display table
        print("\n" + "="*80)
        print("SUMMARY TABLE")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        return df


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Train and compare RL algorithms")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="List of algorithms to train (default: all)"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip creating plots"
    )
    args = parser.parse_args()
    
    # Create experiment runner
    runner = RLExperimentRunner(config_path=args.config)

    # Online training
    print(f"Starting experiment: {runner.experiment_id}")
    print(f"Environment: {runner.env_id}")
    print(f"Algorithms: {args.algorithms or list(ALGORITHMS.keys())}")

    results = runner.train_all_algorithms(algorithms=args.algorithms)
    
    # Create summary table
    runner.create_summary_table()
    
    # Create comparison plots
    if not args.no_plots:
        runner.create_comparison_plots()
    
    print(f"\nExperiment complete! Results saved to: {runner.experiment_dir}")


if __name__ == "__main__":
    main()
