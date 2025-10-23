import os
import random
import numpy as np
import torch
import pandas as pd
from calibrated_llm_core_old import CalibratedRLTrainer, config

def setup_4x4_config():
    """Setup configuration for 4x4 environment"""
    config.TRAIN_GRID_WIDTH = 8
    config.TRAIN_GRID_HEIGHT = 8
    config.EVAL_GRID_WIDTH = 4
    config.EVAL_GRID_HEIGHT = 4
    config.MAX_STEPS = 50

    config.SAVE_DIR = "calibrated_llm_rl/4x4_results"
    os.makedirs(config.SAVE_DIR, exist_ok=True)

def run_single_experiment(dropout_rate, forward_passes):
    """Run a single experiment with specified dropout rate and forward passes"""
    # Set seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Update config for this experiment
    config.DROPOUT_PROB = dropout_rate
    config.MC_SAMPLES = forward_passes
    
    setup_4x4_config()
    trainer = CalibratedRLTrainer()

    print(f"Running experiment: Dropout={dropout_rate}, Forward Passes={forward_passes}")
    
    # Step 1: Fine-tune LLM on 8x8 grid
    accuracy = trainer.train_llm(
        env_width=config.TRAIN_GRID_WIDTH,
        env_height=config.TRAIN_GRID_HEIGHT,
        num_samples=config.TRAIN_SAMPLES
    )

    if accuracy < 0.85:
        print(f"Warning: Accuracy too low: {accuracy:.4f}")
        return {
            "dropout_rate": dropout_rate,
            "forward_passes": forward_passes,
            "success_rate": 0.0,
            "avg_steps": 0.0,
            "reward_auc": 0.0
        }

    # Step 2: Train RL on 4x4 with calibrated LLM
    auc = trainer.train_rl(
        env_width=config.EVAL_GRID_WIDTH,
        env_height=config.EVAL_GRID_HEIGHT
    )

    # Step 3: Evaluate on 4x4 grid
    mean_reward, task_rates, avg_steps = trainer.evaluate(
        env_width=config.EVAL_GRID_WIDTH,
        env_height=config.EVAL_GRID_HEIGHT,
        num_episodes=50  # More episodes for better statistics
    )
    
    # Calculate success rate (goal completion rate)
    success_rate = task_rates[2] * 100  # Goal completion rate as percentage
    
    return {
        "dropout_rate": dropout_rate,
        "forward_passes": forward_passes,
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "reward_auc": auc
    }

def run_ablation_study(dropout_rates, forward_passes_list):
    """Run complete ablation study"""
    results = []
    total_experiments = len(dropout_rates) * len(forward_passes_list)
    current_experiment = 0
    
    for forward_passes in forward_passes_list:
        for dropout_rate in dropout_rates:
            current_experiment += 1
            print(f"\nExperiment {current_experiment}/{total_experiments}")
            print("=" * 50)
            
            result = run_single_experiment(dropout_rate, forward_passes)
            results.append(result)
            
            print(f"Success Rate: {result['success_rate']:.1f}%")
            print(f"Avg Steps: {result['avg_steps']:.1f}")
            print(f"Reward AUC: {result['reward_auc']:.2f}")
    
    # Create DataFrame with desired format
    df = pd.DataFrame(results)
    df = df[["dropout_rate", "forward_passes", "success_rate", "avg_steps", "reward_auc"]]
    df.columns = ["Dropout Rate", "Forward Passes", "Success Rate (%)", "Avg Steps", "Reward AUC"]
    
    # Round values for cleaner display
    df["Success Rate (%)"] = df["Success Rate (%)"].round(1)
    df["Avg Steps"] = df["Avg Steps"].round(1)
    df["Reward AUC"] = df["Reward AUC"].round(2)
    
    return df