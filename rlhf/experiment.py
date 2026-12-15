import numpy as np
import matplotlib.pyplot as plt

from rlhf.models import PolicyModel, RewardModel, PreferenceDataset
from rlhf.train import train_reward_model, train_policy_with_rlhf, train_policy_with_dpo

def run_experiment(env_with_gap, env_without_gap, num_iterations=5):
    """生成・検証ギャップの有無による性能差を検証する実験"""
    input_dim = env_with_gap.input_dim
    output_dim = env_with_gap.output_dim
    
    # 結果を保存するリスト
    results_with_gap = {'rlhf': [], 'dpo': []}
    results_without_gap = {'rlhf': [], 'dpo': []}
    
    for iteration in range(num_iterations):
        print(f"\n=== 実験 {iteration+1}/{num_iterations} ===")
        
        # ----- 1. 生成・検証ギャップがある場合 -----
        print("\n--- 生成・検証ギャップあり ---")
        
        # 初期方策モデル
        policy_model = PolicyModel(input_dim, output_dim)
        
        # 選好データの生成
        inputs, outputs_a, outputs_b, preferences = env_with_gap.generate_preference_data(policy_model, num_samples=2000)
        
        # データセットを訓練用と検証用に分割
        split_idx = int(len(preferences) * 0.8)
        train_dataset = PreferenceDataset(
            inputs[:split_idx], outputs_a[:split_idx], 
            outputs_b[:split_idx], preferences[:split_idx]
        )
        val_dataset = PreferenceDataset(
            inputs[split_idx:], outputs_a[split_idx:], 
            outputs_b[split_idx:], preferences[split_idx:]
        )
        
        # ----- RLHF (2段階アプローチ) -----
        print("\nRLHF (報酬モデル + 強化学習):")
        
        # 報酬モデルの訓練
        reward_model = RewardModel(input_dim, output_dim)
        train_reward_model(reward_model, train_dataset, val_dataset, epochs=30)
        
        # 方策モデルの訓練 (RLHF)
        rlhf_policy = PolicyModel(input_dim, output_dim)
        train_policy_with_rlhf(rlhf_policy, reward_model, env_with_gap, epochs=50)
        
        # 評価
        rlhf_reward = env_with_gap.evaluate_policy(rlhf_policy)
        print(f"RLHF最終性能 (ギャップあり): {rlhf_reward:.4f}")
        results_with_gap['rlhf'].append(rlhf_reward)
        
        # ----- DPO (直接アプローチ) -----
        print("\nDPO (直接選好最適化):")
        
        # 方策モデルの訓練 (DPO)
        dpo_policy = PolicyModel(input_dim, output_dim)
        train_policy_with_dpo(dpo_policy, env_with_gap, train_dataset, epochs=50)
        
        # 評価
        dpo_reward = env_with_gap.evaluate_policy(dpo_policy)
        print(f"DPO最終性能 (ギャップあり): {dpo_reward:.4f}")
        results_with_gap['dpo'].append(dpo_reward)
        
        # ----- 2. 生成・検証ギャップがない場合 -----
        print("\n--- 生成・検証ギャップなし ---")
        
        # 初期方策モデル
        policy_model = PolicyModel(input_dim, output_dim)
        
        # 選好データの生成
        inputs, outputs_a, outputs_b, preferences = env_without_gap.generate_preference_data(policy_model, num_samples=2000)
        
        # データセットを訓練用と検証用に分割
        train_dataset = PreferenceDataset(
            inputs[:split_idx], outputs_a[:split_idx], 
            outputs_b[:split_idx], preferences[:split_idx]
        )
        val_dataset = PreferenceDataset(
            inputs[split_idx:], outputs_a[split_idx:], 
            outputs_b[split_idx:], preferences[split_idx:]
        )
        
        # ----- RLHF (2段階アプローチ) -----
        print("\nRLHF (報酬モデル + 強化学習):")
        
        # 報酬モデルの訓練
        reward_model = RewardModel(input_dim, output_dim)
        train_reward_model(reward_model, train_dataset, val_dataset, epochs=30)
        
        # 方策モデルの訓練 (RLHF)
        rlhf_policy = PolicyModel(input_dim, output_dim)
        train_policy_with_rlhf(rlhf_policy, reward_model, env_without_gap, epochs=50)
        
        # 評価
        rlhf_reward = env_without_gap.evaluate_policy(rlhf_policy)
        print(f"RLHF最終性能 (ギャップなし): {rlhf_reward:.4f}")
        results_without_gap['rlhf'].append(rlhf_reward)
        
        # ----- DPO (直接アプローチ) -----
        print("\nDPO (直接選好最適化):")
        
        # 方策モデルの訓練 (DPO)
        dpo_policy = PolicyModel(input_dim, output_dim)
        train_policy_with_dpo(dpo_policy, env_without_gap, train_dataset, epochs=50)
        
        # 評価
        dpo_reward = env_without_gap.evaluate_policy(dpo_policy)
        print(f"DPO最終性能 (ギャップなし): {dpo_reward:.4f}")
        results_without_gap['dpo'].append(dpo_reward)
    
    return results_with_gap, results_without_gap

def visualize_results(results_with_gap, results_without_gap):
    """実験結果の可視化"""
    # 平均と標準偏差を計算
    rlhf_with_gap_mean = np.mean(results_with_gap['rlhf'])
    rlhf_with_gap_std = np.std(results_with_gap['rlhf'])
    
    dpo_with_gap_mean = np.mean(results_with_gap['dpo'])
    dpo_with_gap_std = np.std(results_with_gap['dpo'])
    
    rlhf_without_gap_mean = np.mean(results_without_gap['rlhf'])
    rlhf_without_gap_std = np.std(results_without_gap['rlhf'])
    
    dpo_without_gap_mean = np.mean(results_without_gap['dpo'])
    dpo_without_gap_std = np.std(results_without_gap['dpo'])
    
    # プロット作成
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # ギャップありの場合
    methods = ['RLHF\n(2段階アプローチ)', 'DPO\n(直接アプローチ)']
    means = [rlhf_with_gap_mean, dpo_with_gap_mean]
    stds = [rlhf_with_gap_std, dpo_with_gap_std]
    
    ax1.bar(methods, means, yerr=stds, capsize=10, color=['blue', 'orange'])
    ax1.set_title('生成・検証ギャップあり')
    ax1.set_ylabel('平均報酬')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # ギャップなしの場合
    means = [rlhf_without_gap_mean, dpo_without_gap_mean]
    stds = [rlhf_without_gap_std, dpo_without_gap_std]
    
    ax2.bar(methods, means, yerr=stds, capsize=10, color=['blue', 'orange'])
    ax2.set_title('生成・検証ギャップなし')
    ax2.set_ylabel('平均報酬')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('rlhf_vs_dpo_comparison.png')
    plt.show()
