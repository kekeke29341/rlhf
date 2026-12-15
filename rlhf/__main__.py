import numpy as np
import random
import torch

from rlhf.env import SimplifiedEnvironment
from rlhf.experiment import run_experiment, visualize_results

def main():
    np.random.seed(42)
    torch.manual_seed(42)
    random.seed(42)
    # パラメータ設定
    input_dim = 8
    output_dim = 8
    
    # 環境の作成
    # 生成・検証ギャップあり (complexity_factor > 1)
    env_with_gap = SimplifiedEnvironment(input_dim, output_dim, complexity_factor=2.5)
    
    # 生成・検証ギャップなし (complexity_factor = 1)
    env_without_gap = SimplifiedEnvironment(input_dim, output_dim, complexity_factor=1.0)
    
    # 実験実行
    results_with_gap, results_without_gap = run_experiment(
        env_with_gap, env_without_gap, num_iterations=3
    )
    
    # 結果の可視化
    visualize_results(results_with_gap, results_without_gap)
    
    # 結果の詳細出力
    print("\n=== 実験結果のまとめ ===")
    print("\n--- 生成・検証ギャップあり ---")
    print(f"RLHF平均性能: {np.mean(results_with_gap['rlhf']):.4f} ± {np.std(results_with_gap['rlhf']):.4f}")
    print(f"DPO平均性能: {np.mean(results_with_gap['dpo']):.4f} ± {np.std(results_with_gap['dpo']):.4f}")
    
    rlhf_advantage = np.mean(results_with_gap['rlhf']) - np.mean(results_with_gap['dpo'])
    print(f"RLHFの優位性: {rlhf_advantage:.4f}")
    
    print("\n--- 生成・検証ギャップなし ---")
    print(f"RLHF平均性能: {np.mean(results_without_gap['rlhf']):.4f} ± {np.std(results_without_gap['rlhf']):.4f}")
    print(f"DPO平均性能: {np.mean(results_without_gap['dpo']):.4f} ± {np.std(results_without_gap['dpo']):.4f}")
    
    rlhf_advantage = np.mean(results_without_gap['rlhf']) - np.mean(results_without_gap['dpo'])
    print(f"RLHFの優位性: {rlhf_advantage:.4f}")

if __name__ == "__main__":
    main()
