import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

class PreferenceDataset(Dataset):
    """選好データセット"""
    def __init__(self, inputs, outputs_a, outputs_b, preferences):
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.outputs_a = torch.tensor(outputs_a, dtype=torch.float32)
        self.outputs_b = torch.tensor(outputs_b, dtype=torch.float32)
        self.preferences = torch.tensor(preferences, dtype=torch.float32)
        
    def __len__(self):
        return len(self.preferences)
    
    def __getitem__(self, idx):
        return {
            'input': self.inputs[idx],
            'output_a': self.outputs_a[idx],
            'output_b': self.outputs_b[idx],
            'preference': self.preferences[idx]
        }

class PolicyModel(nn.Module):
    """方策モデル (LLM本体を簡易的に表現)"""
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super(PolicyModel, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # 簡易的なニューラルネットワーク
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()  # 出力を-1〜1に正規化
        )
        
        # 探索ノイズの大きさ
        self.noise_scale = 0.1
        
    def forward(self, x):
        return self.network(x)
    
    def generate(self, input_data):
        """与えられた入力から出力を生成"""
        # 推論モードに切り替え
        self.eval()
        
        with torch.no_grad():
            input_tensor = torch.tensor(input_data, dtype=torch.float32)
            output = self.forward(input_tensor).numpy()
            
            # 探索のためのノイズを加える
            output += np.random.normal(0, self.noise_scale, output.shape)
            
            # -1〜1の範囲に収める
            output = np.clip(output, -1, 1)
            
        # 訓練モードに戻す
        self.train()
        
        return output

class RewardModel(nn.Module):
    """報酬モデル (人間の選好を学習)"""
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super(RewardModel, self).__init__()
        
        # 入力と出力を組み合わせて評価するネットワーク
        self.network = nn.Sequential(
            nn.Linear(input_dim + output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, input_data, output_data):
        """入力と出力の組み合わせから報酬を予測"""
        combined = torch.cat((input_data, output_data), dim=1)
        return self.network(combined).squeeze()
    
    def predict_reward(self, input_data, output_data):
        """報酬を予測 (numpy配列入力用)"""
        self.eval()
        with torch.no_grad():
            input_tensor = torch.tensor(input_data, dtype=torch.float32)
            output_tensor = torch.tensor(output_data, dtype=torch.float32)
            reward = self.forward(input_tensor, output_tensor).numpy()
        self.train()
        return reward
