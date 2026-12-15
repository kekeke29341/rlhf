import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

def train_reward_model(reward_model, train_dataset, val_dataset=None, 
                       epochs=50, batch_size=32, lr=0.001):
    """報酬モデルを訓練する関数"""
    optimizer = optim.Adam(reward_model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    if val_dataset:
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # 訓練
        reward_model.train()
        epoch_loss = 0
        
        for batch in train_loader:
            inputs = batch['input']
            outputs_a = batch['output_a']
            outputs_b = batch['output_b']
            preferences = batch['preference']
            
            # A, Bそれぞれの報酬を予測
            rewards_a = reward_model(inputs, outputs_a)
            rewards_b = reward_model(inputs, outputs_b)
            
            # 報酬の差から選好確率を計算 (ロジスティックモデル)
            reward_diff = rewards_a - rewards_b
            pred_prefs = torch.sigmoid(reward_diff)
            
            # 損失計算
            loss = criterion(reward_diff, preferences)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        train_losses.append(epoch_loss / len(train_loader))
        
        # 検証
        if val_dataset:
            reward_model.eval()
            val_loss = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    inputs = batch['input']
                    outputs_a = batch['output_a']
                    outputs_b = batch['output_b']
                    preferences = batch['preference']
                    
                    rewards_a = reward_model(inputs, outputs_a)
                    rewards_b = reward_model(inputs, outputs_b)
                    reward_diff = rewards_a - rewards_b
                    
                    loss = criterion(reward_diff, preferences)
                    val_loss += loss.item()
            
            val_losses.append(val_loss / len(val_loader))
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_losses[-1]:.4f}", end="")
            if val_dataset:
                print(f", Val Loss: {val_losses[-1]:.4f}")
            else:
                print("")
    
    return train_losses, val_losses

def train_policy_with_rlhf(policy_model, reward_model, env, 
                          epochs=100, num_samples=64, lr=0.0005):
    """RLHFで方策モデルを訓練する関数"""
    optimizer = optim.Adam(policy_model.parameters(), lr=lr)
    
    avg_rewards = []
    
    for epoch in range(epochs):
        total_reward = 0
        
        for _ in range(num_samples):
            # 入力を取得
            input_data = env.get_input(1)[0]
            input_tensor = torch.tensor(input_data, dtype=torch.float32).requires_grad_(False)
            
            # 方策モデルから出力を生成
            policy_model.train()
            output_tensor = policy_model(input_tensor)
            
            # 報酬モデルから報酬を予測
            reward_model.eval()
            predicted_reward = reward_model(input_tensor.unsqueeze(0), output_tensor.unsqueeze(0))
            
            # 報酬を最大化する方向に更新 (報酬が大きいほど良い)
            loss = -predicted_reward  # 負の報酬を最小化 = 報酬を最大化
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_reward -= loss.item()
        
        avg_reward = total_reward / num_samples
        avg_rewards.append(avg_reward)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Avg Reward: {avg_reward:.4f}")
    
    return avg_rewards

def train_policy_with_dpo(policy_model, env, train_dataset,
                         epochs=100, batch_size=32, lr=0.0005, beta=0.1):
    """Direct Preference Optimizationで方策モデルを訓練する関数"""
    optimizer = optim.Adam(policy_model.parameters(), lr=lr)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        for batch in train_loader:
            inputs = batch['input']
            outputs_a = batch['output_a']
            outputs_b = batch['output_b']
            preferences = batch['preference']
            
            # DPOの損失関数
            # 選好されたほうが高い確率を持つように更新
            policy_model.train()
            
            logits_a = policy_model(inputs)
            logits_b = policy_model(inputs)
            
            # 各出力の確率を計算（簡易的な実装）
            prob_a = torch.sum((logits_a - outputs_a) ** 2, dim=1)
            prob_b = torch.sum((logits_b - outputs_b) ** 2, dim=1)
            
            # 確率の差から選好を予測
            log_ratio = (prob_b - prob_a) / beta
            
            # 損失計算：選好と確率の差を一致させる
            loss = -torch.mean(preferences * log_ratio - torch.log(1 + torch.exp(log_ratio)))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        losses.append(epoch_loss / len(train_loader))
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {losses[-1]:.4f}")
    
    return losses
