import numpy as np

class SimplifiedEnvironment:
    """簡易的なLLM環境をシミュレートするクラス"""
    
    def __init__(self, input_dim=10, output_dim=10, complexity_factor=2.0):
        """
        Args:
            input_dim: 入力の次元
            output_dim: 出力の次元
            complexity_factor: 生成と検証の難易度の差を表す係数 (>1なら生成の方が難しい)
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.complexity_factor = complexity_factor
        
        # 「真の報酬関数」をランダムに生成
        # これは人間の真の選好を表すと考える
        self.true_reward_weights = np.random.normal(0, 1, (input_dim, output_dim))
        
    def get_input(self, batch_size=1):
        """ランダムな入力を生成"""
        return np.random.normal(0, 1, (batch_size, self.input_dim))
    
    def compute_true_reward(self, inputs, outputs):
        """真の報酬関数による評価"""
        batch_size = inputs.shape[0]
        rewards = np.zeros(batch_size)
        
        for i in range(batch_size):
            # 入力と出力の相互作用を評価
            rewards[i] = np.sum(inputs[i].dot(self.true_reward_weights) * outputs[i])
            
        return rewards
    
    def generate_preference_data(self, policy_model, num_samples=1000):
        """選好データを生成する"""
        inputs = []
        outputs_a = []
        outputs_b = []
        preferences = []
        
        for _ in range(num_samples):
            # 同じ入力に対する2つの出力を比較
            input_data = self.get_input(1)[0]
            
            # モデルから2つの候補出力を生成
            output_a = policy_model.generate(input_data)
            output_b = policy_model.generate(input_data)
            
            # 真の報酬関数で評価
            reward_a = self.compute_true_reward(np.array([input_data]), np.array([output_a]))[0]
            reward_b = self.compute_true_reward(np.array([input_data]), np.array([output_b]))[0]
            
            preference = self.label(reward_a, reward_b)
            
            inputs.append(input_data)
            outputs_a.append(output_a)
            outputs_b.append(output_b)
            preferences.append(preference)
            
        return np.array(inputs), np.array(outputs_a), np.array(outputs_b), np.array(preferences)
    
    def evaluate_policy(self, policy_model, num_samples=200):
        """ポリシーモデルの性能を評価"""
        total_reward = 0
        inputs = self.get_input(num_samples)
        
        for i in range(num_samples):
            output = policy_model.generate(inputs[i])
            reward = self.compute_true_reward(np.array([inputs[i]]), np.array([output]))[0]
            total_reward += reward
            
        return total_reward / num_samples

    def label(self, reward_a, reward_b):
        """1 if A is preferred. complexity_factor > 1 flips some labels."""
        prefer_a = reward_a > reward_b
        if self.complexity_factor > 1:
            flip_p = 1 - (1 / self.complexity_factor)
            if np.random.random() < flip_p:
                prefer_a = not prefer_a
        return 1 if prefer_a else 0


