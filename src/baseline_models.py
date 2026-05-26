# -*- coding: utf-8 -*-
"""
对比实验基线模型实现 - 适配简化JSON格式
包含3个SOTA方法的CPU轻量化版本
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import warnings

warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    PYTORCH_AVAILABLE = True
    torch.set_num_threads(4)
    device = torch.device('cpu')
except ImportError:
    PYTORCH_AVAILABLE = False
    print("[警告] PyTorch 未安装")


# ==================== Baseline 1: ST-GCN Lite ====================
class GraphConvolution(nn.Module):
    """图卷积层"""

    def __init__(self, in_features, out_features):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj.unsqueeze(0), support)
        return output + self.bias


class STGCNLite(nn.Module):
    """简化版时空图卷积网络"""

    def __init__(self, num_joints: int = 8, in_channels: int = 3,
                 hidden_channels: int = 64, num_classes: int = 1,
                 temporal_kernel_size: int = 5):
        super(STGCNLite, self).__init__()

        self.num_joints = num_joints
        self.adj_matrix = self._build_adjacency_matrix()

        self.gcn1 = GraphConvolution(in_channels, hidden_channels)
        self.tcn1 = nn.Conv1d(hidden_channels, hidden_channels,
                              kernel_size=temporal_kernel_size,
                              padding=temporal_kernel_size // 2)

        self.gcn2 = GraphConvolution(hidden_channels, hidden_channels)
        self.tcn2 = nn.Conv1d(hidden_channels, hidden_channels,
                              kernel_size=temporal_kernel_size,
                              padding=temporal_kernel_size // 2)

        self.fc = nn.Linear(hidden_channels, num_classes)
        self.dropout = nn.Dropout(0.5)

        print(f"[ST-GCN Lite] 参数量: {self.count_parameters()}")

    def _build_adjacency_matrix(self) -> torch.Tensor:
        adj = torch.zeros(self.num_joints, self.num_joints)

        edges = [
            (0, 2), (2, 4), (1, 3), (3, 5),
            (0, 6), (1, 7), (0, 1), (6, 7)
        ]

        for i, j in edges:
            adj[i, j] = 1
            adj[j, i] = 1

        adj += torch.eye(self.num_joints)

        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0

        adj_normalized = degree_inv_sqrt.view(-1, 1) * adj * degree_inv_sqrt.view(1, -1)

        return adj_normalized

    def forward(self, x):
        batch, channels, frames, joints = x.shape

        x_gcn = x.permute(0, 2, 3, 1).contiguous().view(-1, joints, channels)
        x_gcn = self.gcn1(x_gcn, self.adj_matrix)
        x_gcn = F.relu(x_gcn)

        x_tcn = x_gcn.view(batch, frames, joints, -1).permute(0, 3, 1, 2)
        x_tcn = x_tcn.mean(dim=3)
        x_tcn = self.tcn1(x_tcn)
        x_tcn = F.relu(x_tcn)
        x_tcn = self.dropout(x_tcn)

        x_pool = x_tcn.mean(dim=2)
        out = self.fc(x_pool)

        return out

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==================== Baseline 2: Temporal CNN ====================
class TemporalCNN(nn.Module):
    """时序卷积网络"""

    def __init__(self, input_dim: int = 24, hidden_dim: int = 128,
                 num_layers: int = 3, kernel_size: int = 5):
        super(TemporalCNN, self).__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            self.conv_layers.append(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size,
                          padding=kernel_size // 2)
            )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(0.3)

        print(f"[Temporal CNN] 参数量: {sum(p.numel() for p in self.parameters())}")

    def forward(self, x):
        x = self.input_proj(x)
        x = x.transpose(1, 2)

        for conv in self.conv_layers:
            x = F.relu(conv(x))
            x = self.dropout(x)

        x = self.pool(x).squeeze(-1)
        out = self.fc(x)

        return out


# ==================== Baseline 3: LSTM Regressor ====================
class LSTMRegressor(nn.Module):
    """LSTM回归模型"""

    def __init__(self, input_dim: int = 24, hidden_dim: int = 128, num_layers: int = 2):
        super(LSTMRegressor, self).__init__()

        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, 1)

        print(f"[LSTM] 参数量: {sum(p.numel() for p in self.parameters())}")

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        out = self.fc(h_n[-1])
        return out


# ==================== 通用训练器 ====================
class BaselineTrainer:
    """通用基线模型训练器"""

    def __init__(self, model_type: str = 'tcn', input_dim: int = 24):
        self.device = torch.device('cpu')
        self.scaler = StandardScaler()
        self.model_type = model_type

        if model_type == 'tcn':
            self.model = TemporalCNN(input_dim=input_dim).to(self.device)
        elif model_type == 'lstm':
            self.model = LSTMRegressor(input_dim=input_dim).to(self.device)
        else:
            raise ValueError(f"未知模型类型: {model_type}")

        print(f"[BaselineTrainer] 初始化 {model_type.upper()} 完成")

    def prepare_sequence_data(self, features_df: pd.DataFrame, score: float,
                              seq_length: int = 30):
        """准备序列数据"""
        feature_cols = [col for col in features_df.columns
                        if col not in ['frame_id', 'timestamp', 'frame_score', 'player_category']]

        X = features_df[feature_cols].values
        n_frames = len(X)

        # 截取或填充到固定长度
        if n_frames >= seq_length:
            X = X[:seq_length]
        else:
            padding = np.zeros((seq_length - n_frames, X.shape[1]))
            X = np.vstack([X, padding])

        return X, score

    def train(self, X_train, y_train, epochs: int = 50, batch_size: int = 16, lr: float = 0.001):
        """训练模型"""
        X_train = torch.FloatTensor(X_train).to(self.device)
        y_train = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.model.train()

        for epoch in range(epochs):
            total_loss = 0

            indices = torch.randperm(len(X_train))

            for i in range(0, len(X_train), batch_size):
                batch_idx = indices[i:i + batch_size]
                batch_X = X_train[batch_idx]
                batch_y = y_train[batch_idx]

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                print(f"   Epoch [{epoch + 1}/{epochs}], Loss: {total_loss:.4f}")

    def predict(self, X_test):
        """预测"""
        X_test = torch.FloatTensor(X_test).to(self.device)
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_test).cpu().numpy().flatten()
        return predictions


# ==================== 主函数 ====================
def main():
    """测试baseline模型"""
    print("=" * 60)
    print("Baseline模型测试")
    print("=" * 60)

    if not PYTORCH_AVAILABLE:
        print("\n❌ PyTorch未安装")
        return

    # 生成模拟数据
    print("\n[数据生成] 生成模拟时序数据...")

    seq_length = 30
    n_samples = 50
    input_dim = 12  # 特征维度

    # 模拟特征和评分
    X_data = np.random.randn(n_samples, seq_length, input_dim)
    y_data = np.random.uniform(5, 9, n_samples)  # 0-10分

    print(f"   X shape: {X_data.shape}")
    print(f"   y range: [{y_data.min():.2f}, {y_data.max():.2f}]")

    # 测试Temporal CNN
    print("\n[测试1] Temporal CNN...")
    tcn_trainer = BaselineTrainer(model_type='tcn', input_dim=input_dim)
    tcn_trainer.train(X_data, y_data, epochs=30)
    tcn_pred = tcn_trainer.predict(X_data[:5])
    print(f"   预测样本: {tcn_pred}")

    # 测试LSTM
    print("\n[测试2] LSTM...")
    lstm_trainer = BaselineTrainer(model_type='lstm', input_dim=input_dim)
    lstm_trainer.train(X_data, y_data, epochs=30)
    lstm_pred = lstm_trainer.predict(X_data[:5])
    print(f"   预测样本: {lstm_pred}")

    print("\n✅ Baseline模型测试完成！")


if __name__ == "__main__":
    main()