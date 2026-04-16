import torch
import numpy as np

def get_mock_batch(batch_size=16, feature_dim=41):
    """
    NSL-KDDデータセットを模したテスト用データの生成
    """
    # 正常データの生成（平均0付近のノイズ）
    normal_data = torch.randn(batch_size, feature_dim) * 0.1
    
    # 異常データの生成
    anomaly_data = torch.randn(1, feature_dim) + 2.0
    
    return normal_data, anomaly_data