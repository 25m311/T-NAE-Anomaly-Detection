import torch
import torch.nn as nn
from model import TNAE
from data_utils import get_mock_batch

def main():
    print("=== T-NAE ネットワーク異常検知システムを実行中 ===")
    
    # 特徴量の次元数
    feature_dim = 41 
    
    # モデルの初期化
    model = TNAE(input_dim=feature_dim)
    
    # 損失関数として平均二乗誤差 (MSE) を使用
    # 再構成誤差が大きいほど異常である可能性が高いと判断する
    criterion = nn.MSELoss()

    # テスト用データの取得
    normal_batch, anomaly_sample = get_mock_batch()

    # 推論モード（評価モード）に設定
    model.eval()
    with torch.no_grad():
        # 正常データの再構成
        output_n = model(normal_batch)
        loss_n = criterion(output_n, normal_batch)
        
        # 異常データの再構成
        output_a = model(anomaly_sample)
        loss_a = criterion(output_a, anomaly_sample)

    print(f"正常データの再構成誤差: {loss_n.item():.6f}")
    print(f"異常データの再構成誤差: {loss_a.item():.6f}")

    # 異常判定のしきい値を設定（簡易的な0.5を基準とする）
    threshold = 0.5
    status = "異常判定 (ANOMALY)" if loss_a.item() > threshold else "正常 (NORMAL)"
    
    print("-" * 50)
    print(f"検知結果: [{status}]")
    print("-" * 50)

if __name__ == "__main__":
    main()