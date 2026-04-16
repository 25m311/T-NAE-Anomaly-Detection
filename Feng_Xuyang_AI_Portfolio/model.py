import torch
import torch.nn as nn

class TNAE(nn.Module):
    """
    Transformerを活用したネットワーク異常検知モデル (T-NAE)
    """
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super(TNAE, self).__init__()
        
        # 特徴量埋め込み層：入力データを高次元空間へ投影
        self.embedding = nn.Linear(input_dim, d_model)
        
        # Transformerエンコーダー層の設定
        # batch_first=True により、データの形状を (batch, seq, feature) として扱う
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # デコーダー層：高次元の特徴から元の入力を再構成
        self.decoder = nn.Linear(d_model, input_dim)

    def forward(self, x):
        # Transformerの入力形式に合わせるため、シーケンス次元を追加 [batch, 1, input_dim]
        x = x.unsqueeze(1)
        
        # 埋め込み層の適用
        emb = self.embedding(x)
        
        # Transformerエンコーダーを通過
        out = self.transformer_encoder(emb)
        
        # データの再構成
        reconstructed = self.decoder(out)
        
        # 元の形状に戻して出力 [batch, input_dim]
        return reconstructed.squeeze(1)