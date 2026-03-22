import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class CNNTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        
        self.input_proj = nn.Linear(input_size, d_model)
        
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, d_model, kernel_size=3, padding=1)
        self.conv_bn1 = nn.BatchNorm1d(64)
        self.conv_bn2 = nn.BatchNorm1d(d_model)
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.attention = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
        self.pooling = nn.Sequential(
            nn.Linear(3, 1),
        )
        
    def forward(self, x):
        conv_out = x.permute(0, 2, 1)
        conv_out = F.gelu(self.conv_bn1(self.conv1(conv_out)))
        conv_out = F.gelu(self.conv_bn2(self.conv2(conv_out)))
        conv_out = conv_out.permute(0, 2, 1)
        
        proj_out = self.input_proj(x)
        
        fused = conv_out + proj_out
        
        fused = self.pos_encoder(fused)
        
        transformer_out = self.transformer(fused)
        
        attn_out, attn_weights = self.attention(transformer_out, transformer_out, transformer_out)
        attn_out = attn_out + transformer_out
        
        global_feat = attn_out.mean(dim=1)
        
        token_feat = attn_out[:, -1, :]
        
        combined = global_feat + token_feat
        
        out = self.head(combined)
        
        return out, attn_weights


class CNNTransformerModel(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=3):
        super().__init__()
        self.cnn_transformer = CNNTransformer(input_size, d_model, nhead, num_layers)
        
    def forward(self, x):
        return self.cnn_transformer(x)[0]


def monotonic_loss(preds, y, alpha=0.1):
    if preds.size(1) < 2:
        return torch.tensor(0.0, device=preds.device)
    diff = preds[:, 1:] - preds[:, :-1]
    monotonic_penalty = F.relu(diff).mean()
    smoothness_penalty = (diff[:, 1:] - diff[:, :-1]).abs().mean()
    base_loss = F.smooth_l1_loss(preds, y)
    return base_loss + alpha * (monotonic_penalty + 0.5 * smoothness_penalty)
