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
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class VanillaTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=4):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=0.1, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
    
    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        return self.head(x[:, -1, :])


class PINN_GRU(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
        self.alpha = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class PINN_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
        self.alpha = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class HybridCNNTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, d_model, kernel_size=3, padding=1)
        self.bn1, self.bn2 = nn.BatchNorm1d(64), nn.BatchNorm1d(d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*2, dropout=0.1, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
    
    def forward(self, x):
        conv_out = F.gelu(self.bn1(self.conv1(x.permute(0, 2, 1)))).permute(0, 2, 1)
        conv_out = F.gelu(self.bn2(self.conv2(conv_out.permute(0, 2, 1)))).permute(0, 2, 1)
        proj_out = self.input_proj(x)
        fused = self.pos_encoder(conv_out + proj_out)
        x = self.transformer(fused)
        attn, _ = self.attention(x, x, x)
        return self.head(attn.mean(dim=1) + x[:, -1, :])


class HybridLSTMTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, d_model//2, num_layers=2, batch_first=True, dropout=0.2, bidirectional=True)
        self.pos_encoder = PositionalEncoding(d_model, max_len=50)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*2, dropout=0.1, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = self.pos_encoder(lstm_out)
        x = self.transformer(lstm_out)
        return self.head(x.mean(dim=1) + x[:, -1, :])


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_channels)
    
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class TCN(nn.Module):
    def __init__(self, input_size, num_channels=[64, 128, 128, 64], kernel_size=3):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(TCNBlock(input_size if i == 0 else num_channels[i-1], out_ch, kernel_size, dilation))
        self.network = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(num_channels[-1], 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.network(x)
        x = x.mean(dim=2)
        return self.fc(x)


class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(hidden_size*2, 64), nn.Tanh(), nn.Linear(64, 1), nn.Softmax(dim=1))
        self.fc = nn.Sequential(nn.Linear(hidden_size*2, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context)


class EncoderDecoder(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.encoder = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.decoder = nn.GRU(hidden_size*2, hidden_size, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        encoder_out, _ = self.encoder(x)
        decoder_out, _ = self.decoder(encoder_out)
        return self.fc(decoder_out[:, -1, :])


def pinn_loss(preds, targets, alpha=0.01):
    preds = preds.view(-1)
    targets = targets.view(-1)
    base_loss = F.mse_loss(preds, targets)
    if len(preds) > 2:
        monotonic = F.relu(preds[1:] - preds[:-1]).mean()
        smoothness = (preds[2:] - 2*preds[1:-1] + preds[:-2]).abs().mean()
    else:
        monotonic = torch.tensor(0.0, device=preds.device)
        smoothness = torch.tensor(0.0, device=preds.device)
    return base_loss + alpha * (monotonic + smoothness)


def train_model(model, train_loader, val_loader, epochs=60, use_pinn=False, lr=0.001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
    best_val_loss = float("inf")
    patience, counter = 10, 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            if use_pinn:
                loss = pinn_loss(preds.squeeze(), yb)
            else:
                loss = F.smooth_l1_loss(preds.squeeze(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)
        scheduler.step()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb)
                val_loss += F.smooth_l1_loss(preds.squeeze(), yb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"best_{model.__class__.__name__}.pth")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")
    
    return best_val_loss


def evaluate(model, X_test, y_test, y_scaler):
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        preds = model(X_test_t).cpu().numpy().flatten()
    preds = y_scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
    true_vals = y_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    rmse = math.sqrt(mean_squared_error(true_vals, preds))
    mae = mean_absolute_error(true_vals, preds)
    r2 = r2_score(true_vals, preds)
    return rmse, mae, r2


if __name__ == "__main__":
    from src.data_loader import load_dataset
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset
    
    MAX_RUL_CAP = 125
    
    def piecewise_rul(rul, max_rul=MAX_RUL_CAP):
        return np.minimum(rul, max_rul)
    
    def create_sequences(X, y, window_size=10):
        X_seq, y_seq = [], []
        for i in range(len(X) - window_size):
            X_seq.append(X[i:i+window_size])
            y_seq.append(y[i+window_size])
        return np.array(X_seq), np.array(y_seq)
    
    print("Loading data...")
    train_path = "data/FEMTOBearingDataSet/FEMTOBearingDataSet/Learning_set"
    val_path = "data/FEMTOBearingDataSet/FEMTOBearingDataSet/Full_Test_Set"
    test_path = "data/FEMTOBearingDataSet/FEMTOBearingDataSet/Test_set"
    
    X_train, y_train = load_dataset(train_path)
    X_val, y_val = load_dataset(val_path)
    X_test, y_test = load_dataset(test_path)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    window_size = 20
    X_train, y_train = create_sequences(X_train, y_train, window_size)
    X_val, y_val = create_sequences(X_val, y_val, window_size)
    X_test, y_test = create_sequences(X_test, y_test, window_size)
    
    y_train = piecewise_rul(y_train, MAX_RUL_CAP)
    y_val = piecewise_rul(y_val, MAX_RUL_CAP)
    y_test = piecewise_rul(y_test, MAX_RUL_CAP)
    
    y_scaler = MinMaxScaler()
    y_train = y_scaler.fit_transform(y_train.reshape(-1,1)).flatten()
    y_val = y_scaler.transform(y_val.reshape(-1,1)).flatten()
    y_test = y_scaler.transform(y_test.reshape(-1,1)).flatten()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
    
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64)
    
    input_size = X_train.shape[-1]
    
    models = {
        'PINN-GRU': (PINN_GRU(input_size), True),
        'PINN-LSTM': (PINN_LSTM(input_size), True),
        'Vanilla-Transformer': (VanillaTransformer(input_size), False),
        'Hybrid-CNN-Transformer': (HybridCNNTransformer(input_size), False),
        'Hybrid-LSTM-Transformer': (HybridLSTMTransformer(input_size), False),
        'Attention-LSTM': (AttentionLSTM(input_size), False),
        'TCN': (TCN(input_size), False),
        'Encoder-Decoder': (EncoderDecoder(input_size), False),
    }
    
    results = {}
    print("\n" + "="*70)
    print("TRAINING ALL MODELS")
    print("="*70)
    
    for name, (model, is_pinn) in models.items():
        print(f"\n--- {name} ---")
        model = model.to(device)
        train_model(model, train_loader, val_loader, epochs=60, use_pinn=is_pinn)
        model.load_state_dict(torch.load(f"best_{model.__class__.__name__}.pth"))
        rmse, mae, r2 = evaluate(model, X_test, y_test, y_scaler)
        results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
        print(f"  RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
    
    print("\n" + "="*70)
    print("FINAL RANKING (by RMSE)")
    print("="*70)
    print(f"{'Model':<25} {'RMSE':<10} {'MAE':<10} {'R2':<10}")
    print("-"*60)
    for name, m in sorted(results.items(), key=lambda x: x[1]['RMSE']):
        print(f"{name:<25} {m['RMSE']:<10.4f} {m['MAE']:<10.4f} {m['R2']:<10.4f}")
