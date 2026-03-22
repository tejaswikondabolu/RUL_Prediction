from src.data_loader import load_dataset
from src.feature_extraction import extract_all_features
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import math

MAX_RUL_CAP = 125

def piecewise_rul(rul, max_rul=MAX_RUL_CAP):
    return np.minimum(rul, max_rul)

# =============================
# 1. Load Dataset
# =============================

train_path = "data/FEMTOBearingDataSet/FEMTOBearingDataSet/Learning_set"
val_path = "data/FEMTOBearingDataSet/FEMTOBearingDataSet/Full_Test_Set"
test_path = "data/FEMTOBearingDataSet/FEMTOBearingDataSet/Test_set"

print("Loading Training Data...")
X_train, y_train = load_dataset(train_path)

print("Loading Validation Data...")
X_val, y_val = load_dataset(val_path)

print("Loading Test Data...")
X_test, y_test = load_dataset(test_path)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

print("\nLoading Wavelet Features...")
X_train_w, y_train_w = load_dataset(train_path, use_wavelet=True)
X_val_w, y_val_w = load_dataset(val_path, use_wavelet=True)
X_test_w, y_test_w = load_dataset(test_path, use_wavelet=True)

print(f"Wavelet Train: {X_train_w.shape}, Val: {X_val_w.shape}, Test: {X_test_w.shape}")

# =============================
# 2. Normalize Input Features
# =============================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# =============================
# 3. Create Sequences
# =============================

def create_sequences(X, y, window_size=10):
    X_seq, y_seq = [], []
    for i in range(len(X) - window_size):
        X_seq.append(X[i:i+window_size])
        y_seq.append(y[i+window_size])
    return np.array(X_seq), np.array(y_seq)

window_size = 20

X_train, y_train = create_sequences(X_train, y_train, window_size)
X_val, y_val = create_sequences(X_val, y_val, window_size)
X_test, y_test = create_sequences(X_test, y_test, window_size)

print(f"Sequence shapes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# =============================
# 3.1 Apply Piecewise RUL and Normalize
# =============================

y_train = piecewise_rul(y_train, MAX_RUL_CAP)
y_val = piecewise_rul(y_val, MAX_RUL_CAP)
y_test = piecewise_rul(y_test, MAX_RUL_CAP)

y_scaler = MinMaxScaler()
y_train = y_scaler.fit_transform(y_train.reshape(-1,1)).flatten()
y_val = y_scaler.transform(y_val.reshape(-1,1)).flatten()
y_test = y_scaler.transform(y_test.reshape(-1,1)).flatten()

# Wavelet data preprocessing
scaler_w = StandardScaler()
X_train_w = scaler_w.fit_transform(X_train_w)
X_val_w = scaler_w.transform(X_val_w)
X_test_w = scaler_w.transform(X_test_w)

y_train_w = piecewise_rul(y_train_w, MAX_RUL_CAP)
y_val_w = piecewise_rul(y_val_w, MAX_RUL_CAP)
y_test_w = piecewise_rul(y_test_w, MAX_RUL_CAP)

X_train_w, y_train_w = create_sequences(X_train_w, y_train_w, window_size)
X_val_w, y_val_w = create_sequences(X_val_w, y_val_w, window_size)
X_test_w, y_test_w = create_sequences(X_test_w, y_test_w, window_size)

y_train_w = y_scaler.transform(y_train_w.reshape(-1,1)).flatten()
y_val_w = y_scaler.transform(y_val_w.reshape(-1,1)).flatten()
y_test_w = y_scaler.transform(y_test_w.reshape(-1,1)).flatten()

# =============================
# 4. Models
# =============================

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class CNN1DModel(nn.Module):
    def __init__(self, input_size, hidden_channels=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_size, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels*2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels*2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(nn.Linear(hidden_channels*2, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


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
    def __init__(self, input_size, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, d_model, kernel_size=3, padding=1)
        self.conv_bn1 = nn.BatchNorm1d(64)
        self.conv_bn2 = nn.BatchNorm1d(d_model)
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*2,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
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
        
        attn_out, _ = self.attention(transformer_out, transformer_out, transformer_out)
        attn_out = attn_out + transformer_out
        
        global_feat = attn_out.mean(dim=1)
        token_feat = attn_out[:, -1, :]
        combined = global_feat + token_feat
        
        return self.head(combined)


class WaveletGRU(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2, bidirectional=True)
        self.attention = nn.Linear(hidden_size*2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size*2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        out, _ = self.gru(x)
        attn_weights = F.softmax(self.attention(out), dim=1)
        context = torch.sum(attn_weights * out, dim=1)
        return self.fc(context)


def monotonic_loss(preds, targets, alpha=0.1):
    if preds.size(0) < 2:
        return F.smooth_l1_loss(preds, targets)
    diff = preds[1:] - preds[:-1]
    monotonic_penalty = F.relu(diff).mean()
    smoothness_penalty = (diff[1:] - diff[:-1]).abs().mean()
    base_loss = F.smooth_l1_loss(preds, targets)
    return base_loss + alpha * (monotonic_penalty + 0.5 * smoothness_penalty)


def train_model(model, train_loader, val_loader, epochs=50, use_monotonic=False, lr=0.001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    best_val_loss = float("inf")
    patience, counter = 7, 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            if use_monotonic:
                loss = monotonic_loss(preds.squeeze(), yb)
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


# =============================
# 5. Train & Compare
# =============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)

X_train_w_t = torch.tensor(X_train_w, dtype=torch.float32).to(device)
y_train_w_t = torch.tensor(y_train_w, dtype=torch.float32).to(device)
X_val_w_t = torch.tensor(X_val_w, dtype=torch.float32).to(device)
y_val_w_t = torch.tensor(y_val_w, dtype=torch.float32).to(device)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64)

train_loader_w = DataLoader(TensorDataset(X_train_w_t, y_train_w_t), batch_size=64, shuffle=True)
val_loader_w = DataLoader(TensorDataset(X_val_w_t, y_val_w_t), batch_size=64)

input_size = X_train.shape[-1]
input_size_w = X_train_w.shape[-1]

results = {}

models = {
    'GRU': (GRUModel(input_size), train_loader, val_loader),
    'LSTM': (LSTMModel(input_size), train_loader, val_loader),
    'CNN1D': (CNN1DModel(input_size), train_loader, val_loader),
    'CNN-Transformer': (CNNTransformer(input_size), train_loader, val_loader),
    'Wavelet-GRU': (WaveletGRU(input_size_w), train_loader_w, val_loader_w)
}

print("\n" + "="*60)
print("TRAINING & EVALUATION")
print("="*60)

for name, (model, tr_loader, v_loader) in models.items():
    print(f"\n--- Training {name} ---")
    model = model.to(device)
    train_model(model, tr_loader, v_loader, epochs=50, use_monotonic=(name=='CNN-Transformer'))
    model.load_state_dict(torch.load(f"best_{model.__class__.__name__}.pth"))
    
    if name == 'Wavelet-GRU':
        rmse, mae, r2 = evaluate(model, X_test_w, y_test_w, y_scaler)
    else:
        rmse, mae, r2 = evaluate(model, X_test, y_test, y_scaler)
    results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
    print(f"  {name} -> RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

print("\n" + "="*60)
print("FINAL COMPARISON")
print("="*60)
print(f"{'Model':<20} {'RMSE':<10} {'MAE':<10} {'R2':<10}")
print("-"*50)
for name, metrics in sorted(results.items(), key=lambda x: x[1]['RMSE']):
    print(f"{name:<20} {metrics['RMSE']:<10.4f} {metrics['MAE']:<10.4f} {metrics['R2']:<10.4f}")
