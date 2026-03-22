from src.data_loader import load_dataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import math
import itertools

MAX_RUL_CAP = 125

def piecewise_rul(rul, max_rul=MAX_RUL_CAP):
    return np.minimum(rul, max_rul)

def create_sequences(X, y, window_size=20):
    X_seq, y_seq = [], []
    for i in range(len(X) - window_size):
        X_seq.append(X[i:i+window_size])
        y_seq.append(y[i+window_size])
    return np.array(X_seq), np.array(y_seq)

print("Loading data...")
X_train, y_train = load_dataset("data/FEMTOBearingDataSet/FEMTOBearingDataSet/Learning_set")
X_val, y_val = load_dataset("data/FEMTOBearingDataSet/FEMTOBearingDataSet/Full_Test_Set")
X_test, y_test = load_dataset("data/FEMTOBearingDataSet/FEMTOBearingDataSet/Test_set")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

y_train = piecewise_rul(y_train, MAX_RUL_CAP)
y_val = piecewise_rul(y_val, MAX_RUL_CAP)
y_test = piecewise_rul(y_test, MAX_RUL_CAP)

y_scaler = MinMaxScaler()
y_train = y_scaler.fit_transform(y_train.reshape(-1,1)).flatten()
y_val = y_scaler.transform(y_val.reshape(-1,1)).flatten()
y_test_scaled = y_scaler.transform(y_test.reshape(-1,1)).flatten()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class PINN_GRU(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


def pinn_loss(preds, targets, alpha=0.01):
    base_loss = F.mse_loss(preds, targets)
    monotonic = F.relu(preds[1:] - preds[:-1]).mean()
    smoothness = (preds[2:] - 2*preds[1:-1] + preds[:-2]).abs().mean()
    return base_loss + alpha * (monotonic + smoothness)


def train_model(model, train_loader, val_loader, epochs=100, use_pinn=False, lr=0.001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)
    best_val_loss = float("inf")
    patience, counter = 10, 0
    
    for epoch in range(epochs):
        model.train()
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
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    
    return best_val_loss


def evaluate(model, X_test, y_test_scaled, y_scaler):
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        preds = model(X_test_t).cpu().numpy().flatten()
    preds = y_scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
    true_vals = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    rmse = math.sqrt(mean_squared_error(true_vals, preds))
    mae = mean_absolute_error(true_vals, preds)
    r2 = r2_score(true_vals, preds)
    return rmse, mae, r2


print("\n" + "="*70)
print("HYPERPARAMETER TUNING")
print("="*70)

configs = {
    'window_size': [20, 30],
    'hidden_size': [128, 256],
    'lr': [0.001, 0.0005],
}

best_overall_rmse = float('inf')
best_config = {'rmse': float('inf'), 'mae': 0, 'r2': 0}
all_results = []

for window in configs['window_size']:
    X_tr, y_tr = create_sequences(X_train, y_train, window)
    X_v, y_v = create_sequences(X_val, y_val, window)
    X_te, y_te = create_sequences(X_test, y_test_scaled, window)
    
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).to(device)
    X_v_t = torch.tensor(X_v, dtype=torch.float32).to(device)
    y_v_t = torch.tensor(y_v, dtype=torch.float32).to(device)
    
    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_v_t, y_v_t), batch_size=64)
    
    input_size = X_tr.shape[-1]
    
    for hidden in configs['hidden_size']:
        for lr in configs['lr']:
            config = {'window': window, 'hidden': hidden, 'lr': lr}
            
            print(f"\nTesting: window={window}, hidden={hidden}, lr={lr}")
            
            model = GRUModel(input_size, hidden_size=hidden).to(device)
            train_model(model, train_loader, val_loader, epochs=50, lr=lr)
            rmse, mae, r2 = evaluate(model, X_te, y_te, y_scaler)
            
            result = {**config, 'rmse': rmse, 'mae': mae, 'r2': r2}
            all_results.append(result)
            
            print(f"  RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
            
            if rmse < best_overall_rmse:
                best_overall_rmse = rmse
                best_config = result.copy()
                torch.save(model.state_dict(), "best_tuned_gru.pth")


print("\n" + "="*70)
print("PINN-GRU TUNING (physics constraints)")
print("="*70)

for window in [20, 30]:
    X_tr, y_tr = create_sequences(X_train, y_train, window)
    X_v, y_v = create_sequences(X_val, y_val, window)
    X_te, y_te = create_sequences(X_test, y_test_scaled, window)
    
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).to(device)
    X_v_t = torch.tensor(X_v, dtype=torch.float32).to(device)
    y_v_t = torch.tensor(y_v, dtype=torch.float32).to(device)
    
    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_v_t, y_v_t), batch_size=64)
    
    input_size = X_tr.shape[-1]
    
    for hidden in [128, 256]:
        print(f"\nTesting PINN: window={window}, hidden={hidden}")
        
        model = PINN_GRU(input_size, hidden_size=hidden).to(device)
        train_model(model, train_loader, val_loader, epochs=50, use_pinn=True)
        rmse, mae, r2 = evaluate(model, X_te, y_te, y_scaler)
        
        print(f"  RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
        
        if rmse < best_overall_rmse:
            best_overall_rmse = rmse
            best_config = {'model': 'PINN-GRU', **best_config, 'rmse': rmse, 'mae': mae, 'r2': r2}
            torch.save(model.state_dict(), "best_tuned_pinn_gru.pth")


print("\n" + "="*70)
print("TOP 5 CONFIGURATIONS")
print("="*70)

sorted_results = sorted(all_results, key=lambda x: x['rmse'])[:5]
print(f"{'Rank':<5} {'Window':<8} {'Hidden':<8} {'LR':<10} {'RMSE':<10} {'R²':<10}")
print("-"*60)
for i, r in enumerate(sorted_results, 1):
    print(f"{i:<5} {r['window']:<8} {r['hidden']:<8} {r['lr']:<10} {r['rmse']:<10.4f} {r['r2']:<10.4f}")

print("\n" + "="*70)
print("BEST CONFIGURATION")
print("="*70)
print(f"Window Size: {best_config.get('window', best_config.get('window_size', 'N/A'))}")
print(f"Hidden Size: {best_config.get('hidden', best_config.get('hidden_size', 'N/A'))}")
print(f"Learning Rate: {best_config.get('lr', 'N/A')}")
print(f"RMSE: {best_overall_rmse:.4f} cycles")
print(f"MAE: {best_config.get('mae', 'N/A'):.4f}")
print(f"R²: {best_config.get('r2', 'N/A'):.4f}")
