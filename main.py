from src.data_loader import load_dataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error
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
    X_seq = []
    y_seq = []
    for i in range(len(X) - window_size):
        X_seq.append(X[i:i+window_size])
        y_seq.append(y[i+window_size])
    return np.array(X_seq), np.array(y_seq)

window_size = 20

X_train, y_train = create_sequences(X_train, y_train, window_size)
X_val, y_val = create_sequences(X_val, y_val, window_size)
X_test, y_test = create_sequences(X_test, y_test, window_size)

print("Train Seq:", X_train.shape)

# =============================
# 3.1 Apply Piecewise RUL and Normalize
# =============================

y_train = piecewise_rul(y_train, MAX_RUL_CAP)
y_val = piecewise_rul(y_val, MAX_RUL_CAP)
y_test = piecewise_rul(y_test, MAX_RUL_CAP)

y_scaler = MinMaxScaler()

y_train = y_scaler.fit_transform(y_train.reshape(-1,1))
y_val = y_scaler.transform(y_val.reshape(-1,1))
y_test = y_scaler.transform(y_test.reshape(-1,1))

# =============================
# 4. Convert to PyTorch
# =============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.float32).to(device)

X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val = torch.tensor(y_val, dtype=torch.float32).to(device)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=64)

# =============================
# 5. Define Improved GRU Model
# =============================

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=256, num_layers=2):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.relu(self.fc1(out))
        return self.fc2(out)

model = GRUModel(input_size=31).to(device)

criterion = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=3
)
# =============================
# 6. Train with Early Stopping
# =============================

epochs = 50
best_val_loss = float("inf")
patience = 5
counter = 0

for epoch in range(epochs):
    model.train()
    train_loss = 0

    for xb, yb in train_loader:
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)

    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            preds = model(xb)
            loss = criterion(preds, yb)
            val_loss += loss.item() * xb.size(0)
            scheduler.step(val_loss)

    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    # Early Stopping Logic
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping triggered.")
            break

# Load Best Model
model.load_state_dict(torch.load("best_model.pth"))

# =============================
# 7. Evaluate on Test
# =============================

model.eval()

with torch.no_grad():
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    preds = model(X_test_tensor).cpu().numpy()

# Inverse scaling
preds = y_scaler.inverse_transform(preds)
true_values = y_scaler.inverse_transform(y_test)

rmse_normalized = math.sqrt(mean_squared_error(true_values, preds))
rmse_actual = rmse_normalized * MAX_RUL_CAP

print(f"Test RMSE (normalized): {rmse_normalized:.6f}")
print(f"Test RMSE (actual RUL cycles): {rmse_actual:.2f}")