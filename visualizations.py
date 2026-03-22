import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import math
import os

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

MAX_RUL_CAP = 125

def piecewise_rul(rul, max_rul=MAX_RUL_CAP):
    return np.minimum(rul, max_rul)

def create_sequences(X, y, window_size=20):
    X_seq, y_seq = [], []
    for i in range(len(X) - window_size):
        X_seq.append(X[i:i+window_size])
        y_seq.append(y[i+window_size])
    return np.array(X_seq), np.array(y_seq)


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


class PINN_GRU(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class PINN_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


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


def load_all_models(input_size):
    models = {
        'GRU': GRUModel(input_size),
        'LSTM': LSTMModel(input_size),
        'PINN-GRU': PINN_GRU(input_size),
        'PINN-LSTM': PINN_LSTM(input_size),
        'Vanilla-Transformer': VanillaTransformer(input_size),
        'Hybrid-CNN-Transformer': HybridCNNTransformer(input_size),
        'Hybrid-LSTM-Transformer': HybridLSTMTransformer(input_size),
        'Attention-LSTM': AttentionLSTM(input_size),
        'TCN': TCN(input_size),
        'Encoder-Decoder': EncoderDecoder(input_size),
    }
    return models


def evaluate_model(model, X_test, y_scaler, y_test_original):
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        preds_scaled = model(X_test_t).cpu().numpy().flatten()
    
    preds = y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    true_vals = y_test_original
    
    rmse = math.sqrt(mean_squared_error(true_vals, preds))
    mae = mean_absolute_error(true_vals, preds)
    r2 = r2_score(true_vals, preds)
    
    return preds, true_vals, rmse, mae, r2


def plot_model_comparison(results, save_path="results/model_comparison.png"):
    os.makedirs("results", exist_ok=True)
    
    models = list(results.keys())
    rmse_vals = [results[m]['RMSE'] for m in models]
    mae_vals = [results[m]['MAE'] for m in models]
    r2_vals = [results[m]['R2'] for m in models]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(models)))
    
    axes[0].barh(models, rmse_vals, color=colors)
    axes[0].set_xlabel('RMSE (cycles)')
    axes[0].set_title('Root Mean Square Error (Lower is Better)')
    for i, v in enumerate(rmse_vals):
        axes[0].text(v + 0.05, i, f'{v:.2f}', va='center', fontsize=10)
    
    axes[1].barh(models, mae_vals, color=colors)
    axes[1].set_xlabel('MAE (cycles)')
    axes[1].set_title('Mean Absolute Error (Lower is Better)')
    for i, v in enumerate(mae_vals):
        axes[1].text(v + 0.02, i, f'{v:.2f}', va='center', fontsize=10)
    
    axes[2].barh(models, r2_vals, color=colors)
    axes[2].set_xlabel('R² Score')
    axes[2].set_title('R² Score (Higher is Better)')
    for i, v in enumerate(r2_vals):
        axes[2].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def plot_predictions(true_vals, preds_dict, save_path="results/predictions.png"):
    os.makedirs("results", exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    axes[0, 0].scatter(true_vals, preds_dict[list(preds_dict.keys())[0]], alpha=0.5, s=15)
    axes[0, 0].plot([0, 125], [0, 125], 'r--', lw=2, label='Perfect')
    axes[0, 0].set_xlabel('Actual RUL')
    axes[0, 0].set_ylabel('Predicted RUL')
    axes[0, 0].set_title('Actual vs Predicted')
    axes[0, 0].legend()
    
    errors = list(preds_dict.values())[0] - true_vals
    axes[0, 1].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 1].axvline(0, color='red', linestyle='--', lw=2)
    axes[0, 1].set_xlabel('Error')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Error Distribution')
    
    sample_idx = np.linspace(0, len(true_vals)-1, 300, dtype=int)
    for name, preds in list(preds_dict.items())[:3]:
        axes[1, 0].plot(sample_idx, preds[sample_idx], label=name, alpha=0.7)
    axes[1, 0].plot(sample_idx, true_vals[sample_idx], 'k--', label='Actual', lw=2)
    axes[1, 0].set_xlabel('Sample')
    axes[1, 0].set_ylabel('RUL')
    axes[1, 0].set_title('Predictions Over Time')
    axes[1, 0].legend()
    
    sorted_idx = np.argsort(np.abs(errors))[::-1][:30]
    axes[1, 1].bar(range(30), np.abs(errors)[sorted_idx], color='coral')
    axes[1, 1].set_xlabel('Error Instance')
    axes[1, 1].set_ylabel('Absolute Error')
    axes[1, 1].set_title('Top 30 Largest Errors')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def plot_error_analysis(true_vals, preds_dict, save_path="results/error_analysis.png"):
    os.makedirs("results", exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    best_model = min(preds_dict.items(), key=lambda x: np.mean(np.abs(x[1] - true_vals)))[0]
    preds = preds_dict[best_model]
    errors = np.abs(preds - true_vals)
    
    rul_bins = [0, 25, 50, 75, 100, 125]
    bin_labels = ['0-25', '25-50', '50-75', '75-100', '100-125']
    bin_indices = np.digitize(true_vals, rul_bins) - 1
    
    bin_mae = []
    for i in range(5):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_mae.append(errors[mask].mean())
        else:
            bin_mae.append(0)
    
    axes[0, 0].boxplot([errors], labels=['All Errors'])
    axes[0, 0].set_ylabel('Absolute Error')
    axes[0, 0].set_title('Error Boxplot')
    
    axes[0, 1].bar(bin_labels, bin_mae, color='steelblue', alpha=0.8)
    axes[0, 1].set_xlabel('RUL Range')
    axes[0, 1].set_ylabel('Mean Absolute Error')
    axes[0, 1].set_title(f'Error by RUL Range ({best_model})')
    
    percentiles = [50, 75, 90, 95, 99]
    values = [np.percentile(errors, p) for p in percentiles]
    axes[0, 2].bar([f'{p}%' for p in percentiles], values, color='teal')
    axes[0, 2].set_ylabel('Error Threshold')
    axes[0, 2].set_title('Error Percentiles')
    
    window = 100
    moving_avg = np.convolve(errors, np.ones(window)/window, mode='valid')
    axes[1, 0].plot(moving_avg, color='green', lw=2)
    axes[1, 0].set_xlabel('Sample')
    axes[1, 0].set_ylabel('MAE')
    axes[1, 0].set_title(f'Moving Average Error (window={window})')
    
    for name, preds in list(preds_dict.items())[:3]:
        abs_errors = np.abs(preds - true_vals)
        axes[1, 1].hist(abs_errors, bins=30, alpha=0.5, label=name)
    axes[1, 1].set_xlabel('Absolute Error')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Distribution Comparison')
    axes[1, 1].legend()
    
    for name, preds in list(preds_dict.items())[:4]:
        mae_vals = [np.abs(preds - true_vals).mean()]
        axes[1, 2].bar(name, mae_vals[0], alpha=0.7)
    axes[1, 2].set_ylabel('MAE')
    axes[1, 2].set_title('MAE by Model')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def plot_comprehensive_dashboard(results, true_vals, preds_dict, save_path="results/comprehensive_dashboard.png"):
    os.makedirs("results", exist_ok=True)
    
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['RMSE'])
    names = [r[0] for r in sorted_results]
    rmse_vals = [r[1]['RMSE'] for r in sorted_results]
    mae_vals = [r[1]['MAE'] for r in sorted_results]
    r2_vals = [r[1]['R2'] for r in sorted_results]
    
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(names))
    width = 0.35
    ax1.bar(x - width/2, rmse_vals, width, label='RMSE', color='steelblue', alpha=0.8)
    ax1.bar(x + width/2, mae_vals, width, label='MAE', color='coral', alpha=0.8)
    ax1.set_ylabel('Error (cycles)')
    ax1.set_title('Model Comparison: RMSE vs MAE')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    ax2 = fig.add_subplot(gs[0, 2])
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(names)))
    ax2.barh(names, r2_vals, color=colors)
    ax2.set_xlabel('R² Score')
    ax2.set_title('R² Score by Model')
    ax2.set_xlim(0.8, 1.0)
    
    ax3 = fig.add_subplot(gs[1, :])
    sample_idx = np.linspace(0, len(true_vals)-1, 300, dtype=int)
    ax3.plot(sample_idx, true_vals[sample_idx], 'k-', label='Actual', lw=2)
    for name, preds in list(preds_dict.items())[:4]:
        ax3.plot(sample_idx, preds[sample_idx], '--', label=name, alpha=0.7)
    ax3.set_xlabel('Sample Index')
    ax3.set_ylabel('RUL (cycles)')
    ax3.set_title('RUL Predictions Comparison')
    ax3.legend(loc='upper right')
    ax3.grid(alpha=0.3)
    
    ax4 = fig.add_subplot(gs[2, 0])
    rul_bins = ['0-25', '25-50', '50-75', '75-100', '100-125']
    bin_indices = np.digitize(true_vals, [0, 25, 50, 75, 100, 125]) - 1
    best_preds = preds_dict[sorted_results[0][0]]
    best_errors = np.abs(best_preds - true_vals)
    
    bin_mae = []
    for i in range(5):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_mae.append(best_errors[mask].mean())
        else:
            bin_mae.append(0)
    
    ax4.bar(rul_bins, bin_mae, color='steelblue', alpha=0.8)
    ax4.set_xlabel('RUL Range')
    ax4.set_ylabel('Mean Absolute Error')
    ax4.set_title(f'Error by RUL ({sorted_results[0][0]})')
    
    ax5 = fig.add_subplot(gs[2, 1])
    all_errors = [np.abs(preds - true_vals) for preds in preds_dict.values()]
    bp = ax5.boxplot(all_errors, labels=list(preds_dict.keys()), patch_artist=True)
    colors = plt.cm.Set2(np.linspace(0, 1, len(preds_dict)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax5.set_ylabel('Absolute Error')
    ax5.set_title('Error Distribution')
    ax5.tick_params(axis='x', rotation=45)
    
    ax6 = fig.add_subplot(gs[2, 2])
    improvement = [(rmse_vals[0] / r - 1) * 100 for r in rmse_vals]
    colors = ['green' if i <= 0 else 'red' for i in improvement]
    ax6.barh(names, improvement, color=colors, alpha=0.7)
    ax6.set_xlabel('% RMSE Difference from Best')
    ax6.set_title('Relative Performance')
    ax6.axvline(0, color='black', linestyle='-', lw=1)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def generate_report(results, preds_dict, true_vals, save_path="results/report.txt"):
    os.makedirs("results", exist_ok=True)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['RMSE'])
    best_rmse = sorted_results[0][1]['RMSE']
    
    with open(save_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("RUL PREDICTION - FINAL REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("MODEL RANKINGS (by RMSE)\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Rank':<6} {'Model':<30} {'RMSE':<12} {'MAE':<12} {'R²':<12}\n")
        f.write("-" * 70 + "\n")
        
        for rank, (name, metrics) in enumerate(sorted_results, 1):
            imp = (best_rmse - metrics['RMSE']) / best_rmse * 100
            f.write(f"{rank:<6} {name:<30} {metrics['RMSE']:<12.4f} {metrics['MAE']:<12.4f} {metrics['R2']:<12.4f}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("BEST MODEL: " + sorted_results[0][0] + "\n")
        f.write(f"RMSE: {sorted_results[0][1]['RMSE']:.4f} cycles\n")
        f.write(f"MAE: {sorted_results[0][1]['MAE']:.4f} cycles\n")
        f.write(f"R²: {sorted_results[0][1]['R2']:.4f}\n")
        f.write("=" * 70 + "\n")
        
        f.write("\nKEY FINDINGS:\n")
        f.write("-" * 70 + "\n")
        f.write(f"1. Best performing model: {sorted_results[0][0]}\n")
        f.write(f"2. Worst performing model: {sorted_results[-1][0]}\n")
        f.write(f"3. RMSE range: {sorted_results[-1][1]['RMSE'] - sorted_results[0][1]['RMSE']:.4f} cycles\n")
        f.write(f"4. Average R² across models: {np.mean([r[1]['R2'] for r in sorted_results]):.4f}\n")
        
    print(f"Saved: {save_path}")
    with open(save_path, 'r') as f:
        print(f.read())


if __name__ == "__main__":
    from src.data_loader import load_dataset
    
    print("Loading data...")
    X_train, y_train = load_dataset("data/FEMTOBearingDataSet/FEMTOBearingDataSet/Learning_set")
    X_val, y_val = load_dataset("data/FEMTOBearingDataSet/FEMTOBearingDataSet/Full_Test_Set")
    X_test, y_test = load_dataset("data/FEMTOBearingDataSet/FEMTOBearingDataSet/Test_set")
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    X_val = scaler.transform(X_val)
    
    window_size = 20
    X_train, y_train_seq = create_sequences(X_train, y_train, window_size)
    X_val, y_val_seq = create_sequences(X_val, y_val, window_size)
    X_test, y_test_seq = create_sequences(X_test, y_test, window_size)
    
    y_train_seq = piecewise_rul(y_train_seq, MAX_RUL_CAP)
    y_test_seq = piecewise_rul(y_test_seq, MAX_RUL_CAP)
    
    y_scaler = MinMaxScaler()
    y_train_scaled = y_scaler.fit_transform(y_train_seq.reshape(-1,1)).flatten()
    y_test_scaled = y_scaler.transform(y_test_seq.reshape(-1,1)).flatten()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = X_train.shape[-1]
    
    print(f"Input size: {input_size}")
    print(f"Test samples: {len(X_test)}")
    
    models = load_all_models(input_size)
    results = {}
    preds_dict = {}
    
    print("\n" + "="*70)
    print("EVALUATING ALL MODELS")
    print("="*70)
    
    for name, model in models.items():
        try:
            model.load_state_dict(torch.load(f"best_{model.__class__.__name__}.pth"))
            model = model.to(device)
            preds, true_vals, rmse, mae, r2 = evaluate_model(model, X_test, y_scaler, y_test_seq)
            results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
            preds_dict[name] = preds
            print(f"  {name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
        except Exception as e:
            print(f"  {name}: Model not found or error - {e}")
    
    if results:
        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70)
        
        plot_model_comparison(results)
        plot_predictions(y_test_seq, preds_dict)
        plot_error_analysis(y_test_seq, preds_dict)
        plot_comprehensive_dashboard(results, y_test_seq, preds_dict)
        generate_report(results, preds_dict, y_test_seq)
        
        print("\n" + "="*70)
        print("DONE! All outputs saved to 'results/' folder")
        print("="*70)
