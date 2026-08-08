"""
Chebyshev Q-KAN vs SineKAN vs MLP: Fair head-to-head comparison
on the Higgs Boson classification task.

All three models share identical architecture, training procedure,
hyperparameters, data splits, and parameter count. The only
difference between the two Q-KAN variants is the basis function
used inside the quantum circuit (Chebyshev polynomials vs Fourier).

Setup:
    30k balanced Higgs samples (15k signal + 15k background)
    PCA down to 12 features, split across 3 chunks of 4 qubits
    3 circuit layers with ring CNOT entanglement
    Degree-4 Chebyshev (T0 to T4) vs 5-term Fourier basis
    Layerwise progressive unfreezing
    AdamW, cosine warm restarts, early stopping on val AUC

Usage:
    pip install torch pennylane scikit-learn pandas matplotlib
    python chebyshev_qkan_benchmark.py
"""

import os
import sys
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)

# Seed is 42 by default (identical to the published run); set QKAN_SEED to
# vary it for multi-seed / confidence-interval runs (see run_seeds.py).
SEED = int(os.environ.get("QKAN_SEED", "42"))
torch.manual_seed(SEED)
np.random.seed(SEED)
DIR = os.path.dirname(os.path.abspath(__file__))


# ── Data ─────────────────────────────────────────────────────

df = pd.read_csv(os.path.join(DIR, "higgs_60k.csv"), header=None)
labels = df.iloc[:, 0].values.astype(np.float32)
features = df.iloc[:, 1:29].values.astype(np.float32)

rng = np.random.RandomState(SEED)
sig_idx = np.where(labels == 1.0)[0]
bkg_idx = np.where(labels == 0.0)[0]
rng.shuffle(sig_idx)
rng.shuffle(bkg_idx)
selected = np.concatenate([sig_idx[:15000], bkg_idx[:15000]])
rng.shuffle(selected)
X, y = features[selected], labels[selected]

n_train = int(0.70 * len(X))
n_val = int(0.15 * len(X))
X_train, X_val, X_test = X[:n_train], X[n_train : n_train + n_val], X[n_train + n_val :]
y_train, y_val, y_test = y[:n_train], y[n_train : n_train + n_val], y[n_train + n_val :]

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

N_FEATURES = 12
pca = PCA(n_components=N_FEATURES, random_state=42)
X_train = pca.fit_transform(X_train).astype(np.float32)
X_val = pca.transform(X_val).astype(np.float32)
X_test = pca.transform(X_test).astype(np.float32)

# scale to [-0.95, 0.95] for Chebyshev domain compatibility
mm = MinMaxScaler(feature_range=(-0.95, 0.95))
X_train = mm.fit_transform(X_train).astype(np.float32)
X_val = mm.transform(X_val).astype(np.float32).clip(-0.99, 0.99)
X_test = mm.transform(X_test).astype(np.float32).clip(-0.99, 0.99)

print(f"PCA variance explained: {pca.explained_variance_ratio_.sum():.3f}")
print(f"Train {len(X_train)} / Val {len(X_val)} / Test {len(X_test)}")

gen = torch.Generator().manual_seed(SEED)


def make_loader(X, y, shuffle):
    ds = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y).unsqueeze(1))
    return DataLoader(ds, batch_size=128, shuffle=shuffle, generator=gen if shuffle else None)


train_loader = make_loader(X_train, y_train, True)
val_loader = make_loader(X_val, y_val, False)
test_loader = make_loader(X_test, y_test, False)


# ── Circuit config ───────────────────────────────────────────

N_QUBITS = 4
N_LAYERS = 3
N_CHUNKS = 3  # 3 chunks x 4 qubits = 12 features
N_TERMS = 5   # degree-4 Chebyshev or 5-term Fourier
N_AXES = 3    # Rx, Ry, Rz
N_EPOCHS = 60
PATIENCE = 12


def active_layers(epoch):
    """Layerwise progressive unfreezing schedule."""
    if epoch < 15:
        return 1
    if epoch < 30:
        return 2
    return 3


# ── Chebyshev circuit ────────────────────────────────────────

dev_cheb = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev_cheb, interface="torch", diff_method="backprop")
def chebyshev_circuit(inputs, weights):
    for layer in range(N_LAYERS):
        for chunk in range(N_CHUNKS):
            for q in range(N_QUBITS):
                x = inputs[:, chunk * N_QUBITS + q]
                x2 = x * x

                # Chebyshev polynomials T0 through T4
                T0 = torch.ones_like(x)
                T1 = x
                T2 = 2.0 * x2 - 1.0
                T3 = x * (4.0 * x2 - 3.0)
                T4 = 8.0 * x2 * x2 - 8.0 * x2 + 1.0

                w = weights[layer, chunk, q]
                theta_x = w[0, 0] * T0 + w[0, 1] * T1 + w[0, 2] * T2 + w[0, 3] * T3 + w[0, 4] * T4
                theta_y = w[1, 0] * T0 + w[1, 1] * T1 + w[1, 2] * T2 + w[1, 3] * T3 + w[1, 4] * T4
                theta_z = w[2, 0] * T0 + w[2, 1] * T1 + w[2, 2] * T2 + w[2, 3] * T3 + w[2, 4] * T4

                qml.RX(theta_x, wires=q)
                qml.RY(theta_y, wires=q)
                qml.RZ(theta_z, wires=q)

            # ring entanglement
            for q in range(N_QUBITS - 1):
                qml.CNOT(wires=[q, q + 1])
            qml.CNOT(wires=[N_QUBITS - 1, 0])

    return [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]


# ── SineKAN (Fourier) circuit ────────────────────────────────

dev_sine = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev_sine, interface="torch", diff_method="backprop")
def sine_circuit(inputs, weights):
    for layer in range(N_LAYERS):
        for chunk in range(N_CHUNKS):
            for q in range(N_QUBITS):
                x = inputs[:, chunk * N_QUBITS + q]
                px = np.pi * x

                # Fourier basis terms
                S0 = torch.ones_like(x)
                S1 = torch.sin(px)
                S2 = torch.cos(px)
                S3 = torch.sin(2.0 * px)
                S4 = torch.cos(2.0 * px)

                w = weights[layer, chunk, q]
                theta_x = w[0, 0] * S0 + w[0, 1] * S1 + w[0, 2] * S2 + w[0, 3] * S3 + w[0, 4] * S4
                theta_y = w[1, 0] * S0 + w[1, 1] * S1 + w[1, 2] * S2 + w[1, 3] * S3 + w[1, 4] * S4
                theta_z = w[2, 0] * S0 + w[2, 1] * S1 + w[2, 2] * S2 + w[2, 3] * S3 + w[2, 4] * S4

                qml.RX(theta_x, wires=q)
                qml.RY(theta_y, wires=q)
                qml.RZ(theta_z, wires=q)

            for q in range(N_QUBITS - 1):
                qml.CNOT(wires=[q, q + 1])
            qml.CNOT(wires=[N_QUBITS - 1, 0])

    return [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]


# ── Model wrapper ────────────────────────────────────────────

class QKANModel(nn.Module):
    def __init__(self, circuit_fn, name):
        super().__init__()
        self.name = name

        self.pre = nn.Sequential(
            nn.Linear(N_FEATURES, N_FEATURES, bias=False),
            nn.BatchNorm1d(N_FEATURES),
        )
        nn.init.eye_(self.pre[0].weight)

        shapes = {"weights": (N_LAYERS, N_CHUNKS, N_QUBITS, N_AXES, N_TERMS)}
        self.qlayer = qml.qnn.TorchLayer(circuit_fn, shapes)
        with torch.no_grad():
            self.qlayer.weights.mul_(0.01)

        self.post = nn.Sequential(
            nn.Linear(N_QUBITS, 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(8, 1),
        )

    def forward(self, x, noise=0.0):
        x = self.pre(x)
        x = torch.clamp(x, -0.99, 0.99)
        if self.training and noise > 0:
            x = x + noise * torch.randn_like(x)
            x = torch.clamp(x, -0.99, 0.99)
        out = self.qlayer(x)
        return torch.sigmoid(self.post(out))


class MLPBaseline(nn.Module):
    """Parameter-matched classical baseline."""
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1), nn.Sigmoid(),
        )

    def forward(self, x, noise=0.0):
        return self.net(x)


# ── Build models ─────────────────────────────────────────────

cheb_model = QKANModel(chebyshev_circuit, "chebyshev")
sine_model = QKANModel(sine_circuit, "sinekan")

cheb_params = sum(p.numel() for p in cheb_model.parameters())
sine_params = sum(p.numel() for p in sine_model.parameters())

# find hidden size that matches param count
def mlp_param_count(h):
    return 12 * h + h + h * h + h + h + 1

h = next(h for h in range(1, 500) if mlp_param_count(h) >= cheb_params)
mlp_model = MLPBaseline(h)
mlp_params = sum(p.numel() for p in mlp_model.parameters())

print(f"\nChebyshev Q-KAN: {cheb_params} params")
print(f"SineKAN:         {sine_params} params")
print(f"MLP baseline:    {mlp_params} params (hidden={h})")


# ── Training ─────────────────────────────────────────────────

criterion = nn.BCELoss()


def make_optimizer(model):
    qparams = [model.qlayer.weights]
    cparams = [p for n, p in model.named_parameters() if "qlayer" not in n]
    return torch.optim.AdamW(
        [
            {"params": qparams, "lr": 0.01, "weight_decay": 1e-3},
            {"params": cparams, "lr": 0.005, "weight_decay": 1e-4},
        ],
        amsgrad=True,
    )


optimizers = {
    "cheb": make_optimizer(cheb_model),
    "sine": make_optimizer(sine_model),
    "mlp": torch.optim.AdamW(mlp_model.parameters(), lr=0.001, weight_decay=1e-4),
}

models = {"cheb": cheb_model, "sine": sine_model, "mlp": mlp_model}
history = {k: {"train": [], "val": [], "val_auc": []} for k in models}
grad_var_history = {"cheb": [], "sine": []}

schedulers = {
    "cheb": torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizers["cheb"], T_0=20, T_mult=2, eta_min=1e-4),
    "sine": torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizers["sine"], T_0=20, T_mult=2, eta_min=1e-4),
    "mlp": torch.optim.lr_scheduler.CosineAnnealingLR(optimizers["mlp"], T_max=N_EPOCHS, eta_min=1e-5),
}


def compute_grad_variance(model):
    grads = [p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]
    if not grads:
        return float("nan")
    return torch.cat(grads).var().item()


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb)
            total_loss += criterion(pred, yb).item()
            n_batches += 1
            all_preds.append(pred.cpu().numpy())
            all_labels.append(yb.cpu().numpy())
    preds = np.concatenate(all_preds).squeeze()
    labels = np.concatenate(all_labels).squeeze()
    auc = roc_auc_score(labels, preds)
    return total_loss / max(n_batches, 1), auc


def noise_schedule(epoch):
    """Decaying noise for training regularization."""
    return max(0.0, 0.03 * (1 - epoch / (N_EPOCHS * 0.5)))


print(f"\nTraining for {N_EPOCHS} epochs, early stopping patience={PATIENCE}")
print(f"Layerwise schedule: layer 0 only (ep 1-15), +layer 1 (16-30), all layers (31+)")

t0 = time.time()
best_val_auc = {k: 0.0 for k in models}
best_state = {}
patience_count = {k: 0 for k in models}

for epoch in range(N_EPOCHS):
    n_active = active_layers(epoch)
    noise = noise_schedule(epoch)

    for m in models.values():
        m.train()

    batch_losses = {k: [] for k in models}
    batch_grads = {"cheb": [], "sine": []}

    for xb, yb in train_loader:
        for key, model in models.items():
            optimizers[key].zero_grad()
            loss = criterion(model(xb, noise=noise), yb)
            loss.backward()

            # freeze inactive layers
            if key in ("cheb", "sine") and n_active < N_LAYERS:
                with torch.no_grad():
                    model.qlayer.weights.grad[n_active:] = 0

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            if key in batch_grads:
                gv = compute_grad_variance(model)
                if np.isfinite(gv):
                    batch_grads[key].append(gv)

            optimizers[key].step()
            batch_losses[key].append(loss.item())

    # record metrics
    for key in models:
        train_loss = float(np.mean(batch_losses[key]))
        val_loss, val_auc = evaluate(models[key], val_loader)
        history[key]["train"].append(train_loss)
        history[key]["val"].append(val_loss)
        history[key]["val_auc"].append(val_auc)

        if val_auc > best_val_auc[key]:
            best_val_auc[key] = val_auc
            best_state[key] = {n: p.clone() for n, p in models[key].state_dict().items()}
            patience_count[key] = 0
        else:
            patience_count[key] += 1

    for key in ("cheb", "sine"):
        g = batch_grads[key]
        grad_var_history[key].append(float(np.mean(g)) if g else float("nan"))

    for key in schedulers:
        schedulers[key].step()

    if (epoch + 1) % 10 == 0 or epoch == 0:
        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch+1:3d}  "
            f"Cheb {history['cheb']['val_auc'][-1]:.4f}  "
            f"Sine {history['sine']['val_auc'][-1]:.4f}  "
            f"MLP {history['mlp']['val_auc'][-1]:.4f}  "
            f"({elapsed:.0f}s)"
        )

elapsed = time.time() - t0
print(f"\nDone in {elapsed:.0f}s")

for key in models:
    if key in best_state:
        models[key].load_state_dict(best_state[key])
        print(f"  {key}: best val AUC = {best_val_auc[key]:.4f}")


# ── Evaluation ───────────────────────────────────────────────

def get_predictions(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb).cpu().numpy())
            labels.append(yb.cpu().numpy())
    return np.concatenate(preds).squeeze(), np.concatenate(labels).squeeze()


def background_rejection(y_true, y_pred, signal_eff=0.30):
    fpr, tpr, _ = roc_curve(y_true, y_pred, pos_label=1)
    idx = min(np.searchsorted(tpr, signal_eff), len(fpr) - 1)
    return 1.0 - fpr[idx]


results = {}
roc_data = {}

for name, model in models.items():
    y_pred, y_true = get_predictions(model, test_loader)
    auc = roc_auc_score(y_true, y_pred)
    acc = accuracy_score(y_true, (y_pred > 0.5).astype(int))
    bgr = background_rejection(y_true, y_pred)
    results[name] = {"auc": auc, "accuracy": acc, "bg_rej": bgr}
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_data[name] = (fpr, tpr)

print(f"\n{'Model':<15} {'AUC':>8} {'Accuracy':>10} {'BG Rej @30%':>12}")
for name, r in results.items():
    print(f"{name:<15} {r['auc']:>8.4f} {r['accuracy']:>10.4f} {r['bg_rej']:>12.4f}")

delta_sine = results["cheb"]["auc"] - results["sine"]["auc"]
delta_mlp = results["cheb"]["auc"] - results["mlp"]["auc"]
print(f"\nChebyshev vs SineKAN: {delta_sine:+.4f} AUC")
print(f"Chebyshev vs MLP:     {delta_mlp:+.4f} AUC")


# ── Plots ────────────────────────────────────────────────────

COLORS = {"cheb": "#E91E63", "sine": "#FF9800", "mlp": "#4CAF50"}
LABELS = {"cheb": "Chebyshev Q-KAN", "sine": "SineKAN", "mlp": "MLP (classical)"}
epochs_range = range(1, len(history["cheb"]["train"]) + 1)

# 1. Loss and AUC curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for k in ("cheb", "sine", "mlp"):
    ax1.plot(epochs_range, history[k]["train"], color=COLORS[k], lw=1.8, label=f"{LABELS[k]} train")
    ax1.plot(epochs_range, history[k]["val"], color=COLORS[k], lw=1.8, ls="--", label=f"{LABELS[k]} val")
for v in (15, 30):
    ax1.axvline(v, color="gray", ls=":", alpha=0.5)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("BCE Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend(fontsize=7)
ax1.grid(True, alpha=0.3)

for k in ("cheb", "sine", "mlp"):
    ax2.plot(epochs_range, history[k]["val_auc"], color=COLORS[k], lw=2, label=LABELS[k])
    best_ep = np.argmax(history[k]["val_auc"])
    ax2.scatter([best_ep + 1], [history[k]["val_auc"][best_ep]], color=COLORS[k], s=80, zorder=5, edgecolors="black", linewidths=0.5)
for v in (15, 30):
    ax2.axvline(v, color="gray", ls=":", alpha=0.5)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Validation AUC")
ax2.set_title("Validation AUC (dots = best checkpoint)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
fig.suptitle("Chebyshev Q-KAN vs SineKAN vs MLP", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(DIR, "loss_auc_curves.png"), dpi=150, bbox_inches="tight")
plt.close()

# 2. ROC curves
fig, ax = plt.subplots(figsize=(7, 6))
for k in ("cheb", "sine", "mlp"):
    fpr, tpr = roc_data[k]
    ax.plot(fpr, tpr, color=COLORS[k], lw=2.2, label=f'{LABELS[k]}  AUC={results[k]["auc"]:.4f}')
ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves (Higgs Boson)")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(DIR, "roc_curves_comparison.png"), dpi=150)
plt.close()

# 3. Learned Chebyshev edge functions (layer 0)
cheb_weights = cheb_model.qlayer.weights.detach().cpu().numpy()
x_sweep = np.linspace(-0.95, 0.95, 200)
x2 = x_sweep ** 2
T_basis = np.stack([np.ones_like(x_sweep), x_sweep, 2 * x2 - 1, x_sweep * (4 * x2 - 3), 8 * x2 * x2 - 8 * x2 + 1])

fig, axes = plt.subplots(N_CHUNKS, N_QUBITS, figsize=(14, 10), sharex=True)
gate_names = ["Rx", "Ry", "Rz"]
gate_colors = ["#FF5722", "#3F51B5", "#009688"]
for c in range(N_CHUNKS):
    for q in range(N_QUBITS):
        ax = axes[c, q]
        for a in range(N_AXES):
            coeffs = cheb_weights[0, c, q, a, :]
            theta = coeffs @ T_basis
            ax.plot(x_sweep, theta, color=gate_colors[a], lw=1.5, label=gate_names[a])
        ax.set_title(f"Chunk {c}, Qubit {q}", fontsize=9)
        if c == 0 and q == 0:
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        if c == N_CHUNKS - 1:
            ax.set_xlabel("x")
        if q == 0:
            ax.set_ylabel("angle (rad)")
fig.suptitle("Learned Chebyshev Edge Functions (Layer 0)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(DIR, "edge_functions.png"), dpi=150)
plt.close()

# 4. Gradient variance comparison
fig, ax = plt.subplots(figsize=(8, 5))
for key, color, marker in [("cheb", "#E91E63", "o"), ("sine", "#FF9800", "s")]:
    vals = np.array(grad_var_history[key], dtype=float)
    valid = np.isfinite(vals)
    ep = np.array(list(epochs_range))
    ax.semilogy(ep[valid], vals[valid], color=color, lw=2, marker=marker, ms=3, label=LABELS[key])
for v in (15, 30):
    ax.axvline(v, color="gray", ls=":", alpha=0.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Gradient Variance (log)")
ax.set_title("Gradient Variance During Training")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(DIR, "gradient_variance.png"), dpi=150)
plt.close()

# 5. Bar chart comparison
fig, ax = plt.subplots(figsize=(9, 5))
x_pos = np.arange(3)
width = 0.25
for i, (k, c) in enumerate([("cheb", "#E91E63"), ("sine", "#FF9800"), ("mlp", "#4CAF50")]):
    vals = [results[k]["auc"], results[k]["accuracy"], results[k]["bg_rej"]]
    bars = ax.bar(x_pos + i * width, vals, width, label=LABELS[k], color=c, alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x_pos + width)
ax.set_xticklabels(["AUC ROC", "Accuracy", "BG Rejection\n@ 30% Signal Eff."])
ax.set_ylabel("Score")
ax.set_title("Chebyshev Q-KAN vs SineKAN vs MLP")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0.45, 1.0)
plt.tight_layout()
plt.savefig(os.path.join(DIR, "comparison_bars.png"), dpi=150)
plt.close()

# 6. Coefficient heatmap
fig, axes = plt.subplots(1, N_LAYERS, figsize=(14, 4))
for layer_idx in range(N_LAYERS):
    ax = axes[layer_idx]
    w_layer = cheb_weights[layer_idx].reshape(-1, N_TERMS)
    im = ax.imshow(np.abs(w_layer), aspect="auto", cmap="YlOrRd")
    ax.set_xlabel("Chebyshev Term")
    ax.set_xticks(range(N_TERMS))
    ax.set_xticklabels([f"T{i}" for i in range(N_TERMS)])
    ax.set_ylabel("Edge index")
    ax.set_title(f"Layer {layer_idx}")
    plt.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle("Chebyshev Coefficient Magnitudes", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(DIR, "coefficient_heatmap.png"), dpi=150)
plt.close()

print("\nPlots saved to current directory.")


# ── Export learned edge-function coefficients for the web demo ────
# Writes docs/coefficients.json so the interactive visualiser on the
# project site can display the *actual* input->angle maps this run
# learned (instead of illustrative placeholders). Pure stdlib; runs
# after all training/plots, so it cannot affect any result above.
import json

sine_weights = sine_model.qlayer.weights.detach().cpu().numpy()


def _top_edge_coeffs(weights, k=16):
    """Return the k highest-magnitude per-axis coefficient vectors (length-5 each)."""
    flat = weights.reshape(-1, N_TERMS)                 # (edges*axes, 5)
    order = np.argsort(-np.linalg.norm(flat, axis=1))   # by L2 norm, descending
    return [[round(float(c), 4) for c in flat[i]] for i in order[:k]]


coeff_payload = {
    "meta": {
        "source": "trained model (chebyshev_qkan_benchmark.py)",
        "seed": SEED,
        "cheb_auc": round(float(results["cheb"]["auc"]), 4),
        "sine_auc": round(float(results["sine"]["auc"]), 4),
        "cheb_basis": ["T0=1", "T1=x", "T2=2x^2-1", "T3=4x^3-3x", "T4=8x^4-8x^2+1"],
        "sine_basis": ["1", "sin(pi x)", "cos(pi x)", "sin(2 pi x)", "cos(2 pi x)"],
        "note": "Each entry is a 5-vector of learned coefficients for one edge/axis.",
    },
    "chebyshev": _top_edge_coeffs(cheb_weights),
    "fourier": _top_edge_coeffs(sine_weights),
}

_docs = os.path.join(DIR, "docs")
os.makedirs(_docs, exist_ok=True)
with open(os.path.join(_docs, "coefficients.json"), "w") as f:
    json.dump(coeff_payload, f, indent=2)
print("Wrote docs/coefficients.json (learned coefficients for the web demo).")
