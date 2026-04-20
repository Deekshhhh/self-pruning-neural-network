"""
Self-Pruning Neural Network for CIFAR-10 Image Classification
=============================================================
Case Study: AI Engineer — The Self-Pruning Neural Network
Author   : [Your Name]
Date     : 2026

Overview:
    This script implements a feed-forward neural network for CIFAR-10 image
    classification that learns to prune its own weights during training.
    Each weight in a PrunableLinear layer is paired with a learnable "gate"
    scalar. A sigmoid-activated gate multiplied onto the weight can drive
    that weight's effective contribution to zero, achieving dynamic sparsity.
    An L1 regularisation term on all gate values encourages gates to collapse
    to zero, yielding a sparse, compressed model without any post-training
    pruning step.
"""

import os
import math
import time
import argparse
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
#  Reproducibility
# ─────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# ═══════════════════════════════════════════════════════════════════
# PART 1 — PrunableLinear Layer
# ═══════════════════════════════════════════════════════════════════

class PrunableLinear(nn.Module):
    """
    A custom fully-connected layer that equips every weight with a learnable
    gate scalar.  During the forward pass:

        gates       = sigmoid(gate_scores)           ∈ (0, 1)^{out × in}
        pruned_w    = weight  ⊙  gates               (element-wise product)
        output      = pruned_w @ input.T  +  bias

    Because sigmoid never reaches exactly 0, "pruned" in practice means
    any weight whose gate value falls below a chosen threshold (e.g. 1e-2).

    Both `weight` and `gate_scores` are registered as nn.Parameters so they
    are updated by the same optimiser.  Gradients flow through both branches:
        ∂L/∂weight      = ∂L/∂output · gates
        ∂L/∂gate_scores = ∂L/∂output · weight · sigmoid'(gate_scores)

    Parameters
    ----------
    in_features  : int — Number of input features.
    out_features : int — Number of output features.
    bias         : bool — Whether to include a bias term (default True).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # ── Standard weight & bias ──────────────────────────────────
        # Initialise with Kaiming uniform, matching nn.Linear's default.
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # ── Gate scores (same shape as weight) ──────────────────────
        # Initialise near zero so sigmoid(gate_scores) ≈ 0.5, giving the
        # network a neutral, unconstrained starting point before sparsity
        # pressure takes effect.
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        self._reset_parameters()

    def _reset_parameters(self):
        """Kaiming uniform init for weight; small normal for gate_scores."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    # ── Forward ─────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.

        Steps
        -----
        1. Convert gate_scores → gates via sigmoid  (values ∈ (0,1)).
        2. Element-wise multiply weight by gates to get pruned_weights.
        3. Apply pruned_weights via F.linear (supports autograd natively).
        """
        gates         = torch.sigmoid(self.gate_scores)        # (out, in)
        pruned_weights = self.weight * gates                   # (out, in)
        return F.linear(x, pruned_weights, self.bias)

    # ── Convenience ─────────────────────────────────────────────────
    @torch.no_grad()
    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached, CPU tensor)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# ═══════════════════════════════════════════════════════════════════
# Network Architecture
# ═══════════════════════════════════════════════════════════════════

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 built entirely with PrunableLinear
    layers.

    Architecture
    ------------
    Input  : 32×32×3 = 3072 features (flattened)
    Hidden : 1024 → 512 → 256 (ReLU + BatchNorm after each)
    Output : 10 classes (logits, no softmax — use CrossEntropyLoss)

    All linear transformations use PrunableLinear, so every weight carries
    its own learnable gate.
    """

    def __init__(self, hidden_dims: List[int] = None):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]

        input_dim  = 32 * 32 * 3   # CIFAR-10 flattened
        num_classes = 10

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(PrunableLinear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.3))
            prev_dim = h_dim

        # Final classification head — also prunable
        layers.append(PrunableLinear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)    # Flatten (B, C, H, W) → (B, 3072)
        return self.network(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        """Return all PrunableLinear sub-modules."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def all_gates(self) -> torch.Tensor:
        """Concatenate all gate tensors into one flat vector (CPU)."""
        return torch.cat([layer.get_gates().view(-1)
                          for layer in self.prunable_layers()])

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A gate < threshold means the weight is effectively pruned.
        """
        gates = self.all_gates()
        return (gates < threshold).float().mean().item()

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════
# PART 2 — Sparsity Regularisation Loss
# ═══════════════════════════════════════════════════════════════════

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    Compute the L1 norm of all gate values across every PrunableLinear layer.

    Why L1 encourages sparsity
    --------------------------
    The L1 norm (∑|gᵢ|) exerts a constant-magnitude gradient (±λ) on every
    gate, independent of the gate's current value.  This means even gates
    that are already very small continue to receive a push toward zero,
    unlike the shrinking gradient of L2.  Mathematically, L1 is the convex
    relaxation of the L0 "count of non-zeros" norm, and is well-known to
    produce sparse solutions.  Since sigmoid gates are strictly positive, the
    L1 norm simplifies to the plain sum of gate values.

    Returns
    -------
    Scalar tensor — differentiable w.r.t. gate_scores via the sigmoid.
    """
    total = torch.tensor(0.0, device=DEVICE)
    for layer in model.prunable_layers():
        gates  = torch.sigmoid(layer.gate_scores)   # differentiable path
        total  = total + gates.sum()
    return total


# ═══════════════════════════════════════════════════════════════════
# PART 3 — Data Loading
# ═══════════════════════════════════════════════════════════════════

def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-10 and return (train_loader, test_loader).

    Augmentation (train only): random horizontal flip + random crop.
    Normalisation: per-channel mean/std computed from the CIFAR-10 train set.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader  = DataLoader(
        test_set,  batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader


# ═══════════════════════════════════════════════════════════════════
# Training & Evaluation Helpers
# ═══════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: SelfPruningNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lam: float,
    epoch: int,
) -> Tuple[float, float, float]:
    """
    Run one full training epoch.

    Returns
    -------
    (avg_total_loss, avg_cls_loss, avg_sparse_loss)
    """
    model.train()
    total_loss_sum = cls_loss_sum = sparse_loss_sum = 0.0
    n_batches = len(loader)

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        # ── Classification loss ──────────────────────────────────────
        cls   = F.cross_entropy(logits, labels)

        # ── Sparsity regularisation ──────────────────────────────────
        sparse = sparsity_loss(model)

        # ── Total loss ───────────────────────────────────────────────
        #   Total Loss = ClassificationLoss + λ × SparsityLoss
        loss  = cls + lam * sparse

        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss_sum  += loss.item()
        cls_loss_sum    += cls.item()
        sparse_loss_sum += sparse.item()

    n = n_batches
    return total_loss_sum / n, cls_loss_sum / n, sparse_loss_sum / n


@torch.no_grad()
def evaluate(
    model: SelfPruningNet,
    loader: DataLoader
) -> float:
    """Return top-1 test accuracy (0–100 %)."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        preds  = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


# ═══════════════════════════════════════════════════════════════════
# Visualisation
# ═══════════════════════════════════════════════════════════════════

def plot_gate_distribution(
    model: SelfPruningNet,
    lam: float,
    save_path: str = "gate_distribution.png",
):
    """
    Plot a histogram of the final gate values for the given model.

    A successfully pruned network shows:
    • A large spike near 0   → many weights effectively removed.
    • A smaller cluster > 0  → the surviving important weights.
    """
    gates = model.all_gates().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Gate Value Distribution  (λ = {lam})\n"
        f"Sparsity: {model.sparsity_level()*100:.1f}%  |  "
        f"Total gates: {len(gates):,}",
        fontsize=13, fontweight="bold"
    )

    # Left: full-range histogram
    ax0 = axes[0]
    ax0.hist(gates, bins=100, color="#4C72B0", edgecolor="white", linewidth=0.3)
    ax0.set_xlabel("Gate Value", fontsize=11)
    ax0.set_ylabel("Count", fontsize=11)
    ax0.set_title("Full Range [0, 1]")
    ax0.axvline(x=0.01, color="red", linestyle="--", label="Prune threshold (0.01)")
    ax0.legend()

    # Right: zoomed near 0 to emphasise the spike
    ax1 = axes[1]
    near_zero = gates[gates < 0.1]
    ax1.hist(near_zero, bins=80, color="#DD8452", edgecolor="white", linewidth=0.3)
    ax1.set_xlabel("Gate Value (zoomed: < 0.1)", fontsize=11)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.set_title("Zoomed: Near-Zero Gates")
    ax1.axvline(x=0.01, color="red", linestyle="--", label="Prune threshold (0.01)")
    ax1.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Gate distribution plot saved → {save_path}")


def plot_training_curves(
    history: dict,
    lam: float,
    save_path: str = "training_curves.png",
):
    """Plot total loss, classification loss, sparsity loss, and accuracy."""
    epochs   = range(1, len(history["total_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Training Curves  (λ = {lam})", fontsize=13, fontweight="bold")

    def _plot(ax, data, label, color, ylabel, title):
        ax.plot(epochs, data, color=color, linewidth=1.8, label=label)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)

    _plot(axes[0,0], history["total_loss"],   "Total Loss",       "#4C72B0",
          "Loss",     "Total Loss")
    _plot(axes[0,1], history["cls_loss"],     "CE Loss",          "#DD8452",
          "Loss",     "Classification Loss")
    _plot(axes[1,0], history["sparse_loss"],  "Sparsity Loss",    "#55A868",
          "Sparse Loss", "Sparsity (L1) Loss")
    _plot(axes[1,1], history["test_acc"],     "Test Accuracy (%)", "#C44E52",
          "Accuracy (%)", "Test Accuracy")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Training curves saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════
# Main Experiment — Run for multiple λ values
# ═══════════════════════════════════════════════════════════════════

def run_experiment(
    lam: float,
    epochs: int,
    lr: float,
    batch_size: int,
    data_dir: str,
    out_dir: str,
) -> dict:
    """
    Train a SelfPruningNet for the given λ (sparsity coefficient).
    Returns a summary dictionary with accuracy, sparsity, and training history.
    """
    print(f"\n{'='*60}")
    print(f"  Running experiment  λ = {lam}")
    print(f"{'='*60}")

    train_loader, test_loader = get_cifar10_loaders(data_dir, batch_size)

    model     = SelfPruningNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"  Total trainable params : {model.total_parameters():,}")
    print(f"  Total gate params       : "
          f"{sum(l.gate_scores.numel() for l in model.prunable_layers()):,}")

    history = {
        "total_loss": [], "cls_loss": [],
        "sparse_loss": [], "test_acc": [],
    }

    best_acc    = 0.0
    start_time  = time.time()

    for epoch in range(1, epochs + 1):
        total_l, cls_l, sparse_l = train_one_epoch(
            model, train_loader, optimizer, lam, epoch
        )
        test_acc = evaluate(model, test_loader)
        scheduler.step()

        history["total_loss"].append(total_l)
        history["cls_loss"].append(cls_l)
        history["sparse_loss"].append(sparse_l)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc

        sparsity = model.sparsity_level() * 100
        elapsed  = (time.time() - start_time) / 60

        print(
            f"  Epoch [{epoch:3d}/{epochs}]  "
            f"Loss={total_l:.4f}  CE={cls_l:.4f}  "
            f"Sparse={sparse_l:.1f}  "
            f"Acc={test_acc:.2f}%  "
            f"Sparsity={sparsity:.1f}%  "
            f"({elapsed:.1f} min)"
        )

    final_acc        = evaluate(model, test_loader)
    final_sparsity   = model.sparsity_level() * 100

    # Save artefacts
    lam_tag = str(lam).replace(".", "p")
    plot_gate_distribution(
        model, lam,
        save_path=os.path.join(out_dir, f"gate_dist_lam{lam_tag}.png")
    )
    plot_training_curves(
        history, lam,
        save_path=os.path.join(out_dir, f"training_curves_lam{lam_tag}.png")
    )
    torch.save(model.state_dict(),
               os.path.join(out_dir, f"model_lam{lam_tag}.pt"))

    print(f"\n  ── Final Results (λ={lam}) ──────────────────────────")
    print(f"  Test Accuracy  : {final_acc:.2f}%")
    print(f"  Sparsity Level : {final_sparsity:.2f}%")

    return {
        "lam":       lam,
        "accuracy":  final_acc,
        "sparsity":  final_sparsity,
        "history":   history,
        "best_acc":  best_acc,
    }


# ═══════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — CIFAR-10"
    )
    parser.add_argument("--epochs",     type=int,   default=30,
                        help="Number of training epochs (default: 30)")
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Learning rate for Adam (default: 1e-3)")
    parser.add_argument("--batch_size", type=int,   default=128,
                        help="Mini-batch size (default: 128)")
    parser.add_argument("--data_dir",   type=str,   default="./data",
                        help="Directory to store CIFAR-10 dataset")
    parser.add_argument("--out_dir",    type=str,   default="./results",
                        help="Directory to save plots and model checkpoints")
    parser.add_argument("--lambdas",    type=float, nargs="+",
                        default=[1e-5, 1e-4, 1e-3],
                        help="λ values to evaluate (default: 1e-5 1e-4 1e-3)")
    args = parser.parse_args()

    os.makedirs(args.out_dir,  exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    print("╔══════════════════════════════════════════════════════╗")
    print("║        SELF-PRUNING NEURAL NETWORK — CIFAR-10       ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"  Epochs     : {args.epochs}")
    print(f"  LR         : {args.lr}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  λ values   : {args.lambdas}")

    results = []
    for lam in args.lambdas:
        res = run_experiment(
            lam        = lam,
            epochs     = args.epochs,
            lr         = args.lr,
            batch_size = args.batch_size,
            data_dir   = args.data_dir,
            out_dir    = args.out_dir,
        )
        results.append(res)

    # ── Summary Table ────────────────────────────────────────────────
    print("\n\n" + "═"*55)
    print("  RESULTS SUMMARY")
    print("═"*55)
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity Level (%)'}")
    print("  " + "-"*50)
    for r in results:
        print(
            f"  {r['lam']:<12.1e}"
            f" {r['accuracy']:<18.2f}"
            f" {r['sparsity']:.2f}"
        )
    print("═"*55)

    # ── Best-model gate distribution ─────────────────────────────────
    # Choose the lambda that gives the best accuracy as the "best model"
    best = max(results, key=lambda r: r["accuracy"])
    print(f"\n[INFO] Best model: λ={best['lam']}  "
          f"Acc={best['accuracy']:.2f}%  "
          f"Sparsity={best['sparsity']:.2f}%")


if __name__ == "__main__":
    main()
