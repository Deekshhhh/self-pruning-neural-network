import os
import sys
import math
import time
import argparse
from typing import List, Tuple


if sys.platform == "win32":
    import io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    else:
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt


SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear that attaches a learnable scalar
    gate to every weight.

    Forward pass:
        gates         = sigmoid(gate_scores)       values in (0, 1)
        pruned_weight = weight  *  gates           element-wise product
        output        = pruned_weight @ x.T  +  bias

    Both `weight` and `gate_scores` are nn.Parameters, so the same
    optimizer updates both. Autograd differentiates through the sigmoid
    and the element-wise product, giving correct gradients for both.

    Gradient intuition:
        dL/d(weight)      = dL/d(output) * gates
        dL/d(gate_scores) = dL/d(output) * weight * sigmoid'(gate_scores)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)


        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
       
        gates = torch.sigmoid(self.gate_scores)           
        
        pruned_weights = self.weight * gates              
        
        return F.linear(x, pruned_weights, self.bias)

    @torch.no_grad()
    def get_gates(self) -> torch.Tensor:
        """Return current gate values as a detached CPU tensor."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"bias={self.bias is not None}")




class SelfPruningNet(nn.Module):
    """
    Feed-forward network with PrunableLinear layers for CIFAR-10.

    Default architecture  : 3072 -> 1024 -> 512 -> 256 -> 10
    Quick/CPU architecture: 3072 ->  512 -> 256 -> 128 -> 10
    """

    def __init__(self, hidden_dims: List[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]

        dims = [32 * 32 * 3] + hidden_dims   

        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers += [
                PrunableLinear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
            ]

       
        layers.append(PrunableLinear(dims[-1], 10))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          
        return self.network(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def all_gates(self) -> torch.Tensor:
        """Return all gate values concatenated into a flat CPU tensor."""
        return torch.cat(
            [layer.get_gates().view(-1) for layer in self.prunable_layers()]
        )

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below `threshold` (effectively pruned)."""
        gates = self.all_gates()
        return float((gates < threshold).float().mean().item())

    def count_params(self) -> Tuple[int, int]:
        """Returns (total_params, gate_params)."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        gates = sum(l.gate_scores.numel() for l in self.prunable_layers())
        return total, gates




def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    L1 penalty on all gate values = sum of sigmoid(gate_scores).

    WHY L1 ENCOURAGES SPARSITY
    ---------------------------
    The gradient of |gate| with respect to gate is a *constant* +/-1
    (sign of gate), regardless of the gate's current magnitude.
    This constant pull keeps pushing small gates toward zero even when
    they are already very small -- unlike L2, whose gradient shrinks to
    zero as the weight shrinks, so L2 never truly zeros out weights.

    Since sigmoid values are always positive, |gate| == gate here, so
    the L1 norm is simply the sum of all gate values across all layers.

    The gradient w.r.t. gate_scores flows via the sigmoid derivative:
        d(sum gates)/d(gate_scores_i) = sigmoid(gate_scores_i) * (1-sigmoid(...))

    This is always positive, meaning the optimizer is always pushed to
    decrease gate_scores_i (i.e., gate -> 0) unless the classification
    loss provides a strong enough opposing gradient.
    """
    total = torch.tensor(0.0, device=DEVICE)
    for layer in model.prunable_layers():
        total = total + torch.sigmoid(layer.gate_scores).sum()
    return total




def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 256,
    subset_size: int = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-10 and return (train_loader, test_loader).

    IMPORTANT: num_workers=0 is mandatory on Windows when the script is
    run directly (not inside a `if __name__ == '__main__'` subprocess
    guard).  Using num_workers > 0 causes DataLoader to spawn child
    processes, which on Windows re-imports the script and triggers an
    infinite spawn loop / deadlock.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_tf
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_tf
    )

    
    if subset_size is not None:
        train_idx = torch.randperm(len(train_set))[:subset_size].tolist()
        test_idx  = torch.randperm(len(test_set))[:subset_size // 5].tolist()
        train_set = Subset(train_set, train_idx)
        test_set  = Subset(test_set,  test_idx)

    
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False
    )
    return train_loader, test_loader




def train_one_epoch(
    model: SelfPruningNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lam: float,
) -> Tuple[float, float, float]:
    """
    One full training epoch.
    Returns (avg_total_loss, avg_cls_loss, avg_sparse_loss).
    """
    model.train()
    total_sum = cls_sum = sparse_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

    
        cls_l = F.cross_entropy(logits, labels)

        
        sp_l = sparsity_loss(model)

        
        loss = cls_l + lam * sp_l

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        n = len(loader)
        total_sum  += loss.item()  / n
        cls_sum    += cls_l.item() / n
        sparse_sum += sp_l.item()  / n

    return total_sum, cls_sum, sparse_sum


@torch.no_grad()
def evaluate(model: SelfPruningNet, loader: DataLoader) -> float:
    """Top-1 accuracy in percent."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        preds   = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total




def plot_gate_distribution(model: SelfPruningNet, lam: float, path: str):
    """
    Histogram of gate values.
    A successful run shows a large spike near 0 (pruned weights) and
    a smaller cluster away from 0 (active weights).
    """
    gates = model.all_gates().numpy()
    sparsity_pct = model.sparsity_level() * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Gate Distribution  (lam={lam})  |  "
        f"Sparsity: {sparsity_pct:.1f}%  |  "
        f"Total gates: {len(gates):,}",
        fontsize=12, fontweight="bold"
    )

    
    ax = axes[0]
    ax.hist(gates, bins=100, color="#4C72B0", edgecolor="white", linewidth=0.3)
    ax.axvline(0.01, color="red", linestyle="--", label="Prune threshold (0.01)")
    ax.set_xlabel("Gate Value");  ax.set_ylabel("Count")
    ax.set_title("Full Range [0, 1]");  ax.legend()

    
    ax = axes[1]
    near_zero = gates[gates < 0.15]
    if len(near_zero) > 0:
        ax.hist(near_zero, bins=80, color="#DD8452",
                edgecolor="white", linewidth=0.3)
    ax.axvline(0.01, color="red", linestyle="--", label="Prune threshold (0.01)")
    ax.set_xlabel("Gate Value (zoomed < 0.15)");  ax.set_ylabel("Count")
    ax.set_title("Zoomed: Near-Zero Gates");  ax.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")


def plot_training_curves(history: dict, lam: float, path: str):
    """Loss and accuracy curves for one lambda experiment."""
    epochs = range(1, len(history["total_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Training Curves  lam={lam}", fontsize=12, fontweight="bold")

    items = [
        (axes[0, 0], "total_loss",  "Total Loss",       "#4C72B0", "Loss"),
        (axes[0, 1], "cls_loss",    "CE Loss",          "#DD8452", "Loss"),
        (axes[1, 0], "sparse_loss", "Sparsity Loss",    "#55A868", "L1 sum"),
        (axes[1, 1], "test_acc",    "Test Accuracy (%)", "#C44E52", "Accuracy (%)"),
    ]
    for ax, key, label, color, ylabel in items:
        ax.plot(epochs, history[key], color=color, linewidth=1.8, label=label)
        ax.set_xlabel("Epoch");  ax.set_ylabel(ylabel)
        ax.set_title(label);     ax.legend();  ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")


def plot_all_gate_distributions(results: list, out_dir: str):
    """Side-by-side gate histograms for all lambda values on one figure."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    fig.suptitle("Gate Distributions Across Lambda Values", fontsize=13,
                 fontweight="bold")

    for ax, res in zip(axes, results):
        model = res["model"]
        gates = model.all_gates().numpy()
        sparsity = model.sparsity_level() * 100

        ax.hist(gates, bins=100, color="#4C72B0",
                edgecolor="white", linewidth=0.3)
        ax.axvline(0.01, color="red", linestyle="--", linewidth=1.5)
        ax.set_title(
            f"lam = {res['lam']:.0e}\n"
            f"Acc={res['accuracy']:.1f}%  Sparsity={sparsity:.1f}%",
            fontsize=10
        )
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")

    plt.tight_layout()
    path = os.path.join(out_dir, "gate_dist_all_lambdas.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")




def run_experiment(
    lam: float,
    epochs: int,
    lr: float,
    batch_size: int,
    subset_size: int,
    data_dir: str,
    out_dir: str,
    hidden_dims: List[int],
) -> dict:
    """Train for one value of lam; return summary dict (with model)."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  Experiment: lam = {lam:.1e}")
    print(f"{sep}")

    train_loader, test_loader = get_cifar10_loaders(
        data_dir, batch_size, subset_size
    )

    model     = SelfPruningNet(hidden_dims=hidden_dims).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    total_params, gate_params = model.count_params()
    print(f"  Trainable params : {total_params:,}")
    print(f"  Gate params      : {gate_params:,}")
    print(f"  Hidden dims      : {hidden_dims}")
    print()

    history = {"total_loss": [], "cls_loss": [], "sparse_loss": [], "test_acc": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        total_l, cls_l, sparse_l = train_one_epoch(
            model, train_loader, optimizer, lam
        )
        acc      = evaluate(model, test_loader)
        sparsity = model.sparsity_level() * 100
        scheduler.step()

        history["total_loss"].append(total_l)
        history["cls_loss"].append(cls_l)
        history["sparse_loss"].append(sparse_l)
        history["test_acc"].append(acc)

        elapsed = (time.time() - t0) / 60
        print(
            f"  Epoch [{epoch:2d}/{epochs}]"
            f"  Loss={total_l:.4f}"
            f"  CE={cls_l:.4f}"
            f"  Sparse={sparse_l:,.0f}"
            f"  Acc={acc:.2f}%"
            f"  Sparsity={sparsity:.2f}%"
            f"  ({elapsed:.1f} min)"
        )

    final_acc      = evaluate(model, test_loader)
    final_sparsity = model.sparsity_level() * 100

    
    tag = f"lam{lam:.0e}".replace("+", "").replace("-0", "-")
    plot_gate_distribution(
        model, lam,
        path=os.path.join(out_dir, f"gate_dist_{tag}.png")
    )
    plot_training_curves(
        history, lam,
        path=os.path.join(out_dir, f"training_curves_{tag}.png")
    )
    torch.save(
        model.state_dict(),
        os.path.join(out_dir, f"model_{tag}.pt")
    )

    print(f"\n  >> Final: Acc={final_acc:.2f}%  Sparsity={final_sparsity:.2f}%")

    return {
        "lam":      lam,
        "accuracy": final_acc,
        "sparsity": final_sparsity,
        "history":  history,
        "model":    model,
    }




def parse_args():
    p = argparse.ArgumentParser(
        description="Self-Pruning Neural Network -- CIFAR-10"
    )
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--batch_size",  type=int,   default=256)
    p.add_argument("--subset_size", type=int,   default=None,
                   help="Use a random subset of training data (e.g. 10000) "
                        "for faster CPU experiments. None = full dataset.")
    p.add_argument("--data_dir",    type=str,   default="./data")
    p.add_argument("--out_dir",     type=str,   default="./results")
    p.add_argument("--lambdas",     type=float, nargs="+",
                   default=[1e-5, 1e-4, 1e-3])
    p.add_argument("--hidden_dims", type=int,   nargs="+",
                   default=[512, 256, 128],
                   help="Hidden layer sizes (default: 512 256 128 for CPU speed)")
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.out_dir,  exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    print(f"\n{'='*56}")
    print(f"   SELF-PRUNING NEURAL NETWORK -- CIFAR-10")
    print(f"{'='*56}")
    print(f"  Device      : {DEVICE}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  LR          : {args.lr}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Subset size : {args.subset_size or 'full (50000)'}")
    print(f"  Hidden dims : {args.hidden_dims}")
    print(f"  Lambdas     : {args.lambdas}")
    print(f"  Results dir : {args.out_dir}")

    results = []
    for lam in args.lambdas:
        res = run_experiment(
            lam         = lam,
            epochs      = args.epochs,
            lr          = args.lr,
            batch_size  = args.batch_size,
            subset_size = args.subset_size,
            data_dir    = args.data_dir,
            out_dir     = args.out_dir,
            hidden_dims = args.hidden_dims,
        )
        results.append(res)

    
    plot_all_gate_distributions(results, args.out_dir)

    
    print(f"\n{'='*55}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Lambda':<12}  {'Test Acc (%)':<16}  {'Sparsity (%)'}")
    print(f"  {'-'*48}")
    for r in results:
        print(
            f"  {r['lam']:<12.1e}"
            f"  {r['accuracy']:<16.2f}"
            f"  {r['sparsity']:.2f}"
        )
    print(f"{'='*55}")

    best = max(results, key=lambda r: r["accuracy"])
    print(
        f"\n  Best model: lam={best['lam']:.1e}  "
        f"Acc={best['accuracy']:.2f}%  "
        f"Sparsity={best['sparsity']:.2f}%"
    )
    print(f"\n  All plots/models saved to: {os.path.abspath(args.out_dir)}/")



if __name__ == "__main__":
    main()
