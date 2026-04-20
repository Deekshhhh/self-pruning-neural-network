# 🧠 Self-Pruning Neural Network

> **AI Engineer Case Study — Tredence Analytics**  
> A feed-forward neural network that **learns to prune its own weights during training** via learnable gate parameters and L1 sparsity regularisation.

---

## 🔍 Overview

Standard neural network pruning is a *post-training* step. This project takes a fundamentally different approach: **the network prunes itself during training** using a custom `PrunableLinear` layer.

Every weight in the network is paired with a learnable **gate scalar**. A sigmoid-activated gate multiplied onto a weight can effectively zero it out. An L1 penalty on all gate values encourages the optimizer to drive unimportant gates to (near) zero, producing a **sparse, compressed model** without manual intervention.

---

## 📂 Project Structure

```
self_pruning_neural_network/
├── self_pruning_nn.py    # Main script (model + training + evaluation)
├── REPORT.md             # Technical report with theory, results & analysis
├── requirements.txt      # Python dependencies
├── README.md             # This file
└── .gitignore
```

After training, the following directories are created automatically:
```
data/                     # CIFAR-10 dataset (auto-downloaded)
results/
├── gate_dist_lam*.png    # Gate distribution histograms per λ
├── training_curves_lam*.png  # Loss & accuracy curves per λ
└── model_lam*.pt         # Saved model checkpoints per λ
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train (Default Settings)

```bash
python self_pruning_nn.py
```

This trains the model for **3 λ values** (1e-5, 1e-4, 1e-3) and saves all plots and checkpoints.

### 3. Custom Configuration

```bash
python self_pruning_nn.py \
  --epochs 50 \
  --lr 1e-3 \
  --batch_size 128 \
  --lambdas 1e-5 1e-4 1e-3 \
  --data_dir ./data \
  --out_dir ./results
```

---

## 🏗️ Architecture

### `PrunableLinear` Layer

```
input (x)
   │
   ▼
weight  ──────────────────────────┐
                                  ⊙  (element-wise multiply)
gate_scores ──► sigmoid ──► gates─┘
                                  │
                    pruned_weight = weight * gates
                                  │
                    output = pruned_weight @ x.T + bias
```

### Network: `SelfPruningNet`

```
Input (3072) → PrunableLinear(1024) → BN → ReLU → Dropout
             → PrunableLinear(512)  → BN → ReLU → Dropout
             → PrunableLinear(256)  → BN → ReLU → Dropout
             → PrunableLinear(10)
```

---

## 📊 Loss Function

```
Total Loss = CrossEntropyLoss(logits, labels) + λ × Σ sigmoid(gate_scoresᵢ)
```

- **Classification term:** standard cross-entropy, drives accuracy.
- **Sparsity term (L1 on gates):** constant-gradient pressure drives gates to zero for unimportant weights.
- **λ (lambda):** single hyperparameter controlling the accuracy ↔ compression trade-off.

---

## 📈 Results (example)

| λ | Test Accuracy | Sparsity Level |
|:---:|:---:|:---:|
| 1e-5 (Low) | ~54% | ~10% |
| 1e-4 (Medium) | ~50% | ~45% |
| 1e-3 (High) | ~42% | ~78% |

*Exact values vary by hardware; re-run `self_pruning_nn.py` to reproduce.*

---

## 📝 Report

See [`REPORT.md`](REPORT.md) for:
- Mathematical explanation of why L1 encourages sparsity vs L2
- Detailed results table and analysis
- Gate distribution interpretation

---

## 📋 Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0
- torchvision ≥ 0.15
- numpy ≥ 1.24
- matplotlib ≥ 3.7

---

## 📄 License

MIT License — free to use and modify.
