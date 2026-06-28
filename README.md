# Imbalanced Graph Domain Adaptation

This repository contains the implementation of **Imbalanced Graph Domain Adaptation** with Multi-Expert MoE, EMA Teacher, and Learnable Gate Aggregation for node classification across domains with label distribution shift.

## Method Overview

The model addresses label-imbalanced unsupervised graph domain adaptation through:

1. **Multi-Expert MoE with Logit Adjustment** — Three expert heads with different logit biases (uniform, prior-adjusted, and inverse-prior-adjusted) to handle class imbalance from complementary perspectives.
2. **EMA Teacher Model** — An exponential moving average teacher provides stable pseudo-labels and consistency targets for the target domain.
3. **Consistency Learning** — KL-divergence between augmented-view student outputs and clean-view teacher outputs, applied on high-confidence source/target nodes.
4. **Label Reweighting** — Estimates importance weights via constrained optimization (CVXPY) to align source class distribution with target.
5. **Weighted MMD & Class-wise MMD** — Global and per-class maximum mean discrepancy alignment with source-side class reweighting.
6. **Learnable Gate Aggregation** — A learnable 3-way gate fuses expert outputs with entropy minimization and marginal entropy maximization (IM loss).

## Project Structure

```
├── README.md
├── requirements.txt
├── run.py                  # Main entry point
├── configs/
│   └── default.json        # Default hyperparameters
├── data/
│   ├── __init__.py
│   └── dataset.py          # CitationImbalancedDataset loader
├── model/
│   ├── __init__.py
│   ├── imbalanced_da.py    # Core model implementation
│   ├── metrics.py          # Evaluation metrics
│   └── mmd.py              # MMD loss functions
└── datasets/               # Place raw .mat files here (see below)
```

## Dataset

We use the **Citation Imbalanced** benchmark, which consists of three citation networks (ACM, DBLP, Citation) with artificially imbalanced label distributions.

### Dataset Preparation

1. Create the `datasets/` directory under the project root.
2. For each domain (e.g., `ACMv9_rs`), create the folder structure:

```
datasets/
├── ACMv9_rs/
│   └── raw/
│       └── ACMv9_rs.mat
├── ACMv9_ut/
│   └── raw/
│       └── ACMv9_ut.mat
├── Citationv1_rs/
│   └── raw/
│       └── Citationv1_rs.mat
├── Citationv1_ut/
│   └── raw/
│       └── Citationv1_ut.mat
├── DBLPv7_rs/
│   └── raw/
│       └── DBLPv7_rs.mat
└── DBLPv7_ut/
    └── raw/
        └── DBLPv7_ut.mat
```

Each `.mat` file should contain:
- `attrb`: Node attribute matrix (N × D)
- `network`: Adjacency matrix (N × N, sparse)
- `group`: One-hot label matrix (N × C)

The `_rs` suffix denotes the **resampled source** domain (imbalanced), and `_ut` denotes the **uniform target** domain.

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch and PyG versions should match your CUDA version. See [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Usage

### Run all domain pairs with default config

```bash
python run.py --data-dir ./datasets
```

### Run a single domain pair

```bash
python run.py --source ACMv9_rs --target DBLPv7_ut --data-dir ./datasets
```

### Custom config and device

```bash
python run.py --config configs/default.json --device cuda:1 --seed 42
```

### Command-line arguments

| Argument     | Default                | Description                                       |
|-------------|------------------------|---------------------------------------------------|
| `--config`  | `configs/default.json` | Path to JSON config file                          |
| `--data-dir`| `./datasets`           | Root directory containing dataset folders          |
| `--source`  | (all pairs)            | Source domain name, e.g., `ACMv9_rs`              |
| `--target`  | (all pairs)            | Target domain name, e.g., `DBLPv7_ut`            |
| `--device`  | from config            | Device override, e.g., `cuda:0`, `cpu`            |
| `--seed`    | from config            | Random seed override                              |

## Hyperparameters

All hyperparameters are specified in `configs/default.json`. Key parameters:

| Parameter              | Default | Description                                        |
|-----------------------|---------|-----------------------------------------------------|
| `epochs`              | 800     | Total training epochs                               |
| `lr`                  | 0.001   | Learning rate                                       |
| `nhid`                | 128     | Hidden dimension                                    |
| `encoder_type`        | `gat`   | Encoder backbone (`gat`, `graphsage`, `mlp`)        |
| `moe_lambda`          | 3.0     | Reverse expert bias strength (λ_r)                  |
| `dropout_edge_rate`   | 0.4     | Edge dropout rate for augmentation (p_e)            |
| `mask_feat_rate`      | 0.4     | Feature masking rate for augmentation (p_f)         |
| `pseudo_threshold`    | 0.8     | High-confidence pseudo-label threshold (δ)          |
| `source_end`          | 300     | Epoch to initialize EMA teacher & start adaptation  |
| `wmmd_weight`         | 0.3     | Weight for global weighted MMD loss                 |
| `mmd_classwise_weight`| 0.3     | Weight for class-wise MMD loss                      |
| `source_kl_weight`    | 0.2     | Weight for source consistency loss                  |
| `target_kl_weight`    | 0.2     | Weight for target consistency loss                  |
| `gate_logits_init`    | [0,2,0] | Initial gate logits for expert aggregation          |

## Output

The model prints evaluation metrics every 50 epochs and at the final epoch. After training, a summary table is printed:

```
  Task                                Micro-F1  Macro-F1   AUC-ROC
  ----------------------------------- -------- --------  --------
  ACMv9_rs -> DBLPv7_ut                0.7523   0.7312    0.8945
  ...
```

Returned metrics include:
- **Best Micro-F1 / Macro-F1 / AUC-ROC** and their corresponding epochs
- **Last epoch** Micro-F1 / Macro-F1 / AUC-ROC
