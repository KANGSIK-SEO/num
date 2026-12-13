# num — An autograd engine built with NumPy and training experiments

Implemented Tensor, autograd, layers, AdamW, learning rate schedule, and clipping using only
NumPy, without PyTorch. This engine is used to train on XOR and handwritten digits (8×8).

- Verification: [verification_report.md](verification_report.md)
- Experiments: [experiment_report.md](experiment_report.md), [training_config.csv](training_config.csv), `logs/`, `figures/`

## Installation

```bash
pip install -r requirements.txt     # Python 3.10+, numpy / matplotlib / scikit-learn
```

matplotlib is used only for saving graphs (`make_figures.py`), and scikit-learn only for loading
the `load_digits` data.

## Run order

```bash
python3 gradient_check.py            # verifies 5 types of gradients, exit code 0 on pass (change seed with --seed)
python3 adamw_check.py               # compares one AdamW step against a hand-computed result
python3 train_xor.py --init he       # XOR (--init zero|random|he)
python3 train_digits.py --init he --run-id he
bash run_experiments.sh              # init comparison + learning rate search + collapse/fix + graphs (full reproduction, ~30 seconds)
python3 init_grad_check.py           # parameter gradient norms by initialization
```

Seeds used: model initialization and mini-batch shuffling use `--seed` (default 11 for digit
classification, default 1 for XOR); the train/validation split is fixed at 0; the gradient check
defaults to 0.

### `train_digits.py` options and config table columns

| Option | Config table column | Default |
|---|---|---|
| `--run-id` | run_id (`logs/<run-id>.csv`) | `<init>_lr<lr>` |
| `--optimizer` | optimizer | adamw |
| `--init` | init | he |
| `--lr` | peak_lr | 0.01 |
| `--warmup` | warmup_steps | 90 |
| `--schedule cosine\|constant` | schedule | cosine |
| `--weight-decay` | weight_decay | 0.01 |
| `--clip` (0 disables it) | clip_norm | 1.0 |
| `--batch-size` | batch_size | 32 |
| `--epochs` | epochs | 20 |
| `--seed` | seed | 11 |
| `--role sweep\|selected\|collapse\|fix\|bonus` | role (adds a row to the config table if given) | none |

The way to turn off the protective settings is `--warmup 0 --schedule constant --clip 0`.

## Module structure

| File | Role |
|---|---|
| `tensor.py` | `Tensor`: builds a computation graph by recording the parents and `_backward` for each operation, and `backward()` applies the chain rule in reverse topological order. For broadcasted operations, `_unbroadcast` sums over the expanded axes to restore the input shape. |
| `layer.py` | `Linear`, `relu`, `sigmoid`, `softmax`, `mse`, `cross_entropy` (computed from the logit via log-sum-exp), initializations `zero / random(N(0,1)) / he(N(0,2/n_in))` |
| `optimizer.py` | `AdamW`, `lr_at` (cosine or constant after warmup), `clip_grads` (global L2 norm) |
| `train_digits.py` | Normalization (÷16), 80/20 split, mini-batch splitting and shuffling (`rng.permutation`, every epoch), step-wise log recording |

The dependency direction is `tensor ← layer ← train_*`, `tensor ← optimizer ← train_*`.

## Usage example

```python
import numpy as np
from tensor import Tensor

x = Tensor(np.array([[1.0, 2.0]]), requires_grad=True)
W = Tensor(np.array([[0.5], [-1.0]]), requires_grad=True)
b = Tensor(np.array([[0.1]]), requires_grad=True)
y = (x @ W + b).exp().sum()
y.backward()
print(W.grad, b.grad)      # dy/dW, dy/db
```

## Implementation notes

- **Chain rule**: each operation's `_backward` adds "output gradient × local derivative" to its
  parent (`_acc`). For example, for a matrix multiplication `out = A @ B`, `A.grad += out.grad @
  B.T` and `B.grad += A.T @ out.grad`. If a tensor is used in multiple places, the gradients are
  summed.
- **Weight decay target**: applied only to the Linear layer's weight `W`, excluding the bias `b`
  (`AdamW(decay_params=[W...])`).
- **AdamW**: updates m and v using the clipped gradient, applies bias correction, and then
  updates. Decay is applied separately as `θ ← θ − lr·λ·θ`.
- **Learning rate schedule**: if step < warmup, `peak·(step+1)/warmup`; after that it decreases to
  0 via cosine. Total number of steps = epochs × ⌈1438/batch⌉ = 20 × 45 = 900.
- **Step-wise logging**: `logs/<run-id>.csv` = step, epoch, lr, loss, grad_norm (before clipping), clipped
