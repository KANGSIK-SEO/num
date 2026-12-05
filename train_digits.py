"""손글씨 숫자(8x8, 1797장) 분류: 64 -> 64(ReLU) -> 10, logit + CrossEntropy.

데이터: 픽셀/16 으로 [0,1] 정규화, 시드 0으로 고정 섞은 뒤 80% 학습 / 20% 검증.
단계(미니배치 갱신 1회)마다 lr, loss, 클리핑 전 grad L2 노름을 logs/<run-id>.csv 에 기록.
--role 을 주면 training_config.csv 에 한 행을 추가한다.
"""
import argparse
import csv
import math
import os
import numpy as np
from sklearn.datasets import load_digits
from tensor import Tensor
from layer import Linear, relu, cross_entropy
from optimizer import AdamW, lr_at, clip_grads

CONFIG_COLS = ["run_id", "optimizer", "init", "peak_lr", "warmup_steps", "schedule", "weight_decay",
               "clip_norm", "batch_size", "epochs", "seed", "final_val_loss", "final_val_acc", "role"]


def load_data(split_seed=0, val_ratio=0.2):
    d = load_digits()
    X, y = d.data / 16.0, d.target
    idx = np.random.default_rng(split_seed).permutation(len(X))
    n_val = int(len(X) * val_ratio)
    va, tr = idx[:n_val], idx[n_val:]
    return X[tr], y[tr], X[va], y[va]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="he", choices=["zero", "random", "he"])
    ap.add_argument("--optimizer", default="adamw", choices=["adamw"])
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=90)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0, help="0이면 클리핑 끔")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--role", default=None, help="sweep/selected/collapse/fix 지정 시 설정표에 기록")
    a = ap.parse_args()
    run_id = a.run_id or f"{a.init}_lr{a.lr}"

    Xtr, ytr, Xva, yva = load_data()
    rng = np.random.default_rng(a.seed)
    l1, l2 = Linear(64, a.hidden, a.init, rng), Linear(a.hidden, 10, a.init, rng)
    params = l1.parameters() + l2.parameters()
    opt = AdamW(params, decay_params=[l1.W, l2.W], weight_decay=a.weight_decay)

    steps_per_epoch = math.ceil(len(Xtr) / a.batch_size)
    total = steps_per_epoch * a.epochs
    os.makedirs("logs", exist_ok=True)
    log = open(f"logs/{run_id}.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "epoch", "lr", "loss", "grad_norm", "clipped"])

    def forward(X):
        return l2(relu(l1(Tensor(X))))

    step = 0
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(len(Xtr))            # 에폭마다 시드 기반으로 섞기
        losses = []
        for s in range(0, len(Xtr), a.batch_size):
            b = perm[s:s + a.batch_size]
            opt.zero_grad()
            loss = cross_entropy(forward(Xtr[b]), ytr[b])
            loss.backward()
            norm, clipped = clip_grads(params, a.clip)
            lr = lr_at(step, a.lr, a.warmup, total, a.schedule)
            opt.step(lr)
            lv = float(loss.data)
            losses.append(lv)
            w.writerow([step, ep, f"{lr:.6f}", f"{lv:.6f}", f"{norm:.6f}", int(clipped)])
            step += 1
        logits = forward(Xva)
        val_loss = float(cross_entropy(logits, yva).data)
        val_acc = float((logits.data.argmax(1) == yva).mean())
        print(f"epoch {ep} loss {np.mean(losses):.4f} val loss {val_loss:.4f} val accuracy {val_acc:.3f}")
    log.close()
    print(f"final val loss: {val_loss:.4f}")
    print(f"final val accuracy: {val_acc:.3f}")

    if a.role:
        new = not os.path.exists("training_config.csv")
        with open("training_config.csv", "a", newline="") as f:
            cw = csv.writer(f)
            if new:
                cw.writerow(CONFIG_COLS)
            cw.writerow([run_id, a.optimizer, a.init, a.lr, a.warmup, a.schedule, a.weight_decay,
                         a.clip, a.batch_size, a.epochs, a.seed, f"{val_loss:.4f}", f"{val_acc:.3f}", a.role])


if __name__ == "__main__":
    main()
