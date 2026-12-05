"""XOR: 2 -> 6(ReLU) -> 1(Sigmoid), MSE, AdamW(lr 0.05, 감쇠 0), 전체 배치 1000 에폭."""
import argparse
import numpy as np
from tensor import Tensor
from layer import Linear, relu, sigmoid, mse
from optimizer import AdamW

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="he", choices=["zero", "random", "he"])
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--hidden", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    l1, l2 = Linear(2, a.hidden, a.init, rng), Linear(a.hidden, 1, a.init, rng)
    params = l1.parameters() + l2.parameters()
    opt = AdamW(params, decay_params=[l1.W, l2.W], weight_decay=0.0)

    for ep in range(a.epochs):
        opt.zero_grad()
        loss = mse(sigmoid(l2(relu(l1(Tensor(X))))), Y)
        loss.backward()
        opt.step(a.lr)
        if ep in (0, 250, 500) or ep == a.epochs - 1:
            print(f"epoch {ep} loss {float(loss.data):.4f}")
    pred = sigmoid(l2(relu(l1(Tensor(X))))).data.ravel()
    print("predictions:", np.round(pred, 3).tolist())
    print(f"final loss: {float(mse(Tensor(pred[:, None]), Y).data):.4f}")


if __name__ == "__main__":
    main()
