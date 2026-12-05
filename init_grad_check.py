"""초기화별 첫 미니배치의 파라미터별 기울기 노름 (대칭성 확인용)."""
import numpy as np
from train_digits import load_data
from tensor import Tensor
from layer import Linear, relu, cross_entropy

Xtr, ytr, _, _ = load_data()
for init in ["zero", "random", "he"]:
    rng = np.random.default_rng(11)
    l1, l2 = Linear(64, 64, init, rng), Linear(64, 10, init, rng)
    cross_entropy(l2(relu(l1(Tensor(Xtr[:32])))), ytr[:32]).backward()
    print(f"{init:6s} W1={np.linalg.norm(l1.W.grad):.3e} b1={np.linalg.norm(l1.b.grad):.3e} "
          f"W2={np.linalg.norm(l2.W.grad):.3e} b2={np.linalg.norm(l2.b.grad):.3e} "
          f"| 은닉유닛별 W1 기울기 노름 표준편차={np.linalg.norm(l1.W.grad, axis=0).std():.3e}")
