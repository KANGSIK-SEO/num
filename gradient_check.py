"""역전파 기울기 vs 중앙 차분 수치 기울기 비교.

상대 오차 = ||g_bp - g_num|| / max(||g_bp|| + ||g_num||, 1e-12)  (텐서 전체 L2 노름)
모두 1e-5 이하면 종료 코드 0.
사용: python3 gradient_check.py [--seed N]
"""
import argparse
import sys
import numpy as np
from tensor import Tensor
from layer import Linear, relu, sigmoid, softmax, cross_entropy

TOL, H = 1e-5, 1e-6


def numeric_grad(f, x):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + H; fp = f()
        x[i] = old - H; fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * H)
    return g


def rel_err(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def check(name, build, tensors):
    """build()는 스칼라 손실 Tensor를 만든다. tensors의 모든 기울기를 비교해 최대 상대 오차 반환."""
    for t in tensors:
        t.grad = None
    build().backward()
    bp = [t.grad.copy() for t in tensors]
    err = max(rel_err(g, numeric_grad(lambda: float(build().data), t.data)) for g, t in zip(bp, tensors))
    ok = err <= TOL
    print(f"[{'PASS' if ok else 'FAIL'}] {name} 상대 오차 {err:.1e} (허용 {TOL:.0e})")
    return ok, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    rng = np.random.default_rng(ap.parse_args().seed)

    x = Tensor(rng.standard_normal((4, 5)), requires_grad=True)
    up = rng.standard_normal((4, 3))              # 출력마다 다른 upstream gradient
    results = []

    lin = Linear(5, 3, "he", rng)
    lin.b.data = rng.standard_normal((1, 3))      # 편향 기울기도 검증
    results.append(check("Linear", lambda: (lin(x) * up).sum(), [x, lin.W, lin.b]))

    # ReLU: 차분 구간(±H)이 0을 넘지 않도록 |x| >= 0.1 인 입력만 사용
    xr = rng.standard_normal((4, 3))
    xr = Tensor(np.sign(xr) * (np.abs(xr) + 0.1), requires_grad=True)
    results.append(check("ReLU", lambda: (relu(xr) * up).sum(), [xr]))

    xs = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    results.append(check("Sigmoid", lambda: (sigmoid(xs) * up).sum(), [xs]))
    results.append(check("Softmax", lambda: (softmax(xs) * up).sum(), [xs]))

    labels = rng.integers(0, 3, size=4)
    results.append(check("CrossEntropy", lambda: cross_entropy(xs, labels), [xs]))

    # x = 0 에서 ReLU 역전파 값 따로 확인 (정의: 0)
    z = Tensor(np.zeros((1, 3)), requires_grad=True)
    relu(z).sum().backward()
    print(f"[INFO] ReLU x=0 역전파 기울기 = {z.grad.ravel().tolist()} (0으로 정의)")

    n_ok = sum(ok for ok, _ in results)
    print(f"{n_ok}/{len(results)} 항목 통과, 최대 상대 오차 {max(e for _, e in results):.1e}")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
