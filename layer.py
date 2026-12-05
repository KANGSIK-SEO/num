"""레이어(Linear, ReLU, Sigmoid, Softmax)와 손실 함수(MSE, CrossEntropy), 초기화."""
import numpy as np
from tensor import Tensor


def init_weight(n_in, n_out, method, rng):
    if method == "zero":
        return np.zeros((n_in, n_out))
    if method == "random":   # 표준정규분포 N(0, 1)
        return rng.standard_normal((n_in, n_out))
    if method == "he":       # N(0, 2/n_in)
        return rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
    raise ValueError(method)


class Linear:
    def __init__(self, n_in, n_out, init="he", rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = Tensor(init_weight(n_in, n_out, init, rng), requires_grad=True)
        self.b = Tensor(np.zeros((1, n_out)), requires_grad=True)   # 편향은 0으로 시작

    def __call__(self, x):
        return x @ self.W + self.b          # b는 (1, n_out) → 배치로 브로드캐스팅

    def parameters(self):
        return [self.W, self.b]


def relu(x):
    out = Tensor(np.maximum(x.data, 0), _parents=(x,))

    def _backward():
        x._acc(out.grad * (x.data > 0))     # x = 0에서의 기울기는 0으로 정의
    out._backward = _backward
    return out


def sigmoid(x):
    s = 1.0 / (1.0 + np.exp(-x.data))
    out = Tensor(s, _parents=(x,))

    def _backward():
        x._acc(out.grad * s * (1 - s))
    out._backward = _backward
    return out


def softmax(x):
    z = x.data - x.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    s = e / e.sum(axis=1, keepdims=True)
    out = Tensor(s, _parents=(x,))

    def _backward():
        g = out.grad
        x._acc(s * (g - (g * s).sum(axis=1, keepdims=True)))   # 야코비안-벡터 곱
    out._backward = _backward
    return out


def mse(pred, target):
    return ((pred - target) ** 2).mean()


def cross_entropy(logits, labels):
    """logit에서 바로 계산: log-sum-exp로 overflow를 막는다. labels는 정수 클래스."""
    z = logits.data
    m = z.max(axis=1, keepdims=True)
    lse = m + np.log(np.exp(z - m).sum(axis=1, keepdims=True))
    n = z.shape[0]
    loss = (lse[:, 0] - z[np.arange(n), labels]).mean()
    out = Tensor(loss, _parents=(logits,))

    def _backward():
        p = np.exp(z - lse)
        p[np.arange(n), labels] -= 1
        logits._acc(out.grad * p / n)
    out._backward = _backward
    return out
