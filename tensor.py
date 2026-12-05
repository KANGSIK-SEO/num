"""Tensor + 자동 미분 엔진 (NumPy only).

연산마다 부모 텐서와 _backward 클로저를 기록해 계산 그래프를 동적으로 만든다.
backward()는 위상 정렬 역순으로 _backward를 호출해 연쇄 법칙을 적용한다.
"""
import numpy as np


def _unbroadcast(grad, shape):
    """브로드캐스팅으로 늘어난 축을 합쳐 원래 입력 shape로 되돌린다."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, requires_grad=False, _parents=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.requires_grad = requires_grad
        self._parents = _parents
        self._backward = lambda: None

    shape = property(lambda self: self.data.shape)

    def __repr__(self):
        return f"Tensor({self.data}, grad={self.grad})"

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def _acc(self, g):
        if self.requires_grad or self._parents:
            self.grad = g if self.grad is None else self.grad + g

    # ---------- 사칙연산 ----------
    def __add__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data + other.data, _parents=(self, other))

        def _backward():
            self._acc(_unbroadcast(out.grad, self.shape))
            other._acc(_unbroadcast(out.grad, other.shape))
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data * other.data, _parents=(self, other))

        def _backward():
            self._acc(_unbroadcast(out.grad * other.data, self.shape))
            other._acc(_unbroadcast(out.grad * self.data, other.shape))
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __truediv__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data / other.data, _parents=(self, other))

        def _backward():
            self._acc(_unbroadcast(out.grad / other.data, self.shape))
            other._acc(_unbroadcast(-out.grad * self.data / other.data ** 2, other.shape))
        out._backward = _backward
        return out

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._wrap(other) - self

    def __rtruediv__(self, other):
        return self._wrap(other) / self

    def __pow__(self, p):
        out = Tensor(self.data ** p, _parents=(self,))

        def _backward():
            self._acc(out.grad * p * self.data ** (p - 1))
        out._backward = _backward
        return out

    # ---------- 행렬 곱 ----------
    def __matmul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data @ other.data, _parents=(self, other))

        def _backward():
            self._acc(out.grad @ other.data.T)
            other._acc(self.data.T @ out.grad)
        out._backward = _backward
        return out

    # ---------- 원소별 함수 / 축소 ----------
    def exp(self):
        out = Tensor(np.exp(self.data), _parents=(self,))

        def _backward():
            self._acc(out.grad * out.data)
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), _parents=(self,))

        def _backward():
            self._acc(out.grad / self.data)
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), _parents=(self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape).copy())
        out._backward = _backward
        return out

    def mean(self):
        return self.sum() / self.data.size

    # ---------- 역전파 ----------
    def backward(self, grad=None):
        order, seen = [], set()

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._parents:
                visit(p)
            order.append(t)
        visit(self)
        self.grad = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float64)
        for t in reversed(order):
            t._backward()
