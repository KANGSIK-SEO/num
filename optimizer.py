"""AdamW, 학습률 스케줄(warmup + cosine / constant), 기울기 클리핑."""
import math
import numpy as np


def lr_at(step, peak_lr, warmup, total, schedule):
    """step은 0부터. warmup 동안 선형 증가 후 cosine으로 0까지 감쇠(또는 constant)."""
    if warmup > 0 and step < warmup:
        return peak_lr * (step + 1) / warmup
    if schedule == "constant":
        return peak_lr
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * peak_lr * (1 + math.cos(math.pi * min(1.0, progress)))


def grad_norm(params):
    return math.sqrt(sum(float((p.grad ** 2).sum()) for p in params if p.grad is not None))


def clip_grads(params, max_norm):
    """전역 L2 노름이 max_norm을 넘으면 비율로 줄인다. (클리핑 전 노름, 클리핑 여부) 반환."""
    norm = grad_norm(params)
    clipped = max_norm > 0 and norm > max_norm
    if clipped:
        scale = max_norm / (norm + 1e-12)
        for p in params:
            p.grad = p.grad * scale
    return norm, clipped


class AdamW:
    def __init__(self, params, decay_params=(), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.decay_ids = {id(p) for p in decay_params}   # 가중치만 감쇠, 편향은 제외
        self.b1, self.b2 = betas
        self.eps, self.wd = eps, weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self, lr):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            if id(p) in self.decay_ids:                  # decoupled weight decay
                p.data = p.data - lr * self.wd * p.data
            p.data = p.data - lr * m_hat / (np.sqrt(v_hat) + self.eps)
