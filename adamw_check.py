"""AdamW 1단계 갱신을 손계산 값과 비교 (verification_report.md 에 기록).
θ=1.0, g=0.5, lr=0.1, β1=0.9, β2=0.999, eps=1e-8, λ=0.01
손계산: m=0.05, v=0.00025, m̂=0.5, v̂=0.25, Adam항 = 0.1*0.5/(0.5+1e-8) ≈ 0.1
        감쇠 = 0.1*0.01*1.0 = 0.001  →  θ' = 1.0 - 0.001 - 0.1 = 0.899
"""
import numpy as np
from tensor import Tensor
from optimizer import AdamW

p = Tensor(np.array([1.0]), requires_grad=True)
opt = AdamW([p], decay_params=[p], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
p.grad = np.array([0.5])
opt.step(lr=0.1)
hand = 1.0 - 0.1 * 0.01 * 1.0 - 0.1 * 0.5 / (np.sqrt(0.25) + 1e-8)
print(f"m={opt.m[0][0]:.6f} v={opt.v[0][0]:.8f}")
print(f"code θ'={p.data[0]:.10f} hand θ'={hand:.10f} abs err={abs(p.data[0]-hand):.1e}")
