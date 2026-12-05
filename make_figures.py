"""logs/*.csv 로 그래프 저장: init_compare.png, lr_collapse.png"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(run):
    with open(f"logs/{run}.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


os.makedirs("figures", exist_ok=True)

# 초기화 비교: 에폭별 평균 학습 Loss
plt.figure(figsize=(6, 4))
for init in ["zero", "random", "he"]:
    d = read(f"init_{init}")
    ep = sorted(set(d["epoch"]))
    mean = [sum(l for l, e in zip(d["loss"], d["epoch"]) if e == x) /
            sum(1 for e in d["epoch"] if e == x) for x in ep]
    plt.plot(ep, mean, marker="o", ms=3, label=init)
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("train loss (epoch mean)")
plt.title("Init comparison (digits)"); plt.legend(); plt.tight_layout()
plt.savefig("figures/init_compare.png", dpi=120)

# 붕괴 vs 보호 설정: 단계별 Loss, grad norm (앞 300단계)
fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
for run, label in [("collapse", "lr0.3 protection OFF"), ("lr0.3", "lr0.3 protection ON"),
                   ("fix_warmup", "lr0.3 fix: warmup only")]:
    d = read(run)
    n = 300
    ax[0].plot(d["step"][:n], d["loss"][:n], label=label, lw=1)
    ax[1].plot(d["step"][:n], d["grad_norm"][:n], label=label, lw=1)
ax[0].set_ylabel("loss"); ax[0].set_yscale("log"); ax[0].legend()
ax[1].set_ylabel("grad L2 norm (before clip)"); ax[1].set_yscale("log"); ax[1].set_xlabel("step")
fig.suptitle("High-LR collapse diagnosis"); fig.tight_layout()
fig.savefig("figures/lr_collapse.png", dpi=120)
print("saved figures/init_compare.png, figures/lr_collapse.png")
