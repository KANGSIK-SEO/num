# num — NumPy로 만든 자동 미분 엔진과 학습 실험

PyTorch 없이 NumPy만으로 Tensor와 자동 미분, 레이어, AdamW, 학습률 스케줄, 클리핑을 구현했다. 이 엔진으로 XOR와 손글씨 숫자(8×8)를 학습한다.

- 검증: [verification_report.md](verification_report.md)
- 실험: [experiment_report.md](experiment_report.md), [training_config.csv](training_config.csv), `logs/`, `figures/`

## 설치

```bash
pip install -r requirements.txt     # Python 3.10+, numpy / matplotlib / scikit-learn
```

matplotlib은 그래프 저장(`make_figures.py`)에만, scikit-learn은 `load_digits` 데이터 로드에만 쓴다.

## 실행 순서

```bash
python3 gradient_check.py            # 5종 기울기 검증, 통과 시 종료 코드 0 (--seed 로 시드 변경)
python3 adamw_check.py               # AdamW 1단계 손계산 비교
python3 train_xor.py --init he       # XOR (--init zero|random|he)
python3 train_digits.py --init he --run-id he
bash run_experiments.sh              # 초기화 비교 + 학습률 탐색 + 붕괴/조치 + 그래프 (전체 재현, 약 30초)
python3 init_grad_check.py           # 초기화별 파라미터 기울기 노름
```

사용한 시드: 모델 초기화와 미니배치 섞기는 `--seed` (숫자 분류 기본 11, XOR 기본 1), 학습/검증 분할은 0으로 고정, 기울기 검증은 기본 0.

### `train_digits.py` 옵션과 설정표 열

| 옵션 | 설정표 열 | 기본값 |
|---|---|---|
| `--run-id` | run_id (`logs/<run-id>.csv`) | `<init>_lr<lr>` |
| `--optimizer` | optimizer | adamw |
| `--init` | init | he |
| `--lr` | peak_lr | 0.01 |
| `--warmup` | warmup_steps | 90 |
| `--schedule cosine\|constant` | schedule | cosine |
| `--weight-decay` | weight_decay | 0.01 |
| `--clip` (0이면 끔) | clip_norm | 1.0 |
| `--batch-size` | batch_size | 32 |
| `--epochs` | epochs | 20 |
| `--seed` | seed | 11 |
| `--role sweep\|selected\|collapse\|fix\|bonus` | role (주면 설정표에 한 행 추가) | 없음 |

보호 설정을 끄는 방법은 `--warmup 0 --schedule constant --clip 0`이다.

## 모듈 구조

| 파일 | 역할 |
|---|---|
| `tensor.py` | `Tensor`: 연산마다 부모와 `_backward`를 기록해 계산 그래프를 만들고, `backward()`가 위상 정렬 역순으로 연쇄 법칙을 적용한다. 브로드캐스팅된 연산은 `_unbroadcast`가 늘어난 축을 합쳐 입력 shape로 되돌린다. |
| `layer.py` | `Linear`, `relu`, `sigmoid`, `softmax`, `mse`, `cross_entropy`(logit에서 log-sum-exp로 계산), 초기화 `zero / random(N(0,1)) / he(N(0,2/n_in))` |
| `optimizer.py` | `AdamW`, `lr_at`(warmup 후 cosine 또는 constant), `clip_grads`(전역 L2 노름) |
| `train_digits.py` | 정규화(÷16), 80/20 분할, 미니배치 분할과 섞기(`rng.permutation`, 에폭마다), 단계별 로그 기록 |

의존 방향은 `tensor ← layer ← train_*`, `tensor ← optimizer ← train_*` 이다.

## 사용 예시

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

## 구현 메모

- **연쇄 법칙**: 각 연산의 `_backward`는 "출력 기울기 × 국소 미분"을 부모에게 더한다(`_acc`). 예를 들어 행렬 곱 `out = A @ B`이면 `A.grad += out.grad @ B.T`, `B.grad += A.T @ out.grad`이다. 한 텐서가 여러 곳에 쓰이면 기울기가 합쳐진다.
- **가중치 감쇠 대상**: Linear의 가중치 `W`에만 적용하고, 편향 `b`는 제외한다(`AdamW(decay_params=[W...])`).
- **AdamW**: 클리핑한 기울기로 m, v를 갱신하고 bias correction을 한 뒤 갱신한다. 감쇠는 `θ ← θ − lr·λ·θ`로 따로 적용한다.
- **학습률 스케줄**: step < warmup이면 `peak·(step+1)/warmup`, 그 뒤로는 cosine으로 0까지 줄인다. 총 단계 수 = 에폭 × ⌈1438/배치⌉ = 20 × 45 = 900이다.
- **단계별 기록**: `logs/<run-id>.csv` = step, epoch, lr, loss, grad_norm(클리핑 전), clipped
