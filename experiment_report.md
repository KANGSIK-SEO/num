# 실험 리포트

공통 설정: 숫자 분류 64 → 64(ReLU) → 10, AdamW, 최고 학습률 0.01, warmup 90단계, cosine 감쇠, weight decay 0.01(가중치만), 클리핑 1.0, 배치 32, 20에폭, 시드 11.
데이터: 픽셀을 16으로 나눠 [0, 1]로 정규화, 시드 0으로 섞은 뒤 학습 1438장과 검증 359장(80/20)으로 나눔.
전체 재현: `bash run_experiments.sh` (원본 출력은 `results/`에 있음)

## 1. 초기화 비교

### He 초기화 (정상 학습)

```
$ python3 train_xor.py --init he
epoch 0 loss 0.2589
epoch 250 loss 0.0004
epoch 500 loss 0.0001
epoch 999 loss 0.0000
predictions: [0.012, 0.996, 0.997, 0.002]
final loss: 0.0000

$ python3 train_digits.py --init he --run-id init_he
epoch 1 loss 2.1118 val loss 1.1201 val accuracy 0.847
epoch 2 loss 0.5450 val loss 0.2563 val accuracy 0.950
epoch 5 loss 0.1029 val loss 0.1087 val accuracy 0.969
epoch 10 loss 0.0418 val loss 0.0892 val accuracy 0.969
epoch 20 loss 0.0165 val loss 0.0598 val accuracy 0.986
final val loss: 0.0598
final val accuracy: 0.986
```

### Zero 초기화 (학습이 거의 진행되지 않음)

```
$ python3 train_xor.py --init zero
epoch 0 loss 0.2500
epoch 250 loss 0.2500
epoch 500 loss 0.2500
epoch 999 loss 0.2500
predictions: [0.5, 0.5, 0.5, 0.5]
final loss: 0.2500

$ python3 train_digits.py --init zero --run-id init_zero
epoch 1 loss 2.3028 val loss 2.3033 val accuracy 0.078
epoch 2 loss 2.3033 val loss 2.3052 val accuracy 0.092
epoch 5 loss 2.3036 val loss 2.3071 val accuracy 0.078
epoch 10 loss 2.3027 val loss 2.3078 val accuracy 0.078
epoch 20 loss 2.3020 val loss 2.3071 val accuracy 0.078
final val loss: 2.3071
final val accuracy: 0.078
```

### 에폭별 학습 Loss (그 에폭 배치 Loss 평균), `figures/init_compare.png`

| 에폭 | Zero | Random N(0,1) | He |
|---|---|---|---|
| 1 | 2.3028 | 28.5025 | 2.1118 |
| 2 | 2.3033 | 5.5426 | 0.5450 |
| 5 | 2.3036 | 0.2355 | 0.1029 |
| 10 | 2.3027 | 0.0407 | 0.0418 |
| 20 | 2.3020 | 0.0057 | 0.0165 |
| 최종 검증 정확도 | 0.078 | 0.953 | **0.986** |

### 기울기 노름으로 본 원인

`logs/init_*.csv`의 단계별 grad_norm 평균은 1에폭 기준 Zero 0.164, Random 13.231, He 1.195이다. Zero도 전역 노름이 0이 아니라서, 대칭 여부는 파라미터별 노름으로 따로 확인했다(`python3 init_grad_check.py`, 첫 미니배치).

```
zero   W1=0.000e+00 b1=0.000e+00 W2=0.000e+00 b2=8.615e-02 | 은닉유닛별 W1 기울기 노름 표준편차=0.000e+00
random W1=9.251e+00 b1=2.743e+00 W2=9.366e+00 b2=4.416e-01 | 은닉유닛별 W1 기울기 노름 표준편차=8.020e-01
he     W1=7.701e-01 b1=1.837e-01 W2=6.611e-01 b2=1.362e-01 | 은닉유닛별 W1 기울기 노름 표준편차=5.776e-02
```

- **Zero (대칭성 문제)**: 모든 가중치가 0이면 은닉 출력이 전부 0이다. 그래서 W2의 기울기(= 은닉 출력ᵀ × 상위 기울기)가 0이다. ReLU 입력도 0이라 그 아래로 전달되는 기울기도 0이다. 전역 노름 0.16은 출력 편향 b2 하나에서만 나온 값이다. b2만 학습되니 모델은 클래스 비율에 맞춘 상수 출력밖에 못 내고, Loss는 ln 10 ≈ 2.30에 머문다. XOR도 출력이 0.5로 고정돼 MSE 0.25에서 멈췄다. 은닉 유닛이 64개여도 모두 똑같아서(유닛별 노름 표준편차 0) 사실상 유닛 하나와 같다.
- **Random N(0,1)**: 분산이 1이라 64개 입력이 합쳐지면 logit 크기가 매우 커진다. 1에폭 Loss 28.5, 기울기 노름 13.2(He의 약 11배)가 그 증거로, 폭주에 가까운 상태다. 클리핑(1.0)과 AdamW가 갱신 크기를 막아 결국 학습은 되지만, 출발이 나빠 검증 Loss 0.140으로 He(0.060)보다 과적합이 크다.
- **He N(0, 2/n_in)**: ReLU가 절반을 0으로 만드는 것을 고려해 층마다 활성값 분산을 유지한다. 기울기 노름이 1 근처에서 시작해 소실도 폭주도 없이 전파되고, 유닛별 노름이 서로 달라 대칭도 깨진다. 그래서 가장 빠르고 가장 좋다.

## 2. 학습률 탐색 (`training_config.csv`)

He 초기화, 시드 11, AdamW에 나머지는 기본값으로 고정하고 최고 학습률만 바꿨다(0.0003 ~ 1.0, 약 3300배, 로그 간격 8개).

| peak_lr | 최종 검증 Loss | 최종 검증 정확도 | role |
|---|---|---|---|
| 0.0003 | 0.8577 | 0.869 | sweep |
| 0.001 | 0.2287 | 0.961 | sweep |
| 0.003 | 0.1018 | 0.981 | sweep |
| 0.01 | 0.0598 | 0.986 | sweep |
| **0.03** | **0.0521** | **0.989** | **selected** |
| 0.1 | 0.0557 | 0.986 | sweep |
| 0.3 | 0.1821 | 0.967 | sweep |
| 1.0 | 2.3063 | 0.078 | sweep |

**선택: 0.03.** 검증 Loss가 가장 낮고(0.0521) 정확도도 가장 높다(0.989). 최선값이 범위 끝이 아니라 가운데에 있으니 범위는 충분하다. 0.01과 0.1도 정확도는 0.986으로 비슷해서 0.03은 넓고 평평한 좋은 구간의 가운데다. 그래서 시드가 바뀌어도 안전한 값으로 판단했다. 0.3부터 Loss가 다시 커지고, 1.0에서는 학습이 완전히 실패한다.

## 3. 높은 학습률 붕괴와 진단 (`figures/lr_collapse.png`)

후보 0.3: 보호 설정(warmup, cosine, 클리핑)을 모두 끈 실행은 0.359(< 0.70), 켠 실행은 0.967(≥ 0.75)이다. 그래서 **붕괴 학습률 = 0.3**으로 정했다. NaN이나 inf는 없었고, Loss가 커진 뒤 높은 값(약 1.5)에 머무는 형태의 붕괴다.

```
$ python3 train_digits.py --lr 0.3 --warmup 0 --schedule constant --clip 0 --run-id collapse --role collapse
final val loss: 1.5547
final val accuracy: 0.359

$ head -7 logs/collapse.csv
step,epoch,lr,loss,grad_norm,clipped
0,1,0.300000,2.730465,1.759374,0
1,1,0.300000,35.021446,15.549985,0
2,1,0.300000,17.226876,13.874443,0
3,1,0.300000,5.505523,7.726982,0
4,1,0.300000,3.538653,4.073307,0
5,1,0.300000,2.536291,2.115411,0

$ python3 train_digits.py --lr 0.3 --run-id lr0.3        # 보호 설정 켬
final val loss: 0.1821
final val accuracy: 0.967

$ head -7 logs/lr0.3.csv
step,epoch,lr,loss,grad_norm,clipped
0,1,0.003333,2.730465,1.759374,1
1,1,0.006667,2.631959,1.294396,1
2,1,0.010000,2.505443,1.508901,1
3,1,0.013333,2.355465,1.364742,1
4,1,0.016667,2.147426,1.280234,1
5,1,0.020000,2.062189,1.627328,1
```

**진단.** 기울기 노름이 처음 급증한 곳은 **step 1**이다(1.76 → 15.55, lr 0.3, Loss 2.73 → 35.0). Adam은 첫 단계에서 m̂/√v̂ ≈ ±1이라 모든 파라미터가 기울기 크기와 상관없이 약 lr(=0.3)만큼 움직인다. 가중치 크기가 약 0.18(He, √(2/64))인데 0.3을 한 번에 더하면 logit이 크게 튀어 Loss가 35로 뛴다. 이후에도 lr이 0.3으로 고정되어 줄지 않으므로 갱신이 계속 최적점을 넘나들고, Loss는 1.5 근처에서 회복하지 못한다(ReLU 유닛이 대량으로 죽었을 가능성도 있으나 이번에는 측정하지 않음). 보호 설정을 켠 실행은 같은 step에서 lr이 0.0067뿐이고, 클리핑도 걸려 노름이 1~2 사이에 머문다. 이 실행의 첫 급증은 lr이 정점(0.297)에 거의 도달한 step 143(0.75 → 4.06)이지만, 클리핑과 이후 cosine 감쇠 덕에 바로 회복한다.

## 4. 조치: warmup만 되돌림 (`fix` 행)

collapse 설정에서 warmup만 90으로 바꿨다(constant, 클리핑 0은 그대로).

```
$ python3 train_digits.py --lr 0.3 --warmup 90 --schedule constant --clip 0 --run-id fix_warmup --role fix
final val loss: 1.1802
final val accuracy: 0.515
```

- **안정성**: 초반 폭발이 사라졌다. 최대 기울기 노름은 15.55에서 4.30으로 줄었고, step 1의 Loss 35 같은 급등도 없다.
- **최종 성능**: 0.359에서 0.515로 올랐지만 0.75에는 못 미친다. warmup 직전인 step 50(lr 0.17)에서 노름이 0.76 → 3.92로 처음 급증한다. warmup이 끝난 뒤에도 0.3을 줄이지 않고 계속 쓰니(constant) 진동이 이어진다.
- **해석**: warmup은 "출발 직후의 폭발"만 막는다. 0.3이라는 정점 자체가 이 모델에 너무 커서 끝까지 유지하면 수렴하지 못한다. 보호 설정을 모두 켠 실행(0.967)과 비교하면, 남은 차이는 cosine 감쇠(후반에 lr을 줄여 수렴)와 클리핑(급증 단계의 갱신 제한)이 메운다고 볼 수 있다. 최종 설정은 붕괴 경계에서 한 단계 떨어진 0.03(selected)으로 둔다.
