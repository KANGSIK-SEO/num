#!/usr/bin/env bash
# 전체 실험 재현: 설정표, logs/, figures/ 를 새로 만든다.
set -e
cd "$(dirname "$0")"
rm -rf logs figures training_config.csv
mkdir -p results

# 1) 초기화 비교 (He 초기화, 기본 설정)
for init in zero random he; do
  python3 train_xor.py --init $init      > results/xor_$init.txt
  python3 train_digits.py --init $init --run-id init_$init > results/digits_$init.txt
done

# 2) 최고 학습률 탐색 (He, AdamW, seed 11, 나머지 기본값)
for lr in 0.0003 0.001 0.003 0.01 0.03 0.1 0.3 1.0; do
  role=sweep; [ "$lr" = "0.03" ] && role=selected
  python3 train_digits.py --lr $lr --run-id lr$lr --role $role > results/lr$lr.txt
done

# 3) 붕괴 재현: lr 0.3 에서 보호 설정(warmup, cosine, 클리핑) 모두 끔
python3 train_digits.py --lr 0.3 --warmup 0 --schedule constant --clip 0 --run-id collapse --role collapse > results/collapse.txt

# 4) 조치: collapse 설정에서 warmup 만 90으로 되돌림
python3 train_digits.py --lr 0.3 --warmup 90 --schedule constant --clip 0 --run-id fix_warmup --role fix > results/fix_warmup.txt

python3 make_figures.py
