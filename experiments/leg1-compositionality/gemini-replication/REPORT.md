# Leg 1 Independent Replication Report

## Bootstrap Environment

- `pwd`: `(fresh working directory)`
- `nproc`: `2`
- `python3 --version`: `Python 3.11.2`
- `numpy.__version__`: `2.1.3`

## Experiment Summary

- Pure NumPy implementation (`replication.py`) with manual backpropagation and Adam (`lr=5e-3`, `beta1=0.9`, `beta2=0.999`, `eps=1e-8`, elementwise gradient clip `[-5, 5]`).
- Combos: `(family=6, slot_a=4, slot_b=4)` = 96 combos in lexicographic order.
- Sender: `26 -> 64 tanh -> 8 tanh` (inputs: one-hot `family(6)` + `slot_a(4)` + `slot_b(4)` + 4 nuisance `N(0, 0.15)` + 8 zeros feedback).
- Receiver: `8 -> 64 tanh -> 3 linear heads (6, 4, 4)`.
- Loss: sum of per-factor cross-entropies (batch mean).
- Init: `N(0, 1) * sqrt(1 / fan_in)`, biases zero.
- Channel during training: `z + N(0, 0.02)`, clipped to `[-1, 1]`.
- Population: 4 senders x 4 receivers, 12 trained pairs (`i + j != 3`), round-robin 1 pair/step.
- Training: 1800 steps x batch 64, uniform combo sampling with replacement, fresh nuisance context per episode.
- Split conditions:
  - **S (structured)**: train `(a + b) % 4 != 3` (72 combos), unseen `(a + b) % 4 == 3` (24 combos).
  - **R (random)**: `numpy.random.default_rng(123).permutation(96)`; train first 72, unseen remaining 24.
- Seeds: `0, 1, 2` per condition.
- Evaluation: 12 trained pairs x 200 episodes = 2400 episodes per metric, fresh nuisance context.

## Per-Condition, Per-Seed Results

| Cond | Seed | Seen Exact | Unseen Exact | Unseen int8 Exact | Unseen Null (`z=0`) | Unseen Shuffle | Unseen Family | Unseen `slot_a` | Unseen `slot_b` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 0 | 2400/2400 (1.0000) | 83/2400 (0.0346) | 96/2400 (0.0400) | 0/2400 (0.0000) | 2/2400 (0.0008) | 2400/2400 (1.0000) | 748/2400 (0.3117) | 1175/2400 (0.4896) |
| S | 1 | 2400/2400 (1.0000) | 35/2400 (0.0146) | 41/2400 (0.0171) | 0/2400 (0.0000) | 2/2400 (0.0008) | 2400/2400 (1.0000) | 685/2400 (0.2854) | 839/2400 (0.3496) |
| S | 2 | 2400/2400 (1.0000) | 73/2400 (0.0304) | 60/2400 (0.0250) | 0/2400 (0.0000) | 5/2400 (0.0021) | 2400/2400 (1.0000) | 807/2400 (0.3363) | 802/2400 (0.3342) |
| **S mean** | — | **7200/7200 (1.0000)** | **191/7200 (0.0265)** | **197/7200 (0.0274)** | **0/7200 (0.0000)** | **9/7200 (0.0013)** | **7200/7200 (1.0000)** | **2240/7200 (0.3111)** | **2816/7200 (0.3911)** |
| R | 0 | 2400/2400 (1.0000) | 1958/2400 (0.8158) | 1984/2400 (0.8267) | 29/2400 (0.0121) | 93/2400 (0.0388) | 2143/2400 (0.8929) | 2252/2400 (0.9383) | 2257/2400 (0.9404) |
| R | 1 | 2400/2400 (1.0000) | 2153/2400 (0.8971) | 2166/2400 (0.9025) | 0/2400 (0.0000) | 106/2400 (0.0442) | 2266/2400 (0.9442) | 2391/2400 (0.9963) | 2296/2400 (0.9567) |
| R | 2 | 2400/2400 (1.0000) | 2061/2400 (0.8588) | 2083/2400 (0.8679) | 58/2400 (0.0242) | 96/2400 (0.0400) | 2195/2400 (0.9146) | 2187/2400 (0.9113) | 2392/2400 (0.9967) |
| **R mean** | — | **7200/7200 (1.0000)** | **6172/7200 (0.8572)** | **6233/7200 (0.8657)** | **87/7200 (0.0121)** | **295/7200 (0.0410)** | **6604/7200 (0.9172)** | **6830/7200 (0.9486)** | **6945/7200 (0.9646)** |

## Legs Not Run

- Evaluation on the 4 held-out sender-receiver pairs (`i + j == 3`) was not run (only the 12 trained pairs were evaluated per spec).
- Later replication legs (e.g., feedback-slot protocols, additional architectures, hyperparameter sweeps, or cross-leg comparisons) were not run.
- No timing/elapsed fields are recorded in `results.json`.
