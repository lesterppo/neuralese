# Neuralese ensemble distillation into single adapter (2027-01-01 HKT)

Peter chose distill ensemble into single adapter after valavg: logit ensemble all5 445/512=86.91% (5x forwards), top3 432/512=84.38%, best single seed123 262/512=51.17%, median seed999 120/512=23.44%, weight averaging 0/512. Prereg amendment 2027-01-01 bars X1-X6 written before any distill run. Teacher = all5 mean-log-prob ensemble, soft targets precomputed once on training-distribution pool only (held combos excluded, templates 0-2, prefix 64D), top-64 mean log-prob per answer token, KD T=2 truncated-renormalized (approximation stated), loss 0.7*KD+0.3*hard CE, FP32+no_tanh, full 64D z (no prefix masking in KD phase), bs64 cap1000 steps, lr peak 3e-4 cosine, val256 seed12345/100 steps selection, test512 seed99 once for selected.

## Compute
Kaggle lesteryannes quota before: used 26:09:15/30h (3:50:45 left); after: used 28:25:30/30h (1:34:30 left, >=1h reserve kept). Colab free T4 first: provisioned attempt2 (fallback account), controls/bandwidth + teacher pool (13112, 1458.5s) done there; student phase2 OOM at bs64 (fixed microbatch 2x32), session then lost mid-rerun (registry pruned by status call, session stopped, primary account restored). Kaggle fallback: student A kernel v1 283/512 but outputs written to /content (not retrieved, log only); kernel v2 phase23 (A rerun + B, WORK=/kaggle/working/distill) retrieved adapters/results; A replicated exactly (283/512, best adapter sha256 identical to v1 log). Test512 for A therefore touched twice with identical recipe/seed/selection, disclosed.

## Ensemble controls + bandwidth (phase1 run1, n=256 seed99)
- ensemble_null256: 0/256=0.00% fields [0.3047, 0.0078, 0.0, 0.0, 0.0]
- ensemble_shuffle256: 5/256=1.95% fields [0.2617, 0.0352, 0.0586, 0.043, 0.2734]
- ensemble_bandwidth4_256: 6/256=2.34% fields [0.9961, 0.2344, 0.2617, 0.4922, 0.7148]
- ensemble_bandwidth8_256: 19/256=7.42% fields [0.9961, 0.4062, 0.2656, 0.7305, 0.8984]
- ensemble_bandwidth16_256: 184/256=71.88% fields [1.0, 0.832, 0.918, 0.957, 0.9805]
- ensemble_bandwidth32_256: 212/256=82.81% fields [1.0, 0.8828, 0.9805, 0.9883, 0.9766]
- ensemble_bandwidth64_256: 223/256=87.11% fields [1.0, 0.9062, 0.9922, 0.9922, 0.9805]
Phase1 run1 then OOM in teacher precompute (encode graph retained; controls/bandwidth banked above). Fix: teacher under no_grad + detach; phase1t rerun teacher-only, controls not rerun.

## Teacher pool
- rate: {'elapsed_512_s': 52.6, 'proj_full_min': 22.4, 'target_n': 13112, 'truncated': None}
- pool: {'full_train_combos': 13112, 'pool_n': 13112, 'topk': 64, 'teacher_tok_acc': 1.0, 'teacher_forced_seq_exact': 1.0, 'truncated': None, 'seconds': 1458.5, 'file': 'teacher_pool.pt', 'bytes': 50627021, 'sha256': 'fb2057c9e27b70a5b7f5c67a9a965ee570e32668050bad75cda832671fc9ede4'}

## Student A init seed123
- A_seed123_ckpt0_val256: 137/256=53.52% fields [0.9922, 0.6836, 0.8281, 0.8789, 0.9766]
- A_seed123_ckpt100_val256: 134/256=52.34% fields [1.0, 0.6797, 0.8242, 0.8711, 0.9922]
- A_seed123_ckpt200_val256: 145/256=56.64% fields [1.0, 0.7109, 0.8438, 0.8867, 0.9961]
- A_seed123_ckpt300_val256: 148/256=57.81% fields [1.0, 0.7227, 0.8398, 0.8984, 0.9922]
- A_seed123_ckpt400_val256: 145/256=56.64% fields [1.0, 0.7188, 0.8242, 0.9023, 0.9922]
- A_seed123_ckpt500_val256: 145/256=56.64% fields [1.0, 0.7188, 0.8359, 0.8945, 0.9961]
- A_seed123_ckpt600_val256: 137/256=53.52% fields [1.0, 0.6914, 0.8164, 0.8906, 0.9961]
- A_seed123_ckpt700_val256: 148/256=57.81% fields [1.0, 0.7266, 0.8203, 0.8945, 0.9961]
- A_seed123_selected_null256: 0/256=0.00% fields [0.3047, 0.0234, 0.0234, 0.0703, 0.207]
- A_seed123_selected_shuffle256: 4/256=1.56% fields [0.2969, 0.0352, 0.0781, 0.0742, 0.2656]
- A_seed123_selected_test512: 283/512=55.27% fields [1.0, 0.7402, 0.8086, 0.8887, 0.9844]
- A_seed123_train: {'init': 'adapter_sr_s123.pt', 'steps_done': 700, 'stop': 'plateau', 'lr_peak': 0.0003, 'kd_w': 0.7, 'temp': 2.0, 'topk': 64, 'best_val_step': 300, 'best_val_n256': 148, 'loss_first10': 0.0602, 'mean_loss_last50': 0.0111, 'mean_kd_last50': 0.0157, 'mean_hard_last50': 0.0003, 'nonfinite': 0, 'seconds': 2216.1, 'best_file': 'adapter_distill_A_seed123_best.pt', 'best_sha256': '9b7004a040bd2974539f84b09689ec6191c6ee682c5f1850520a6258dc02dedb', 'last_file': 'adapter_distill_A_seed123_last.pt', 'last_sha256': '6180f6d01295768268aa8af66ec9d6f60cd7de3e9a07381efb4323c69b257986'}

## Student B init seed999
- B_seed999_ckpt0_val256: 67/256=26.17% fields [0.918, 0.6641, 0.7266, 0.7227, 0.5352]
- B_seed999_ckpt100_val256: 76/256=29.69% fields [0.9297, 0.6641, 0.75, 0.7812, 0.5195]
- B_seed999_ckpt200_val256: 84/256=32.81% fields [0.9375, 0.6836, 0.7969, 0.7812, 0.543]
- B_seed999_ckpt300_val256: 87/256=33.98% fields [0.9531, 0.6992, 0.8125, 0.7734, 0.5391]
- B_seed999_ckpt400_val256: 86/256=33.59% fields [0.9492, 0.7227, 0.7969, 0.8008, 0.5586]
- B_seed999_ckpt500_val256: 94/256=36.72% fields [0.9531, 0.7344, 0.8516, 0.7969, 0.5586]
- B_seed999_ckpt600_val256: 85/256=33.20% fields [0.9531, 0.7305, 0.8438, 0.8008, 0.5117]
- B_seed999_ckpt700_val256: 90/256=35.16% fields [0.9531, 0.7227, 0.8516, 0.7852, 0.5273]
- B_seed999_ckpt800_val256: 85/256=33.20% fields [0.9531, 0.7344, 0.8438, 0.793, 0.5156]
- B_seed999_ckpt900_val256: 88/256=34.38% fields [0.9531, 0.7422, 0.8555, 0.8008, 0.5352]
- B_seed999_selected_null256: 0/256=0.00% fields [0.2578, 0.0234, 0.0195, 0.0508, 0.2969]
- B_seed999_selected_shuffle256: 4/256=1.56% fields [0.3008, 0.0273, 0.0781, 0.082, 0.3008]
- B_seed999_selected_test512: 160/512=31.25% fields [0.9355, 0.6777, 0.791, 0.7559, 0.5371]
- B_seed999_train: {'init': 'adapter_sr_s999.pt', 'steps_done': 900, 'stop': 'plateau', 'lr_peak': 0.0003, 'kd_w': 0.7, 'temp': 2.0, 'topk': 64, 'best_val_step': 500, 'best_val_n256': 94, 'loss_first10': 0.0681, 'mean_loss_last50': 0.0105, 'mean_kd_last50': 0.0148, 'mean_hard_last50': 0.0003, 'nonfinite': 0, 'seconds': 2860.5, 'best_file': 'adapter_distill_B_seed999_best.pt', 'best_sha256': '35f31e8ae5b62d993e3506e6a118295dab99e71ebfe2b1bc5dda596aae18aa7e', 'last_file': 'adapter_distill_B_seed999_last.pt', 'last_sha256': '15005f3c5e36195c32fc21d01aa8315080d904a44a0c61455bc658933af20f90'}

## Bars X1-X6 (missed = missed)
- X1 primary A >=65% (333/512): **MISS** — 283/512=55.27%
- X2 stretch >=75% (384/512): **MISS**; >=80% (410/512): **MISS** — 283/512
- X3 A >262/512 best single: **PASS** — 283/512
- X4 controls <=2% n=256: ensemble null 0/256=0.00% fields [0.3047, 0.0078, 0.0, 0.0, 0.0], shuffle 5/256=1.95% fields [0.2617, 0.0352, 0.0586, 0.043, 0.2734]; student A null 0/256=0.00% fields [0.3047, 0.0234, 0.0234, 0.0703, 0.207], shuffle 4/256=1.56% fields [0.2969, 0.0352, 0.0781, 0.0742, 0.2656]: **PASS**
- X5 ensemble bandwidth exact/256 at 4/8/16/32/64D: [6, 19, 184, 212, 223] (monotonic: True)
- X6 arm B: 160/512 vs median 120/512 and best single 262/512

## Verdict / boundaries
General-use readiness remains YELLOW unless X1 passes with controls: synthetic 5-field task, held combos, stranger/open-ended unproven. Ensemble 86.91% remains 5-adapter inference unless a single distilled adapter matches it on test512. Adapters/results hashes above; student adapters local only (~34MB each, not vendored), teacher pool local only. Files vendored colab/: driver_distill.py, results-distill-phase1/1t/23.json (as available).
