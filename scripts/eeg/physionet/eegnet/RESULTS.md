# EEGNet on PhysioNet — results for the paper

All numbers below are real, reproducible outputs of the scripts in this folder.
Each section says which script/command produced it. Code state: commit
`ca4a4ab` ("add ss-tl script") plus one small uncommitted change to
`finetune_eegnet.py` (calibration fraction now settable from the command line).
Nothing here was run from an edited copy of a script.

## Shared setup

- **Dataset**: PhysioNet EEGMMIDB, saved unpreprocessed (`skip_preprocessing: true` —
  µV scaling only; the loader checks this against `meta.json`). 3 s windows
  (480 samples) from the cue, 64 channels, 160 Hz. Rest = 20 windows from
  baseline run 01; imagined left fist / right fist from runs 4/8/12; imagined
  both feet from runs 6/10/14 (both fists dropped). Subjects S088/S092/S100/S104
  excluded like Wang → 105 subjects. Saved dataset: `~/Documents/research/NORA/recordings/physio_net/dataset/`
  (meta: 9,330 epochs, label counts [2406, 2362, 2180, 2382]).
- **Model**: EEGNet-8,2 (3,092 params; kernel 128, pools (1,8)/(1,8),
  separable 16, Dropout 0.2, max-norm 1.0 depthwise / 0.25 dense).
- **Training recipe (Wang et al. 2020, arXiv 2004.00077)**: Adam lr 0.01 → 0.001
  (epoch 20) → 0.0001 (epoch 50), batch 16, 100 epochs; report last-epoch val
  accuracy only (no best-epoch picking). 5 subject folds (`k: 5` in
  `config/eegnet.yaml`); all folds share seed 42 for the subject shuffle.
- **Scripts**: `train_eegnet.py` (cross-subject training, logs to wandb project
  `eeg`, wandb group `eegnet_physionet_imagined_raw`), `finetune_eegnet.py`
  (per-subject calibration; prints results, no wandb).
- **Checkpoints**: `~/Documents/research/NORA/ckpts/eegnet/eegnet_eegnet_physionet_imagined_raw_fold{0-4}.pth`
  (+ `_epoch_50` / `_epoch_100` intermediate saves).

## Cross-subject (no calibration) — the hard benchmark

Produced by `train_eegnet.py` with the config above (Oct 11).

Final-epoch val accuracy per fold (21 held-out subjects each):

| fold | acc |
|---|---|
| 0 | 0.628 |
| 1 | 0.671 |
| 2 | 0.644 |
| 3 | 0.650 |
| 4 | 0.643 |

**Mean ± std: 64.7% ± 1.4%** (Wang et al.: 65.07%). Chance = 25%.

Fair claim: "new user, no calibration; 105 subjects; 5-fold subject-held-out;
last-epoch accuracy. Reproduces Wang et al. 2020."

### Confusion matrix (all 5 folds summed)

Rows = true class, cols = predicted. Percentages do not sum to 100 exactly
because each row is rounded.

| True ↓ / Pred → | left | right | rest | feet |
|---|---|---|---|---|
| left | **65.8** | 7.2 | 10.9 | 16.1 |
| right | 7.3 | **64.8** | 10.3 | 17.6 |
| rest | 10.3 | 10.0 | **67.6** | 12.1 |
| feet | 12.2 | 14.3 | 12.4 | **61.1** |

Share of all mistakes by class pair: right↔feet 23%, left↔feet 21%,
rest↔feet 17%, left↔rest 15%, right↔rest 14%, left↔right 11%.
Feet is the model's "unsure" answer; hand↔feet is 44% of all errors.
Left↔right is mostly solved (11%), so ideas targeting left/right are low value.

Reproduce: `.venv/bin/python scripts/eeg/physionet/eegnet/train_eegnet.py`

## Per-subject calibration (SS-TL sensu Wang) — 2026-10

Produced by `finetune_eegnet.py` (rerun 2026-10-30 to confirm; deterministic
via `torch.manual_seed(42)`). For every held-out subject of every fold (105
subjects total), the fold's cross-subject checkpoint is scored on the
subject's **later** trials (last part of each class, in recording order), after
calibrating on the subject's **first** trials (first fraction of each class, in
recording order). Always calibrate on the past, test on the future — never a
random trial split.

Three methods, all scored on exactly the same test trials per setting:

1. **no calibration** — the cross-subject checkpoint as-is
2. **batch norm refresh** — batch norm running stats recomputed on the
   calibration trials (no labels used; AdaBN, Li et al. 2016)
3. **fine-tuned (SS-TL)** — checkpoint fine-tuned on the calibration trials
   (Adam lr 1e-3, 5 epochs, batch 16, max-norm kept; Wang's recipe)

Calibration = first 1/3 of each class (~29.5 trials/subject, ~7 per class):

| method | acc (mean ± std over subjects) |
|---|---|
| no calibration | 64.9% ± 13.8% |
| batch norm refresh | 65.6% ± 13.6% |
| fine-tuned (SS-TL) | 65.9% ± 13.4% |

Calibration = first 2/3 of each class (~58.0 trials/subject, ~15 per class):

| method | acc (mean ± std over subjects) |
|---|---|
| no calibration | 64.7% ± 15.5% |
| batch norm refresh | 65.2% ± 14.8% |
| fine-tuned (SS-TL) | **68.7% ± 14.7%** |

Wang's SS-TL number is 70.83% with ~63 calibration trials per subject — so 68.7%
at ~58 trials is close. Note the test trials differ between the two settings
(1/3 leaves more test trials than 2/3), and the no-calibration baselines on
those two test sets differ by the same token (64.9 vs 64.7).

Reproduce: edit `calib_fraction` in `scripts/eeg/physionet/eegnet/finetune_eegnet.py`
(1/3 or 2/3) and run `.venv/bin/python scripts/eeg/physionet/eegnet/finetune_eegnet.py`.

### Confusion matrices (integer counts, all 105 subjects summed)

Calibration 1/3:

- no calibration:
  ```
  [[1060  120  168  240]
   [ 113 1010  164  275]
   [ 157  131  915  162]
   [ 190  225  188  967]]
  ```
- batch norm refresh:
  ```
  [[1073  152  138  225]
   [ 121 1063  141  237]
   [ 148  126  954  137]
   [ 220  263  185  902]]
  ```
- fine-tuned:
  ```
  [[1052  132  162  242]
   [ 126  982  170  284]
   [ 142   91  987  145]
   [ 193  183  206  988]]
  ```

Calibration 2/3:

- no calibration:
  ```
  [[532  62  83 119]
   [ 57 502  76 144]
   [ 86  68 495  86]
   [102 125  86 476]]
  ```
- batch norm refresh:
  ```
  [[541  71  78 106]
   [ 60 516  80 123]
   [ 83  62 523  67]
   [112 143  92 442]]
  ```
- fine-tuned:
  ```
  [[557  67  62 110]
   [ 72 520  54 133]
   [ 74  51 538  72]
   [ 98 108  70 513]]
  ```

## What is NOT in this file yet

- **From-scratch within-person baseline** — train a fresh (random-init) EEGNet
  on the same calibration trials instead of the checkpoint, same test trials.
  Needed as a control column so the SS-TL gain is attributable to the
  cross-subject pretraining, not to any training on 58 trials.
- **Extra calibration points** — only 1/3 and 2/3 are on the
  accuracy-vs-calibration curve so far.
- **End-to-end EEG → sentence demo** — not written yet. Needs: held-out test
  trials per class (this data), the fold checkpoints (exists), the LM
  checkpoints (`~/Documents/research/NORA/ckpts/lm/{experiment}_acc{0.5..1.0}.pth`,
  exist), and a mapping from the 4 PhysioNet classes to letter groups.

## Rules for fair claims (applies to everything above)

- Calibrated numbers go in a separate column from the 64.7%, stating the
  calibration trials per class, tested on the subject's later trials
  (time-ordered, never random trial mixing).
- No best-epoch selection on test; no tuning settings on the test subjects;
  report all folds / all subjects.
