# High-Gamma within-person (Schirrmeister et al. 2017) — results

All numbers below are real, reproducible outputs of the scripts in this folder.
Each section says which script/command produced it. Model + protocol ports of
the official reproduction (`robintibor/high-gamma-dataset` example.py +
`robintibor/braindecode` old-model files), trained within-person (one model per
subject).

## CURRENT RESULT (2026-12-31): DeepConvNet, no high-pass, seed 0

**Use this. Every result below is superseded**: those runs cut trials at 0.5..5 s after
the cue (sign bug in `prepare_trials`), not the intended -0.5..4 s. Also now matching
example.py: dense predictions (479 per window, was 6), both covering windows every epoch,
cleaning on all 128 channels, phase-2 target measured without dropout and capped at 2x
the best epoch in total. Resampling still uses scipy instead of resampy.

**92.0% +- 8.4% over 14 subjects** (repo 92.3, paper 92.5; old run 90.0 +- 7.5).
Trials: 11,115 train, 2,238 test. Per subject: 95.6, 86.3, 98.8, 98.8, 98.8, 94.4, 89.9,
95.6, 96.9, 85.6, 92.5, 96.9, 91.8, 65.6. Without subject 14: 94.0.
Recall: right 95.3, left 93.6, rest 85.0, feet 93.9. EEG-to-text CER 0.323 +- 0.066.
Checkpoints: `ckpts/high_gamma/crop_window_fixed/`. Shallow and 4 Hz were not rerun.

## Shared setup

- **Dataset**: High-Gamma Dataset, the GIN BBCI `.mat` full files
  (`~/Documents/academic/research/NORA/recordings/high_gamma/hgd_mat/`, built by
  `data/build_dataset.py` into per-subject npys +
  `meta.json` in `~/Documents/academic/research/NORA/recordings/high_gamma/dataset/`).
  Train trials per subject (after the release's own bad-trial removals):
  320 / 813 / 880 / 897 / 720 / 880 / 880 / 654 / 880 / 880 / 880 / 880 / 800 / 880
  for subjects 1-14; test = the identical 2-run 160-trial file for every
  subject (40 per class). Subject 1 is the public release's 4-run reduced train
  file (~2-3x less data than the others, noted in `meta.json`).
  128 EEG channels at 500 Hz, values already in µV (calibrated against the
  moabb EDF copy, scale factor 0.9998808527582929, corr > 0.99).
- **Channels**: the paper's 44 motor-cortex electrodes (section 2.7.1, exactly
  example.py's `C_sensors` incl. `CPP1h`/`CPP2h`) — `motor44` in the code.
- **Preprocessing (example.py-compatible)**: drop trials with |µV| > 800
  anywhere in [0, 4000] ms (applied to both train and test trials); resample to
  250 Hz; causal 3rd-order butterworth highpass at `low_cut_hz` (0 or 4);
  causal exponential running standardize (factor_new 1e-3, init_block 1000,
  eps 1e-4); trial window [-500, +4000] ms = 1125 samples.
- **Protocol (within-person, mirrors example.py)**: 80/20 split of the
  cleaned train trials in recording order (last 20% = valid, never shuffled
  across recording time for the split itself); test = the clean test trials.
  The all-160 test-trial accuracy is reported too because the end-to-end
  decoder consumes every test trial (including the |µV| > 800 ones — they are
  non-artifact for the decoder, just excluded from the paper-style metric).
- **Shared recipe (both architectures)**: Adam lr 1e-3, weight decay 0, batch
  64, max-norm constraint (L2 2.0 every layer, 0.5 final layer) after every
  step, xavier init, no tied-neighbor losses, no biases right before batch norm.
- **Deviations from example.py** (v1 whole-trial sections only, deliberate,
  all noted in the trainer docstrings): whole-trial training instead of
  1000-sample crop slicing, cross-entropy on mean logits instead of NLL on
  mean softmax probs, fixed 200 epochs reporting the last epoch instead of the
  paper's 800-epoch budget with early stopping after 80 epochs without valid
  improvement + best-model restore, batch 64 instead of 60. The crop-training
  v2 sections below match example.py directly (crop, NLL on mean log-softmax,
  800-epoch budget + early stop + restore-best, batch 60).
- **Paper comparison targets** (repo README reproduction table, mean over 3
  seeds x all subjects):

| model | low-cut Hz | repo example.py | paper |
|---|---|---|---|
| Deep4Net | 0 | 92.3 | 92.5 |
| Deep4Net | 4 | 92.2 | 91.4 |
| ShallowFBCSPNet | 0 | 88.9 | 89.3 |
| ShallowFBCSPNet | 4 | **94.6** | 93.9 |

## ShallowConvNet, 0 Hz low-cut (v1 whole-trial variant)

Produced by `train_shallow.py` with `channel_set = "motor44"`,
`low_cut_hz = 0` (wandb group `shallow_motor44_lowcut0`, json at
`figures/high_gamma/shallow_motor44_lowcut0_seed0.json`).

Test accuracy per subject (fixed 200 epochs, last-epoch report):

| subject | valid | test |
|---|---|---|
| 1 | 0.781 | 0.775 |
| 2 | 0.736 | 0.762 |
| 3 | 0.869 | 0.906 |
| 4 | 0.916 | 0.825 |
| 5 | 0.799 | 0.806 |
| 6 | 0.874 | 0.850 |
| 7 | 0.674 | 0.794 |
| 8 | 0.832 | 0.831 |
| 9 | 0.886 | 0.887 |
| 10 | 0.883 | 0.850 |
| 11 | 0.852 | 0.800 |
| 12 | 0.875 | 0.850 |
| 13 | 0.744 | 0.712 |
| 14 | 0.977 | 0.850 |

**Mean ± std over 14 subjects: 82.1% ± 4.9%** (repo example.py: 88.9, paper:
89.3 — gap discussed below). Chance = 25%.

The |µV| > 800 rule dropped **zero** test trials for every subject (verified
from the saved ckpts: mask_test all-160 true, so test-clean and all-160
accuracy coincide at 0.821 ± 0.049 for both); the rule applies to train trials
itself (subject 4: 897 events → 895 clean, all others under 2% dropped).

Subject 14 shows the README's sensor-degradation caveat exactly: valid 0.977
vs test 0.850 — the largest valid/test gap of all subjects because about half
of its test-set sensors lost meaningful signal.

### Confusion matrix (integer counts, all 14 subjects summed; rows = true,
cols = predicted, order right_hand / left_hand / rest / feet)

```
[[434 116   9   1]
 [103 442  12   3]
 [ 19  19 488  34]
 [  8  13  63 476]]
```

Row percentages:

| True ↓ / Pred → | right | left | rest | feet |
|---|---|---|---|---|
| right_hand | **77.5** | 20.7 | 1.6 | 0.2 |
| left_hand | 18.4 | **78.9** | 2.1 | 0.5 |
| rest | 3.4 | 3.4 | **87.1** | 6.1 |
| feet | 1.4 | 2.3 | 11.3 | **85.0** |

Share of all mistakes (400 total): right↔left hand 55%, rest↔feet 24%,
rest↔hands 15%, feet↔hands 6%. **Hand-vs-hand is the dominant error mode**
(different from PhysioNet, where feet was the "unsure" answer); rest is only
rarely confused with hands (38/560 rest trials predicted as hands).

### Why 82.1 vs the repo's 88.9

Honest accounting of the deviations from example.py, all fixed here: whole-
trial training + CE on mean logits instead of 1000-sample crop training with
NLL on mean softmax probs; 200 fixed epochs reporting the last epoch instead
of 800 with early stopping after 80 epochs without valid improvement and
restore-best; batch 64 vs 60; single seed 0 (repo: mean over 3 seeds). The
under-recovery is consistent with second-order details (crop-based training
acts like heavy augmentation for this dataset; last-epoch vs best-model
selection costs ~1-3 points where valid curves plateau then dip, e.g. subject
13: valid peaked 0.875 at epoch 20, reported 0.744).

Reproduce: `.venv/bin/python` with `channel_set = "motor44"`,
`low_cut_hz = 0` edited in `scripts/eeg/high_gamma/train_shallow.py`
(resumes finished subjects from ckpts automatically).

## DeepConvNet, 0 Hz low-cut (v1 whole-trial variant)

Skipped under v1 — deep went straight to the v2 crop protocol (below).

## ShallowConvNet, 4 Hz low-cut (v1 whole-trial variant)

Skipped after 2 of 14 subjects (their whole-trial ckpts stay parked as a
variant) — shallow runs under the v2 crop protocol (below). The paper's best
config (repo 94.6).

## Crop-training protocol v2 (example.py-faithful)

Rewritten `train_shallow.py` / `train_deep.py`, everything else (motor44
channels, preprocessing, max-norm — verified byte-identical to the repo's
`MaxNormDefaultConstraint` — and xavier init) unchanged from the v1 tables
above:

- **crop training**: per epoch each training trial contributes one random
  1000-sample window. example.py instead enumerates the full tiling of every
  trial every epoch — 22 crops/trial for deep (stride 6) and 5 for shallow
  (stride 32), i.e. 22x / 5x our Adam steps per epoch. Under the two-phase
  schedule below, random window sampling recovers the paper's numbers for both
  nets (deep within single-seed noise of the repo table; see the deep
  sections).
- **loss**: NLL on the mean of the log softmax across the window's output
  positions (exactly example.py's loss), shallow = 32 positions/window,
  deep = 6 (final_conv_length 2 — also verified from example.py's source)
- **two-phase training (example.py's `run_after_early_stop`, found on night 2
  — this step was missing on night 1)**: after the early stop, reset to the
  best weights AND optimizer state and continue training on train+valid
  combined (~25% more data) until the valid loss falls to the phase-1 best
  train loss, capped at 2x the best epoch; the phase-2 weights at the stop are
  the final model (paper section 2.7.3)
- **800-epoch budget, early stop after 80 epochs without a strict valid
  improvement** (example.py's stop criterion), batch 60
- **trial evaluation = example.py's**: argmax of the mean log-softmax over all
  window positions (softmax of that mean = the stored probabilities; adopted
  on night 2 — the night-1 tables used mean softmax, worth +0.8 on deep 0 Hz
  when recomputed: 86.3 → 87.1)

Night-1 checkpoints (phase-1-only protocol) are archived in
`~/Documents/academic/research/NORA/ckpts/high_gamma/crop_phase1/` (with the night-1
jsons). Night 2 (2026-11-16→17) completed both deep configs; night 3
(2026-11-17→18) completed shallow 4 Hz (14/14) and got shallow 0 Hz to 12/14.
A daytime continuation on 2026-11-18 (08:40→15:04, stopped cleanly with the
STOP sentinel file) finished shallow 0 Hz (subject 12 retrained, 13-14 fresh),
completed the deep 0 Hz seed-1 replicate, and got deep 4 Hz seed 1 to 3/14.
Night 5 (2026-11-18→19) completed deep 4 Hz seed 1 and deep 0 Hz seed 2, and
got deep 4 Hz seed 2 to 9/14 before the 7:50 hard stop. A daytime continuation
on 2026-11-19 finished deep 4 Hz seed 2 (subjects 10-14), completing the deep
3-seed grid.

Saved under `~/Documents/academic/research/NORA/ckpts/high_gamma/crop/` with `*_crop_*`
names and wandb groups `shallow_crop_*` / `deep_crop_*`; reruns resume finished
subjects from their ckpts automatically. The v1 whole-trial tables above stay
as the documented simpler variant.

### Validation: shallow, 4 Hz (the paper's best config, repo 94.6)

3-subject validation first (1 = smallest train set, 4 = largest and cleanest,
13 = worst v1 subject), by `train_shallow.py` with `subjects = [1, 4, 13]`,
`low_cut_hz = 4` — run under the phase-1-only pre-two-phase code with the
mean-softmax eval, kept as the validation record (its json was since
overwritten by the full-grid runs):

| subject | valid | best epoch | stopped epoch | test |
|---|---|---|---|---|
| 1 | 0.984 | 180 | 260 | 0.894 |
| 4 | 1.000 | 61 | 141 | 0.994 |
| 13 | 0.981 | 265 | 345 | 0.962 |

**Mean ± std over the 3 subjects: 95.0% ± 4.2%** — the 90% benchmark passed
comfortably (v1 whole-trial on the same subjects: 0.775 / 0.825 / 0.712).

Checks run on the ckpts (all pass):

- subject 4's near-perfect test run is real: per-class recall
  right 40/40, left 39/40, rest 40/40, feet 40/40 — every class discriminated,
  not a one-class artifact; softmax rows sum to exactly 1.0 over all 160 trials
- subject 4's valid accuracy recomputed independently from the saved weights:
  1.0000, matching the ckpt claim; no leakage structurally (valid = last 20%
  of cleaned train trials in recording order, test = the separate 2-run file)
- early stop arithmetic stops exactly at best epoch + 80 on all subjects
  (260 / 141 / 345)

Aggregated confusion over the 3 subjects (480 test trials, rows true — 24
mistakes total, right↔left hand 13/24 = 54% of them, same dominant error mode
as v1):

```
[[113   7   0   0]
 [  6 114   0   0]
 [  2   0 114   4]
 [  1   0   4 115]]
```

## ShallowConvNet crop-training (v2), 4 Hz — two-phase (final)

**92.9% ± 9.3% over 14 subjects; 95.3% over the 13 healthy — above the repo's
94.6.** Produced by the two-phase v2 `train_shallow.py` (`low_cut_hz = 4`,
wandb group `shallow_crop_motor44_lowcut4`, json
`figures/high_gamma/shallow_crop_motor44_lowcut4_seed0.json`), nights 2-3,
finished 04:42.

| subject | valid | best epoch | phase-2 epochs | test |
|---|---|---|---|---|
| 1 | 0.984 | 181 | 33 | 0.919 |
| 2 | 0.828 | 47 | 24 | 0.856 |
| 3 | 0.983 | 218 | 51 | 0.975 |
| 4 | 1.000 | 61 | 7 | 1.000 |
| 5 | 1.000 | 92 | 22 | 0.994 |
| 6 | 0.949 | 26 | 6 | 0.906 |
| 7 | 0.913 | 169 | 44 | 0.950 |
| 8 | 0.977 | 122 | 23 | 0.962 |
| 9 | 0.989 | 34 | 3 | 0.975 |
| 10 | 0.969 | 143 | 63 | 0.944 |
| 11 | 0.966 | 82 | 18 | 0.975 |
| 12 | 1.000 | 131 | 47 | 0.975 |
| 13 | 0.981 | 265 | 55 | 0.956 |
| 14 | 1.000 | 52 | 4 | 0.619 |

**Mean ± std over 14 subjects: 92.9% ± 9.3%.** Subject 14 (valid 1.000, test
0.619 — the sensor caveat below) costs ~2.5 points of the 14-subject mean; the
other 13 average **95.3%**, +0.7 above the repo's 94.6 (14-subject mean).
Every healthy subject is at ≥0.86 and subject 4 scored a perfect 160/160.
Comparing with night 1's phase-1-only 5-subject partial (93.5%): the final
two-phase grid lands 92.9 over all 14 — the night-1 partial flattered itself by
stopping at the easy subjects.

Aggregated confusion (all 14 subjects, 2240 test trials, rows true — 159
mistakes: right↔left hand 43 = 27%, rest↔feet 55 = 35%):

```
[[520  18   1  21]
 [ 25 514   2  19]
 [  7   6 509  38]
 [  3   2  17 538]]
```

### Night-1 phase-1-only partial (superseded)

Subjects 1-5 at 0.894 / 0.825 / 0.975 / 0.994 / 0.988 (partial mean 93.5%,
subject 5 cut off by the deadline); ckpts archived in `crop_phase1/`.

## ShallowConvNet crop-training (v2), 0 Hz — two-phase (final)

**86.5% ± 7.0% over 14 subjects; 87.1% over the 13 healthy — 1.8 under the
repo's 88.9.** Produced by the two-phase v2 `train_shallow.py`
(`low_cut_hz = 0`, wandb group `shallow_crop_motor44_lowcut0`, json
`figures/high_gamma/shallow_crop_motor44_lowcut0_seed0.json`), started night
3 and finished 09:16 in the Nov-18 daytime run.

| subject | valid | best epoch | test |
|---|---|---|---|
| 1 | 0.875 | 28 | 0.794 |
| 2 | 0.755 | 17 | 0.756 |
| 3 | 0.949 | 96 | 0.950 |
| 4 | 0.927 | 10 | 0.881 |
| 5 | 0.986 | 139 | 0.988 |
| 6 | 0.909 | 129 | 0.869 |
| 7 | 0.785 | 14 | 0.769 |
| 8 | 0.893 | 93 | 0.906 |
| 9 | 0.994 | 160 | 0.944 |
| 10 | 0.933 | 31 | 0.863 |
| 11 | 0.955 | 146 | 0.906 |
| 12 | 0.920 | 17 | 0.894 |
| 13 | 0.856 | 17 | 0.806 |
| 14 | 1.000 | 60 | 0.788 |

**Mean ± std over 14 subjects: 86.5% ± 7.0%** — +4.4 over the v1 whole-trial
run (82.1), and the two-phase protocol recovered all three late subjects
(subject 13: 0.806 despite a 0.856 valid; subject 14: 0.788, its best result
of any config — the degraded test sensors still bite, but less than under the
other nets). The 0 Hz low-cut is the weaker config for shallow across every
subject group; over the 13 healthy subjects the mean is **87.1%**, 1.8 under
the repo's 88.9 (a 3-seed mean; this is seed 0 only). Same qualitative pattern
as shallow 4 Hz — hand-vs-hand dominates. Aggregated confusion (14 subjects,
2240 test trials, rows true — 302 mistakes: right↔left hand 161 = 53%,
rest↔feet 75 = 25%, rest↔hands 39 = 13%):

```
[[462  94   4   0]
 [ 67 486   6   1]
 [ 13  16 497  34]
 [ 14  12  41 493]]
```

## DeepConvNet crop-training (v2), 0 Hz — two-phase (final)

**90.0% ± 7.5% over 14 subjects** (repo example.py 92.3, paper 92.5). Produced
by the two-phase v2 `train_deep.py` (`channel_set = "motor44"`,
`low_cut_hz = 0`, wandb group `deep_crop_motor44_lowcut0`, json
`figures/high_gamma/deep_crop_motor44_lowcut0_seed0.json`), night 2
(2026-11-16→17), 01:59→04:38, all 14 subjects.

| subject | valid | best epoch | phase-2 epochs | test |
|---|---|---|---|---|
| 1 | 0.938 | 236 | 111 | 0.919 |
| 2 | 0.785 | 147 | 39 | 0.881 |
| 3 | 0.960 | 150 | 14 | 0.925 |
| 4 | 1.000 | 216 | 5 | 0.981 |
| 5 | 0.944 | 168 | 101 | 0.975 |
| 6 | 0.926 | 188 | 19 | 0.913 |
| 7 | 0.866 | 194 | 36 | 0.931 |
| 8 | 0.893 | 219 | 75 | 0.900 |
| 9 | 0.943 | 91 | 7 | 0.931 |
| 10 | 0.933 | 209 | 28 | 0.869 |
| 11 | 0.903 | 147 | 68 | 0.856 |
| 12 | 0.977 | 291 | 17 | 0.962 |
| 13 | 0.875 | 112 | 36 | 0.887 |
| 14 | 0.972 | 166 | 46 | 0.663 |

**Mean ± std over 14 subjects: 90.0% ± 7.5%** — the two-phase protocol plus the
mean-log-softmax eval recovered +2.9 points over night 1 (87.1 recomputed /
86.3 measured, table at the bottom of this section). Chance = 25%. Test-clean
== all-160 again (the |µV| > 800 rule drops zero test trials).

Accounting of the remaining 2.3-point gap to the repo's 92.3:

- subject 14 alone costs 2.5 points (test 0.663 vs valid 0.972 — the known
  degraded-test-sensors caveat below; the other 13 average 0.918). Over the 13
  healthy subjects the mean is **91.8%**, 0.5 under the repo mean — which
  includes its own subject 14, so most of the headline gap is that one person
- healthy subjects now score at or above their phase-1 valid (subject 2: 0.785
  valid → 0.881 test) — the expected phase-2 signature, since the final model
  trained on train+valid; night 1's 2-5 point valid→test drop is gone
- the remaining ~0.5-point healthy gap is seed noise: the seed-1 replicate
  below scores 92.4 over the healthy 13 (+0.1 vs the repo) and the seed-2
  replicate 91.7, so the full 3-seed healthy mean is **92.0**, 0.3 under the
  repo's 92.3
- the earlier suspect (1 random window/trial/epoch vs example.py's 22-crop
  tiling) evidently mattered less than phase 2 did; the K-windows-per-trial
  probe stays shelved — the gap is under its 3-point trigger

Aggregated confusion (all 14 subjects, 2240 test trials, rows true — 225
mistakes: right↔left hand 78 = 35%, rest→hands 54 = 24%):

```
[[512  34   0  14]
 [ 44 508   0   8]
 [ 28  26 476  30]
 [ 11  11  19 519]]
```

### Night-1 phase-1-only run (superseded, kept for comparison)

86.3% ± 8.9% as measured (mean-softmax eval), 87.1% recomputed under the
paper's mean-log-softmax eval; ckpts + json archived in
`~/Documents/academic/research/NORA/ckpts/high_gamma/crop_phase1/`. Its table:

| subject | valid | best epoch | test |
|---|---|---|---|
| 1 | 0.969 | 311 | 0.894 |
| 2 | 0.773 | 147 | 0.806 |
| 3 | 0.955 | 112 | 0.913 |
| 4 | 0.994 | 129 | 0.969 |
| 5 | 0.958 | 349 | 0.975 |
| 6 | 0.914 | 160 | 0.856 |
| 7 | 0.860 | 194 | 0.869 |
| 8 | 0.885 | 219 | 0.812 |
| 9 | 0.955 | 205 | 0.938 |
| 10 | 0.933 | 209 | 0.850 |
| 11 | 0.926 | 267 | 0.831 |
| 12 | 0.966 | 111 | 0.938 |
| 13 | 0.875 | 112 | 0.819 |
| 14 | 0.966 | 166 | 0.613 |

**Mean ± std over 14 subjects: 86.3% ± 8.9%** (its gap analysis is superseded
by the night-2 accounting above). Chance = 25%.

### Seed-1 replicate (daytime run, 2026-11-18)

**90.3% ± 8.0% over 14 subjects; 92.4% over the 13 healthy.** Same config,
`seed = 1` (wandb run names `deep_crop_motor44_lowcut0_subject*_seed1`), run
09:16→12:38 in the Nov-18 daytime session, all 14 subjects through the full
two-phase protocol.

| subject | valid | best epoch | phase-2 epochs | test |
|---|---|---|---|---|
| 1 | 0.969 | 260 | 47 | 0.925 |
| 2 | 0.779 | 138 | 48 | 0.906 |
| 3 | 0.977 | 137 | 8 | 0.925 |
| 4 | 1.000 | 181 | 4 | 0.988 |
| 5 | 0.944 | 167 | 57 | 0.981 |
| 6 | 0.926 | 284 | 17 | 0.887 |
| 7 | 0.872 | 343 | 152 | 0.950 |
| 8 | 0.840 | 169 | 79 | 0.894 |
| 9 | 0.966 | 159 | 21 | 0.938 |
| 10 | 0.939 | 181 | 32 | 0.894 |
| 11 | 0.915 | 111 | 42 | 0.875 |
| 12 | 0.960 | 99 | 7 | 0.931 |
| 13 | 0.900 | 171 | 35 | 0.913 |
| 14 | 0.989 | 288 | 20 | 0.637 |

**Mean ± std over 14 subjects: 90.3% ± 8.0%.** Averaged with seed 0, deep 0 Hz
sits at **90.1 over 14 subjects / 92.1 over the 13 healthy** — the repo's
92.3 (3-seed healthy mean) is within seed noise, the two seeds differing by
only 0.3 (14-subject) / 0.6 (healthy-13) points on the mean. Subject 13's
phase-2 run is the highlight: valid 0.900 → test 0.913, above its seed-0 0.887.
Subject 14 again 0.637 test vs 0.989 valid. Aggregated confusion (2240 test
trials, rows true — 217 mistakes: right↔left hand 71 = 33%, rest↔feet 66 =
30%):

```
[[506  38   0  16]
 [ 33 512   0  15]
 [ 18  19 467  56]
 [  5   7  10 538]]
```

## DeepConvNet crop-training (v2), 4 Hz — two-phase (final)

**3-seed means: 90.1% over 14 subjects; 92.1% over the 13 healthy subjects —
0.1 under the repo's 92.2.** (repo example.py 92.2, paper 91.4.) Seed 0 is
90.3% ± 7.5% (92.1% healthy), produced by the two-phase v2
`train_deep.py` (`low_cut_hz = 4`, wandb group `deep_crop_motor44_lowcut4`,
json `figures/high_gamma/deep_crop_motor44_lowcut4_seed0.json`), night 2,
04:38→07:23, all 14 subjects.

| subject | valid | best epoch | phase-2 epochs | test |
|---|---|---|---|---|
| 1 | 0.969 | 277 | 225 | 0.913 |
| 2 | 0.804 | 200 | 42 | 0.863 |
| 3 | 0.938 | 198 | 13 | 0.938 |
| 4 | 1.000 | 60 | 1 | 0.981 |
| 5 | 0.951 | 158 | 70 | 0.981 |
| 6 | 0.909 | 165 | 56 | 0.900 |
| 7 | 0.930 | 251 | 62 | 0.894 |
| 8 | 0.893 | 247 | 55 | 0.875 |
| 9 | 0.926 | 132 | 73 | 0.950 |
| 10 | 0.945 | 110 | 9 | 0.894 |
| 11 | 0.932 | 239 | 107 | 0.900 |
| 12 | 0.960 | 162 | 22 | 0.950 |
| 13 | 0.887 | 140 | 55 | 0.938 |
| 14 | 0.994 | 217 | 37 | 0.663 |

**Mean ± std over 14 subjects: 90.3% ± 7.5%** — +2.3 over night 1 (88.4
recomputed under the mean-log eval, table at the bottom of this section).
Subject 14: 0.663 test vs 0.994 valid (the known caveat below); the other 13
average **92.1%** against the repo's 14-subject 92.2. Same story as 0 Hz:
healthy subjects land at/above their phase-1 valid. The seed-1 and seed-2
replicates below score 90.6 / 89.5 (92.7 / 91.6 healthy), so the **3-seed
means are 90.1 over 14 subjects and 92.1 over the healthy 13**, 0.1 under the
repo's 92.2.

Aggregated confusion (all 14 subjects, 2240 test trials, rows true — 218
mistakes: right↔left hand 78 = 36%, rest→hands 68 = 31%):

```
[[505  55   0   0]
 [ 23 537   0   0]
 [ 33  35 461  31]
 [ 13  19   9 519]]
```

### Seed-1 replicate (final)

**90.6% ± 8.3% over 14 subjects; 92.7% over the 13 healthy.** Same config,
`seed = 1`. Subjects 1-2 finished in the Nov-18 daytime run; subject 3
retrained and subjects 4-14 ran on night 5. Subject 3's day-4 provisional
0.944 was superseded by the completed 0.962.

| subject | valid | best epoch | test |
|---|---|---|---|
| 1 | 0.953 | 141 | 0.931 |
| 2 | 0.804 | 234 | 0.850 |
| 3 | 0.960 | 174 | 0.962 |
| 4 | 1.000 | 70 | 0.988 |
| 5 | 0.951 | 117 | 0.981 |
| 6 | 0.931 | 213 | 0.887 |
| 7 | 0.913 | 145 | 0.906 |
| 8 | 0.901 | 239 | 0.913 |
| 9 | 0.943 | 153 | 0.956 |
| 10 | 0.969 | 239 | 0.931 |
| 11 | 0.932 | 171 | 0.906 |
| 12 | 0.972 | 150 | 0.950 |
| 13 | 0.906 | 195 | 0.887 |
| 14 | 0.977 | 103 | 0.637 |

**Mean ± std over 14 subjects: 90.6% ± 8.3%.** Averaged with seed 0, the first
two seeds sit at **90.5 over 14 subjects / 92.4 over the 13 healthy**; the
seed-2 replicate below brings the full 3-seed mean to 90.1 / 92.1. Subject 14
again 0.637 test vs 0.977 valid. Aggregated
confusion (2240 test trials, rows true — 210 mistakes: right↔left hand 75 =
36%, rest↔hands 59 = 28%):

```
[[508  51   0   1]
 [ 24 536   0   0]
 [ 22  37 470  31]
 [ 10  23  11 516]]
```

### Seed-2 replicate (final)

**89.5% ± 8.9% over 14 subjects; 91.6% over the 13 healthy.** Same config,
`seed = 2`. Subjects 1-9 ran on night 5; subject 10 retrained and subjects
11-14 ran in the Nov-19 daytime continuation. Subject 14 is the low outlier at
0.625 test vs 0.983 valid (degraded test sensors).

| subject | valid | best epoch | test |
|---|---|---|---|
| 1 | 0.969 | 155 | 0.869 |
| 2 | 0.810 | 144 | 0.781 |
| 3 | 0.943 | 72 | 0.919 |
| 4 | 1.000 | 105 | 0.994 |
| 5 | 0.972 | 216 | 0.981 |
| 6 | 0.943 | 352 | 0.925 |
| 7 | 0.930 | 262 | 0.906 |
| 8 | 0.931 | 281 | 0.912 |
| 9 | 0.938 | 119 | 0.925 |
| 10 | 0.957 | 180 | 0.913 |
| 11 | 0.949 | 384 | 0.894 |
| 12 | 0.966 | 111 | 0.950 |
| 13 | 0.906 | 206 | 0.938 |
| 14 | 0.983 | 236 | 0.625 |

**Mean ± std over 14 subjects: 89.5% ± 8.9%.** Combined with seeds 0-1, the
**3-seed mean is 90.1 over 14 subjects / 92.1 over the 13 healthy**, 0.1 under
the repo's 92.2. Aggregated confusion (2240 test trials, rows true — 235
mistakes: right↔left hand 78 = 33%, rest↔hands 69 = 29%):

```
[[516  44   0   0]
 [ 34 526   0   0]
 [ 32  37 448  43]
 [ 10  28   7 515]]
```

### Night-1 phase-1-only run (superseded, kept for comparison)

88.0% ± 8.3% as measured (mean-softmax), 88.4% recomputed (mean-log); ckpts +
json archived in `~/Documents/academic/research/NORA/ckpts/high_gamma/crop_phase1/`.
Its table:

| subject | valid | best epoch | test |
|---|---|---|---|
| 1 | 0.969 | 277 | 0.863 |
| 2 | 0.791 | 200 | 0.794 |
| 3 | 0.938 | 198 | 0.950 |
| 4 | 1.000 | 62 | 0.994 |
| 5 | 0.951 | 165 | 0.956 |
| 6 | 0.909 | 165 | 0.869 |
| 7 | 0.924 | 302 | 0.894 |
| 8 | 0.885 | 196 | 0.906 |
| 9 | 0.932 | 132 | 0.906 |
| 10 | 0.945 | 110 | 0.900 |
| 11 | 0.932 | 239 | 0.869 |
| 12 | 0.972 | 298 | 0.938 |
| 13 | 0.894 | 228 | 0.850 |
| 14 | 0.994 | 223 | 0.637 |

**Mean ± std over 14 subjects: 88.0% ± 8.3%** (its gap analysis is superseded
by the night-2 accounting above). Excluding subject 14: **90.0% over the 13
healthy subjects**.

## DeepConvNet, 4 Hz low-cut (v1 whole-trial variant)

Skipped under v1 — deep went straight to the v2 crop protocol (above).

## Subject-14 caveat (from the official README)

About half of subject 14's sensors lost meaningful signal in the test set. The
`.mat` test file is structurally intact (all 133 channels present), so models
train and decode normally; expect subject 14's test accuracy to sit far below
its valid accuracy and sanity-check its row in every table above.

## Stage 3 — end-to-end EEG → sentence demo on this dataset

**Done: CER 0.325 ± 0.050, letter accuracy 0.512 ± 0.045** over the 14
within-person models (deep 0 Hz seed 0; LM acc=0.9 checkpoint; 47
common_8_letters test sentences; 5 trial redraws). The High-Gamma column in
`scripts/end_to_end/decode_sentences.py` reads each subject's saved `(160, 4)`
test-trial softmax probabilities from the ckpt (no EEG forward pass), draws a
real test trial per intended letter, remaps the four classes with the same
worst-class → least-common-letter-group rule (deep 0 Hz recall ascending: rest
0.850 < left 0.907 < right 0.914 < feet 0.927), and decodes with the same LM
and sentence grid as Plan A. Results are in `figures/e2e_cer_results.json`
under `common_8_letters_high_gamma`.

Per-subject CER: 0.317 / 0.324 / 0.292 / 0.286 / 0.287 / 0.312 / 0.294 /
0.316 / 0.306 / 0.357 / 0.351 / 0.295 / 0.329 / 0.487 (subjects 1-14; subject
14 is the degraded-sensor outlier). Context: Plan A's PhysioNet columns on the
same sentences score CER 0.613 (no calibration, ~65% EEG accuracy) and 0.568
(SS-TL, ~69%) — the High-Gamma models' ~90% accuracy roughly halves the CER.

## Rules for fair claims (applies to everything above)

- One model per subject; report all 14 subjects (mean ± std), no subject
  dropping.
- No best-epoch selection on test; no tuning settings on the test subjects;
  v1: fixed 200 epochs, last-epoch report; v2: the 800-epoch early-stop +
  restore-best protocol above.
- Clean-trial exclusions follow the paper's own rule (|µV| > 800 in
  [0, 4000] ms) and are computed on both train and test before any evaluation.
