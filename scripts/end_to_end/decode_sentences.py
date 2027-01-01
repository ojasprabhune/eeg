"""
This is the end2end demonstration script. The pipeline goes like the following:
    1. PhysioNet EEG trials held-out for letter group with shape (N, 1, C, T).
    2. Pass through EEGNet to obtain class probabilities (T, 4).
    3. Feed the (T, 4) probability sequence to the language model.
    4. Decode the sentence from the LM's output logits.
    5. Obtain character error rate (CER).

For every held-out subject (105 across the 5 folds), decodes the exact test
sentences the language model never saw (its 10% test split of the corpus). For
each letter of a sentence, a real test trial of the assigned PhysioNet class is
run through EEGNet, the softmax is taken, and the (T, 4) probability sequence
over gesture classes is fed to the language model - the same input format the
LM was trained on (probability rows, one per letter, never argmax). CER is
averaged over redraws of the random trial picks, then over subjects.

Two calibration columns are scored on the same subject x sentence grid:
1. no calibration: the fold's cross-subject EEG checkpoint as-is (~64.7%)
2. ss-tl: the checkpoint fine-tuned on the subject's first calib_fraction of
   each class (~68.7%), same recipe as finetune_eegnet.py

A High-Gamma column reuses the same sentences, LM checkpoints and mapping rule
with the within-person Schirrmeister models: each subject's checkpoint already
stores the softmax probabilities of its 160 test trials, so no EEG forward pass
is needed (at ~90-95% test accuracy the nearest LM checkpoint is acc=0.9).

A one-hot sanity check runs first, with the LM checkpoint trained on perfect
(acc=1.0) synthetic inputs: feeding the true gesture class with probability 1
per letter must land near the sweep's acc=1.0 CER (~0.17 for common_8_letters,
~0.23 for asl_8_letters, val split of the current-mapping sweep rerun - the
test split used here can differ a bit; the old sweep numbers 0.125/0.177 were
pre-mapping-redesign and are not comparable). If it doesn't, wiring is wrong.

Runs on CPU, roughly 30-60 min per experiment. Prints metrics and saves
figures/e2e_cer_results.json. See scripts/eeg/physionet/eegnet/RESULTS.md for
where every number used here comes from.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from eeg.gesture2hand import (
    Colors,
    EEGNet,
    get_gesture_class,
    load_physionet_data,
)
from eeg.language_model import LanguageDataset, LanguageModel
from eeg.language_model.metrics import compute_cer
from eeg.language_model.tokenizer import LanguageTokenizer

# --- configuration -----------------------------------------------------------

experiment = "common_8_letters"  # switch to "asl_8_letters" (both are 4-class)

num_sentences = (
    50  # capped at the LM test split size (~50 sentences, never seen in LM training)
)
num_draws = 5  # redraws of the random trial picks per sentence, averaged
calib_fraction = 2 / 3  # first part of each class calibrates (SS-TL), the rest is test
device = "cpu"

# LM checkpoints exist per synthetic input accuracy (0.5-1.0). Pick the one
# nearest to each column's headline EEG accuracy: no-calibration 65.2% -> 0.7,
# ss-tl 67.1% -> 0.7.
lm_ckpt_accuracy = {"no calibration": 0.7, "ss-tl": 0.7}
# same dir run_sweep.sh saves to (SWEEP_CKPT_DIR); the pre-mapping-redesign
# sweep models moved to the sibling lm_old_mapping/
lm_ckpt_dir = Path("~/Documents/academic/research/NORA/ckpts/lm").expanduser()

# the one-hot sanity check goes through the perfect-accuracy checkpoint, since
# that is the model which produced the sweep's acc=1.0 CER numbers
sanity_lm_ckpt_accuracy = 1.0

# Which PhysioNet class stands in for each gesture class of the experiment
# (physio classes: 0 left, 1 right, 2 rest, 3 feet). Rule from the confusion
# matrix: the worst class (lowest recall) takes the least common letter group,
# second-worst takes the next-least-common group, and so on.
# EEG recall ascending (worst first): feet 61.7, left 63.9, right 64.9, rest 70.6.
# Letter-group frequency summed over its letters, ascending (per gestures.py):
#   common_8_letters: 0={n,i} 13.7 < 3={s,a} 14.5 < 1={t,r} 15.1 < 2={e,o} 20.2
#   asl_8_letters: 1={h,f} 8.3 < 3={o,c} 10.3 < 2={i,r} 13.0 < 0={e,t} 21.8
# This mapping is a free choice (physio classes are limb movements, gesture
# classes are letter groups) - describe it in the paper exactly like that.
gesture_to_physio = {
    "common_8_letters": {0: 3, 1: 1, 2: 2, 3: 0},
    "asl_8_letters": {0: 2, 1: 3, 2: 1, 3: 0},
}

# --- High-Gamma column -------------------------------------------------------
# The within-person dataset has its own trained model per subject, and every
# ckpt stores the (160, 4) softmax probabilities of the 160 test trials plus
# the true labels. The classes are the same four limb classes, in the
# trainers' order (right_hand, left_hand, rest, feet).
#
# Same worst-class -> least-common-letter-group rule as the PhysioNet mapping
# above, applied to the deep 0 Hz confusion matrix (recall ascending: rest
# 0.850 < left 0.936 < feet 0.939 < right 0.953):
#   common_8_letters: 0={n,i} 13.7 < 3={s,a} 14.5 < 1={t,r} 15.1 < 2={e,o} 20.2
#   asl_8_letters: 1={h,f} 8.3 < 3={o,c} 10.3 < 2={i,r} 13.0 < 0={e,t} 21.8
gesture_to_high_gamma = {
    "common_8_letters": {0: 2, 1: 3, 2: 0, 3: 1},
    "asl_8_letters": {0: 0, 1: 2, 2: 3, 3: 1},
}

# (column name, ckpt prefix, seed). Add more rows to score other configs; all
# four configs are 86.5-92.9% test, so the acc=0.9 LM is nearest for every one.
high_gamma_configs = [
    ("high_gamma deep 0 Hz", "deep_crop_motor44_lowcut0", 0),
]
high_gamma_ckpt_dir = Path(
    "~/Documents/academic/research/NORA/ckpts/high_gamma/crop_window_fixed"
).expanduser()
high_gamma_subjects = list(range(1, 15))
high_gamma_lm_ckpt_accuracy = 0.9
high_gamma_class_order = ["right_hand", "left_hand", "rest", "feet"]


with open("config/language_model.yaml", "r") as config_file:
    lm_config = yaml.safe_load(config_file)

with open("config/eegnet.yaml", "r") as config_file:
    eegnet_config = yaml.safe_load(config_file)

SOS, EOS, PAD = 1, 2, 0  # from LanguageTokenizer

torch.manual_seed(42)
rng = random.Random(42)


# --- EEG: model loading, fine-tuning and class probabilities -----------------
# same as finetune_eegnet.py

finetune_epochs = 5
finetune_lr = 1e-3


def load_eeg_model(fold: int) -> EEGNet:
    """Builds EEGNet and loads the cross-subject checkpoint of this fold."""
    model = EEGNet(
        vocab_size=eegnet_config["vocab_size"],
        num_channels=eegnet_config["num_channels"],
        num_samples=eegnet_config["num_samples"],
        dropout=eegnet_config["dropout"],
        kern_length=eegnet_config["kern_length"],
        f1=eegnet_config["f1"],
        f2=eegnet_config["f2"],
        d=eegnet_config["d"],
    ).to(device)

    # one forward pass so LazyLinear creates its weights before loading them
    dummy_batch = torch.zeros(
        1, 1, eegnet_config["num_channels"], eegnet_config["num_samples"]
    )
    with torch.no_grad():
        model(dummy_batch.to(device))

    run_name = (
        f"eegnet_{eegnet_config['experiment']}_{eegnet_config['input_type']}_fold{fold}"
    )
    checkpoint = torch.load(
        f"{eegnet_config['save_ckpt_path']}_{run_name}.pth", map_location=device
    )
    model.load_state_dict(checkpoint["model"])

    model.eval()
    return model


def apply_max_norm(model: EEGNet) -> None:
    """Max-norm constraints from the paper, same as finetune_eegnet.py."""
    with torch.no_grad():
        model.depthwise_conv2d.weight.data = torch.renorm(
            model.depthwise_conv2d.weight.data.flatten(1),
            p=2,
            dim=0,
            maxnorm=1.0,
        ).view_as(model.depthwise_conv2d.weight)
        model.vocab_projection.weight.data = torch.renorm(
            model.vocab_projection.weight.data, p=2, dim=0, maxnorm=0.25
        )


def finetune(model: EEGNet, x: torch.Tensor, y: torch.Tensor) -> None:
    """Trains all layers a few more epochs on this subject's calibration trials."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=finetune_lr)
    model.train()

    for _ in range(finetune_epochs):
        perm = torch.randperm(len(y))  # new random order every epoch

        for start in range(0, len(y), eegnet_config["batch_size"]):
            batch = perm[start : start + eegnet_config["batch_size"]]

            logits = model(x[batch])  # (B, num_classes)
            loss = loss_fn(logits, y[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            apply_max_norm(model)

    model.eval()


def build_prob_pool(model: EEGNet, x: torch.Tensor) -> np.ndarray:
    """Softmaxed class probabilities for a batch of trials."""
    model.eval()
    with torch.no_grad():
        logits = model(x)  # (N, num_classes)
    return torch.softmax(logits, dim=1).cpu().numpy()  # (N, num_classes)


# --- language model: loading and decoding ------------------------------------


def load_lm(accuracy: float) -> LanguageModel:
    """Builds the LM and loads the sweep checkpoint of the given accuracy."""
    # same constructor args as run_experiments.train_one
    model = LanguageModel(
        vocab_size=lm_config["vocab_size"],
        num_layers=lm_config["num_layers"],
        decoder_num_layers=lm_config["decoder_num_layers"],
        num_heads=lm_config["num_heads"],
        num_inputs_classes=4,
        decoder_embedding_dim=lm_config["decoder_embedding_dim"],
        ffn_hidden_dim=lm_config["ffn_hidden_dim"],
        encoder_dropout=lm_config["encoder_dropout"],
        decoder_dropout=lm_config["decoder_dropout"],
        k=lm_config["k"],
        min_value=lm_config["min_value"],
    ).to(device)

    checkpoint = torch.load(
        lm_ckpt_dir / f"{experiment}_acc{accuracy}.pth", map_location=device
    )
    model.load_state_dict(checkpoint["model"])

    model.eval()
    return model


def decode_features(
    model: LanguageModel,
    features: torch.Tensor,
    feature_masks: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    """
    Autoregressive letter decoding from encoder features, copied from
    run_experiments.greedy_decode. Starts every row at SOS, steps the whole
    batch until every row has emitted EOS, argmax on the LM's own letter
    logits each step.
    """
    model.eval()
    with torch.no_grad():
        src = features.to(device)  # (B, T, 4)
        src_pad = ~feature_masks.to(device).bool()  # (B, T)

        ys = torch.full((features.size(0), 1), SOS, dtype=torch.long, device=device)
        finished = torch.zeros(features.size(0), dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_pad = torch.zeros_like(ys, dtype=torch.bool)
            logits, _ = model(
                src=src,
                tgt=ys,
                src_pad_mask=src_pad,
                tgt_pad_mask=tgt_pad,
                step=0,
                return_epsilon=False,
                use_scheduled_sampling=False,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)
            ys = torch.cat([ys, next_tok], dim=1)
            finished |= next_tok.squeeze(1) == EOS
            if finished.all():
                break

    return ys.cpu()  # (B, decode length)


def truncate_at_eos(preds: torch.Tensor) -> torch.Tensor:
    """
    Blanks everything after the first EOS of each row, copied from
    run_experiments.evaluate_cer. decode_features keeps stepping every row
    until ALL rows emit EOS, so a row that finished early carries garbage
    letters after its EOS, which the tokenizer would decode as extra letters.
    """
    preds = preds.clone()
    for row in range(preds.size(0)):
        eos_positions = (preds[row] == EOS).nonzero()
        if len(eos_positions) > 0:
            preds[row, eos_positions[0].item() :] = PAD
    return preds


def decode_sentences(
    model: LanguageModel, features: np.ndarray, feature_masks: np.ndarray, max_len: int
) -> list[str]:
    """Decodes one batch of feature sequences into predicted sentences."""
    preds = decode_features(
        model, torch.tensor(features), torch.tensor(feature_masks), max_len
    )
    return LanguageTokenizer().decode(truncate_at_eos(preds))


# --- sentence features ---------------------------------------------------------


def build_features(
    gesture_classes: list[int],
    max_len: int,
    pools: dict[int, np.ndarray] | None = None,
    mapping: dict[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Builds the (num_draws, max_len, 4) feature batch and mask for one sentence.

    Row t holds the probability vector of letter t over the experiment's
    gesture classes - the input format the LM was trained on (see
    make_placeholder_feature_sequences). Each row comes from a real trial: a
    random draw from that trial's class pool, with its softmax columns
    reordered from the EEG classes to the experiment's gesture classes via
    mapping (default: the PhysioNet map; the High-Gamma column passes its own).
    pools=None gives true-class one-hot rows instead, for the sanity check.
    """
    if mapping is None:
        mapping = gesture_to_physio[experiment]
    features = np.zeros((num_draws, max_len, 4), dtype=np.float32)  # (num_draws, T, 4)
    feature_masks = np.zeros((num_draws, max_len), dtype=np.int64)  # (num_draws, T)

    for draw in range(num_draws):
        for t, gesture_cls in enumerate(gesture_classes):
            if pools is None:
                features[draw, t, gesture_cls] = 1.0
            else:
                eeg_cls = mapping[gesture_cls]
                eeg_probs = pools[eeg_cls][
                    rng.randrange(len(pools[eeg_cls]))
                ]  # (4,) softmax over EEG classes
                for gesture_cls_i in range(4):
                    features[draw, t, gesture_cls_i] = eeg_probs[
                        mapping[gesture_cls_i]
                    ]

            feature_masks[draw, t] = 1

    return features, feature_masks


def stack_sentence_features(
    gesture_classes_all: list[list[int]],
    max_len: int,
    pools: dict[int, np.ndarray] | None = None,
    mapping: dict[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stacks build_features over every test sentence into one decode batch, so
    the LM decodes num_sentences x num_draws rows in a single call instead of
    one call per sentence.
    """
    features, feature_masks = zip(
        *(
            build_features(gesture_classes, max_len, pools, mapping)
            for gesture_classes in gesture_classes_all
        )
    )
    return np.concatenate(features), np.concatenate(feature_masks)


# --- High-Gamma column: per-subject models, same sentences and LM -----------


def run_high_gamma_columns(
    true_strs: list[str],
    gesture_classes_all: list[list[int]],
    max_features_len: int,
    max_decode_len: int,
) -> dict:
    """
    Decodes the same LM test sentences from High-Gamma within-person models.

    Each config is one model per subject; the ckpt already holds the softmax
    probabilities of that subject's 160 test trials, so no EEG forward pass is
    needed. Per letter we draw a random trial from the true class's pool (the
    same simulation Plan A runs for PhysioNet), reorder its columns with
    gesture_to_high_gamma, and feed the (T, 4) probability sequence to the LM.
    """
    hg_models = {
        name: load_lm(high_gamma_lm_ckpt_accuracy)
        for name, _, _ in high_gamma_configs
    }
    columns = {}

    for name, prefix, seed in high_gamma_configs:
        per_subject_cer, per_subject_letter_acc = [], []

        for subject in high_gamma_subjects:
            ckpt_path = (
                high_gamma_ckpt_dir / f"{prefix}_subject{subject}_seed{seed}.pth"
            )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            assert ckpt["finished"], f"{ckpt_path.name} is unfinished"

            probs, y_test = ckpt["probs"], ckpt["y_test"]  # (160, 4), (160,)
            pools = {cls: probs[y_test == cls] for cls in range(4)}
            features, feature_masks = stack_sentence_features(
                gesture_classes_all,
                max_features_len,
                pools,
                gesture_to_high_gamma[experiment],
            )
            pred_strs = decode_sentences(
                hg_models[name], features, feature_masks, max_decode_len
            )

            subject_cer, subject_letter_acc = [], []
            for true_str_idx, true_str in enumerate(true_strs):
                true_draws = pred_strs[
                    true_str_idx * num_draws : (true_str_idx + 1) * num_draws
                ]
                subject_cer.extend(
                    compute_cer(pred, true_str) for pred in true_draws
                )
                subject_letter_acc.extend(
                    sum(p == t for p, t in zip(pred, true_str)) / len(true_str)
                    for pred in true_draws
                )

            per_subject_cer.append(float(np.mean(subject_cer)))
            per_subject_letter_acc.append(float(np.mean(subject_letter_acc)))
            print(
                f"{name} subject {subject} ({len(y_test)} test trials): "
                f"CER {per_subject_cer[-1]:.3f}"
            )

        columns[name] = {
            "mean_cer": float(np.mean(per_subject_cer)),
            "std_cer": float(np.std(per_subject_cer)),
            "mean_letter_acc": float(np.mean(per_subject_letter_acc)),
            "std_letter_acc": float(np.std(per_subject_letter_acc)),
            "per_subject_cer": per_subject_cer,
        }
        print(
            f"{Colors.OKGREEN}{name}: CER {np.mean(per_subject_cer):.3f} "
            f"+- {np.std(per_subject_cer):.3f}, letter acc "
            f"{np.mean(per_subject_letter_acc):.3f} "
            f"+- {np.std(per_subject_letter_acc):.3f} "
            f"(mean +- std over subjects){Colors.ENDC}"
        )

    return {
        "num_subjects": len(high_gamma_subjects),
        "num_sentences": len(true_strs),
        "num_draws": num_draws,
        "lm_ckpt_accuracy": high_gamma_lm_ckpt_accuracy,
        "classes": high_gamma_class_order,
        "gesture_to_high_gamma": gesture_to_high_gamma[experiment],
        "columns": columns,
    }


if __name__ == "__main__":
    assert experiment in gesture_to_physio, f"no mapping written for {experiment}"

    # --- test sentences: the LM's own held-out split -------------------------

    # same args as the sweep, so split indices, shapes and masks are identical;
    # the placeholder features themselves are unused, real EEG probabilities
    # replace them below
    dataset = LanguageDataset(
        experiment=experiment,
        num_classes=4,
        mode="val",
        device=device,
        accuracy=1.0,
    )

    true_strs = [s for s in dataset.test_sentences]  # letters only, de-spaced
    num_sentences = min(num_sentences, len(true_strs))
    true_strs = true_strs[:num_sentences]
    max_features_len = dataset.test_features.shape[1]
    max_decode_len = dataset.test_labels.shape[1] + 2

    lm_models = {
        column: load_lm(accuracy) for column, accuracy in lm_ckpt_accuracy.items()
    }
    columns = list(lm_models)

    # --- sanity check: true-class one-hot through the acc=1.0 LM -------------

    gesture_classes_all = [
        [get_gesture_class(letter, experiment) for letter in true_str]
        for true_str in true_strs
    ]

    sanity_model = load_lm(sanity_lm_ckpt_accuracy)
    features, feature_masks = stack_sentence_features(
        gesture_classes_all, max_features_len
    )
    pred_strs = decode_sentences(sanity_model, features, feature_masks, max_decode_len)
    del sanity_model

    sanity_cers = []
    for true_str_idx, true_str in enumerate(true_strs):
        true_draws = pred_strs[
            true_str_idx * num_draws : (true_str_idx + 1) * num_draws
        ]
        sanity_cers.extend(compute_cer(pred, true_str) for pred in true_draws)

    sanity_mean = float(np.mean(sanity_cers))
    print(
        f"\n{Colors.OKGREEN}sanity check (true-class one-hot, acc={sanity_lm_ckpt_accuracy} LM): "
        f"CER {sanity_mean:.3f} over {num_sentences} test sentences{Colors.ENDC}"
    )
    print(
        "expected ~0.17 for common_8_letters / ~0.23 for asl_8_letters "
        "(current-mapping sweep, acc=1.0, val split)\n"
    )

    # --- per-subject decoding ------------------------------------------------

    per_subject_cer = {column: [] for column in columns}
    per_subject_letter_acc = {column: [] for column in columns}

    for fold in range(eegnet_config["k"]):
        # same k, fold and seed as train_eegnet.py, so these val subjects were
        # never seen by this fold's checkpoint
        data = load_physionet_data(
            split="subject",
            k=eegnet_config["k"],
            fold=fold,
            load_from_saved=True,
            skip_preprocessing=eegnet_config["skip_preprocessing"],
            fit_csp=False,
        )
        raw_epochs = data["raw_epochs"]
        labels = data["labels"]
        subject_ids = data["subject_ids"]
        val_idx = data["val_idx"]
        class_names = data["class_names"]
        num_physio_classes = data["num_classes"]

        print(
            f"{Colors.WARNING}fold {fold}: {len(np.unique(subject_ids[val_idx]))} held-out subjects{Colors.ENDC}"
        )

        for subject in np.unique(subject_ids[val_idx]):
            # val_idx is sorted, so each subject's trials stay in recording order
            subject_idx = val_idx[subject_ids[val_idx] == subject]

            # split each class by time: first part calibrates, rest is test
            calib_idx, test_idx = [], []
            for cls in range(num_physio_classes):
                cls_idx = subject_idx[labels[subject_idx] == cls]
                n_calib = round(len(cls_idx) * calib_fraction)
                calib_idx.extend(cls_idx[:n_calib])
                test_idx.extend(cls_idx[n_calib:])

            # (N, T, C) -> (N, 1, C, T), same as the training scripts
            x_calib = torch.tensor(raw_epochs[calib_idx]).transpose(1, 2).unsqueeze(1)
            x_test = torch.tensor(raw_epochs[test_idx]).transpose(1, 2).unsqueeze(1)
            y_calib = torch.tensor(labels[calib_idx])
            y_test = torch.tensor(labels[test_idx])

            x_calib, x_test = x_calib.to(device), x_test.to(device)
            y_calib, y_test = y_calib.to(device), y_test.to(device)

            # one probability pool per column: softmax over physio classes of
            # every test trial, grouped by true class, drawn from later
            pools = {}
            test_probs = build_prob_pool(load_eeg_model(fold), x_test)  # (N_test, 4)
            pools["no calibration"] = {
                cls: test_probs[y_test == cls] for cls in range(4)
            }

            model = load_eeg_model(fold)
            finetune(model, x_calib, y_calib)
            test_probs = build_prob_pool(model, x_test)
            pools["ss-tl"] = {cls: test_probs[y_test == cls] for cls in range(4)}
            del model

            subject_cer = {column: [] for column in columns}
            subject_letter_acc = {column: [] for column in columns}

            for column in columns:
                features, feature_masks = stack_sentence_features(
                    gesture_classes_all, max_features_len, pools[column]
                )
                pred_strs = decode_sentences(
                    lm_models[column], features, feature_masks, max_decode_len
                )

                for true_str_idx, true_str in enumerate(true_strs):
                    true_draws = pred_strs[
                        true_str_idx * num_draws : (true_str_idx + 1) * num_draws
                    ]

                    subject_cer[column].extend(
                        compute_cer(pred, true_str) for pred in true_draws
                    )

                    # per-letter accuracy: wrong-position and missing letters
                    # count as wrong, extra letters past the end are ignored
                    subject_letter_acc[column].extend(
                        sum(p == t for p, t in zip(pred, true_str)) / len(true_str)
                        for pred in true_draws
                    )

            for column in columns:
                per_subject_cer[column].append(float(np.mean(subject_cer[column])))
                per_subject_letter_acc[column].append(
                    float(np.mean(subject_letter_acc[column]))
                )

            print(
                f"{subject} ({len(calib_idx)} calib, {len(test_idx)} test): "
                + ", ".join(
                    f"{column} CER {per_subject_cer[column][-1]:.3f}"
                    for column in columns
                )
            )

    # --- High-Gamma column: same sentences, within-person ckpt probabilities -

    hg_results = run_high_gamma_columns(
        true_strs, gesture_classes_all, max_features_len, max_decode_len
    )

    # --- results -------------------------------------------------------------

    results = {
        "experiment": experiment,
        "num_subjects": len(next(iter(per_subject_cer.values()))),
        "num_sentences": num_sentences,
        "num_draws": num_draws,
        "calib_fraction": calib_fraction,
        "gesture_to_physio": gesture_to_physio[experiment],
        "sanity_cer": sanity_mean,
        "columns": {},
    }

    for column in columns:
        results["columns"][column] = {
            "mean_cer": float(np.mean(per_subject_cer[column])),
            "std_cer": float(np.std(per_subject_cer[column])),
            "mean_letter_acc": float(np.mean(per_subject_letter_acc[column])),
            "std_letter_acc": float(np.std(per_subject_letter_acc[column])),
            "per_subject_cer": per_subject_cer[column],
        }
        print(
            f"{Colors.OKGREEN}{column}: CER "
            f"{np.mean(per_subject_cer[column]):.3f} +- {np.std(per_subject_cer[column]):.3f}, "
            f"letter acc {np.mean(per_subject_letter_acc[column]):.3f} "
            f"+- {np.std(per_subject_letter_acc[column]):.3f} "
            f"(mean +- std over subjects){Colors.ENDC}"
        )

    # alphabetize the classes for the record
    print(
        f"classes (letters mapped as {list(gesture_to_physio[experiment])}): {class_names}"
    )

    # merge by experiment into one json, so both experiments coexist
    output_path = Path("figures/e2e_cer_results.json")
    output_path.parent.mkdir(exist_ok=True)
    saved = json.loads(output_path.read_text()) if output_path.exists() else {}
    saved[experiment] = results
    saved[f"{experiment}_high_gamma"] = hg_results
    output_path.write_text(json.dumps(saved, indent=2))
    print(f"{Colors.OKGREEN}saved {output_path}{Colors.ENDC}")
