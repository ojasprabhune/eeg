"""High-Gamma dataset (Schirrmeister et al. 2017) within-person: .mat reader,
download helper, the example.py-compatible preprocessing and the npy builder.

Load source is the GIN BBCI .mat files (robintibor/high-gamma-dataset), not the
MOABB/EDF mirrors: the .mat train files hold the paper recordings (~813-897
trials after bad-trial removals, subject 1 only 320) while the moabb EDFs
mirror the 4-run reduced subject-1 subset for every subject.
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.signal


download_root = Path("~/Documents/academic/research/NORA/recordings/high_gamma").expanduser()
dataset_root = download_root / "dataset"
mat_root = download_root / "hgd_mat"
mat_url_base = "https://gin.g-node.org/robintibor/high-gamma-dataset/raw/master/data"

sfreq = 500.0  # .mat recordings and builder npys
target_sfreq = 250.0  # example.py resamples to 250 Hz for decoding
epoch_start_ms = -500  # example.py's ival [-500, 4000]; builder npys store [-500, 4500]
epoch_end_ms = 4000
class_names = ["Right Hand", "Left Hand", "Rest", "Feet"]  # .mat className order
label_names = ["right_hand", "left_hand", "rest", "feet"]  # label desc 1..4 -> 0..3
unit_scale = 0.9998808527582929  # µV scale of the .mat values, calibrated against the subject-1 moabb EDF copy

# the paper's motor-cortex electrode subset, 44 sensors — matches example.py's C_sensors exactly
motor_channels = [
    "FC5", "FC1", "FC2", "FC6", "C3", "C4", "CP5", "CP1", "CP2", "CP6",
    "FC3", "FCz", "FC4", "C5", "C1", "C2", "C6", "CP3", "CPz", "CP4",
    "FFC5h", "FFC3h", "FFC4h", "FFC6h", "FCC5h", "FCC3h", "FCC4h", "FCC6h",
    "CCP5h", "CCP3h", "CCP4h", "CCP6h", "CPP5h", "CPP3h", "CPP4h", "CPP6h",
    "FFC1h", "FFC2h", "FCC1h", "FCC2h", "CCP1h", "CCP2h", "CPP1h", "CPP2h",
]


def mat_path(side: str, subject: int) -> Path:
    return mat_root / side / f"{subject}.mat"


def download_mat(side: str, subject: int) -> None:
    target = mat_path(side, subject)
    if target.exists():
        return
    subprocess.run(
        ["curl", "-sfL", "--retry", "3", "--create-dirs", "-C", "-",
         "-o", str(target), f"{mat_url_base}/{side}/{subject}.mat"],
        check=True,
    )


def ref_str(file: h5py.File, ref) -> str:
    return "".join(chr(int(c)) for c in file[ref][()].ravel())


def read_mat(side: str, subject: int):
    """µV float32 signal (C, T) @ 500 Hz, channel names, marker times (ms) and labels."""
    with h5py.File(mat_path(side, subject), "r") as file:
        clab = [ref_str(file, ref) for ref in file["nfo/clab"][:].squeeze()]
        names = [ref_str(file, ref) for ref in file["mrk/className"][:].squeeze()]
        assert names == class_names, f"unexpected className order {names}"
        samples = int(file["nfo/T"][()].squeeze())
        signal = np.empty((samples, len(clab)), np.float32)  # (samples, 133)
        for i, _ in enumerate(clab):
            signal[:, i] = unit_scale * file[f"ch{i + 1}"][:].squeeze()
        signal = signal.T  # (133, samples)
        t_ms = file["mrk/time"][()].squeeze()
        desc = file["mrk/event/desc"][()].squeeze().astype(np.int64)
    eeg_mask = ~np.array([n.startswith(("EOG", "EMG")) for n in clab])  # 128 eeg, 5 aux dropped
    signal = signal[eeg_mask]
    names = [n for n in clab if not n.startswith(("EOG", "EMG"))]
    labels = desc - 1
    return signal, names, t_ms, labels


def clean_trial_mask(signal: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """|µV| > 800 anywhere in the [0, 4000] ms window marks the trial for removal (example.py)."""
    mask = np.ones(len(t_ms), bool)
    for i, t0_ms in enumerate(t_ms):
        i0 = int(np.round(t0_ms * sfreq / 1000))
        window = signal[:, i0 : i0 + int(4000 * sfreq / 1000)]
        mask[i] = np.max(np.abs(window)) < 800
    return mask


def exponential_running_standardize(data: np.ndarray, factor_new=0.001, init_block_size=None, eps=1e-4) -> np.ndarray:
    """Causal exponential running standardization, (T, C) -> (T, C), port of braindecode signalproc."""
    df = pd.DataFrame(data)
    meaned = df.ewm(alpha=factor_new).mean()
    demeaned = df - meaned
    squared = demeaned * demeaned
    square_ewmed = squared.ewm(alpha=factor_new).mean()
    standardized = demeaned / np.maximum(eps, np.sqrt(np.array(square_ewmed)))
    if init_block_size is not None:
        init_mean = np.mean(data[:init_block_size], axis=0, keepdims=True)
        init_std = np.std(data[:init_block_size], axis=0, keepdims=True)
        standardized[:init_block_size] = (
            data[:init_block_size] - init_mean
        ) / np.maximum(eps, init_std)
    return np.array(standardized)


def highpass_cnt(data: np.ndarray, low_cut_hz, fs: float, filt_order=3, axis=1) -> np.ndarray:
    """Causal 3rd-order butterworth highpass, port of braindecode signalproc."""
    if (low_cut_hz is None) or (low_cut_hz == 0):
        return data.copy()
    b, a = scipy.signal.butter(filt_order, low_cut_hz / (fs / 2.0), btype="highpass")
    return scipy.signal.lfilter(b, a, data, axis=axis)


def prepare_trials(subject: int, side: str = "train", channel_set: str = "motor44", low_cut_hz=0.0, clean=False):
    """example.py preprocessing -> x (N, C, n_times), y labels, channel names, clean mask.

    channel_set 'motor44' keeps the paper's motor-cortex subset, 'all128' keeps every eeg
    channel. Returns all trials by default; clean=True drops the |µV|>800 leakage trials.
    """
    signal, names, t_ms, labels = read_mat(side, subject)
    if channel_set == "motor44":
        keep_idx = [names.index(n) for n in motor_channels]
        keep_names = list(motor_channels)
    elif channel_set == "all128":
        keep_idx = list(range(len(names)))
        keep_names = list(names)
    else:
        raise ValueError(f"unknown channel_set: {channel_set}")

    sig = scipy.signal.resample_poly(signal[keep_idx], 1, 2, axis=-1).astype(np.float32)
    sig = highpass_cnt(sig, low_cut_hz, target_sfreq, axis=1)
    standardized = exponential_running_standardize(sig.T, factor_new=0.001, init_block_size=1000)
    sig = np.ascontiguousarray(standardized.T.astype(np.float32))

    i0 = np.round(t_ms * target_sfreq / 1000).astype(int)
    start = int(epoch_start_ms * target_sfreq / 1000)  # -125
    n_times = int((epoch_end_ms - epoch_start_ms) * target_sfreq / 1000)  # 1125
    assert (i0 + start >= 0).all() and (i0 + start + n_times <= sig.shape[1]).all(), "trial outside recording"
    x = np.empty((len(i0), len(keep_names), n_times), np.float32)  # (N, C, 1125)
    for i, trial_start in enumerate(i0 + start):
        x[i] = sig[:, trial_start : trial_start + n_times]
    mask = clean_trial_mask(signal, t_ms)  # all 128 channels decide, like example.py, not just the 44 kept
    if clean:
        x, labels = x[mask], labels[mask]
    return x, labels, keep_names, mask


def build_subject(subject: int) -> dict:
    """Per-subject npys: µV float32 (N, 128, 2500) trials at [-500, 4500] ms — used by the decoder, not the trainers."""
    train_sig, train_names, train_t, train_labels = read_mat("train", subject)
    test_sig, test_names, test_t, test_labels = read_mat("test", subject)
    keep = [n for n in train_names if n in set(test_names)]  # electrode order preserved; the .mat did not lose subject 14's channels, only the moabb EDF did
    epoch_samples = 2500
    for side in ["train", "test"]:
        out_dir = dataset_root / f"subject_{subject}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sig, names = (train_sig, train_names) if side == "train" else (test_sig, test_names)
        t0, labels = (train_t, train_labels) if side == "train" else (test_t, test_labels)
        keep_idx = [names.index(n) for n in keep]
        i0 = np.round(t0 * sfreq / 1000).astype(int)
        assert (i0 + epoch_samples <= sig.shape[1]).all(), f"subject {subject} {side} trial outside signal"
        epochs = np.empty((len(i0), len(keep), epoch_samples), np.float32)  # (N, 128, 2500)
        for i, start in enumerate(i0):
            epochs[i] = sig[keep_idx][:, start : start + epoch_samples]
        np.save(out_dir / f"{side}_epochs.npy", epochs)
        np.save(out_dir / f"{side}_labels.npy", labels)
        np.save(out_dir / f"{side}_channels.npy", np.array(keep))
    return {"train_trials": len(train_t), "test_trials": len(test_t), "n_channels": len(keep)}


def build_all(subjects=range(1, 15)) -> None:
    counts = {}
    for s in subjects:
        download_mat("train", s)
        download_mat("test", s)
        counts[s] = build_subject(s)
        print(f"subject {s}: {counts[s]}")
    meta = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source": mat_url_base,
        "mat_root": str(mat_root),
        "sfreq": sfreq,
        "epoch_ms": [-500, 4500],
        "class_names": class_names,
        "label_names": label_names,
        "unit_scale_vs_moabb_edf": unit_scale,
        "unit": "uV after scale",
        "counts": {str(k): v for k, v in counts.items()},
        "subject_1_train_note": "subject 1's train .mat is the 4-run (320-trial) reduced version; subjects 2-14 are the full ~11-run train files",
    }
    dataset_root.mkdir(parents=True, exist_ok=True)
    (dataset_root / "meta.json").write_text(json.dumps(meta, indent=2))
    print("saved to", dataset_root)


def load_saved_trials(subject: int, side: str = "train"):
    out_dir = dataset_root / f"subject_{subject}"
    return (
        np.load(out_dir / f"{side}_epochs.npy"),
        np.load(out_dir / f"{side}_labels.npy"),
        np.load(out_dir / f"{side}_channels.npy"),
    )
