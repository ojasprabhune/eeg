"""
Trains the paper's DeepConvNet (Deep4Net) within-person on the High-Gamma
dataset (Schirrmeister et al. 2017), following example.py closely:

- crop training: every epoch uses all windows needed to cover each trial (two
  1000-sample windows, starting at samples 0 and 125)
- dense predictions (example.py's to_dense_prediction_model): strides become
  dilations, so one window gives 479 overlapping predictions instead of 6
- NLL over the mean of the log softmax across the window's output positions
  (exactly example.py's loss function)
- up to 800 epochs, early stop after 80 epochs without valid improvement,
  restore the best-valid weights before test (example.py's stop criterion)
- `hard_stop` (normally None, set by run_overnight.py): wall-clock time after
  which a subject stops training mid-run with its best-valid weights; a ckpt
  written that way is marked unfinished and retrains on the next run
- `stop_file`: `touch ~/Documents/academic/research/NORA/ckpts/high_gamma/STOP` stops a
  run cleanly the same way (checked every epoch, between subjects and between
  configs); run_overnight.py clears a leftover file at startup
- two-phase training, exactly example.py's `run_after_early_stop`: after the
  early stop, reset to the best weights AND optimizer state and continue
  training on train+valid combined (~25% more data) until the valid loss falls
  to the phase-1 best train loss, capped at 2x the best epoch in total; the phase-2
  weights at the stop are the final model

The architecture is the old braindecode Deep4Net with final_conv_length=2:
two first convs (25 temporal filters of length 10, then a full spatial conv),
a shared batch norm, max pool 3 stride 3, then three blocks (dropout 0.5,
length-10 convs to 50/100/200 filters, batch norm, ELU, max pool 3 stride 3),
and a length-2 classifier conv. Xavier init, no biases right before batch
norm, max-norm constraint 2.0 / 0.5 final layer (paper's recipe).
"""

from datetime import datetime
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import wandb
from torch import nn

from eeg.gesture2hand.datasets.existing import prepare_trials

# `channel_set` motor44 = the paper's 44 motor-cortex channels (example.py's C_sensors), all128 = every eeg sensor
channel_set = "motor44"
# 0 or 4 per the paper's low-cut table; the paper's deep nets peak at 92.3 (0 Hz) / 92.2 (4 Hz)
low_cut_hz = 0

# example.py's training recipe
max_epochs = 800  # paper budget; early stopping below usually ends it sooner
patience = 80  # stop after this many epochs without a valid improvement
window_samples = 1000  # example.py's input_time_length (4 s at 250 Hz), cropped out of the 1125-sample trials
batch_size = 60  # example.py's batch size
lr = 1e-3
weight_decay = 0
valid_fraction = 0.2  # paper's 80/20 split of the cleaned train trials in recording order

seeds = [0]
subjects = list(range(1, 15))  # edit to a few subjects for a quick check
hard_stop = None  # set by run_overnight.py: stop training at this wall-clock time; unfinished subjects retrain on the next run
stop_file = Path("~/Documents/academic/research/NORA/ckpts/high_gamma/STOP").expanduser()  # touch this file to stop the run cleanly at the next epoch
device = "mps"
save_dir = Path("~/Documents/academic/research/NORA/ckpts/high_gamma/crop_window_fixed").expanduser()
results_dir = Path("figures/high_gamma/window_fixed")

class_names = ["right_hand", "left_hand", "rest", "feet"]


def stop_requested() -> bool:
    """The wall-clock deadline or the STOP sentinel file — checked at every epoch."""
    return (hard_stop is not None and datetime.now() >= hard_stop) or stop_file.exists()


class DeepConvNet(nn.Module):
    """
    Deep4Net from example.py (final_conv_length=2): 25 temporal filters of
    length 10, a full spatial conv, shared batch norm, max pool 3 stride 3,
    then three conv blocks (50, 100, 200 filters, length-10 convs, dropout 0.5,
    max pool 3 stride 3) and a length-2 classifier conv. Input
    (batch, 1, C, T), output (batch, num_classes, window positions).
    """

    def __init__(self, num_channels: int, num_classes: int = 4,
                 first_filters: int = 25, kern_length: int = 10,
                 pool_window: int = 3, pool_stride: int = 3,
                 filters_2: int = 50, filters_3: int = 100, filters_4: int = 200,
                 later_kern_length: int = 10, final_conv_length: int = 2,
                 dropout: float = 0.5) -> None:
        super().__init__()
        self.conv_time = nn.Conv2d(1, first_filters, (1, kern_length), bias=False)  # no bias: the shared batch norm after the spatial conv makes any constant shift a no-op
        self.conv_spatial = nn.Conv2d(first_filters, first_filters, (num_channels, 1), bias=False)  # full conv (not depthwise) per the old deep4.py
        self.batch_norm = nn.BatchNorm2d(first_filters, eps=1e-5)  # single shared bn after both convs
        self.elu = nn.ELU()
        # strides are replaced by dilations (3, 9, 27, 81), so every time position gets a prediction
        self.pools = nn.ModuleList([nn.MaxPool2d((1, pool_window), stride=1, dilation=(1, pool_stride**i)) for i in range(4)])
        self.block2_dropout = nn.Dropout(dropout)
        self.block2_filters = nn.Conv2d(first_filters, filters_2, (1, later_kern_length), dilation=(1, pool_stride), bias=False)
        self.block2_norm = nn.BatchNorm2d(filters_2, eps=1e-5)
        self.block3_dropout = nn.Dropout(dropout)
        self.block3_filters = nn.Conv2d(filters_2, filters_3, (1, later_kern_length), dilation=(1, pool_stride**2), bias=False)
        self.block3_norm = nn.BatchNorm2d(filters_3, eps=1e-5)
        self.block4_dropout = nn.Dropout(dropout)
        self.block4_filters = nn.Conv2d(filters_3, filters_4, (1, later_kern_length), dilation=(1, pool_stride**3), bias=False)
        self.block4_norm = nn.BatchNorm2d(filters_4, eps=1e-5)
        self.final_filters = nn.Conv2d(filters_4, num_classes, (1, final_conv_length), dilation=(1, pool_stride**4))
        torch.nn.init.xavier_uniform_(self.conv_time.weight, gain=1)  # xavier init, same as the old code
        torch.nn.init.xavier_uniform_(self.conv_spatial.weight, gain=1)
        for block_filters, block_norm in [(self.block2_filters, self.block2_norm),
                                          (self.block3_filters, self.block3_norm),
                                          (self.block4_filters, self.block4_norm)]:
            torch.nn.init.xavier_uniform_(block_filters.weight, gain=1)
            torch.nn.init.constant_(block_norm.weight, 1)
            torch.nn.init.constant_(block_norm.bias, 0)
        torch.nn.init.xavier_uniform_(self.final_filters.weight, gain=1)
        torch.nn.init.constant_(self.final_filters.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1, num_channels, T) -> (batch, num_classes, window positions)."""
        out = self.conv_time(x)  # (B, 25, C, T - 9)
        out = self.conv_spatial(out)  # (B, 25, 1, T - 9)
        out = self.elu(self.batch_norm(out))
        out = self.pools[0](out)  # (B, 25, 1, T - 11)
        for pool, drop, conv, norm in [(self.pools[1], self.block2_dropout, self.block2_filters, self.block2_norm),
                                 (self.pools[2], self.block3_dropout, self.block3_filters, self.block3_norm),
                                 (self.pools[3], self.block4_dropout, self.block4_filters, self.block4_norm)]:
            out = drop(out)
            out = self.elu(norm(conv(out)))
            out = pool(out)
        out = self.final_filters(out)  # (B, 4, 1, T - 521) logits per window position
        return out.squeeze(2)


def apply_max_norm(model: DeepConvNet) -> None:
    """Max-norm from the paper: L2 2.0 for every layer, 0.5 for the final layer."""
    last_weight = None
    for module in list(model.children()):
        if hasattr(module, "weight") and not module.__class__.__name__.startswith("BatchNorm"):
            module.weight.data = torch.renorm(module.weight.data, 2, 0, maxnorm=2)
            last_weight = module.weight
    if last_weight is not None:
        last_weight.data = torch.renorm(last_weight.data, 2, 0, maxnorm=0.5)


def crop_starts(n_samples: int, window: int, stride: int) -> list[int]:
    """Window start offsets covering [0, n_samples): windows every `stride`
    samples plus one right-aligned final window. `stride` is the model's
    positions per window = example.py's n_preds_per_input, so the per-position
    softmax sums tile the trial without gaps."""
    starts = list(range(0, n_samples - window + 1, stride))
    if starts[-1] != n_samples - window:
        starts.append(n_samples - window)
    return starts


def trial_probs(model: DeepConvNet, x: torch.Tensor, positions: int) -> torch.Tensor:
    """(N, 4) per-trial probabilities, example.py's trial evaluation: every
    covering window contributes its per-position log-softmax, and the trial
    prediction is the softmax of the mean log-softmax over all positions,
    counting positions covered by two windows only once."""
    starts = crop_starts(x.shape[3], window_samples, positions)
    model.eval()
    summed_log = torch.zeros((len(x), 4), device=device)
    covered = 0  # positions already counted by earlier windows
    with torch.no_grad():
        for window_start in starts:
            for batch_start in range(0, len(x), batch_size):
                windows = x[batch_start : batch_start + batch_size, :, :,
                            window_start : window_start + window_samples]  # (B, 1, C, 1000)
                summed_log[batch_start : batch_start + batch_size] += torch.log_softmax(model(windows), dim=1)[:, :, covered - window_start:].sum(dim=2)
            covered = window_start + positions
    return torch.softmax(summed_log / covered, dim=1)


def trial_acc(model: DeepConvNet, x: torch.Tensor, y: torch.Tensor, positions: int) -> float:
    probs = trial_probs(model, x, positions)
    return float((probs.argmax(dim=1) == y).float().mean().item())


def train_one_epoch(model: DeepConvNet, x: torch.Tensor, y: torch.Tensor,
                    positions: int, optimizer, loss_fn) -> float:
    """One crop-training epoch over the whole (x, y): every trial contributes
    all its covering 1000-sample windows, NLL on the mean log-softmax over the
    window's output positions. Returns the mean batch loss."""
    model.train()
    starts = crop_starts(x.shape[3], window_samples, positions)  # [0, 125]
    perm = torch.randperm(len(y) * len(starts))  # new random order of all (trial, window) pairs every epoch
    batches = perm.tensor_split(max(1, len(perm) // batch_size))  # equal-sized batches, no tiny last one
    epoch_loss = 0.0
    for pairs in batches:
        batch = pairs % len(y)  # which trial
        windows = torch.stack(
            [x[i, :, :, starts[w] : starts[w] + window_samples]
             for i, w in zip(batch.tolist(), (pairs // len(y)).tolist())]
        )  # (B, 1, C, 1000)
        batch = batch.to(device)
        log_probs = torch.log_softmax(model(windows), dim=1)  # (B, 4, positions)
        loss = loss_fn(log_probs.mean(dim=2), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        apply_max_norm(model)
        epoch_loss += loss.item()
    return epoch_loss / len(batches)


def eval_loss(model: DeepConvNet, x: torch.Tensor, y: torch.Tensor, positions: int, loss_fn) -> float:
    """NLL on the mean log-softmax per window, averaged over every window of
    the trial tiling (example.py's monitored valid_loss column)."""
    model.eval()
    starts = crop_starts(x.shape[3], window_samples, positions)
    total_loss = 0.0
    n_windows = 0
    with torch.no_grad():
        for window_start in starts:
            for batch_start in range(0, len(y), batch_size):
                windows = x[batch_start : batch_start + batch_size, :, :,
                            window_start : window_start + window_samples]  # (B, 1, C, 1000)
                log_probs = torch.log_softmax(model(windows), dim=1)  # (B, 4, positions)
                batch_loss = loss_fn(log_probs.mean(dim=2), y[batch_start : batch_start + batch_size])
                total_loss += batch_loss.item() * len(windows)
                n_windows += len(windows)
    return total_loss / n_windows


def wandb_init_safe(name: str, group: str, config: dict):
    """wandb.init with retries and a longer init timeout - a wifi blip killed
    the first full run at subject 6 (ConnectionError retry loop, then a 90 s
    init timeout)."""
    import time

    for attempt in range(5):
        try:
            return wandb.init(
                name=name,
                group=group,
                entity="prabhuneojas-evergreen-valley-high-school",
                project="eeg",
                config=config,
                settings=wandb.Settings(init_timeout=120),
            )
        except wandb.errors.CommError as error:
            if attempt == 4:
                raise
            print(f"wandb init failed ({error}); retry {attempt + 1}/5 in 20 s")
            time.sleep(20)


def load_result(subject: int, seed: int) -> dict | None:
    """Rebuilds the result dict from a finished subject's ckpt, so reruns resume."""
    path = save_dir / f"deep_crop_{channel_set}_lowcut{low_cut_hz}_subject{subject}_seed{seed}.pth"
    if not path.exists():
        return None
    ckpt = torch.load(path, weights_only=False)
    if not ckpt.get("finished", False):  # stopped by the overnight hard stop: retrain from scratch
        return None
    preds = torch.tensor(ckpt["probs"]).argmax(dim=1).numpy()  # (160,)
    mask = np.array(ckpt["mask_test"])
    y_test = np.array(ckpt["y_test"])
    return {
        "valid": float(ckpt["valid_acc"]), "best_epoch": int(ckpt["best_epoch"]),
        "test_clean": float((preds[mask] == y_test[mask]).mean()),
        "test_all": float((preds == y_test).mean()),
        "preds_clean": preds[mask],
        "y_test_clean": y_test[mask],
    }


def train_subject(subject: int, seed: int) -> dict:
    run_name = f"deep_crop_{channel_set}_lowcut{low_cut_hz}_subject{subject}_seed{seed}"
    print(f"--- {run_name}")

    x_train, y_train, names, mask_train = prepare_trials(subject, "train", channel_set, low_cut_hz)
    x_train, y_train = x_train[mask_train], y_train[mask_train]
    n_train = round(len(y_train) * (1 - valid_fraction))
    x_valid, y_valid = x_train[n_train:], y_train[n_train:]
    x_train, y_train = x_train[:n_train], y_train[:n_train]

    x_train = torch.tensor(x_train).unsqueeze(1).to(device)  # (N, 1, C, 1125) whole trials
    y_train = torch.tensor(y_train).to(device)
    x_valid = torch.tensor(x_valid).unsqueeze(1).to(device)
    y_valid = torch.tensor(y_valid).to(device)
    x_test, y_test, _, mask_test = prepare_trials(subject, "test", channel_set, low_cut_hz)
    x_test = torch.tensor(x_test).unsqueeze(1).to(device)
    y_test = torch.tensor(y_test).to(device)

    run = wandb_init_safe(
        run_name,
        group=f"deep_crop_{channel_set}_lowcut{low_cut_hz}",
        config={
            "architecture": "DeepConvNet",
            "training": "dense_crop",
            "dataset": "high_gamma",
            "channel_set": channel_set,
            "low_cut_hz": low_cut_hz,
            "num_channels": len(names),
            "window_samples": window_samples,
            "max_epochs": max_epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "valid_fraction": valid_fraction,
            "n_train": n_train,
            "n_valid": len(y_valid),
            "subject": subject,
            "seed": seed,
        },
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DeepConvNet(num_channels=len(names)).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dummy = torch.zeros(1, 1, len(names), window_samples, device=device)
    with torch.no_grad():
        positions = int(model(dummy).shape[-1])  # window output positions = example.py's n_preds_per_input (479)
    print(f"params: {param_count:,}, window positions: {positions}")
    run.log({"param_count": param_count, "positions_per_window": positions})

    loss_fn = nn.NLLLoss()  # example.py: NLL on the mean over positions of the log softmax
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # --- phase 1: train on the 80% split with early stopping on valid
    # (example.py's first stop), remembering the best model AND optimizer state
    best_state = None  # best-valid weights, restored before phase 2 and test
    best_optimizer = None  # optimizer state at the best epoch, restored for phase 2 (example.py does the same)
    best_train_loss = None  # the train loss at the best epoch: phase 2's stop target
    best_valid_acc = -1.0
    best_epoch = 0
    stale_epochs = 0  # epochs since the last valid improvement
    finished = True  # only the overnight hard stop below flips this to False, meaning: retrain the subject on the next run
    for epoch in range(max_epochs):
        if stop_requested():  # overnight deadline or the STOP file hit mid-subject
            print("stop requested, stopping this subject with the best-valid weights so far")
            finished = False
            break
        train_loss = train_one_epoch(model, x_train, y_train, positions, optimizer, loss_fn)
        valid_acc = trial_acc(model, x_valid, y_valid, positions)
        run.log({"epoch": epoch + 1, "train_loss": train_loss, "valid_acc": valid_acc})
        # like example.py: only a strict improvement resets the counter, but a tie still replaces the best weights
        stale_epochs = 0 if valid_acc > best_valid_acc else stale_epochs + 1
        if valid_acc >= best_valid_acc:
            best_valid_acc = valid_acc
            best_epoch = epoch + 1
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_optimizer = deepcopy(optimizer.state_dict())
            best_train_loss = eval_loss(model, x_train, y_train, positions, loss_fn)  # dropout off, same measure as valid loss
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1}: valid {valid_acc:.3f}, best {best_valid_acc:.3f} @ epoch {best_epoch}")
        if stale_epochs >= patience:
            print(f"early stop after {stale_epochs} epochs without valid improvement")
            break

    if best_state is None:  # the hard stop hit before the first epoch finished: fall back to the untrained weights
        best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)

    if finished:
        # --- phase 2 (example.py's run_after_early_stop): reset to the best
        # weights + optimizer, then keep training on train+valid combined
        # (~25% more data) until the valid loss falls to the phase-1 best train
        # loss, capped at 2x the best epoch. The phase-2 weights at the stop
        # are the final model (their remember-best drifts to the last epoch
        # here, since the memorized valid keeps improving).
        model.load_state_dict(best_state)
        optimizer.load_state_dict(best_optimizer)
        x_all = torch.cat([x_train, x_valid])
        y_all = torch.cat([y_train, y_valid])
        for epoch in range(best_epoch):  # their cap: 2x the best epoch in total, counting phase 1
            if stop_requested():
                print("stop requested during phase 2")
                finished = False
                break
            train_loss = train_one_epoch(model, x_all, y_all, positions, optimizer, loss_fn)
            valid_loss = eval_loss(model, x_valid, y_valid, positions, loss_fn)  # valid is inside train now: example.py's monitored column
            run.log({"epoch": epoch + 1, "train_loss": train_loss, "valid_loss": valid_loss, "phase": 2})
            if (epoch + 1) % 20 == 0:
                print(f"phase 2 epoch {epoch + 1}: train loss {train_loss:.4f}, valid loss {valid_loss:.4f} "
                      f"(target {best_train_loss:.4f})")
            if valid_loss <= best_train_loss:  # their ColumnBelow stop: the net fits the extra data as well as it fit the split
                print(f"phase 2: valid loss reached the phase-1 train loss after {epoch + 1} epochs")
                break
    else:
        model.load_state_dict(best_state)  # hard-stopped subject: the ckpt below saves the best-so-far weights, marked unfinished
    probs = trial_probs(model, x_test, positions)  # (160, 4) mean softmax per test trial
    test_acc_all = float((probs.argmax(dim=1) == y_test).float().mean().item())
    mask = torch.tensor(mask_test, device=device)
    test_acc_clean = float((probs.argmax(dim=1)[mask] == y_test[mask]).float().mean().item())

    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "num_channels": len(names), "valid_acc": best_valid_acc,
         "best_epoch": best_epoch, "finished": finished, "probs": probs.cpu().numpy(),
         "y_test": y_test.cpu().numpy(), "mask_test": mask_test},
        save_dir / f"{run_name}.pth",
    )

    print(
        f"subject {subject} seed {seed}: best valid {best_valid_acc:.3f} @ epoch {best_epoch}, "
        f"test clean {test_acc_clean:.3f}, test all-160 {test_acc_all:.3f} ({n_train} train / {len(y_valid)} valid)"
    )
    try:
        run.log({"test_acc_clean": test_acc_clean, "test_acc_all": test_acc_all, "best_epoch": best_epoch})
        run.finish()
    except Exception as error:  # network failure after training is fine to lose the summary over
        print(f"wandb finish failed ({error})")

    return {
        "valid": best_valid_acc, "best_epoch": best_epoch,
        "test_clean": test_acc_clean, "test_all": test_acc_all,
        "preds_clean": probs.argmax(dim=1)[mask].cpu().numpy(),
        "y_test_clean": y_test[mask].cpu().numpy(),
    }


def run_all(seed: int, subject_list: list[int] | None = None) -> None:
    """Trains every unfinished subject of the config (skipping the ones past the
    hard stop), aggregates what it got through and writes the results json — a
    partial overnight run simply lists fewer subjects, the next run finishes it."""
    if subject_list is None:
        subject_list = subjects
    accs_clean, accs_all = [], []
    seen = []  # subjects aggregated so far
    confusion = np.zeros((4, 4), dtype=np.int64)
    for subject in subject_list:
        result = load_result(subject, seed)  # resume: finished subjects keep their ckpt
        if result is None:
            if stop_requested():  # don't start a subject we can't finish
                print("stop requested, leaving the remaining subjects for the next run")
                break
            result = train_subject(subject, seed)
        else:
            print(f"subject {subject} seed {seed}: resumed from ckpt, "
                  f"test clean {result['test_clean']:.3f}, test all-160 {result['test_all']:.3f}")
        accs_clean.append(result["test_clean"])
        accs_all.append(result["test_all"])
        seen.append(subject)
        for true, pred in zip(result["y_test_clean"], result["preds_clean"]):
            confusion[true][pred] += 1
    if not seen:
        print("no subjects finished, skipping the aggregate and the json")
        return
    print(f"\n{len(seen)} subjects, seed {seed}: test clean {np.mean(accs_clean):.3f} +- {np.std(accs_clean):.3f}, "
          f"test all-160 {np.mean(accs_all):.3f} +- {np.std(accs_all):.3f}")
    print("per-subject test clean:", [round(a, 3) for a in accs_clean])
    print("aggregated clean confusion (rows true, cols pred, order right_hand/left_hand/rest/feet):")
    print(confusion)

    results_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "model": "deep_crop", "channel_set": channel_set, "low_cut_hz": low_cut_hz, "seed": seed,
        "max_epochs": max_epochs, "patience": patience, "window_samples": window_samples,
        "subjects": seen, "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "per_subject_test_clean": accs_clean, "per_subject_test_all": accs_all,
        "mean_test_clean": float(np.mean(accs_clean)), "std_test_clean": float(np.std(accs_clean)),
        "mean_test_all": float(np.mean(accs_all)), "std_test_all": float(np.std(accs_all)),
        "confusion_clean": confusion.tolist(), "class_names": class_names,
    }
    (results_dir / f"deep_crop_{channel_set}_lowcut{low_cut_hz}_seed{seed}.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    for seed in seeds:
        run_all(seed)
