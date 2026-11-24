"""Builds per-subject npy arrays (+ meta.json) for the High-Gamma within-person
dataset from the GIN BBCI .mat files, exactly like save_dataset.py does for
PhysioNet: builders live in the package, this script just runs them."""

from eeg.gesture2hand.datasets.existing import build_all

build_all()
