"""
Overnight launcher for the crop-training grid: runs the benchmark configs that
are still unfinished, then the deep nets again as extra seed replicates, and
stops before the morning deadline. How the stop works: each trainer checks the wall clock on
every epoch, saves its best-valid weights, and marks the subject unfinished, so
the next run retrains just that subject. Resume-friendly: finished subjects
keep their ckpts, so rerunning this script tomorrow night continues exactly
where tonight stopped.
"""

from datetime import datetime
from pathlib import Path
import importlib.util

# a subject still training at this time wraps up with its best-so-far weights
# (final eval + ckpt save take a few minutes), so everything is saved by 8:00
hard_stop = datetime(2026, 11, 20, 7, 50)

# touch this file to stop the whole chain cleanly at the next epoch (the
# current subject saves its best-so-far weights and retrains on the next run)
stop_file = Path("~/Documents/academic/research/NORA/ckpts/high_gamma/STOP").expanduser()
if stop_file.exists():  # leftover from an earlier stop would halt this run immediately
    stop_file.unlink()
    print("cleared the stale STOP file")

# benchmark configs, then the deep seed replicates (the repo's table is a mean
# over 3 seeds; the deep 3-seed grid is complete as of 2026-11-19, shallow
# seeds 1-2 are optional). Fully ckpt-resumable: a hard-stopped subject just
# continues the next night.
grid = [
    ("shallow4", "train_shallow.py", 4, 0),  # repo target 94.6, the headline shallow numbers
    ("shallow0", "train_shallow.py", 0, 0),  # repo target 88.9
    ("deep0", "train_deep.py", 0, 0),  # repo target 92.3 (done night 2, resumes instantly)
    ("deep4", "train_deep.py", 4, 0),  # repo target 92.2 (done night 2, resumes instantly)
    ("deep0_s1", "train_deep.py", 0, 1),  # seed replicate (done day 4, resumes instantly)
    ("deep4_s1", "train_deep.py", 4, 1),  # seed replicate (done night 5, resumes instantly)
    ("deep0_s2", "train_deep.py", 0, 2),  # seed replicate 2 of 3 (done night 5, resumes instantly)
    ("deep4_s2", "train_deep.py", 4, 2),  # seed replicate 2 of 3 (done 2026-11-19, resumes instantly)
]

here = Path(__file__).parent


def load_module(name: str, file: str):
    """A fresh module per config entry so its constants can differ between entries."""
    spec = importlib.util.spec_from_file_location(name, here / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


for name, file, low_cut, seed in grid:
    if stop_file.exists():
        print("STOP file present, skipping the rest of the grid")
        break
    print(f"\n=== {name} starting at {datetime.now():%H:%M} ===")
    mod = load_module(f"overnight_{name}", file)
    mod.subjects = list(range(1, 15))  # the full benchmark grid
    mod.low_cut_hz = low_cut
    mod.hard_stop = hard_stop
    mod.run_all(seed)
    print(f"=== {name} reached {datetime.now():%H:%M} ===")

print(f"\novernight run done at {datetime.now():%H:%M}")
