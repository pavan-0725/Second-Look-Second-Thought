"""Shared locations. Override with environment variables instead of editing commands:

  DATA_ROOT     folder holding Repcount/, vstat/, gen_pilot/, repcount_val/   (default: ../data next to stage0/)
  RESULTS_ROOT  where pilot results go                                        (default: stage0/results)
"""
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("DATA_ROOT", os.path.join(HERE, "..", "data")))
RESULTS = os.path.abspath(os.environ.get("RESULTS_ROOT", os.path.join(HERE, "results")))


def data(*p):
    return os.path.join(DATA, *p)


def results(*p):
    return os.path.join(RESULTS, *p)


def find_repcount(split, root=None):
    """Locate <...>/annotation/<split>.csv and <...>/video/<split>/ under the RepCount folder,
    whatever the wrapper folder is called (e.g. Repcount/LLSP/...)."""
    root = root or next((p for p in (data("Repcount"), data("RepCount"), data("RepCountA"), data("repcount"))
                         if os.path.isdir(p)), data("Repcount"))
    csvs = sorted(glob.glob(os.path.join(root, "**", "annotation", f"{split}.csv"), recursive=True))
    vids = sorted(glob.glob(os.path.join(root, "**", "video", split), recursive=True))
    if not csvs or not vids:
        raise FileNotFoundError(
            f"Could not find annotation/{split}.csv and video/{split}/ under {root}. "
            f"Found csv={csvs}, video={vids}. Pass --csv and --videos explicitly.")
    return csvs[0], vids[0]
