"""Rebuild and score either synthetic inverse study without leaving arrays in the checkout."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def pair(root):
    import fit
    import hidden
    import score

    seen, answers, ranges = (root / name for name in ("seen.npz", "answers.npz", "ranges.npz"))
    fit.choose()
    hidden.main(seen, answers)
    for metres in (10, 30, 60, 90):
        for errors in (False, True) if metres in (10, 60) else (False,):
            print(f"Well {metres} m, reading errors {errors}")
            fit.fit(seen, metres, ranges, errors)
            score.main(ranges, answers)


def recharge(root):
    import recharge_fit
    import recharge_hidden
    import recharge_score

    seen, answers, told, ranges = (root / name for name in ("seen.npz", "answers.npz", "told.npz", "ranges.npz"))
    recharge_hidden.main(seen, answers)
    # Only the control receives the true recharge fraction. The unseen heads stay in answers.
    with np.load(answers) as data:
        np.savez(told, f=data["f"])
    recharge_fit.main(seen, told, ranges)
    recharge_score.main(ranges, answers)


if __name__ == "__main__":
    studies = {"pair": pair, "recharge": recharge}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=studies)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        studies[args.study](Path(folder))
