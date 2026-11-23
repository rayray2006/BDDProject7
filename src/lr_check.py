"""Check whether a model confuses left and right: for every organ pair X_L / X_R, how much of what it
predicts as one side lies on the other side's organ in the reference.

nnU-Net mirrors scans along every axis during training and test-time augmentation by default. A mirrored
scan moves the left organs to the right without renaming their labels, so a model trained that way cannot
tell X_L from X_R and swaps them. That shows up here as:

  dice        Dice of each side against its own reference (mean of L and R), as in dice.csv
  dice_merged Dice after merging L and R into one organ in both prediction and reference
  crossed     share of the pair's overlap where a predicted side lies on the other side's reference
              (0 = never swapped, 0.5 = a coin flip, 1 = always swapped)
  n_swapped   cases where more than half of that overlap is crossed

dice_merged far above dice, together with a large crossed share, means the organ is found but put on
the wrong side. Uses the predictions evaluate.py already wrote; needs no GPU.

    python -m src.lr_check 110 -tr nnUNetTrainerNoVal_250epochs
    python -m src.lr_check 110 -p PRED_DIR          # any prediction folder
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

from src import config


def confusion(task) -> tuple[str, np.ndarray]:
    """Joint voxel counts: c[p, r] = voxels predicted as label p whose reference label is r."""
    pred_file, ref_file, k = task
    pred = np.asarray(nib.load(pred_file).dataobj)
    ref = np.asarray(nib.load(ref_file).dataobj)
    if pred.shape != ref.shape:
        raise ValueError(f"{pred_file.name}: prediction {pred.shape} and reference {ref.shape} differ")
    c = np.zeros(k * k, dtype=np.int64)
    for z in range(pred.shape[-1]):  # one slice at a time keeps memory small on 1024 x 1024 scans
        code = pred[..., z].astype(np.int32) * k + ref[..., z].astype(np.int32)
        c += np.bincount(code.ravel(), minlength=k * k)
    return pred_file.name, c.reshape(k, k)


def dice(inter: float, a: float, b: float) -> float:
    return 2 * inter / (a + b) if a + b else float("nan")


def pair_stats(c: np.ndarray, left: int, right: int) -> dict:
    pred_n, ref_n = c.sum(1), c.sum(0)
    same = c[left, left] + c[right, right]
    crossed = c[left, right] + c[right, left]
    both = [left, right]
    return {
        "dice": np.nanmean([dice(c[s, s], pred_n[s], ref_n[s]) for s in both]),
        "dice_merged": dice(c[np.ix_(both, both)].sum(), pred_n[both].sum(), ref_n[both].sum()),
        "crossed": crossed / (same + crossed) if same + crossed else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_id", type=int)
    ap.add_argument("-tr", "--trainer", default="nnUNetTrainerNoVal_250epochs")
    ap.add_argument("-c", "--configuration", default=config.DEFAULT_CONFIG)
    ap.add_argument("--plans", default=config.DEFAULT_PLANS)
    ap.add_argument("-f", "--folds", nargs="+", default=["all"])
    ap.add_argument("-p", "--pred-dir", type=Path, help="prediction folder; default the one evaluate.py writes")
    ap.add_argument("-np", "--num-processes", type=int, default=4)
    args = ap.parse_args()

    name = config.dataset_name(args.dataset_id)
    raw = config.NNUNET_RAW / name
    tag = f"{args.trainer}__{args.plans}__{args.configuration}_folds_{'_'.join(args.folds)}"
    pred_dir = args.pred_dir or config.NNUNET_RESULTS / name / "predictions" / tag
    labels = {k: int(v) for k, v in json.loads((raw / "dataset.json").read_text())["labels"].items()}
    pairs = sorted((n[:-2], labels[n], labels[n[:-2] + "_R"]) for n in labels
                   if n.endswith("_L") and n[:-2] + "_R" in labels)
    k = max(labels.values()) + 1

    refs = sorted((raw / "labelsTs").glob("*.nii.gz"))
    tasks = [(pred_dir / r.name, r, k) for r in refs if (pred_dir / r.name).exists()]
    print(f"{len(tasks)} test cases, {len(pairs)} left/right pairs, predictions in {pred_dir}")
    with Pool(max(1, args.num_processes)) as pool:
        cases = dict(pool.map(confusion, tasks))

    rows = []
    for organ, left, right in pairs:
        per_case = [pair_stats(c, left, right) for c in cases.values()]
        total = pair_stats(sum(cases.values()), left, right)  # pooled over all voxels of all cases
        rows.append({
            "organ": organ,
            "dice": np.nanmean([s["dice"] for s in per_case]),
            "dice_merged": np.nanmean([s["dice_merged"] for s in per_case]),
            "crossed": total["crossed"],
            "n_swapped": sum(s["crossed"] > 0.5 for s in per_case),
        })

    out = pred_dir / "lr_check.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'organ':<16}{'dice':>7}{'merged':>8}{'crossed':>9}{'swapped':>9}")
    for r in rows:
        print(f"{r['organ']:<16}{r['dice']:7.3f}{r['dice_merged']:8.3f}{r['crossed']:9.2f}"
              f"{r['n_swapped']:>6}/{len(cases)}")
    print(f"mean            {np.mean([r['dice'] for r in rows]):7.3f}{np.mean([r['dice_merged'] for r in rows]):8.3f}"
          f"{np.mean([r['crossed'] for r in rows]):9.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
