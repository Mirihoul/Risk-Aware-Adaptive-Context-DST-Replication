"""Check the 26-page manuscript tables from the archived inputs. No training."""
import csv
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def main():
    for script in ["results/verify.py", "results/verify_turns.py",
                   "results/verify_official.py", "models/verify.py"]:
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
    splits = read_csv("data_splits/dialogue_partitions.csv")
    counts = Counter(row["partition"] for row in splits)
    check(len({r["dialogue_id"] for r in splits}) == len(splits) == 4700
          and counts == {"dst_training": 3700, "dst_validation": 100,
                         "selector_training": 300, "selector_calibration": 100,
                         "internal_test": 500}, "T2 partition IDs")
    print("T2 original dialogue counts:", dict(counts))
    grid = read_csv("selector/grille_calibration.csv")
    rows = sorted(grid, key=lambda r: float(r["seuil"]))
    check(len(rows) == 202 and float(rows[0]["seuil"]) == -1
          and all(abs(float(r["seuil"]) - i/200) < 1e-10
                  for i, r in enumerate(rows[1:])), "T3 grid")
    feasible = [r for r in rows[1:] if int(r["pertes"]) <= 9]
    winner = min(feasible, key=lambda r: (int(r["tokens_total"]), int(r["pertes"]), float(r["seuil"])))
    check(len(feasible) == 17 and float(winner["seuil"]) == 0.08
          and sum(r["tokens_total"] == winner["tokens_total"] for r in feasible) == 1,
          "T3 feasible candidates")
    print("T3 threshold, tokens, losses, gains, savings (%)")
    for r in [rows[0], *feasible, rows[18]]:
        pct = 100 * (1 - int(r["tokens_total"])/int(rows[0]["tokens_total"]))
        check(abs(pct - float(r["reduction_tokens (%)"])) < 1e-8, "T3 savings")
        print(f'{float(r["seuil"]):.3f}', r["tokens_total"], r["pertes"], r["gains"], f"{pct:.3f}")
    turns = read_csv("results/predictions_test.csv")
    pairs = Counter((int(r["correct_BFULL"]), int(r["correct_adaptive"])) for r in turns)
    check(pairs == {(1,1):2599, (1,0):58, (0,1):17, (0,0):6329}, "T5")
    print("T5 (full, adaptive):", dict(pairs))
    official = json.loads((ROOT / "results/official_metrics.json").read_text(encoding="utf-8"))
    for split, freq in [("internal", Counter(r["selected_budget"] for r in turns)),
                        ("official", official["budget_counts"])]:
        for b in ["B0","B1","B2","B4","BFULL"]:
            print("T10", split, b, freq[b], f"{100*freq[b]/sum(freq.values()):.2f}%")
    subprocess.run([sys.executable, str(ROOT / "official/analyse.py")], cwd=ROOT, check=True)
    print("Official tables verified from grouped counts. No model inference performed.")


if __name__ == "__main__":
    main()
