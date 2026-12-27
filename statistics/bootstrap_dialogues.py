"""Reconstructed from the archived protocols and verified against the saved draws.

Run: python statistics/bootstrap_dialogues.py --out results/statistics
Requires NumPy and pandas. Input: one row per dialogue, in original sorted ID
order (IDs omitted). Counts are sufficient for these paired bootstrap analyses.
The matched-cost subset uses reference transcripts for the 499 ASR-paired
dialogues. The policy is frozen. Only mixture probabilities are re-estimated.
Intervals are marginal percentile intervals, conditional on the fitted models.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = ["B0", "B1", "B2", "B4"]
POLICIES = BUDGETS + ["BFULL", "Adaptatif"]
METRICS = ["JGA (%)", "Ecart JGA vs BFULL (points)",
           "Reussites BFULL perdues / tours (%)", "Reduction tokens (%)"]
REPS = 5000
SEED = 42


def aggregate(turns, paired_ids):
    """Optional rebuild from the trusted comparison table and ASR-paired IDs."""
    if turns.duplicated(["dialogue_id", "user_turn_index"]).any():
        raise ValueError("Duplicate turn")
    full = turns["correct_BFULL"]
    counts = pd.DataFrame(dict(dialogue_id=turns.dialogue_id, n=1,
                               tokens_full=turns.tokens_BFULL, correct_full=full))
    for key in ["adapt"] + BUDGETS:
        ok = turns["correct_adaptatif" if key == "adapt" else "correct_" + key]
        counts["tokens_" + key] = turns["selected_tokens" if key == "adapt" else "tokens_" + key]
        counts["correct_" + key] = ok
        counts["pertes_" + key] = full & ~ok
        counts["gains_" + key] = ~full & ok
    result = counts.groupby("dialogue_id", sort=True).sum()
    result["paired"] = result.index.isin(paired_ids).astype(int)
    return result.reset_index(drop=True)


def totals(frame):
    # Row zero is the observed sample. Draw whole dialogues jointly for all policies.
    x = frame.drop(columns="paired")
    values = x.to_numpy(dtype=np.int64)
    rng = np.random.default_rng(SEED)
    n = len(x)
    sums = [values.sum(axis=0)]
    for _ in range(REPS):
        sums.append(values[rng.integers(n, size=n)].sum(axis=0))
    return dict(zip(x.columns, np.asarray(sums).T))


def main_analysis(frame):
    s = totals(frame)
    n, f = s["n"], s["correct_full"]
    rows = []
    for key in BUDGETS + ["full", "adapt"]:
        ok = s["correct_" + key]
        losses = s.get("pertes_" + key, np.zeros_like(n))
        rows.append([100 * ok / n, 100 * (ok - f) / n, 100 * losses / n,
                     100 * (1 - s["tokens_" + key] / s["tokens_full"])])
    values = np.asarray(rows).transpose(2, 0, 1)
    lo, hi = np.percentile(values[1:], [2.5, 97.5], axis=0)
    index = pd.MultiIndex.from_product([POLICIES, METRICS], names=["Politique", "Mesure"])
    table = pd.DataFrame({"Estimation": values[0].ravel(), "IC95_bas": lo.ravel(),
                          "IC95_haut": hi.ravel()}, index=index)
    return table.reset_index(), values[1:]


def matched_cost(frame):
    s = totals(frame)
    n, f = s["n"], s["correct_full"]
    saved = s["tokens_full"] - s["tokens_adapt"]
    saving = 100 * saved[0] / s["tokens_full"][0]
    adaptive = 100 * s["correct_adapt"] / n
    rows = [["Adaptatif", np.nan, adaptive[0], saving, 100*s["pertes_adapt"][0]/n[0],
             100*s["gains_adapt"][0]/n[0], 0., np.nan, np.nan]]
    draws = []
    for b in BUDGETS:
        # Match total expected tokens in each sample, without using labels.
        denominator = s["tokens_full"] - s["tokens_" + b]
        if np.any((denominator <= 0) | (saved < 0) | (saved > denominator)):
            raise ValueError(f"Invalid mixture for {b}")
        p = saved / denominator
        jga = 100 * (f + p * (s["correct_" + b] - f)) / n
        delta = adaptive - jga
        draws.append(delta[1:])
        lo, hi = np.percentile(delta[1:], [2.5, 97.5])
        rows.append([f"Aléatoire {b}/BFULL", p[0], jga[0], saving,
                     100*p[0]*s["pertes_" + b][0]/n[0], 100*p[0]*s["gains_" + b][0]/n[0],
                     delta[0], lo, hi])
    return pd.DataFrame(rows, columns=[
        "Politique", "Probabilite_budget_reduit", "JGA_pct", "Reduction_tokens_pct",
        "Pertes_BFULL_sur_tours_pct", "Gains_sur_tours_pct", "Avantage_adaptatif_points",
        "IC95_avantage_bas", "IC95_avantage_haut"]), np.column_stack(draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("comptes_dialogues.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/statistics"))
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    paired = data[data.paired == 1]
    if (len(data), data.n.sum(), len(paired), paired.n.sum()) != (500, 9003, 499, 8991):
        raise ValueError("Unexpected dialogue or turn counts")
    intervals, draws = main_analysis(data)
    mixtures, differences = matched_cost(paired)
    args.out.mkdir(parents=True, exist_ok=True)
    intervals.to_csv(args.out / "intervalles_confiance_test.csv", index=False)
    mixtures.to_csv(args.out / "comparaison_cout_egal.csv", index=False)
    np.savez_compressed(args.out / "bootstrap_dialogues_test.npz", tirages=draws,
                        politiques=POLICIES, mesures=METRICS)
    np.savez_compressed(args.out / "bootstrap_avantages.npz", ecarts=differences, budgets=BUDGETS)
    print(intervals.tail(4).to_string(index=False))
    print(mixtures.to_string(index=False))
