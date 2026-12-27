"""Offline oracle reconstructed for the internal 500-dialogue evaluation.

Run python oracle/analyser_suffisance.py (pandas, NumPy). The supplied counts
group turns by selected budget, five correctness flags and token cost ordering
(including ties). Within each group the cheapest correct budget is identical,
so sums of token counts suffice. No transcripts or IDs are required.
For a fresh per-turn comparison DataFrame use analyse(aggregate(turns)).
Correctness is a reference-label diagnostic, never a selector input.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = ["B0", "B1", "B2", "B4", "BFULL"]
COST = ["tokens_" + b for b in BUDGETS]
OK = ["correct_" + b for b in BUDGETS]


def aggregate(turns):
    """Rebuild the public-format counts from comparaison_budgets_test columns."""
    if turns.duplicated(["dialogue_id", "user_turn_index"]).any():
        raise ValueError("Duplicate turn")
    df = turns[["selected_budget"] + OK + COST].copy()
    df[OK] = df[OK].astype(int)
    selected = pd.Index(BUDGETS).get_indexer(df.selected_budget)
    rows = np.arange(len(df))
    if (selected < 0).any() or not np.array_equal(
        df[COST].to_numpy()[rows, selected], turns.selected_tokens
    ) or not np.array_equal(df[OK].to_numpy()[rows, selected], turns.correct_adaptatif):
        raise ValueError("Inconsistent selected costs or outcomes")
    # Preserve equal costs as equal ranks, including first turns.
    df["order"] = df[COST].rank(axis=1, method="dense").astype(int).astype(str).agg("-".join, axis=1)
    df["n"] = 1
    return df.groupby(["selected_budget", "order"] + OK, as_index=False)[["n"] + COST].sum()


def decisions(df):
    costs = df[COST].to_numpy()
    correct = df[OK].to_numpy(dtype=bool)
    # argmin breaks ties by B0, B1, B2, B4, BFULL.
    best = np.where(correct, costs, np.inf).argmin(axis=1)
    best[~correct[:, -1]] = len(BUDGETS) - 1
    return np.array(BUDGETS)[best], costs[np.arange(len(df)), best]


def analyse(df):
    budget, minimum = decisions(df)
    f = df.correct_BFULL.to_numpy(dtype=bool)
    n = df.n.to_numpy()
    idx = pd.Index(BUDGETS).get_indexer(df.selected_budget)
    if (idx < 0).any() or (n <= 0).any() or (df[COST] <= 0).any().any():
        raise ValueError("Invalid budget, count or cost")
    rows = np.arange(len(df))
    a = df[OK].to_numpy(dtype=bool)[rows, idx]
    chosen = df[COST].to_numpy()[rows, idx]
    kept = f & a
    if (chosen[kept] < minimum[kept]).any():
        raise ValueError("Inconsistent oracle cost")

    def count(mask):
        return int(n[mask].sum())

    total = count(f)
    base = int(df.tokens_BFULL.to_numpy()[f].sum())

    def saving(cost):
        return 100 * (1 - int(cost[f].sum()) / base)

    distribution, preservation = [], []
    for b in BUDGETS:
        k = count(f & (budget == b))
        distribution.append([b, k, 100*k/total])
        m = df.selected_budget.to_numpy() == b
        successes = count(m & f)
        preserved = count(m & kept)
        preservation.append([b, count(m), successes, preserved, count(m & f & ~a),
                             100*preserved/successes if successes else np.nan,
                             count(m & ~f & a), count(m & ~f & ~a)])
    tables = {
        "repartition_oracle_test.csv": pd.DataFrame(distribution, columns=["Budget", "Tours", "Pourcentage"]),
        "preservation_par_budget_choisi.csv": pd.DataFrame(preservation, columns=[
            "Budget choisi", "Tours", "BFULL correct", "Reussites preservees", "Reussites perdues",
            "Preservation BFULL (%)", "Reussites gagnees", "Deux incorrects"]),
        "bilan_oracle_test.csv": pd.DataFrame([
            ["BFULL", total, 0, 0.],
            ["Adaptatif", total, count(f & ~a), saving(chosen)],
            ["Oracle parmi 5 budgets", total, 0, saving(minimum)]],
            columns=["Politique", "Tours BFULL corrects", "Reussites perdues", "Reduction tokens sur ce groupe (%)"]),
    }
    diagnostic = {
        "tours_BFULL_correct": total,
        "reussites_preservees_au_cout_minimal": count(kept & (chosen == minimum)),
        "reussites_preservees_avec_surcout": count(kept & (chosen > minimum)),
        "reussites_perdues": count(f & ~a),
        "tokens_excedentaires_sur_reussites_preservees": int((chosen[kept]-minimum[kept]).sum()),
        "reduction_oracle_sur_BFULL_correct_pct": saving(minimum),
        "reduction_adaptative_sur_BFULL_correct_pct": saving(chosen),
    }
    return tables, diagnostic


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("comptes_oracle.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/oracle"))
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    if data.n.sum() != 9003:
        raise ValueError("Expected 9003 internal test turns")
    tables, diagnostic = analyse(data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / name, index=False)
    text = json.dumps(diagnostic, indent=2)
    (args.out / "diagnostic_oracle_test.json").write_text(text + "\n", encoding="utf-8")
    print(text)
