"""Verify the six archived tables from repository counts without writing files."""
from pathlib import Path
from runpy import run_path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def verify(name, calculated):
    archived = pd.read_csv(HERE / name)
    pd.testing.assert_frame_equal(archived, calculated, check_dtype=False,
                                  check_exact=False, rtol=0, atol=1e-10)
    print(f"OK: {name} ({len(archived)} rows)")


def budgets(frame):
    totals = frame.sum()
    n = int(totals["n"])
    rows = []
    for key in ["B0", "B1", "B2", "B4", "full", "adapt"]:
        name = {"full": "BFULL", "adapt": "Adaptatif"}.get(key, key)
        correct = totals["correct_" + key]
        losses = totals.get("pertes_" + key, 0)
        gains = totals.get("gains_" + key, 0)
        if correct - totals["correct_full"] != gains - losses:
            raise ValueError(f"Inconsistent gains and losses for {name}")
        rows.append([name, n, 100*correct/n, 100*(gains-losses)/n, losses, gains,
                     100*losses/n, 100*(1-totals["tokens_"+key]/totals["tokens_full"])])
    return pd.DataFrame(rows, columns=[
        "Politique", "Tours", "JGA (%)", "Ecart vs BFULL (points)", "Reussites perdues",
        "Reussites gagnees", "Pertes / tours (%)", "Reduction tokens (%)"])


def main():
    stats = run_path(str(ROOT / "statistics/bootstrap_dialogues.py"))
    speech = run_path(str(ROOT / "asr/comparer_texte_asr.py"))
    oracle = run_path(str(ROOT / "oracle/analyser_suffisance.py"))
    data = pd.read_csv(ROOT / "statistics/comptes_dialogues.csv")
    paired = data[data.paired == 1]
    audio = pd.read_csv(ROOT / "asr/comptes_asr.csv")
    grouped = pd.read_csv(ROOT / "oracle/comptes_oracle.csv")
    if (len(data), data.n.sum(), len(paired), paired.n.sum(), len(audio),
            audio.n.sum(), grouped.n.sum()) != (500, 9003, 499, 8991, 499, 8991, 9003):
        raise ValueError("Unexpected population sizes")
    verify("01_budgets_500_dialogues.csv", budgets(data))
    verify("02_IC95_500_dialogues.csv", stats["main_analysis"](data)[0])
    verify("03_texte_ASR_499_dialogues.csv", speech["analyse"](audio)[0])
    verify("04_cout_egal_499_dialogues.csv", stats["matched_cost"](paired)[0])
    tables, _ = oracle["analyse"](grouped)
    verify("05_preservation_par_budget_500.csv", tables["preservation_par_budget_choisi.csv"])
    verify("06_oracle_diagnostic_500.csv", tables["bilan_oracle_test.csv"])


if __name__ == "__main__":
    main()
