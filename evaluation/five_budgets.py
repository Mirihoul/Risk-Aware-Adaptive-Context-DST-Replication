"""Reconstruct the official five-budget run. Same CLI as official_test.py.

Use a trusted private working directory outside the repository. The original
script controls the checkpoint, preprocessing, decision policy and generation.
"""
from pathlib import Path
import runpy
import numpy as np

BUDGETS = ["B0", "B1", "B2", "B4"]
EXPECTED = [(3883, 0, 13899), (847, 2000, 14935),
            (744, 3000, 14038), (1050, 4998, 11734)]


def complete(ctx):
    table = ctx["table"].copy()
    folder = ctx["args"].work / "complement"
    folder.mkdir(parents=True, exist_ok=True)
    gold = table.target_state.map(ctx["parse_state"])
    for b, expected in zip(BUDGETS, EXPECTED):
        selected = table.selected_budget.eq(b)
        same = table[b].eq(table.BFULL) & ~selected
        missing = ~(selected | same)
        sizes = tuple(int(mask.sum()) for mask in (selected, same, missing))
        if sizes != expected:
            raise ValueError(f"Unexpected selection, reuse or inference count for {b}: {sizes}")
        print(b, "selected / identical / additional", sizes, flush=True)
        # Keep the original per-budget row order and batches. Never use gold
        # to choose which predictions are generated or copied.
        pred = table.prediction_BFULL.copy()
        pred.loc[selected] = table.loc[selected, "prediction_adaptative"]
        pred.loc[missing] = ctx["predire"](
            table.loc[missing], b, folder / f"predictions_complement_{b}.pkl")
        if pred.isna().any():
            raise ValueError(f"Incomplete predictions for {b}")
        ok = pred.map(ctx["parse_state"]) == gold
        if not (ok[selected].equals(table.correct_adaptatif[selected])
                and ok[same].equals(table.correct_BFULL[same])):
            raise ValueError(f"Reuse mismatch for {b}")
        table["correct_" + b] = ok
    fields = (ctx["CLES"] + ["selected_budget", "selected_tokens"]
              + ["tokens_" + b for b in ctx["BUDGETS"]]
              + ["risque_" + b for b in BUDGETS]
              + ["correct_" + b for b in ctx["BUDGETS"]] + ["correct_adaptatif"])
    numeric = table[fields].copy()
    numeric["loss"] = (table.correct_BFULL & ~table.correct_adaptatif).astype(int)
    numeric["gain"] = (~table.correct_BFULL & table.correct_adaptatif).astype(int)
    dest = folder.parent / "evaluation_numerique_officielle.csv"
    temp = dest.with_suffix(".csv.tmp")
    numeric.to_csv(temp, index=False)
    temp.replace(dest)
    print("Private numeric records:", dest)


if __name__ == "__main__":
    # runpy forwards the command line. Without --run, preflight exits here.
    ctx = runpy.run_path(str(Path(__file__).with_name("official_test.py")), run_name="__main__")
    m = ctx["mesures"]
    if (m["reussites_perdues"], m["reussites_gagnees"]) != (109, 37) or not np.allclose(
            [m["JGA_BFULL_pct"], m["JGA_adaptatif_pct"], m["reduction_tokens_pct"]],
            [27.449105837363625, 27.04420200202452, 25.853873611104383], rtol=0, atol=1e-8):
        raise ValueError("Inspect the frozen baseline before generating additional predictions")
    complete(ctx)
