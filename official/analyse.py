"""Rebuild the official five-budget tables on CPU. See official/README.md."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
boot = runpy.run_path(str(ROOT / "statistics/bootstrap_dialogues.py"))
oracle = runpy.run_path(str(ROOT / "oracle/analyser_suffisance.py"))
B = oracle["BUDGETS"]
KEYS = ["dialogue_id", "user_turn_index"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def prepare(path):
    """Reduce private turn records to counts. Never export IDs or predictions."""
    d = pd.read_csv(path, float_precision="round_trip")
    require(len(d) == 17782 and d.dialogue_id.nunique() == 1000 and
            not d.duplicated(KEYS).any() and not d.isna().any().any(), "Invalid official split")
    for key in oracle["OK"] + ["correct_adaptatif"]:
        require(d[key].isin([0, 1]).all(), key)
        d[key] = d[key].astype(bool)
    costs = d[oracle["COST"]].to_numpy()
    scores = d[["risque_" + b for b in B[:-1]]].to_numpy()
    correct = d[oracle["OK"]].to_numpy()
    require(((scores >= 0) & (scores <= 1)).all() and (costs > 0).all(), "Scores or costs")
    full = correct[:, -1]
    rows = np.arange(len(d))
    grid = []
    for step in range(201):
        valid = (scores <= step / 200) & (costs[:, :-1] < costs[:, [-1]])
        k = np.where(np.column_stack((valid, np.ones(len(d), bool))), costs, np.inf).argmin(1)
        y = correct[rows, k]
        lost, gained = full & ~y, ~full & y
        if step == 16:
            for actual, expected in [(np.array(B)[k], d.selected_budget),
                                     (costs[rows, k], d.selected_tokens),
                                     (y, d.correct_adaptatif), (lost, d.loss), (gained, d.gain)]:
                require(np.array_equal(actual, expected), "Policy mismatch at 0.08")
        grid.append([step, costs[rows, k].sum(), lost.sum(), gained.sum()])
    # Preserve the original sorted dialogue order for seeded bootstrap draws.
    frame = boot["aggregate"](d, []).drop(columns="paired")
    minimum = np.where(correct, costs, np.inf).min(1)
    conditional = pd.DataFrame({
        "full_if_correct": costs[:, -1] * full,
        "adaptive_if_correct": d.selected_tokens * full,
        "oracle_if_correct": np.where(full, minimum, 0).astype(np.int64)
    }).groupby(d.dialogue_id, sort=True).sum().reset_index(drop=True)
    return {"dialogues": pd.concat([frame, conditional], axis=1),
            "oracle_counts": oracle["aggregate"](d),
            "grid_counts": pd.DataFrame(grid, columns=["step", "tokens", "losses", "gains"])}


def bounds(v):
    return [v[0], *np.percentile(v[1:], [2.5, 97.5])]


def analyse(inputs):
    d = inputs["dialogues"].assign(paired=1)
    require(len(d) == 1000 and d.n.sum() == 17782 and (d.n > 0).all(), "Dialogue counts")
    summary = json.loads((ROOT / "results/official_metrics.json").read_text())
    s = boot["totals"](d)
    n, f, a = s["n"], s["correct_full"], s["correct_adapt"]
    savings = 100 * (1 - s["tokens_adapt"] / s["tokens_full"])
    checks = {"JGA_BFULL_pct": 100*f/n, "JGA_adaptatif_pct": 100*a/n,
              "ecart_JGA_points": 100*(a-f)/n, "gross_loss_pct": 100*s["pertes_adapt"]/n,
              "input_token_saving_pct": savings}
    for key, draw in checks.items():
        np.testing.assert_allclose(bounds(draw), summary["paired_bootstrap_estimate_low95_high95"][key],
                                   rtol=0, atol=1e-10, err_msg=key)
    intervals, _ = boot["main_analysis"](d)
    mixtures, _ = boot["matched_cost"](d)
    rows = []
    for k, name in zip(B[:-1]+["full", "adapt"], B+["Adaptive"]):
        ok = s["correct_"+k][0]
        cost = s["tokens_"+k][0]
        loss = 0 if k == "full" else s["pertes_"+k][0]
        gain = 0 if k == "full" else s["gains_"+k][0]
        require(ok == f[0]-loss+gain, name)
        rows.append([name, 100*ok/n[0], cost, cost/n[0], 100*(1-cost/s["tokens_full"][0]),
                     loss, gain, 100*loss/n[0], 100*(1-loss/f[0])])
    fixed = pd.DataFrame(rows, columns=["budget","JGA_pct","tokens","mean_tokens","saving_pct",
                                         "losses","gains","gross_loss_pct","preservation_pct"])
    tables, diag = oracle["analyse"](inputs["oracle_counts"])
    require(diag["tours_BFULL_correct"] == f[0] and diag["reussites_perdues"] == 109, "Oracle")
    shares = tables["preservation_par_budget_choisi.csv"]
    require(dict(zip(shares.iloc[:,0],shares.iloc[:,1])) == summary["budget_counts"], "Allocation")
    adapt = 100*(1-s["adaptive_if_correct"]/s["full_if_correct"])
    best = 100*(1-s["oracle_if_correct"]/s["full_if_correct"])
    np.testing.assert_allclose([adapt[0],best[0]], tables["bilan_oracle_test.csv"].iloc[1:,3])
    conditional = pd.DataFrame([[k,*bounds(v)] for k,v in
        [("Adaptive_pct",adapt),("Oracle_pct",best),("Gap_pp",best-adapt)]],
        columns=["conditional_saving","estimate","low95","high95"])
    g = inputs["grid_counts"].copy()
    require(np.array_equal(g.pop("step"),np.arange(201)), "Threshold grid")
    g.insert(0, "tau", np.arange(201)/200)
    g["saving_pct"] = 100*(1-g.tokens/s["tokens_full"][0])
    g["JGA_pct"] = 100*(f[0]-g.losses+g.gains)/n[0]
    g["gross_loss_pct"] = 100*g.losses/n[0]
    g["preservation_pct"] = 100*(1-g.losses/f[0])
    require(list(g.loc[16,["tokens","losses","gains"]]) == [5356179,109,37], "Frozen policy")
    return {"budgets":fixed, "intervals":intervals, "matched_cost":mixtures,
            "conditional_savings":conditional, "oracle":pd.DataFrame([diag]),
            "oracle_allocation":tables["repartition_oracle_test.csv"],
            "selected_budget":shares, "sensitivity":g}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--turns", type=Path, help="Private numeric CSV from five_budgets.py")
    p.add_argument("--out", type=Path, help="Write a fresh copy outside the archived tables")
    args = p.parse_args()
    inputs = {key: pd.read_csv(HERE/"inputs"/(key+".csv"))
              for key in ["dialogues","oracle_counts","grid_counts"]}
    if args.turns:
        rebuilt = prepare(args.turns)
        for name, df in rebuilt.items():
            pd.testing.assert_frame_equal(df,inputs[name],check_exact=True)
        print("All private decisions and grouped inputs verified.")
    outputs = analyse(inputs)
    for name, df in outputs.items():
        expected = pd.read_csv(HERE/"results"/(name+".csv"))
        pd.testing.assert_frame_equal(df, expected, check_dtype=False, check_exact=False,
                                      atol=1e-8, rtol=0)
    if args.out:
        require(args.out.resolve() != (HERE/"results").resolve(), "Choose a separate output directory")
        args.out.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            df.to_csv(args.out/(name+".csv"),index=False,float_format="%.10f")
    print("Verified 1000 dialogues, 17782 turns, 5000 paired draws and 201 thresholds.")
    print(outputs["matched_cost"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
