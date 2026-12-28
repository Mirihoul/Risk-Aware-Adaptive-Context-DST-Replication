"""Check the published official-test counts and metric arithmetic using only Python."""
import json
import math
from pathlib import Path


def check(valid, field):
    if not valid:
        raise ValueError(f"Inconsistent official-test result: {field}")


def verify(d):
    n = d["tours"]
    check(d["split"] == "SpokenWOZ-Test-Text-Fixed", "split")
    check((n, d["dialogues"], d["seuil"]) == (17782, 1000, 0.08), "protocol")
    budgets = d["budget_counts"]
    check(set(budgets) == {"B0", "B1", "B2", "B4", "BFULL"}, "budgets")
    check(sum(budgets.values()) == n and min(budgets.values()) >= 0, "budget counts")
    lost, gained = d["reussites_perdues"], d["reussites_gagnees"]
    neither = d["deux_systemes_incorrects"]
    kept = n - neither - lost - gained
    check(min(kept, lost, gained, neither) >= 0, "correctness counts")
    check(lost + gained <= n - budgets["BFULL"], "fallback")
    expected = {
        "JGA_BFULL_pct": 100 * (kept + lost) / n,
        "JGA_adaptatif_pct": 100 * (kept + gained) / n,
        "ecart_JGA_points": 100 * (gained - lost) / n,
        "pertes_sur_tous_les_tours_pct": 100 * lost / n,
        "reussites_BFULL_preservees_pct": 100 * kept / (kept + lost),
    }
    for key, value in expected.items():
        check(math.isclose(d[key], value, abs_tol=1e-10), key)
    names = {"gross_loss_pct": "pertes_sur_tous_les_tours_pct",
             "input_token_saving_pct": "reduction_tokens_pct"}
    for key in ["JGA_BFULL_pct", "JGA_adaptatif_pct", "ecart_JGA_points", *names]:
        point, low, high = d["paired_bootstrap_estimate_low95_high95"][key]
        check(low <= high and math.isclose(point, d[names.get(key, key)], abs_tol=1e-10), key)
    print(f"OK: {n} turns, {kept} preserved, {lost} lost, {gained} gained.")
    print("Run python official/analyse.py to verify token totals and bootstrap bounds from grouped counts.")


if __name__ == "__main__":
    verify(json.loads(Path(__file__).with_name("official_metrics.json").read_text(encoding="utf-8")))
