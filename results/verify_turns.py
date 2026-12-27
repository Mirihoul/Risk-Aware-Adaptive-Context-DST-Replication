"""Replay frozen budget choices from saved scores. No textual labels are included."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B = ["B0", "B1", "B2", "B4", "BFULL"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(d):
    require(len(d) == 9003 and d.dialogue_key.nunique() == 500, "Unexpected cohort")
    require(not d.isna().any().any() and d.dialogue_key.str.fullmatch(r"D[0-9]{3}").all(),
            "Missing values or unexpected keys")
    for _, group in d.groupby("dialogue_key"):
        require(np.array_equal(sorted(group.user_turn_index), 2*np.arange(len(group))),
                "Missing or duplicate turn")
    t = d[["tokens_"+b for b in B]].to_numpy()
    scores = d[["score_"+b for b in B[:-1]]].to_numpy()
    require(np.all((scores >= 0) & (scores <= 1)), "Invalid scores")
    require(np.all(t > 0) and np.issubdtype(t.dtype, np.integer), "Invalid costs")
    allowed = np.ones_like(t, dtype=bool)
    allowed[:, :-1] = (scores <= 0.08) & (t[:, :-1] < t[:, [-1]])
    choice = np.where(allowed, t, np.inf).argmin(axis=1)
    rows = np.arange(len(d))
    require(np.array_equal(np.array(B)[choice], d.selected_budget), "Budget mismatch")
    require(np.array_equal(t[rows, choice], d.selected_tokens), "Cost mismatch")
    flags = d[["correct_"+b for b in B]].to_numpy()
    require(np.isin(flags, [0, 1]).all(), "Invalid correctness flags")
    f, a = flags[:, -1], flags[rows, choice]
    require(np.array_equal(a, d.correct_adaptive), "Adaptive correctness mismatch")
    require(np.array_equal(f*(1-a), d.loss) and np.array_equal((1-f)*a, d.gain),
            "Gross loss or gain mismatch")
    # Compare unordered dialogue aggregates without linking keys to corpus identifiers.
    parts = pd.DataFrame(dict(n=1, tokens_full=t[:, -1], correct_full=f,
                              tokens_adapt=t[rows, choice], correct_adapt=a,
                              pertes_adapt=d.loss, gains_adapt=d.gain))
    for i, b in enumerate(B[:-1]):
        ok = flags[:, i]
        parts["tokens_"+b] = t[:, i]
        parts["correct_"+b] = ok
        parts["pertes_"+b] = f*(1-ok)
        parts["gains_"+b] = (1-f)*ok
    actual = parts.groupby(d.dialogue_key).sum()
    archived = pd.read_csv(HERE.parent / "statistics/comptes_dialogues.csv")
    require(sorted(map(tuple, actual.to_numpy())) ==
            sorted(map(tuple, archived[actual.columns].to_numpy())), "Dialogue counts differ")
    print(f"OK: {len(d)} turns, {len(actual)} dialogues, all choices and counts match")
    print(f"JGA BFULL {100*f.mean():.3f}% | adaptive {100*a.mean():.3f}%")
    print(f"Losses {d.loss.sum()} | gains {d.gain.sum()} | preserved {100*(1-d.loss.sum()/f.sum()):.2f}%")
    print(f"Input tokens {t[:, -1].sum()} -> {d.selected_tokens.sum()} | saved {100*(1-d.selected_tokens.sum()/t[:, -1].sum()):.3f}%")


if __name__ == "__main__":
    verify(pd.read_csv(HERE / "predictions_test.csv", float_precision="round_trip"))
