"""Reconstructed paired reference-text vs Whisper analysis (NumPy, pandas).

Run python asr/comparer_texte_asr.py to reproduce 16 estimates and 95% CIs
using the included dialogue counts, or pass --counts and --out for other paths.
Optional aggregate(reference, speech) rebuilds counts from the internal test
DataFrames resultats_test_final and resultats_DST_ASR. No audio or model required.

Archived protocol: openai-whisper 20250625, small.en, language en, temperature 0,
condition_on_previous_text=False, fp16=True. Channel 0, annotated word boundaries,
no added margin. Only user utterances transcribed; system text held fixed.
SNG0605 excluded for ambiguous customer channel. Empty hypotheses retained.
Frozen checkpoint-12288 and threshold 0.08. Token counts are from archived inputs.
Intervals are paired dialogue percentiles, not an equivalence test.
"""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]


def state(text):
    pairs = [tuple(v.strip() for v in part.split("=", 1))
             for part in str(text).split(";") if "=" in part]
    return {p for p in pairs if all(p)}


def aggregate(reference, speech):
    keys = ["dialogue_id", "user_turn_index"]
    ref = reference[reference.dialogue_id != "SNG0605"].set_index(keys, verify_integrity=True).sort_index()
    hyp = speech.set_index(keys, verify_integrity=True).sort_index()
    if not ref.index.equals(hyp.index) or not ref.target_state.equals(hyp.target_state):
        raise ValueError("Unpaired turns or different targets")
    gold = ref.target_state.map(state)
    out = pd.DataFrame(index=ref.index)
    out["n"] = 1
    for name, df, full, adaptive in [
        ("texte", ref, "prediction_BFULL", "prediction_adaptative"),
        ("asr", hyp, "prediction_BFULL_ASR", "prediction_adaptatif_ASR"),
    ]:
        f = df[full].map(state) == gold
        a = df[adaptive].map(state) == gold
        out[name+"_full"], out[name+"_adapt"] = f, a
        out["pertes_"+name], out["gains_"+name] = f & ~a, ~f & a
        out["tokens_full_"+name] = df.tokens_BFULL
        out["tokens_adapt_"+name] = df.selected_tokens
    r, h = ref.B0.map(words), hyp.B0.fillna("").map(words)
    out["erreurs_mots"] = [distance(x, y) for x, y in zip(r, h)]
    out["mots_reference"] = r.map(len)
    out["transcription_vide"] = hyp.B0.fillna("").str.strip().eq("")
    out["changements_budget"] = ref.selected_budget != hyp.selected_budget
    return out.groupby(level="dialogue_id", sort=True).sum().reset_index(drop=True)


def analyse(data):
    if len(data) != 499 or data.n.sum() != 8991:
        raise ValueError("Expected 499 paired dialogues and 8991 turns")
    x = data.to_numpy(dtype=np.int64)
    rng = np.random.default_rng(42)
    totals = [x.sum(axis=0)]
    for _ in range(5000):
        totals.append(x[rng.integers(len(x), size=len(x))].sum(axis=0))
    s = dict(zip(data.columns, np.array(totals).T))
    results = {}
    for k, label in [("texte", "texte"), ("asr", "ASR")]:
        results[f"JGA BFULL {label} (%)"] = 100*s[k+"_full"]/s["n"]
        results[f"JGA adaptatif {label} (%)"] = 100*s[k+"_adapt"]/s["n"]
    f, a, g, b = results.values()
    results.update({
        "Écart adaptatif - BFULL texte (points)": a-f,
        "Écart adaptatif - BFULL ASR (points)": b-g,
        "Variation ASR - texte : BFULL (points)": g-f,
        "Variation ASR - texte : adaptatif (points)": b-a,
        "Variation du compromis : écart ASR - écart texte (points)": (b-g)-(a-f),
        "Pertes BFULL / tours texte (%)": 100*s["pertes_texte"]/s["n"],
        "Pertes BFULL / tours ASR (%)": 100*s["pertes_asr"]/s["n"],
        "Préservation BFULL texte (%)": 100*(1-s["pertes_texte"]/s["texte_full"]),
        "Préservation BFULL ASR (%)": 100*(1-s["pertes_asr"]/s["asr_full"]),
        "Réduction tokens texte (%)": 100*(1-s["tokens_adapt_texte"]/s["tokens_full_texte"]),
        "Réduction tokens ASR (%)": 100*(1-s["tokens_adapt_asr"]/s["tokens_full_asr"]),
        "WER normalisé (%)": 100*s["erreurs_mots"]/s["mots_reference"],
    })
    vals = np.column_stack(list(results.values()))
    lo, hi = np.percentile(vals[1:], [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(Mesure=list(results), Estimation=vals[0],
                             IC95_bas=lo, IC95_haut=hi)), vals[1:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=Path(__file__).with_name("comptes_asr.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/asr"))
    args = parser.parse_args()
    counts = pd.read_csv(args.counts)
    table, draws = analyse(counts)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "comparaison_texte_ASR_IC95.csv", index=False)
    np.savez_compressed(args.out / "bootstrap_texte_ASR.npz", valeurs=draws,
                        mesures=table.Mesure.to_numpy(dtype=str))
    print(table.to_string(index=False))
    print(counts[["pertes_asr", "gains_asr", "transcription_vide", "changements_budget"]].sum())
