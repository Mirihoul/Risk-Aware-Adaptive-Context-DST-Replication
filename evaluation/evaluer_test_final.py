from pathlib import Path
import json
import time
import zipfile
import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

ROOT = Path("/kaggle/working/DST_complet_rapide")
OUT = ROOT / "test_final_adaptatif"
CLES = ["dialogue_id", "user_turn_index"]
BUDGETS = ["B0", "B1", "B2", "B4", "BFULL"]

table = pd.read_pickle(OUT / "selection_test.pkl").reset_index(drop=True)
assert len(table) == 9003
assert not table.duplicated(CLES).any()
assert table["selected_budget"].isin(BUDGETS).all()

with open(OUT / "politique_utilisee.json") as f:
    politique = json.load(f)
assert politique["seuil_commun"] == 0.08

assert transformers.__version__ == "4.57.6"
assert torch.cuda.is_available(), "GPU nécessaire pour cette évaluation."

tokenizer = AutoTokenizer.from_pretrained(ROOT / "tokenizer")
model = AutoModelForSeq2SeqLM.from_pretrained(
    ROOT / "checkpoints/checkpoint-12288"
).to("cuda")
model.config.use_cache = True
model.eval()

def parse_state(texte):
    resultat = set()
    if texte is None:
        return resultat
    for morceau in str(texte).split(";"):
        if "=" in morceau:
            slot, valeur = morceau.split("=", 1)
            slot, valeur = slot.strip(), valeur.strip()
            if slot and valeur:
                resultat.add((slot, valeur))
    return resultat

def predire(df, budget, fichier):
    df = df.reset_index(drop=True)
    predictions = []

    if fichier.exists():
        precedent = pd.read_pickle(fichier)
        n = len(precedent)
        assert n <= len(df)

        for col in CLES + [budget, "target_state"]:
            assert precedent[col].reset_index(drop=True).equals(
                df.iloc[:n][col].reset_index(drop=True)
            ), f"Reprise incohérente : {fichier.name}, {col}"

        predictions = precedent["prediction"].tolist()

    print(
        f"\n{budget} : reprise {len(predictions)}/{len(df)}",
        flush=True,
    )
    debut = time.time()

    for i in range(len(predictions), len(df), 4):
        textes = (
            "track dialogue state: "
            + df.iloc[i:i+4][budget].fillna("").astype(str)
        ).tolist()

        entrees = tokenizer(
            textes,
            return_tensors="pt",
            padding=True,
            truncation=False,
            verbose=False,
        ).to("cuda")

        with torch.inference_mode():
            sorties = model.generate(
                **entrees,
                max_new_tokens=192,
                num_beams=1,
                do_sample=False,
                use_cache=True,
            )

        predictions.extend(
            tokenizer.batch_decode(sorties, skip_special_tokens=True)
        )

        if len(predictions) % 100 == 0 or len(predictions) == len(df):
            resultat = df.iloc[:len(predictions)][
                CLES + [budget, "target_state"]
            ].copy()
            resultat["prediction"] = predictions

            temporaire = fichier.with_suffix(".tmp")
            resultat.to_pickle(temporaire)
            temporaire.replace(fichier)

            print(
                f"{budget} : {len(predictions)}/{len(df)} | "
                f"{(time.time()-debut)/60:.1f} min",
                flush=True,
            )

    return predictions

# 1. Référence complète sur tous les tours.
table["prediction_BFULL"] = predire(
    table, "BFULL", OUT / "predictions_reference_BFULL.pkl"
)

# 2. Réutiliser BFULL lorsqu'il a été sélectionné.
table["prediction_adaptative"] = table["prediction_BFULL"].copy()

# 3. Calculer uniquement les prédictions réduites nécessaires.
for budget in BUDGETS[:-1]:
    masque = table["selected_budget"].eq(budget)
    if not masque.any():
        continue

    predictions = predire(
        table.loc[masque],
        budget,
        OUT / f"predictions_selection_{budget}.pkl",
    )
    table.loc[masque, "prediction_adaptative"] = predictions

gold = table["target_state"].map(parse_state)
table["correct_BFULL"] = [
    parse_state(p) == g
    for p, g in zip(table["prediction_BFULL"], gold)
]
table["correct_adaptatif"] = [
    parse_state(p) == g
    for p, g in zip(table["prediction_adaptative"], gold)
]

a = table["correct_BFULL"].to_numpy(dtype=bool)
b = table["correct_adaptatif"].to_numpy(dtype=bool)
pertes = int((a & ~b).sum())
gains = int((~a & b).sum())

mesures = {
    "tours": len(table),
    "dialogues": int(table["dialogue_id"].nunique()),
    "seuil": 0.08,
    "JGA_BFULL_pct": float(100*a.mean()),
    "JGA_adaptatif_pct": float(100*b.mean()),
    "ecart_JGA_points": float(100*(b.mean()-a.mean())),
    "reussites_perdues": pertes,
    "reussites_gagnees": gains,
    "pertes_sur_tous_les_tours_pct": float(100*pertes/len(table)),
    "reussites_BFULL_preservees_pct": (
        float(100*(1-pertes/a.sum())) if a.sum() else None
    ),
    "reduction_tokens_pct": float(
        100*(1-table["selected_tokens"].sum()/table["tokens_BFULL"].sum())
    ),
    "deux_systemes_incorrects": int((~a & ~b).sum()),
}

table.to_pickle(OUT / "resultats_test_final.pkl")
with open(OUT / "mesures_test_final.json", "w") as f:
    json.dump(mesures, f, indent=2)

print("\n=== RÉSULTATS TEST FINAL — JGA STRICT ===")
print(f"Tours : {len(table)}")
print(f"JGA BFULL : {mesures['JGA_BFULL_pct']:.2f} %")
print(f"JGA adaptatif : {mesures['JGA_adaptatif_pct']:.2f} %")
print(f"Écart : {mesures['ecart_JGA_points']:+.2f} points")
print("Réussites perdues :", pertes)
print("Réussites gagnées :", gains)
print(
    "Pertes sur tous les tours : "
    f"{mesures['pertes_sur_tous_les_tours_pct']:.2f} %"
)
if mesures["reussites_BFULL_preservees_pct"] is not None:
    print(
        "Réussites BFULL préservées : "
        f"{mesures['reussites_BFULL_preservees_pct']:.2f} %"
    )
print(f"Réduction tokens : {mesures['reduction_tokens_pct']:.2f} %")
print("Les deux incorrects :", mesures["deux_systemes_incorrects"])

print("\n=== ÉCONOMIE PAR GROUPE ===")
for nom, masque in [("BFULL correct", a), ("BFULL incorrect", ~a)]:
    groupe = table.loc[masque]
    if len(groupe):
        reduction = 100*(
            1-groupe["selected_tokens"].sum()/groupe["tokens_BFULL"].sum()
        )
        print(f"{nom} : {len(groupe)} tours | réduction = {reduction:.2f} %")

print("\n=== BUDGETS CHOISIS ===")
print(
    table["selected_budget"].value_counts()
    .reindex(BUDGETS, fill_value=0)
)

# Archive complémentaire du test.
archive = ROOT.parent / "DST_test_final_resultats.zip"
temporaire = archive.with_suffix(".zip.part")

with zipfile.ZipFile(
    temporaire, "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for fichier in sorted(OUT.rglob("*")):
        if fichier.is_file() and fichier.suffix != ".tmp":
            z.write(
                fichier,
                arcname=str(fichier.relative_to(ROOT.parent)),
            )

    script = ROOT / "evaluer_test_final.py"
    if script.exists():
        z.write(script, arcname=str(script.relative_to(ROOT.parent)))

with zipfile.ZipFile(temporaire) as z:
    assert z.testzip() is None

temporaire.replace(archive)
print("\nArchive vérifiée :", archive, flush=True)
