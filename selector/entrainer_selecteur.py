from pathlib import Path
import json
import re
import zipfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from IPython.display import FileLink, display

ROOT = Path("/kaggle/working/DST_complet_rapide")
ENTREE = ROOT / "evaluations_reconstruction"
SORTIE = ROOT / "selecteur_adaptatif"
SORTIE.mkdir(exist_ok=True)

BUDGETS = ["B0", "B1", "B2", "B4", "BFULL"]
CLES = ["dialogue_id", "user_turn_index"]

table = pd.read_pickle(ENTREE / "table_budgets.pkl")
assert len(table) == 7285
assert not table.duplicated(CLES).any()

# Aligner les contextes sur la table des résultats.
def charger_contexte(budget):
    df = pd.read_pickle(ENTREE / f"selecteur_{budget}.pkl")
    jointure = table[CLES].merge(
        df[CLES + [budget]],
        on=CLES,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    assert jointure["_merge"].eq("both").all()
    return jointure[budget].fillna("").astype(str)

courants = charger_contexte("B0")
complets = charger_contexte("BFULL")

def mots(texte):
    return re.findall(r"[a-z0-9']+", str(texte).lower())

ACK = set(
    "yes yeah yep okay ok sure right correct great fine "
    "thanks thank hello hi hmm hm mm mhm".split()
)
REFERENCES = set(
    "it that this there they them he she one ones same "
    "again those these former latter".split()
)
INDICES_SLOTS = set(
    "name phone number address postcode area north south east west centre "
    "price cheap moderate expensive food restaurant hotel guesthouse "
    "train taxi attraction day monday tuesday wednesday thursday friday "
    "saturday sunday time arrive leave people person persons stay night "
    "nights parking internet wifi stars star".split()
)

def precedents(contexte):
    users, systems = [], []
    for ligne in str(contexte).splitlines()[:-1]:
        if ligne.startswith("USER:"):
            users.append(ligne[len("USER:"):].strip())
        elif ligne.startswith("SYSTEM:"):
            systems.append(ligne[len("SYSTEM:"):].strip())
    return (
        users[-1] if users else "",
        systems[-1] if systems else "",
    )

def jaccard(a, b):
    a, b = set(mots(a)), set(mots(b))
    return len(a & b) / len(a | b) if a and b else 0.0

lignes = []
for courant, complet in zip(courants, complets):
    precedent_user, precedent_system = precedents(complet)
    termes = mots(courant)

    lignes.append({
        "user_words": len(courant.split()),
        "history_words": max(
            0, len(complet.split()) - len(courant.split())
        ),
        # Même convention que V3 : compte les USER, courant inclus.
        "previous_turns": complet.count("USER:"),
        "is_short_turn": int(len(termes) <= 3),
        "has_ack": int(any(w in ACK for w in termes)),
        "has_reference": int(any(w in REFERENCES for w in termes)),
        "slot_cue_count": sum(w in INDICES_SLOTS for w in termes),
        "has_spelling_signal": int(
            bool(re.search(
                r"\b(double|spell|spells|spelled)\b", courant.lower()
            ))
            or sum(len(w) == 1 for w in termes) >= 2
        ),
        "prev_system_words": len(mots(precedent_system)),
        "prev_user_words": len(mots(precedent_user)),
        "overlap_prev_system": jaccard(courant, precedent_system),
        "overlap_prev_user": jaccard(courant, precedent_user),
    })

X = pd.DataFrame(lignes)
for budget in BUDGETS:
    # Longueurs réellement calculées, sans limite à 512.
    X[f"tokens_{budget}"] = table[f"tokens_{budget}"].to_numpy()

FEATURES = [
    "user_words", "history_words", "previous_turns",
    "tokens_B0", "tokens_B1", "tokens_B2", "tokens_B4", "tokens_BFULL",
    "is_short_turn", "has_ack", "has_reference", "slot_cue_count",
    "has_spelling_signal", "prev_system_words", "prev_user_words",
    "overlap_prev_system", "overlap_prev_user",
]
X = X[FEATURES]
assert np.isfinite(X.to_numpy()).all()

train = table["partition"].eq("entrainement_selecteur").to_numpy()
cal = table["partition"].eq("calibration_selecteur").to_numpy()

assert train.sum() == 5401
assert cal.sum() == 1884
assert not set(table.loc[train, "dialogue_id"]) & set(
    table.loc[cal, "dialogue_id"]
)

parametres = dict(
    n_estimators=400,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=2,
)

scores_cal = table.loc[cal].copy()
bilans = []

for budget in BUDGETS[:-1]:
    # Cible relative : perte d'une réussite de BFULL.
    cible = (
        table["correct_BFULL"].astype(bool)
        & ~table[f"correct_{budget}"].astype(bool)
    ).astype(int)

    modele = RandomForestClassifier(**parametres)
    modele.fit(X.loc[train], cible.loc[train])

    probabilites = modele.predict_proba(X.loc[cal])
    classes = list(modele.classes_)
    scores = (
        probabilites[:, classes.index(1)]
        if 1 in classes
        else np.zeros(cal.sum())
    )

    scores_cal[f"risque_{budget}"] = scores

    joblib.dump({
        "modele": modele,
        "features": FEATURES,
        "budget": budget,
        "cible": "BFULL correct et budget incorrect",
    }, SORTIE / f"detecteur_{budget}.joblib")

    bilans.append({
        "Budget": budget,
        "Tours apprentissage": int(train.sum()),
        "Pertes BFULL à apprendre": int(cible.loc[train].sum()),
        "Score calibration moyen": float(scores.mean()),
    })
    print(f"{budget} : détecteur entraîné.", flush=True)

X.to_pickle(SORTIE / "features_7285.pkl")
scores_cal.to_pickle(SORTIE / "scores_calibration.pkl")

with open(SORTIE / "configuration.json", "w", encoding="utf-8") as f:
    json.dump({
        "features": FEATURES,
        "parametres": parametres,
        "sklearn_version": sklearn.__version__,
        "checkpoint_dst": "checkpoint-12288",
        "tokens_tronques": False,
        "seuils_calibres": False,
        "cible": "BFULL correct et budget incorrect",
    }, f, indent=2)

bilan = pd.DataFrame(bilans)
bilan.to_csv(SORTIE / "bilan_apprentissage.csv", index=False)

print("\n=== DÉTECTEURS ENTRAÎNÉS ===")
print(bilan.to_string(index=False))
print("\nAucun seuil choisi : sélection adaptative pas encore évaluée.")

archive = ROOT.parent / "DST_selecteur_detecteurs.zip"
with zipfile.ZipFile(
    archive, "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for fichier in sorted(SORTIE.rglob("*")):
        if fichier.is_file():
            z.write(fichier, arcname=str(fichier.relative_to(ROOT.parent)))

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None

print("\nArchive vérifiée :", archive)
display(FileLink(str(archive)))
