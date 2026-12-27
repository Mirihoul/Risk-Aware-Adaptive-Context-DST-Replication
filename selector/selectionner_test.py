
from pathlib import Path
import json
import re
import joblib
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path("/kaggle/working/DST_complet_rapide")
SOURCE = Path(
    "/kaggle/input/replication-source/SpokenWOZ_Context_DST"
)
SELECTEUR = ROOT / "selecteur_adaptatif"
OUT = ROOT / "test_final_adaptatif"
OUT.mkdir(exist_ok=True)

BUDGETS = ["B0", "B1", "B2", "B4", "BFULL"]
CLES = ["dialogue_id", "user_turn_index"]

with open(SELECTEUR / "politique_calibree.json") as f:
    politique = json.load(f)

seuil = politique["seuil_commun"]
assert seuil == 0.08, "Le seuil diffère de la politique figée."

table = pd.read_pickle(
    SOURCE / "data/contexts/test_bfull.pkl"
).copy().reset_index(drop=True)

assert len(table) == 9003
assert not table.duplicated(CLES).any()
table["dialogue_id"] = table["dialogue_id"].astype(str)

with open(ROOT / "roles_dialogues.json") as f:
    roles = json.load(f)

dialogues_developpement = set().union(
    *(set(ids) for ids in roles.values())
)
assert not set(table["dialogue_id"]) & dialogues_developpement

# Les budgets B1/B2/B4 conservent respectivement les derniers
# 1/2/4 échanges précédents, puis le tour utilisateur actuel.
contextes = {b: [] for b in BUDGETS}

for texte in table["BFULL"].fillna("").astype(str):
    lignes = texte.splitlines()
    assert lignes and len(lignes) % 2 == 1
    assert all(
        ligne.startswith("USER:" if i % 2 == 0 else "SYSTEM:")
        for i, ligne in enumerate(lignes)
    ), "Format de contexte inattendu."

    contextes["BFULL"].append(texte)
    contextes["B0"].append(lignes[-1][len("USER:"):].strip())

    for b, nombre in [("B1", 1), ("B2", 2), ("B4", 4)]:
        contextes[b].append("\n".join(lignes[-(2*nombre+1):]))

for b in BUDGETS:
    table[b] = contextes[b]

# Si des contextes réduits sont déjà présents, vérifier leur équivalence.
for b in BUDGETS[:-1]:
    fichier = SOURCE / f"data/contexts/test_{b.lower()}.pkl"
    if fichier.exists():
        ancien = pd.read_pickle(fichier).copy()
        ancien["dialogue_id"] = ancien["dialogue_id"].astype(str)
        verif = table[CLES + [b]].merge(
            ancien[CLES + [b]],
            on=CLES,
            suffixes=("_construit", "_source"),
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        assert verif["_merge"].eq("both").all()
        assert (
            verif[f"{b}_construit"].fillna("")
            == verif[f"{b}_source"].fillna("")
        ).all(), f"Différence de construction pour {b}"

tokenizer = AutoTokenizer.from_pretrained(ROOT / "tokenizer")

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

def jaccard(a, b):
    a, b = set(mots(a)), set(mots(b))
    return len(a & b) / len(a | b) if a and b else 0.0

features = []
for courant, complet in zip(table["B0"], table["BFULL"]):
    users, systems = [], []
    for ligne in complet.splitlines()[:-1]:
        if ligne.startswith("USER:"):
            users.append(ligne[len("USER:"):].strip())
        elif ligne.startswith("SYSTEM:"):
            systems.append(ligne[len("SYSTEM:"):].strip())

    pu = users[-1] if users else ""
    ps = systems[-1] if systems else ""
    termes = mots(courant)

    features.append({
        "user_words": len(courant.split()),
        "history_words": max(
            0, len(complet.split()) - len(courant.split())
        ),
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
        "prev_system_words": len(mots(ps)),
        "prev_user_words": len(mots(pu)),
        "overlap_prev_system": jaccard(courant, ps),
        "overlap_prev_user": jaccard(courant, pu),
    })

X = pd.DataFrame(features)

for b in BUDGETS:
    longueurs = []
    textes = table[b].tolist()

    for i in range(0, len(textes), 256):
        enc = tokenizer(
            ["track dialogue state: " + t for t in textes[i:i+256]],
            truncation=False,
            padding=False,
            verbose=False,
        )
        longueurs.extend(map(len, enc["input_ids"]))

    X[f"tokens_{b}"] = longueurs
    table[f"tokens_{b}"] = longueurs
    print(f"Tokens {b} calculés.", flush=True)

scores = []
for b in BUDGETS[:-1]:
    objet = joblib.load(SELECTEUR / f"detecteur_{b}.joblib")
    modele = objet["modele"]
    entree = X[objet["features"]]
    assert np.isfinite(entree.to_numpy()).all()

    proba = modele.predict_proba(entree)
    classes = list(modele.classes_)
    risque = (
        proba[:, classes.index(1)]
        if 1 in classes else np.zeros(len(table))
    )
    scores.append(risque)
    table[f"risque_{b}"] = risque

risques = np.column_stack(scores)
tokens = table[[f"tokens_{b}" for b in BUDGETS]].to_numpy()

admissibles = np.ones((len(table), 5), dtype=bool)
admissibles[:, :4] = (
    (risques <= seuil)
    & (tokens[:, :4] < tokens[:, [-1]])
)

choix = np.where(admissibles, tokens, np.inf).argmin(axis=1)
table["selected_budget"] = np.array(BUDGETS)[choix]
table["selected_tokens"] = tokens[np.arange(len(table)), choix]

table.to_pickle(OUT / "selection_test.pkl")
X.to_pickle(OUT / "features_test.pkl")

with open(OUT / "politique_utilisee.json", "w") as f:
    json.dump(politique, f, indent=2)

print("\n=== SÉLECTION TEST TERMINÉE ===")
print("Tours :", len(table))
print("Seuil inchangé :", seuil)
print(
    table["selected_budget"].value_counts()
    .reindex(BUDGETS, fill_value=0)
)
print(
    "Réduction des tokens d'entrée prévue : "
    f"{100*(1-table['selected_tokens'].sum()/table['tokens_BFULL'].sum()):.2f} %"
)
print("Aucun état attendu utilisé pour choisir les budgets.")
print("JGA non encore mesuré.")
print("Sauvegarde :", OUT, flush=True)
