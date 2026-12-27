"""Supplementary reference-text test. Original selection and decoding blocks
adapted for the disjoint official split. No fitting or threshold selection.
Run without --run first. Keep working files private (turns and predictions).
"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import re
import runpy
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BUDGETS = ["B0", "B1", "B2", "B4", "BFULL"]
CLES = ["dialogue_id", "user_turn_index"]
DATA_HASH = "96b6ff493a8294ffaf03021c024ef4aa2bfe92f980b84c029c81f2aa0f07f728"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(path):
    if digest(path) != DATA_HASH:
        raise ValueError("Unexpected SpokenWOZ-Test-Text-Fixed data.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    prior = pd.read_csv(REPO / "data_splits/dialogue_partitions.csv")
    if len(data) != 1000 or prior.dialogue_id.nunique() != 4700 or set(data).intersection(prior.dialogue_id):
        raise ValueError("Check split sizes and dialogue overlap")
    pre = runpy.run_path(str(REPO / "preprocessing/construire_contextes.py"))
    turns = pre["build_turns"](data)
    if len(turns) != 17782 or turns.duplicated(CLES).any() or turns.dialogue_id.nunique() != 1000:
        raise ValueError("Unexpected official test structure")
    print("Official test:", len(data), "dialogues,", len(turns), "turns,",
          turns.target_state.eq("").sum(), "empty states retained, no overlap")
    return pre["build_bfull_for_split"](turns, data)


def summarize(table):
    f = table.correct_BFULL.astype(int)
    a = table.correct_adaptatif.astype(int)
    counts = pd.DataFrame(dict(n=1, full=f, adaptive=a, loss=f*(1-a), gain=(1-f)*a,
                               tokens_full=table.tokens_BFULL, tokens_adaptive=table.selected_tokens))
    x = counts.groupby(table.dialogue_id, sort=True).sum().to_numpy(dtype=np.int64)
    rng = np.random.default_rng(42)
    totals = [x.sum(axis=0)]
    for _ in range(5000):
        totals.append(x[rng.integers(len(x), size=len(x))].sum(axis=0))
    n, bf, ad, loss, gain, tf, ta = np.array(totals).T
    metrics = {"JGA_BFULL_pct": 100*bf/n, "JGA_adaptatif_pct": 100*ad/n,
               "ecart_JGA_points": 100*(ad-bf)/n, "gross_loss_pct": 100*loss/n,
               "input_token_saving_pct": 100*(1-ta/tf)}
    return {k: [float(v[0]), *np.percentile(v[1:], [2.5, 97.5]).tolist()]
            for k, v in metrics.items()}


if __name__ != "__main__":
    raise ImportError("Run as a script")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, help="Local official data.json, otherwise download the pinned revision")
parser.add_argument("--root", type=Path, default=Path("/kaggle/input/replication-source/DST_complet_rapide"))
parser.add_argument("--work", type=Path, default=Path("/kaggle/working/DST_official_1000"))
parser.add_argument("--run", action="store_true", help="Enable GPU inference")
args = parser.parse_args()
if args.data is None:
    from huggingface_hub import hf_hub_download
    args.data = Path(hf_hub_download("ssz1111/SpokenWOZ-Test-Text-Fixed", "data.json",
        repo_type="dataset", revision="d6c2d9e53b1005e327db582d327b69311092eb65", token=False))
table = prepare(args.data)
ROOT = args.root
manifest = json.loads((REPO / "models/manifest.json").read_text())
weights = ROOT / "checkpoints" / manifest["checkpoint"]["file"]
if not weights.is_file() or digest(weights) != manifest["checkpoint"]["sha256"]:
    raise ValueError(f"Missing checkpoint or SHA-256 mismatch: {weights}")
print("Checkpoint SHA-256 verified")
for path in [weights.parent / "config.json", ROOT / "tokenizer/tokenizer_config.json"]:
    if not path.is_file():
        raise FileNotFoundError(path)
forests = {}
for b in BUDGETS[:-1]:
    name = f"detecteur_{b}.joblib"
    raw = lzma.decompress((REPO / "models" / (name+".xz")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["forests"][name]["sha256"]:
        raise ValueError(name)
    forests[b] = raw
politique = json.loads((REPO / "selector/politique_calibree.json").read_text())
seuil = politique["seuil_commun"]
if seuil != 0.08 or not __debug__:
    raise ValueError("Expected frozen threshold 0.08 and enabled assertions")
print("Four original forest files verified. Threshold:", seuil)
if not args.run:
    print("Preflight passed. No predictions generated.")
    raise SystemExit(0)

import io
import joblib
import sklearn
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

if sklearn.__version__ != "1.6.1" or transformers.__version__ != "4.57.6":
    raise RuntimeError("Use scikit-learn==1.6.1 and transformers==4.57.6")
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU")
OUT = args.work / "reference_text"
OUT.mkdir(parents=True, exist_ok=True)
signature = {str(p.relative_to(ROOT)): digest(p) for p in
             [*sorted((ROOT / "tokenizer").glob("*")), *sorted(weights.parent.glob("*.json"))] if p.is_file()}
signature.update(script=digest(Path(__file__)), torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0))
stamp = OUT / "run.json"
if stamp.exists():
    if json.loads(stamp.read_text()) != signature:
        raise ValueError("Different environment or tokenizer. Use a new --work directory.")
elif any(OUT.iterdir()):
    raise ValueError("Unrecognized working directory")
else:
    stamp.write_text(json.dumps(signature, indent=2))

gold_targets = table.pop("target_state")
table = table[CLES + ["BFULL"]].copy()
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
    objet = joblib.load(io.BytesIO(forests[b]))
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

table["target_state"] = gold_targets
print(table.selected_budget.value_counts())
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

mesures["split"] = "SpokenWOZ-Test-Text-Fixed"
mesures["budget_counts"] = {b:int((table.selected_budget == b).sum()) for b in BUDGETS}
mesures["paired_bootstrap_estimate_low95_high95"] = summarize(table)
report = json.dumps(mesures, indent=2, allow_nan=False)
(OUT / "official_metrics.json").write_text(report, encoding="utf-8")
print(report)
