
from pathlib import Path
import json
import time
import zipfile
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

ROOT = Path("/kaggle/working/DST_complet_rapide")
SOURCE = Path(
    "/kaggle/input/replication-source/SpokenWOZ_Context_DST"
)
OUT = ROOT / "evaluations_reconstruction"
OUT.mkdir(exist_ok=True)

CLES = ["dialogue_id", "user_turn_index"]
BUDGETS = ["BFULL", "B0", "B1", "B2", "B4"]

assert transformers.__version__ == "4.57.6"
assert torch.cuda.is_available()

with open(ROOT / "roles_dialogues.json") as f:
    roles = json.load(f)

groupes = {nom: set(ids) for nom, ids in roles.items()}
noms = list(groupes)
assert all(
    not groupes[noms[i]] & groupes[noms[j]]
    for i in range(len(noms))
    for j in range(i + 1, len(noms))
)

contextes = {}
for budget in BUDGETS:
    df = pd.read_pickle(
        SOURCE / f"data/contexts/validation_{budget.lower()}.pkl"
    ).copy()
    df["dialogue_id"] = df["dialogue_id"].astype(str)
    df["user_turn_index"] = df["user_turn_index"].astype(int)
    df = df.sort_values(CLES).reset_index(drop=True)
    assert not df.duplicated(CLES).any()
    contextes[budget] = df

reference = contextes["BFULL"]
assert len(reference) == 9169
assert set(reference["dialogue_id"]) == set.union(*groupes.values())

for budget, df in contextes.items():
    assert df[CLES].equals(reference[CLES])
    assert df["target_state"].fillna("").equals(
        reference["target_state"].fillna("")
    )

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

def evaluer(df, budget, fichier):
    df = df.reset_index(drop=True)
    predictions, longueurs = [], []

    if fichier.exists():
        precedent = pd.read_pickle(fichier)
        n = len(precedent)
        assert n <= len(df)
        for col in CLES + ["target_state", budget]:
            assert precedent[col].reset_index(drop=True).equals(
                df.iloc[:n][col].reset_index(drop=True)
            ), f"Reprise incohérente : {fichier.name}, {col}"

        predictions = precedent["prediction"].tolist()
        longueurs = precedent["tokens_entree"].tolist()

    print(
        f"\n{fichier.stem} : reprise {len(predictions)}/{len(df)}",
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
            padding=True,
            truncation=False,
            return_tensors="pt",
            verbose=False,
        )
        tailles = entrees["attention_mask"].sum(dim=1).tolist()
        entrees = entrees.to("cuda")

        with torch.inference_mode():
            sorties = model.generate(
                **entrees,
                max_new_tokens=192,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )

        predictions.extend(
            tokenizer.batch_decode(sorties, skip_special_tokens=True)
        )
        longueurs.extend(tailles)

        if len(predictions) % 100 == 0 or len(predictions) == len(df):
            partiel = df.iloc[:len(predictions)].copy()
            partiel["prediction"] = predictions
            partiel["tokens_entree"] = longueurs

            temporaire = fichier.with_suffix(".tmp")
            partiel.to_pickle(temporaire)
            temporaire.replace(fichier)

            print(
                f"{budget} : {len(predictions)}/{len(df)} | "
                f"{(time.time()-debut)/60:.1f} min",
                flush=True,
            )

    resultat = df.copy()
    resultat["prediction"] = predictions
    resultat["tokens_entree"] = longueurs
    resultat["correct"] = [
        parse_state(p) == parse_state(r)
        for p, r in zip(predictions, df["target_state"])
    ]

    temporaire = fichier.with_suffix(".tmp")
    resultat.to_pickle(temporaire)
    temporaire.replace(fichier)
    return resultat

# 1. Validation DST : les 1884 tours réservés.
val = reference[
    reference["dialogue_id"].isin(groupes["validation_dst"])
]
assert len(val) == 1884

val = evaluer(val, "BFULL", OUT / "validation_dst_BFULL.pkl")

print(
    "\n=== JGA STRICT DU NOUVEAU DST ===\n"
    f"{int(val['correct'].sum())}/{len(val)} états exacts "
    f"| JGA : {100*val['correct'].mean():.2f} %",
    flush=True,
)

# 2. Budgets : groupes d'apprentissage et de calibration uniquement.
ids_selecteur = (
    groupes["entrainement_selecteur"]
    | groupes["calibration_selecteur"]
)
base = reference[
    reference["dialogue_id"].isin(ids_selecteur)
].reset_index(drop=True)

assert len(base) == 7285

table = base[CLES + ["target_state"]].copy()
table["partition"] = [
    "entrainement_selecteur"
    if d in groupes["entrainement_selecteur"]
    else "calibration_selecteur"
    for d in table["dialogue_id"]
]

for budget in BUDGETS:
    df = contextes[budget]
    df = df[df["dialogue_id"].isin(ids_selecteur)].reset_index(drop=True)
    assert df[CLES].equals(base[CLES])

    resultat = evaluer(
        df, budget, OUT / f"selecteur_{budget}.pkl"
    )
    table[f"prediction_{budget}"] = resultat["prediction"].tolist()
    table[f"tokens_{budget}"] = resultat["tokens_entree"].tolist()
    table[f"correct_{budget}"] = resultat["correct"].tolist()

    temporaire = OUT / "table_budgets.tmp"
    table.to_pickle(temporaire)
    temporaire.replace(OUT / "table_budgets.pkl")

bilans = []
for partition, groupe in table.groupby("partition"):
    for budget in ["B0", "B1", "B2", "B4", "BFULL"]:
        bilans.append({
            "Partition": partition,
            "Budget": budget,
            "Tours": len(groupe),
            "JGA (%)": 100*groupe[f"correct_{budget}"].mean(),
            "Tokens moyens": groupe[f"tokens_{budget}"].mean(),
        })

bilan = pd.DataFrame(bilans)
bilan.to_csv(OUT / "bilan_budgets.csv", index=False)

print("\n=== COMPARAISON DES BUDGETS ===", flush=True)
print(bilan.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# 3. Archive complémentaire : résultats, scripts et partitions.
archive = ROOT.parent / "DST_resultats_reconstruction.zip"
temporaire = archive.with_suffix(".zip.part")

fichiers = set(ROOT.glob("*.py")) | set(ROOT.glob("*.json"))
fichiers.update(
    p for p in OUT.rglob("*")
    if p.is_file() and p.suffix != ".tmp"
)

with zipfile.ZipFile(
    temporaire, "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for fichier in sorted(fichiers):
        z.write(
            fichier,
            arcname=str(Path(ROOT.name) / fichier.relative_to(ROOT)),
        )

with zipfile.ZipFile(temporaire) as z:
    assert z.testzip() is None

temporaire.replace(archive)

print("\n=== ÉVALUATIONS TERMINÉES ===", flush=True)
print("Archive vérifiée :", archive, flush=True)
print("À télécharger en complément de l'archive du modèle.", flush=True)
