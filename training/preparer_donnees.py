
from pathlib import Path
import json
import pandas as pd
import torch
import transformers
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

BASE = Path("/kaggle/input/replication-source")
SOURCE = BASE / "SpokenWOZ_Context_DST"
ROOT = Path("/kaggle/working/DST_complet_rapide")
ROOT.mkdir(parents=True, exist_ok=True)

assert transformers.__version__ == "4.57.6", transformers.__version__

train = pd.read_pickle(SOURCE / "data/contexts/train_bfull.pkl")
validation = pd.read_pickle(SOURCE / "data/contexts/validation_bfull.pkl")

partitions = pd.read_pickle(
    SOURCE / "results/sufficiency_analysis/selector_dialogue_split.pkl"
)

# Conserver exactement les partitions utilisées précédemment.
roles = {
    "validation_dst": sorted(map(str, partitions["test_dialogues"])),
    "entrainement_selecteur": sorted(map(str, partitions["train_dialogues"])),
    "calibration_selecteur": sorted(map(str, partitions["cal_dialogues"])),
}

groupes = [set(ids) for ids in roles.values()]

assert all(
    not groupes[i] & groupes[j]
    for i in range(len(groupes))
    for j in range(i + 1, len(groupes))
)
assert set.union(*groupes) == set(validation["dialogue_id"].astype(str))
assert not set(train["dialogue_id"].astype(str)) & set.union(*groupes)

val_dst = validation[
    validation["dialogue_id"].astype(str).isin(roles["validation_dst"])
].copy()

assert len(train) == 65521
assert len(val_dst) == 1884

tokenizer = AutoTokenizer.from_pretrained(
    SOURCE / "models/BFULL_final_v4576"
)

def preparer(df):
    return Dataset.from_dict({
        "input_text": (
            "track dialogue state: " + df["BFULL"].fillna("").astype(str)
        ).tolist(),
        "target_text": df["target_state"].fillna("").astype(str).tolist(),
    })

def tokeniser(batch):
    entrees = tokenizer(
        batch["input_text"],
        truncation=False,
        verbose=False,
    )
    entrees["labels"] = tokenizer(
        text_target=batch["target_text"],
        truncation=False,
        verbose=False,
    )["input_ids"]
    return entrees

donnees = DatasetDict({
    "train": preparer(train),
    "validation": preparer(val_dst),
})

donnees = donnees.map(
    tokeniser,
    batched=True,
    remove_columns=["input_text", "target_text"],
)

for nom, df in donnees.items():
    entree_max = max(map(len, df["input_ids"]))
    cible_max = max(map(len, df["labels"]))

    assert entree_max <= 2048
    assert cible_max <= 192

    print(
        f"{nom} : {len(df)} tours | "
        f"entrée maximale={entree_max} | cible maximale={cible_max}",
        flush=True,
    )

donnees.save_to_disk(str(ROOT / "donnees_tokenisees"))
tokenizer.save_pretrained(str(ROOT / "tokenizer"))

with open(ROOT / "roles_dialogues.json", "w", encoding="utf-8") as f:
    json.dump(roles, f, ensure_ascii=False, indent=2)

print("\n=== PRÉPARATION TERMINÉE ===", flush=True)
print("Transformers :", transformers.__version__, flush=True)
print("Aucune entrée ni cible tronquée.", flush=True)
print("Données et tokenizer sauvegardés dans :", ROOT, flush=True)

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0), flush=True)
else:
    print(
        "Données prêtes. Un GPU devra être activé pour l'entraînement.",
        flush=True,
    )

print("Entraînement non encore lancé.", flush=True)
