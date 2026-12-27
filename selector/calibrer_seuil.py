from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from IPython.display import FileLink, display

ROOT = Path("/kaggle/working/DST_complet_rapide")
DOSSIER = ROOT / "selecteur_adaptatif"
df = pd.read_pickle(DOSSIER / "scores_calibration.pkl")

BUDGETS = ["B0", "B1", "B2", "B4", "BFULL"]
assert len(df) == 1884

tokens = df[[f"tokens_{b}" for b in BUDGETS]].to_numpy()
correct = df[[f"correct_{b}" for b in BUDGETS]].to_numpy(dtype=bool)
risques = df[[f"risque_{b}" for b in BUDGETS[:-1]]].to_numpy()

assert np.isfinite(risques).all()
assert (tokens > 0).all()

n = len(df)
lignes = np.arange(n)
correct_full = correct[:, -1]

TOLERANCE = 0.005  # 0,5 point sur l'ensemble des tours
MAX_PERTES = int(np.floor(TOLERANCE * n))

def appliquer(seuil):
    admissibles = np.ones((n, 5), dtype=bool)

    # Un budget réduit doit aussi économiser réellement des tokens.
    admissibles[:, :4] = (
        (risques <= seuil)
        & (tokens[:, :4] < tokens[:, [-1]])
    )

    couts = np.where(admissibles, tokens, np.inf)
    choix = couts.argmin(axis=1)

    reussites = correct[lignes, choix]
    cout = tokens[lignes, choix]

    pertes = int((correct_full & ~reussites).sum())
    gains = int((~correct_full & reussites).sum())

    bilan = {
        "seuil": float(seuil),
        "pertes": pertes,
        "gains": gains,
        "JGA_V3 (%)": 100 * reussites.mean(),
        "reduction_tokens (%)": 100 * (
            1 - cout.sum() / tokens[:, -1].sum()
        ),
        "tokens_total": int(cout.sum()),
    }
    return choix, reussites, cout, bilan

# Grille fixée ; -1 représente le choix BFULL pour tous les tours.
seuils = np.concatenate(([-1.0], np.linspace(0, 1, 201)))

essais = pd.DataFrame([
    appliquer(seuil)[3] for seuil in seuils
])
acceptables = essais[essais["pertes"] <= MAX_PERTES]

# Économie maximale sous contrainte, puis départage conservateur.
meilleur = acceptables.sort_values(
    ["tokens_total", "pertes", "seuil"],
    ascending=[True, True, True],
).iloc[0]

seuil = float(meilleur["seuil"])
choix, reussites, cout, bilan = appliquer(seuil)

resultats = df.copy()
resultats["selected_budget"] = np.array(BUDGETS)[choix]
resultats["selected_tokens"] = cout
resultats["adaptive_correct"] = reussites
resultats["BFULL_success_lost"] = correct_full & ~reussites

print("=== POLITIQUE CALIBRÉE ===")
print("Tours :", n)
print("Seuil commun :", seuil)
print("Pertes maximales autorisées :", MAX_PERTES)
print("Réussites BFULL perdues :", bilan["pertes"])
print("Réussites gagnées :", bilan["gains"])
print(f"JGA BFULL : {100*correct_full.mean():.2f} %")
print(f"JGA adaptatif : {100*reussites.mean():.2f} %")
print(f"Réduction des tokens : {bilan['reduction_tokens (%)']:.2f} %")

if correct_full.sum():
    preservation = 100 * (
        1 - bilan["pertes"] / correct_full.sum()
    )
    print(f"Réussites BFULL préservées : {preservation:.2f} %")

print("\n=== BUDGETS CHOISIS ===")
print(
    resultats["selected_budget"].value_counts()
    .reindex(BUDGETS, fill_value=0)
)

# Distinguer l'économie sur les réussites et les échecs de BFULL.
print("\n=== ÉCONOMIE PAR GROUPE ===")
for nom, masque in [
    ("BFULL correct", correct_full),
    ("BFULL incorrect", ~correct_full),
]:
    if masque.any():
        economie = 100 * (
            1 - cout[masque].sum() / tokens[masque, -1].sum()
        )
        print(
            f"{nom} : {int(masque.sum())} tours | "
            f"réduction tokens = {economie:.2f} %"
        )

print(
    "\nLes deux systèmes incorrects :",
    int((~correct_full & ~reussites).sum()),
)

essais.to_csv(DOSSIER / "grille_calibration.csv", index=False)
resultats.to_pickle(DOSSIER / "selection_calibration.pkl")

politique = {
    "budgets": BUDGETS,
    "seuil_commun": seuil,
    "tolerance_pertes_par_tour": TOLERANCE,
    "maximum_pertes_calibration": MAX_PERTES,
    "regle": (
        "Minimum de tokens parmi les budgets de score <= seuil "
        "et moins coûteux que BFULL ; sinon BFULL."
    ),
    "calibration_tours": n,
    "resultats_calibration": bilan,
    "test_final_effectue": False,
}

with open(DOSSIER / "politique_calibree.json", "w") as f:
    json.dump(politique, f, indent=2)

archive = ROOT.parent / "DST_selecteur_calibre.zip"
with zipfile.ZipFile(
    archive, "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for fichier in sorted(DOSSIER.rglob("*")):
        if fichier.is_file():
            z.write(
                fichier,
                arcname=str(fichier.relative_to(ROOT.parent)),
            )

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None

display(FileLink(str(archive)))
