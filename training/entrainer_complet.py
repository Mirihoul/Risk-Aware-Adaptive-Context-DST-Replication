
from pathlib import Path
import json
import time
import zipfile
import torch
import transformers

from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

ROOT = Path("/kaggle/working/DST_complet_rapide")
CHECKPOINTS = ROOT / "checkpoints"
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

assert transformers.__version__ == "4.57.6"
assert torch.cuda.is_available(), "GPU absent."
assert torch.cuda.device_count() == 1

set_seed(42)

donnees = load_from_disk(str(ROOT / "donnees_tokenisees"))
tokenizer = AutoTokenizer.from_pretrained(ROOT / "tokenizer")

dernier = get_last_checkpoint(str(CHECKPOINTS))
etape_depart = 0
termine = False

if dernier:
    with open(Path(dernier) / "trainer_state.json") as f:
        etat = json.load(f)
    etape_depart = etat["global_step"]
    termine = (
        etat.get("max_steps", 0) > 0
        and etape_depart >= etat["max_steps"]
    )

print("Checkpoint de reprise :", dernier, flush=True)
print("Étape de départ :", etape_depart, flush=True)
print("GPU :", torch.cuda.get_device_name(0), flush=True)
print("Programme : 3 époques, sans troncature.", flush=True)

debut = time.time()

if not termine:
    origine = dernier if dernier else "google/flan-t5-small"
    model = AutoModelForSeq2SeqLM.from_pretrained(origine)
    model.config.use_cache = False
    model.gradient_checkpointing_disable()

    class SauvegardeFinale(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= state.max_steps:
                control.should_save = True
            return control

    arguments = TrainingArguments(
        output_dir=str(CHECKPOINTS),
        num_train_epochs=3,
        learning_rate=5e-5,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_ratio=0.0,

        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,

        fp16=False,
        bf16=False,
        gradient_checkpointing=False,
        group_by_length=True,

        logging_strategy="steps",
        logging_steps=100,
        logging_first_step=True,
        logging_nan_inf_filter=False,

        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        save_only_model=False,

        eval_strategy="no",
        load_best_model_at_end=False,

        optim="adamw_torch",
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        report_to="none",
        seed=42,
        data_seed=42,
    )

    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=donnees["train"],
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            label_pad_token_id=-100,
        ),
        callbacks=[SauvegardeFinale()],
    )

    trainer.train(resume_from_checkpoint=dernier)
else:
    print("Entraînement déjà terminé : création de l'archive.", flush=True)

dernier = Path(get_last_checkpoint(str(CHECKPOINTS)))

with open(dernier / "trainer_state.json") as f:
    etat = json.load(f)

assert etat["max_steps"] > 0
assert etat["global_step"] >= etat["max_steps"]

for nom in [
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
]:
    assert (dernier / nom).exists(), f"Fichier manquant : {nom}"

assert (
    (dernier / "model.safetensors").exists()
    or (dernier / "pytorch_model.bin").exists()
), "Poids du modèle manquants."

etape = etat["global_step"]
archive = ROOT.parent / f"DST_complet_rapide_reprise_{etape}.zip"
temporaire = archive.with_suffix(".zip.part")

print("\nCréation de l'archive de reprise...", flush=True)

with zipfile.ZipFile(
    temporaire, "w", compression=zipfile.ZIP_STORED
) as z:
    for fichier in sorted(ROOT.rglob("*")):
        if not fichier.is_file():
            continue

        relatif = fichier.relative_to(ROOT)

        # Ne conserver que le dernier checkpoint dans l'archive.
        if relatif.parts[0] == "checkpoints":
            if not fichier.is_relative_to(dernier):
                continue

        z.write(
            fichier,
            arcname=str(Path(ROOT.name) / relatif),
        )

print("Vérification de l'archive...", flush=True)

with zipfile.ZipFile(temporaire) as z:
    erreur = z.testzip()
    assert erreur is None, f"Fichier corrompu : {erreur}"

temporaire.replace(archive)

print("\n=== ENTRAÎNEMENT TERMINÉ ===", flush=True)
print("Étape :", etape, flush=True)
print("Époque :", etat["epoch"], flush=True)
print("Checkpoint :", dernier, flush=True)
print("Archive vérifiée :", archive, flush=True)
print(
    "Taille :", round(archive.stat().st_size / 1024**3, 2), "Go",
    flush=True,
)
print(
    "Durée de cette exécution :",
    round((time.time() - debut) / 60, 1), "minutes",
    flush=True,
)
