# Risk-Aware Adaptive Context Selection for Spoken Dialogue State Tracking

Research repository for the replication and verification
of experiments on adaptive conversational context
selection for spoken dialogue state tracking (DST).

This standalone replication snapshot contains no source dialogues, audio, generated state strings or tracker weights. See [data access and attribution](DATA_AVAILABILITY.md).

## 1. Research Overview

This study investigates whether the amount of dialogue
history supplied to a fixed dialogue state tracker can
be reduced while preserving its successful predictions.

The proposed approach uses four Random Forest classifiers
to estimate the risk of losing a correct full-history
prediction when using a reduced conversational context.

An adaptive selection policy chooses the lowest-token
admissible context and retains the full dialogue history
when no reduced context satisfies the selection criteria.

## 2. Research Objectives

- Reduce the number of input tokens required for DST.
- Preserve successful full-history predictions.
- Quantify gross prediction losses and gains.
- Evaluate the behavior of the selection policy under
  automatic speech recognition.
- Investigate the trade-off between input-token
  reduction and dialogue state accuracy.

## 3. Dataset

The experiments are conducted using SpokenWOZ.

- Dataset: SpokenWOZ
- Official website: https://spokenwoz.github.io/
- License: CC BY-NC 4.0
- Training and development dialogues used: 4,700

### Experimental partitions

| Subset | Dialogues | User turns |
|---|---:|---:|
| DST training | 3,700 | 65,521 |
| DST validation | 100 | 1,884 |
| Selector training | 300 | 5,401 |
| Threshold calibration | 100 | 1,884 |
| Internal test | 500 | 9,003 |
| Original study subtotal | 4,700 | 83,693 |
| Supplementary official test | 1,000 | 17,782 |

The internal test set was constructed from the official
training partition using a fixed random seed of 42.

The supplementary [official text test](https://huggingface.co/datasets/ssz1111/SpokenWOZ-Test-Text-Fixed/tree/d6c2d9e53b1005e327db582d327b69311092eb65) used the same frozen tracker and selector without recalibration. Its dialogues are disjoint from the original 4,700. Scores use the study's state parser. Report the two tests separately.

## 4. Methodology

### Dialogue State Tracker

- Backbone: google/flan-t5-small
- Training epochs: 3
- Final checkpoint: checkpoint-12288
- Training context: Full dialogue history

### Context Budgets

| Budget | Description |
|---|---|
| B0 | Current user utterance |
| B1 | Current utterance and one preceding exchange |
| B2 | Current utterance and two preceding exchanges |
| B4 | Current utterance and four preceding exchanges |
| BFULL | Complete available dialogue history |

### Risk Estimation

- Classifier: Random Forest
- Number of classifiers: 4
- Number of features: 17
- Number of trees per classifier: 400
- Maximum depth: 12
- Minimum samples per leaf: 5
- Class weighting: Balanced
- Random seed: 42

### Threshold Calibration

- Candidate thresholds: 201
- Search range: 0 to 1
- Step size: 0.005
- Calibration turns: 1,884
- Maximum permitted gross losses: 9
- Selected threshold: 0.08

The selected threshold achieved the lowest input-token
cost among the feasible candidates on the evaluated grid.

## 5. Main Experimental Results

### Supplementary official test

[Official aggregate results](results/official_metrics.json) cover 1,000 dialogues. Full-history JGA was 27.449% and adaptive JGA was 27.044% (paired difference −0.405 percentage points, 95% CI [−0.605, −0.223]). Input-token savings were 25.854%. Of 4,881 reference successes, 4,772 were preserved. Gross losses (109/17,782, 0.613%) exceeded the 0.5% calibration target. There were 37 gains. The Whisper comparison uses only the internal paired subset.

### Official five-budget extension · 1.1.0

[Reproduce the official tables](official/README.md) with the same frozen checkpoint, four forests and threshold of 0.08. The extension adds fixed budgets, matched expected cost, an offline oracle and a descriptive threshold sweep.

| Budget | JGA (%) | Input tokens saved (%) | Reference successes preserved (%) |
| --- | ---: | ---: | ---: |
| B0 | 12.456 | 94.913 | 44.315 |
| B1 | 15.572 | 85.152 | 55.562 |
| B2 | 17.979 | 76.617 | 64.434 |
| B4 | 21.584 | 61.152 | 77.750 |
| BFULL | 27.449 | 0.000 | 100.000 |
| Adaptive | 27.044 | 25.854 | 97.767 |

At equal expected input cost the adaptive policy exceeded the four mixtures by 2.075–3.679 JGA points. The closest mixture was B4/BFULL (paired 95% interval for the advantage 1.749–2.404 points). On BFULL successes alone, adaptive savings were 10.354% and oracle savings were 18.511%. The official comparison includes all 1,000 dialogues. The internal matched-cost comparison uses 499 paired dialogues.

### Internal Test Set

| Metric | Result |
|---|---:|
| Full-history JGA | 29.512% |
| Adaptive JGA | 29.057% |
| JGA difference | -0.455 percentage points |
| Input-token reduction | 25.827% |
| Reference-success preservation | 97.82% |
| Gross losses | 58 |
| Gross gains | 17 |
| Gross-loss rate | 0.644% |

The observed gross-loss rate exceeded the empirical
calibration target of 0.5%.

### Automatic Speech Recognition Evaluation

- ASR model: Whisper small.en
- Paired dialogues: 499
- User turns: 8,991
- Word Error Rate: 27.21%
- Input-token reduction: 25.715%

## 6. Statistical Analysis

Uncertainty is estimated using a paired dialogue-level
bootstrap with the following configuration:

- Bootstrap replications: 5,000
- Random seed: 42
- Confidence level: 95%
- Interval method: Percentile bootstrap
- Resampling unit: Entire dialogue

## 7. Replication Materials

Run from the repository root with Python 3.12.16. The CPU checks use NumPy 2.3.5 and pandas 2.2.3 from [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
python results/check_paper.py
```

The command recomputes internal summary tables from archived counts, checks internal per-turn decisions and forest integrity, and prints checks for the split, calibration, paired outcomes and allocation. It does not train a model. For the official test, grouped counts support verification of all eight supplementary tables on CPU. Regenerating individual predictions requires the separate checkpoint and tokenizer. See [instructions](REPRODUCIBILITY.md) and [access details](DATA_AVAILABILITY.md).

### Original manuscript tables and supplementary outputs

For the new official analyses see the [1.1.0 table map](official/README.md). The numbering below follows the original 26-page manuscript.

Paths in the last column identify archived outputs or inputs to the stated checks. The CPU checks leave these files unchanged.

| Table | Script or method | Output or verification source |
|---|---|---|
| 1. Related work | Literature synthesis | Manuscript references, no numeric output |
| 2. Partitions | `results/check_paper.py` checks IDs. `preprocessing/construire_contextes.py` and `evaluation/official_test.py` reconstruct turns from external data | `data_splits/dialogue_partitions.csv` (4,700 IDs), private context files and official count in `results/official_metrics.json` |
| 3. Thresholds | `selector/calibrer_seuil.py` / `results/check_paper.py` | `selector/grille_calibration.csv`, console (control, 17 feasible thresholds and 0.085) |
| 4. Fixed budgets | `results/verify.py` and `statistics/bootstrap_dialogues.py` | `results/01_budgets_500_dialogues.csv`, `results/02_IC95_500_dialogues.csv` |
| 5. Paired correctness | `results/check_paper.py` | Console from `results/predictions_test.csv` |
| 6. Conditional preservation | `oracle/analyser_suffisance.py` via `results/verify.py` | `results/05_preservation_par_budget_500.csv` and sums of budget counts |
| 7. ASR | `asr/comparer_texte_asr.py` via `results/verify.py` | `results/03_texte_ASR_499_dialogues.csv` |
| 8. Matched expected cost | `statistics/bootstrap_dialogues.py` via `results/verify.py` | `results/04_cout_egal_499_dialogues.csv` |
| 9. Internal and official tests | `results/verify_turns.py`, `evaluation/official_test.py`, `results/verify_official.py` | `results/predictions_test.csv` and `results/official_metrics.json` |
| 10. Budget shares | `results/check_paper.py` | Counts and percentages printed from the two Table 9 files |

The oracle values in Section 4.2 are checked against `results/06_oracle_diagnostic_500.csv`. The original split manifest concerns only the training and development source partitions. The supplementary official test is separate.

### Recorded versions and release scope

- Official GPU evaluation on Kaggle: Python 3.12 (patch unavailable), PyTorch 2.10.0+cu128, Transformers 4.57.6, Tokenizers 0.22.1, scikit-learn 1.6.1, huggingface-hub 0.36.0, NumPy 2.0.2, pandas 2.3.3 and joblib 1.5.3.
- Archived comparison and ASR evaluation: PyTorch 2.11.0+cu130, openai-whisper 20250625 for transcription. The original tracker training environment is only partially documented. Do not substitute the CPU verification versions for training.
- Read the [checkpoint card](models/FLAN_T5_MODEL_CARD.md) before distributing any artifact.

### Download the frozen tracker for inference

The [public FLAN-T5-small checkpoint and tokenizer](https://huggingface.co/Narelle1/flan-t5-small-spokenwoz-dst/tree/6afc8a06c09a92297542bc47d570184d68774cc3) are hosted separately on Hugging Face. The four Random Forest classifiers and the calibrated selection policy are in this replication repository. The model card describes the training data and terms of use.

For the [official evaluation](REPRODUCIBILITY.md), run this Python snippet in a new working directory with Python 3.12 and `huggingface-hub==0.36.0`. Set `ROOT` to the printed path. The snippet downloads only the seven inference files and verifies the original weights.

```python
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path("DST_complet_rapide").resolve()
checkpoint = root / "checkpoints" / "checkpoint-12288"
for folder, files in [
    (checkpoint, ["config.json", "generation_config.json", "model.safetensors"]),
    (root / "tokenizer", ["tokenizer.json", "tokenizer_config.json",
                          "special_tokens_map.json", "spiece.model"]),
]:
    snapshot_download(
        repo_id="Narelle1/flan-t5-small-spokenwoz-dst",
        revision="6afc8a06c09a92297542bc47d570184d68774cc3",
        allow_patterns=files,
        local_dir=folder,
        token=False,
    )
    for name in files:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)

with (checkpoint / "model.safetensors").open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != "126b82fe03cad86d75270c317fcdf688cfe7516e2d945da652fce91d39ce7248":
    raise ValueError("Checkpoint SHA-256 mismatch")
print(root)
```

## 8. Data Availability and Licensing

The collection and experimental artifacts are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Individual components have separate terms.

| Component | License |
| --- | --- |
| Original Python code, requirements.txt and .gitignore | MIT |
| Original Markdown documentation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CSV and JSON data, partition identifiers, scores, evaluation tables, fitted Random Forest files and calibrated policy | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

See [LICENSE.md](LICENSE.md) for scope, attribution and the MIT notice. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for the original SpokenWOZ source and third-party terms.

## 9. Limitations

- Both test partitions come from SpokenWOZ.
- A single trained DST checkpoint.
- A single threshold calibration.
- One ASR configuration.
- No end-to-end latency or energy measurements.
- No population-level risk guarantee.

## 10. Associated Research Article

Risk-Aware Adaptive Context Selection for Spoken
Dialogue State Tracking.

Manuscript in preparation.

## 11. Institutional Affiliation

Department of Mathematics and Computer Science
Faculty of Sciences
University of Garoua
Cameroon
