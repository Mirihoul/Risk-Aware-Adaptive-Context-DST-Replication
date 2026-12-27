# Verification and inference

Use Python 3.12.16 with the requirements in the repository root for the CPU checks. Run `python results/check_paper.py` after installation. The README maps the archived inputs and results to each paper table. No network access or model is needed for the CPU checks. The grouped analyses were reconstructed from the archived outputs. The confidence intervals use 5,000 paired resamples of whole dialogues with seed 42.

## Original study

Get data.json from [the pinned release](https://huggingface.co/datasets/ssz1111/SpokenWOZ-Train-Text/tree/d3aad10f2e5a37e7e1e84375f0db368b5872a044). Use the original partition identifiers. To reconstruct reference contexts in a separate private directory:

```bash
python preprocessing/construire_contextes.py /path/to/data.json --root /path/to/private/SpokenWOZ_Context_DST
```

Kaggle scripts are research records. Their input mount uses /kaggle/input/replication-source as a placeholder. Change this mount to your local project before using the scripts. Training also requires the original tokenizer and selector split files. These are not in this snapshot. The GPU versions in the README are separate from the CPU environment. Treat generated files as private. Do not load untrusted pickle or joblib files.

## Supplementary official text test

The [evaluation script](evaluation/official_test.py) checks the [pinned data.json](https://huggingface.co/datasets/ssz1111/SpokenWOZ-Test-Text-Fixed/tree/d6c2d9e53b1005e327db582d327b69311092eb65), the 4,700 original split identifiers, tracker digest and four forests. The completed Kaggle run used a Tesla T4, PyTorch 2.10.0+cu128, Transformers 4.57.6, scikit-learn 1.6.1 and threshold 0.08. The original checkpoint and tokenizer must be obtained separately. Use an empty private working directory and set ROOT to the directory containing checkpoints/checkpoint-12288 and tokenizer.

```bash
python results/verify_official.py
python evaluation/official_test.py --root "$ROOT" --work "$WORK"
python evaluation/official_test.py --root "$ROOT" --work "$WORK" --run
```

The first command checks reported aggregates only. The second performs preflight checks. The third runs GPU inference and writes reference_text/official_metrics.json under WORK. Keep all prediction files private. The paired percentile bootstrap uses 5,000 resamples of entire dialogues with seed 42. Independent recomputation of the token savings and bootstrap endpoints requires per-turn data. No official Whisper or matched-cost analysis was performed.
