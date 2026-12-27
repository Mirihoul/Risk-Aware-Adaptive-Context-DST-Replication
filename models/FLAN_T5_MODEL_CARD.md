---
base_model: google/flan-t5-small
language:
- en
library_name: transformers
pipeline_tag: text2text-generation
tags:
- dialogue-state-tracking
- spokenwoz
---

# FLAN-T5-small for SpokenWOZ dialogue state tracking

Candidate model card for checkpoint-12288. The weights and tokenizer are stored separately from this replication repository.

## Model and training

Fine-tuned from [google/flan-t5-small](https://huggingface.co/google/flan-t5-small) for English text-to-text dialogue state prediction. Input begins with `track dialogue state: ` and uses the full history up to the current user turn. Output consists of domain-qualified slot and value pairs. This checkpoint does not contain the external four-forest context selector.

Source: [SpokenWOZ](https://spokenwoz.github.io/), Si et al. (2023), [training text revision](https://huggingface.co/datasets/ssz1111/SpokenWOZ-Train-Text/tree/d3aad10f2e5a37e7e1e84375f0db368b5872a044). From the 4,200 training dialogues, 500 were held out internally and 3,700 (65,521 user turns) were used for training. The official test was kept separate.

- Seed and data seed 42. Full histories, no truncation, three epochs, final step 12,288. No early stopping or best-checkpoint selection.
- AdamW, learning rate 5e-5, weight decay 0.01, linear schedule, no warm-up, batch 4, gradient accumulation 4, one GPU, FP16 and BF16 disabled.
- Transformers 4.57.6. Evaluation uses greedy decoding, one beam and at most 192 new tokens.
- Expected model.safetensors SHA-256: `126b82fe03cad86d75270c317fcdf688cfe7516e2d945da652fce91d39ce7248`.

## Evaluation and limits

Full-history exact set-match joint goal accuracy: 29.512% on 9,003 internal turns and 27.449% on 17,782 official text turns. Scores use the study parser. Performance depends on transcription quality and domain. The model is intended for research. Errors and possible reproduction of sensitive slot values warrant review before sharing weights or outputs.

## Source terms

The base model lists Apache-2.0. SpokenWOZ lists CC BY-NC 4.0. This draft does not assign a license to the fine-tuned artifact. Confirm applicable terms, attribution, privacy review and redistribution rights before release.
