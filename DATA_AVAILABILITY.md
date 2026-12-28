# Data access and attribution

SpokenWOZ was created by Si et al. (2023). See the [paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7b16688a2b053a1b01474ab5c78ce662-Abstract.html), [dataset](https://spokenwoz.github.io/) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. We derived splits, token counts, decision scores, binary outcomes and summary statistics. Obtain all dialogue text, annotations and audio from the original providers.

The split manifest covers the 4,700 original training and development IDs. The 1,000 official test IDs are read from the separately distributed official dataset. The original split and calibration metadata describe their creation stages, before the complementary evaluation.

The internal audit table uses randomized dialogue keys with no mapping to source IDs. Turn order and token counts can potentially be linked to source records. Do not attempt re-identification. No generated slot values, reference state strings, transcripts, or raw training inputs are included. The official extension distributes grouped counts and summary tables without official dialogue IDs, individual scores, transcripts or prediction strings. See [official analysis](official/README.md) for the limits of public verification.

The [base tracker](https://huggingface.co/google/flan-t5-small) lists Apache-2.0. The [Whisper implementation](https://github.com/openai/whisper) used for transcription lists MIT. Neither set of weights is distributed here. Third-party terms remain applicable. No blanket permission to redistribute underlying materials is implied.
