# Official SpokenWOZ test · five budgets

Run from the repository root. The public analysis needs Python, NumPy and pandas only.

```bash
python -m pip install -r requirements.txt
python official/analyse.py --out /tmp/spokenwoz-official
```

The command recomputes all eight tables, compares them with the archived CSV files and checks the five bootstrap summaries from [the original official evaluation](../results/official_metrics.json). Omitting `--out` performs the same checks without writing files. The [full check](../results/check_paper.py) also runs this analysis.

## Reading the results

| Question | Archived output | Population |
| --- | --- | --- |
| What does each fixed history cost and how accurate is it? | [Budgets](results/budgets.csv), [95% intervals](results/intervals.csv) | 17,782 turns |
| Which turns does the selector preserve? | [Counts by chosen budget](results/selected_budget.csv) | Turns grouped by the actual decision |
| How does adaptive allocation compare with four content-independent policies? | [Matched expected cost](results/matched_cost.csv) | All 1,000 official dialogues |
| How much could a label-informed oracle save? | [Conditional savings and intervals](results/conditional_savings.csv), [counts](results/oracle.csv), [allocation](results/oracle_allocation.csv) | 4,881 correct full-history predictions |
| What changes with the threshold? | [Post hoc sensitivity](results/sensitivity.csv) | 201 settings on the same official turns |

The tracker processes text. This evaluation uses the fixed official text revision linked in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). The 499 paired Whisper dialogues belong to the internal analysis. All estimates are conditional on the fitted models and the parser used in the study.

* **Inference.** The frozen rule accepts a reduced budget if its score is at most 0.08 and it costs strictly fewer tokens than BFULL. Minimum cost wins in B0, B1, B2, B4, BFULL order. BFULL is the fallback. The original run covered 17,782 full histories and 6,524 selected reduced inputs. The extension generated 54,606 additional predictions and reused 9,998 identical same-turn full-history inputs (B1 2,000, B2 3,000, B4 4,998). Thus 78,912 generated outputs cover 88,910 turn-budget pairs. Token savings measure inputs to the policy, independent of this offline reuse.
* **Uncertainty.** Sample 1,000 whole dialogues with replacement in each of 5,000 draws (NumPy default_rng, seed 42). All policies share the same draws. Sum counts before computing ratios. Intervals use the 2.5th and 97.5th percentiles and are marginal, without a multiple-comparison adjustment.
* **Mixtures.** In each sample, including the observed one, choose reduced budget b with probability (full tokens − adaptive tokens)/(full tokens − b tokens), otherwise use BFULL. Use expected correct counts under this distribution. The advantage is adaptive JGA minus expected mixture JGA in percentage points. No model is refitted. These four comparisons do not cover learned competitors.
* **Oracle.** On full-history successes, choose the cheapest correct input using the labels. Conditional savings compare costs on those same turns. Of 4,772 successes retained by the policy, 3,315 already use a minimum-cost correct input and 1,457 allow further reduction. The oracle is an offline diagnostic.
* **Sensitivity.** For each grid index i from 0 to 200, recompute the decision at i/200. The published operating point stays at index 16. At this point 109 gross losses (0.613% of turns) exceed the calibration target of 0.5%. The test sweep is descriptive and cannot select a replacement threshold.

## Audit inputs and boundaries

[Dialogue counts](inputs/dialogues.csv) retain the original sorted group order for seeded draws, without the source IDs. The last three columns sum costs only on BFULL successes. [Oracle counts](inputs/oracle_counts.csv) group equal decision, correctness and token-cost rank patterns, including ties. [Grid counts](inputs/grid_counts.csv) store cost, losses and gains for each threshold. The public CPU check reconstructs the statistics from these counts. Checking individual decisions or rebuilding the grid counts from raw scores requires the private numeric table.

For a trusted private numeric CSV from the authors' Kaggle run or a local GPU reproduction:

```bash
python official/analyse.py --turns "$WORK/evaluation_numerique_officielle.csv"
```

This verifies the frozen choice, cost, correctness, losses and gains on every row, then compares all three reconstructed count tables exactly. The original numeric CSV has SHA-256 `3c96d4377859abe4e9a276610fd0214079e8431a1a93292434c574d646c4571b`. Exact file bytes may differ after serialization. Keep the CSV and inference directory private.
