# Results

The verifier's per-claim output, the per-question scores, the routers' decisions and the
frontier models' answers on the 135 evaluation questions of the question bank
(`../Question-bank`).

| Path | Content |
|---|---|
| `verifier-labels/pipelines/<pipeline>.jsonl` | the three pipelines' answers, claim by claim |
| `verifier-labels/frontier-paper/<model>.jsonl` | the frontier models' answers reported in the paper, claim by claim |
| `verifier-labels/frontier-rerun/<model>.jsonl` | the frontier models' rerun answers (CPIC-links prompt), claim by claim |
| `verifier-labels/gt-correction-rescoring/<answer set>_<system>.jsonl` | the 10 questions whose GT claims were corrected, scored again against the corrected claims and, as a control, against the claims before the correction |
| `routing/decisions.csv` | the pipeline each of the nine routers picked for each question, and the question's fold |
| `frontier-answers/paper/<model>.jsonl` | the frontier models' answers reported in the paper |
| `frontier-answers/rerun/<model>.jsonl` | the frontier models' rerun answers |
| `search-baseline/answers.jsonl` | the answers of Qwen3.8-27B with web search, the same-model search baseline |
| `search-baseline/scores.csv` | its per-question scores |

## What was scored

**Pipelines.** `api_only`, `reasoning_only` and `full` (the names used in `../PGxRoute`). The
pipelines were run end to end repeatedly. The runs' results differ little (a pipeline's mean F1.5
on a tier varies by 1.2 to 4.1 points between runs), so this folder holds one run as an example
(`run` = `r1`). Reasoning-only answered all 135 questions. API-only and Full answered the 90 hard
and intermediate questions; they have no record for the 45 common questions, where their score is
counted as 0. The pipelines' answers appear as their decomposed claims.

**Frontier models, paper runs.** GPT-5.4, GPT-5.6-sol, Gemini-3.8-flash and
Gemini-3.1-pro-preview, asked with `../Frontier-baselines/prompts/system_prompt_paper.txt`. Each
model has one answer per question (`run` = `main`; Gemini-3.8-flash has none for question 0) and
repeated answers to some questions (`repeat1`, `repeat2`, ...):

| Model | Questions with repeats | Repeated answers |
|---|---|---|
| `gpt-5.4` | 6 | 12 |
| `gpt-5.6-sol` | 13 | 19 |
| `gemini-3.8-flash` | 6 | 15 |
| `gemini-3.1-pro-preview` | 6 | 15 |

A model's score on a question is the mean over its answers to that question.

**Frontier models, reruns.** The same models and settings on the 90 hard and intermediate
questions, asked with `../Frontier-baselines/prompts/system_prompt_rerun.txt`, which lists the
CPIC guideline pages and the CPIC API address; the GPT models were limited to 10 web-search
calls per question. Scored on 2026-11-27. Seven answers are missing:

| Model | Missing questions | Reason |
|---|---|---|
| `gpt-5.4` | 7, 68, 163 | the request ran past the runner's 30-minute timeout and was not resent |
| `gemini-3.8-flash` | 66 | no usable reply after three resends |
| `gemini-3.1-pro-preview` | 66, 79, 84 | no usable reply after three resends |

**Rescoring after the GT audit.** The GT claims of 10 questions (1, 5, 6, 12, 25, 45, 55, 64, 66, 68)
were corrected after an audit (`../Question-bank/gt_corrections.jsonl`). For these questions, the
pipeline answers, each frontier model's `main` answer of the paper runs and its rerun answer were
scored again on 2026-11-28 through the whole verifier, once against the corrected claims
(`gt_set` = `corrected`) and once against the claims before the correction as a control
(`before_correction`): 107 answers, 214 records. An answer is decomposed and labelled anew in each
scoring, so a control record is not identical to the earlier record of the same answer.

## Verifier labels

One JSON record per scored answer:

| Field | Content |
|---|---|
| `answer_set` | `paper` or `rerun` |
| `system` | the pipeline or the model |
| `run` | `r1` for a pipeline; `main` or `repeat<k>` for a frontier model |
| `question_id`, `tier` | as in the question bank |
| `gt_set` | `corrected`: scored against the GT claims of the question bank, which include the audit's corrections; `before_correction`: scored against the claims before these corrections (the same claims for a question the audit did not change). The scores reported in the paper use the corrected claims, as described under [Scores](#scores) |
| `label_judge` | the labelling judge |
| `scored` | `paper` for the first scoring, otherwise the date of a later scoring |
| `n_answer_claims`, `n_gt_claims`, `n_extra` | the claim counts that enter the score |
| `P`, `R`, `F1.5` | the scores of this answer |
| `answer_claims` | one entry per answer claim: `claim`, `label` (`addressed`, `partially_addressed`, `extra` or `wrong`), `matching_gt` (indices into `gt_claims`, where the judge named any) and `credit` (the grading judge's credit, for `addressed` and `partially_addressed` claims) |
| `gt_claims` | one entry per GT claim: `claim`, `label` (`covered`, `partial` or `missing`) and `credit` (for `covered` and `partial` claims) |

`label` is the label after the labelling judge's consistency pass; where that pass changed a
label, `label_before_correction` gives the first one.

The scores follow `../Verifier`:

- P = sum of the answer claims' credits / (`n_answer_claims` − 0.9 · `n_extra`);
- R = sum of the GT claims' credits / `n_gt_claims`;
- F1.5 = 3.25 · P · R / (2.25 · P + R).

`n_extra` counts the `extra` labels before the consistency pass. An answer with no claims scores 0.

## Scores

A router's score on a question is the score of the pipeline it picked (`routing/decisions.csv`),
and 0 where it sent a common question to API-only or Full.

A frontier model's score on a question is the mean over its answers to that question.

The scores reported in the paper use the corrected GT claims. For the 10 questions whose
claims were corrected, the reported score is the score in `verifier-labels/pipelines` or
`verifier-labels/frontier-paper` plus the difference between the two scorings in
`verifier-labels/gt-correction-rescoring` (`corrected` minus the `before_correction` control). It
thus changes only by what the correction changes, and not by the variation between two scorings of
the same answer. For every other question, whose GT claims did not change, it is the score in the
first two folders as it stands.

## Routing decisions

`routing/decisions.csv` holds one row per evaluation question:

| Column | Content |
|---|---|
| `question_id`, `tier` | as in the question bank |
| `classifier_fold` | the question's fold (0 or 1) in the text classifiers' two-fold cross-validation, as in `../Question-bank/folds.txt`; its pick comes from the classifier trained on the other fold |
| `llm_router_fold` | the question's fold (A or B) in the trained LLM routers' two-fold cross-validation; its pick comes from the router trained on the other fold |
| `fg_untrained`, `fg_optimal`, `fg_token_efficient` | the pick of the facet-guided (FG) LLM router: untrained, and trained with cost weight 0.4 and 0.8 |
| `sf_untrained`, `sf_optimal`, `sf_token_efficient` | the pick of the self-faceted (SF) LLM router: untrained, and trained with cost weight 0.2 and 0.8 |
| `logistic_regression`, `xgboost` | the picks of the two text classifiers |
| `rule_baseline` | the pick of the rule-based router |

The untrained routers and the rule-based router are not trained, so no fold applies to them.

## Frontier answers

One JSON record per answer: `answer_set`, `system`, `run`, `question_id`, `tier`, `answer` (the
answer text), `n_search_calls`, `search_queries` and `finish_reason` (Gemini models), `tokens` and
`usage` (the API's usage record). `tokens` is input plus output tokens for a GPT model, and
prompt, candidate and thought tokens for a Gemini model.

## Same-model search baseline

`search-baseline/` holds one answer of Qwen3.8-27B with web search
(`../Frontier-baselines/run_qwen_search.py`) to each of the 135 evaluation questions. On the 90 hard
and intermediate questions the model had 12 tool calls per question; the 47 questions that used all
12 were run again with 30, and the second answer is the one kept.

The 45 common questions were run with `--optional-tools`, which lets the model answer without a tool
call when a question needs no CPIC material. The model called no tool on any of them, so their
`tool_calls` are empty and their `tokens` are those of a single turn.

In the first run, NCBI Bookshelf blocked a page on 11 questions (6, 8, 14, 19, 50, 66, 91, 95, 107,
119, 163). They were run again after the script was changed to read that book from NCBI's open-access
archive, and the new answers are kept (`rerun` = `true`). The other 79 questions had requested no
Bookshelf page, and their answers come from the script before that change.

`answers.jsonl` has one record per question: `answer_set`, `system`, `run`, `question_id`, `tier`,
`rerun`, `answer`, `finish_reason`, `call_limit` (12 or 30), `n_tool_calls`, `n_search_calls`,
`n_fetch_calls`, `tool_calls` and `tokens` (input plus output, added up over all turns). Each entry of
`tool_calls` gives the `tool`, its `arg` (the query or address), the `outcome`, and the `result_urls`
of a search or the `part` and `n_parts` of a fetched page. The text of the pages is not included.

`scores.csv` gives, per question, the claim counts, `P`, `R`, `F1.5` and `tokens`. The answers were
scored once (hard and intermediate on 2026-12-28, common on 2026-12-29) against the corrected GT
claims (`v2`), with the formulas above. The
claim-by-claim labels are not included.

## Licence

The files in this folder are under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, `LICENSE`). The answers of the frontier models and the search baseline may quote text from the web pages they
searched, which remains under its owners' terms.
