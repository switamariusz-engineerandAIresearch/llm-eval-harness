# llm-eval-harness

Local evaluation and monitoring harness for two prompt variants on one fixed task set.

Every case records a quality score, an exact-match flag, a lenient rubric flag, latency, token counts, and an estimated cost. Runs are stored as JSONL plus a summary CSV so a later run can be compared with a regression check.

No API key is required. The experiment below ran on this machine with `Qwen/Qwen2.5-0.5B-Instruct` through transformers. Sampling was off.

## Metrics

The production contract is a strict exact match. `quality_score` is 1.0 when the full output matches the gold string after casefolding and whitespace collapsing. It is 0.5 when that match fails but a lenient rubric still recovers the answer, and 0.0 otherwise. Punctuation is kept, so `Yes.` does not match `yes`.

The lenient rubric reads a JSON `answer` field when the output is JSON, otherwise the last `Final answer:` line, otherwise the full output. `exact_match` is the strict flag. `rubric_pass` is the lenient flag.

Estimated cost uses the fixed rate card `reference-mini-chat-2025-11` in `src/evalharness/pricing.py`:

| | USD per 1,000,000 tokens |
| --- | ---: |
| input | 0.15 |
| output | 0.60 |

Local inference is free. `cost_estimated_usd` applies the rate card to measured token counts and `cost_is_estimated` is always `true`.

## Prompt variants

Both variants see the same 14 questions in `src/evalharness/tasks.py`.

- `baseline` asks for the bare answer and nothing else.
- `improved` adds a role, step-by-step instructions, four few-shot examples, and a required `Final answer:` line. It tells the model never to reply with only the bare value.

## Run locally

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
PYTHONPATH=src python -m evalharness run --backend auto --output-dir results
```

`auto` loads `Qwen/Qwen2.5-0.5B-Instruct` with sampling off. If that model cannot be loaded, the same command falls back to a deterministic local policy. The policy reads the prompt and the question text and writes a real answer. It does not look up gold labels by case id. Force it with:

```bash
PYTHONPATH=src python -m evalharness run --backend policy --output-dir results
```

The policy counts tokens with the regex tokenizer in `src/evalharness/tokens.py`. The transformers backend counts tokens with the model tokenizer, including the chat template the tokenizer applies.

Outputs:

- `results/runs/<run_id>.jsonl` — one row per variant per case
- `results/summaries/<run_id>.csv` — one row per variant
- `results/history.csv` — summary rows appended across runs
- `results/runs/<run_id>.manifest.json` — model, price table, libraries, and hardware

## Optional hosted client

The API backend is off unless you select it. It is a chat-completions POST and it is not used by the default run or by the committed experiment.

```bash
export LLM_API_KEY=...          # or OPENAI_API_KEY
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=gpt-4o-mini
PYTHONPATH=src python -m evalharness run --backend api --output-dir results
```

## Regression check

```bash
PYTHONPATH=src python -m evalharness regress \
  --previous results/summaries/<previous>.csv \
  --current results/summaries/<current>.csv
```

The process exits with status 1 when, for any variant in the previous summary, mean quality drops by more than 0.05, mean latency rises by more than 25%, or estimated cost rises by more than 25%. A drop or rise equal to the threshold passes. A variant that disappears fails. A new variant does not.

## Tests

```bash
PYTHONPATH=src python -m pytest
```

## Experiment

Command, with `LLM_API_KEY` and `OPENAI_API_KEY` unset:

```bash
PYTHONPATH=src python -m evalharness run \
  --backend transformers \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --max-new-tokens 64 \
  --output-dir results
```

Run id `20261201T000340Z-transformers`, created `2026-12-01T00:03:40Z`. Case count: **14**. Decoding: `do_sample` false, `max_new_tokens` 64. Token counts come from the model tokenizer.

Hardware and libraries, from `results/runs/20261201T000340Z-transformers.manifest.json`:

- 4 CPUs, `Intel(R) Xeon(R) Processor`, `x86_64`
- `MemTotal` 16387328 KiB
- `Linux-6.12.113+-x86_64-with-glibc2.39`
- Python 3.12.3, torch 2.15.0+cpu, transformers 5.24.1

The table is copied from `results/summaries/20261201T000340Z-transformers.csv`. `cost_is_estimated` is `true` on both rows. Raw per-case outputs are in `results/runs/20261201T000340Z-transformers.jsonl`.

| variant | n | quality_mean | exact_match_rate | rubric_pass_rate | latency_mean_ms | latency_p50_ms | latency_p95_ms | prompt_tokens_sum | completion_tokens_sum | total_tokens_sum | cost_estimated_usd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 14 | 0.6428571429 | 0.6428571429 | 0.6428571429 | 152.484852 | 119.051273 | 331.717599 | 849 | 56 | 905 | 0.000160950000 |
| improved | 14 | 0.3214285714 | 0.0000000000 | 0.6428571429 | 1139.116386 | 1042.295484 | 1705.764216 | 3621 | 495 | 4116 | 0.000840150000 |

Mean tokens per case, from the same file: baseline prompt 60.642857 and completion 4.000000; improved prompt 258.642857 and completion 35.357143.

The improved prompt scored worse on the harness quality score (0.3214285714 versus 0.6428571429), on exact match (0.0000000000 versus 0.6428571429), on latency, and on estimated cost. The lenient rubric pass rate tied at 0.6428571429, which is 9 of 14 cases for each variant, and those were not the same 9 cases.

Two things show up in the raw rows.

The strict score charges for the format the improved prompt demands. That prompt forbids a bare answer, and this model followed it: every improved output has extra text, so exact match is 0. Where the rubric still recovered the gold string, quality is 0.5 instead of 1.0. That alone pulls the mean down. `arith-03` is a clean example. Baseline output was `40`. Improved output was:

```
Reasoning: To find the product of 8 and 5, we multiply them together. Eight multiplied by five equals forty.
Final answer: 40
```

The longer prompt also changed some answers. On `arith-01` (`What is 12 + 7?`, gold `19`) the baseline output was `19`. The improved output was wrong:

```
Reasoning: I add the two numbers together. Twelve plus seven equals thirteen.
Final answer: 13
```

On `extract-04` (`Color code: teal. Report the color code.`, gold `teal`) the baseline output was `teal`. The improved output invented a hex code:

```
Reasoning: The color code for teal is #007BFF (a hexadecimal representation).
Final answer: #007BFF
```

On `arith-02` (`What is 20 - 6?`, gold `14`) the baseline output was `14`. The improved output hit `max_new_tokens` 64 and stopped before a final answer:

```
Reasoning: To solve this problem, we need to subtract 6 from 20. We can do this by breaking it down into simpler steps:
- First, we find how many times 6 goes into 20. It goes in twice because \(20 = 6 \times 3\).
```

On `yn-02` (`Is 3 greater than 10? Answer yes or no.`, gold `no`) the longer prompt was the one that matched. The baseline output was `Yes.` The improved output was:

```
Reasoning: Three is less than ten. The correct word is no.
Final answer: no
```

Counted from the JSONL, the rubric flipped in both directions. The improved prompt recovered a gold answer the baseline missed on `arith-04`, `extract-01`, `yn-01`, and `yn-02`. The baseline had a gold answer the improved prompt lost on `arith-01`, `arith-02`, `extract-02`, and `extract-04`. On `yn-01` the baseline output was `Yes.`, and the scorer kept the period, so that row failed even though the word was right. The four baseline answers the improved prompt lost were full-string matches.
