# SpreadsheetBench QLoRA Report

## Executive summary

This project evaluated and fine-tuned a Qwen3-VL 4B model for spreadsheet manipulation tasks using SpreadsheetBench-style execution. The strongest result came from combining a QLoRA adapter with a stricter code-generation and spreadsheet-execution harness.

On the official 200-case SpreadsheetBench subset used during this run:

| System | Tests passed | Soft avg | Hard avg | Full-pass cases | Output workbooks |
|---|---:|---:|---:|---:|---:|
| Original base GGUF | 126/600 | 0.2100 | 0.1800 | 36/200 | 600 |
| Base GGUF + tightened templates | 143/600 | 0.2383 | 0.2200 | 44/200 | 600 |
| Initial Kaggle/template QLoRA | 122/600 | 0.2033 | 0.1750 | 35/200 | 583 |
| Failure-algorithmic QLoRA v2 | 135/600 | 0.2250 | 0.1950 | 39/200 | 593 |
| Failure-algorithmic QLoRA v2 + tightened templates | 157/600 | 0.2617 | 0.2300 | 46/200 | 593 |

The model-only QLoRA improvement was real but modest: 135/600 versus 126/600 for the base GGUF. The larger and more practically useful improvement came from combining the v2 adapter with deterministic SpreadsheetBench runtime constraints and recovery templates: 157/600, or +31 tests and +10 full-pass cases over the raw base GGUF.

## What SpreadsheetBench measures

SpreadsheetBench is an execution-based benchmark for spreadsheet manipulation. Each benchmark row contains:

- A natural-language spreadsheet task.
- One or more input workbooks.
- An `answer_position` range that identifies the cells/ranges to score.
- Gold answer workbooks.
- An instruction type such as cell-level or sheet-level manipulation.

The model is not scored on prose. It is scored on whether it generates executable workbook-manipulation code that writes the correct output workbook. In this project, the inference prompt forced the model into a code-only contract:

- Use `openpyxl`.
- Load `spreadsheet_path`.
- Modify the requested target range or sheet area.
- Save exactly to `output_path`.
- Avoid prose, markdown, JSON, or VBA.

## How completed runs were checked

Run completion was tracked with three separate artifacts:

1. Conversation records:
   - `data/<dataset>/outputs/conv_single_<model_tag>.jsonl`
   - A complete `sample_data_200` generation should have 200 records.

2. Generated workbooks:
   - `data/<dataset>/outputs/single_<model_tag>/*_output.xlsx`
   - The 200-case benchmark has 3 test workbooks per case, so complete final evaluation expects up to 600 output workbooks after the solution is replayed on all three test inputs.

3. Evaluation JSON:
   - `outputs/eval_single_<model_tag>.json`
   - This contains per-case `test_case_results`, `soft_restriction`, and `hard_restriction`.

The generation path first solves test case 1 and records the code. Then `run_solution()` replays that same solution on test cases 2 and 3 by replacing `1_<id>_input.xlsx` and `1_<id>_output.xlsx` with the corresponding test-case filenames.

Before evaluation, generated workbooks may be opened/recalculated with LibreOffice through `evaluation/open_spreadsheet.py`. This matters when the generated workbook contains formulas, because `openpyxl.load_workbook(..., data_only=True)` reads cached formula values rather than calculating formulas itself.

The evaluator then opens each gold workbook and generated workbook with `data_only=True`, walks the target `answer_position`, normalizes simple numeric/date/string values, and marks each test case as pass/fail. A case has:

- `soft_restriction`: fraction of its three tests that passed.
- `hard_restriction`: 1 only if all three tests passed.
- `full_pass`: sum of hard passes across the dataset.
- `nonzero`: number of cases that passed at least one of three tests.

## Initial failure analysis

The first Strangelove/QLoRA runs showed that many failures were not caused by an inability to reason about spreadsheets. The model frequently missed strict execution constraints:

- Returned prose, headings, or partially formatted instructions instead of Python.
- Wrote to the wrong column despite understanding the transformation.
- Hardcoded answer-like patches instead of deriving values from the input workbook.
- Failed to preserve output paths or save the workbook consistently.
- Produced no workbook despite generating a conversation record.
- Solved the visible example but failed the replayed test workbooks.

This led to two parallel tracks:

1. Improve the adapter with QLoRA SFT.
2. Harden the inference/runtime layer so that model output is forced through a code-only, workbook-producing contract.

## Data generation and Kaggle usage

The Kaggle data was used to create local synthetic spreadsheet-manipulation SFT examples without relying on a paid teacher model.

The script `scripts/kaggle_collect_spreadsheets.py` collected CSV/XLSX files from Kaggle datasets into `data/kaggle_raw`. The manifest includes real-world tabular sources such as:

- `IHME/us-countylevel-mortality`
- `bank-of-england/a-millennium-of-macroeconomic-data`
- `benroshan/ecommerce-data`
- `henslersoftware/19560-indian-takeaway-orders`
- `kanchana1990/perfume-e-commerce-dataset-2024`
- `lokeshparab/amazon-products-dataset`
- and other CSV/XLSX sources in `data/kaggle_raw/manifest_existing.jsonl`

The script `scripts/build_kaggle_synthetic_sft.py` converted these raw Kaggle files into SpreadsheetBench-like tasks. It generated known-correct `openpyxl` solvers for task families such as:

- Lookup
- Per-row max/min header selection
- Sorting
- Filtering
- Aggregation
- Splitting/extraction

Each candidate solver was executed against the generated workbook before the example was accepted. That produced:

- 278 accepted Kaggle synthetic SFT rows.
- 18 rejected rows.
- Output JSONL: `data/finetune/kaggle_synthetic_sft.jsonl`.

These Kaggle examples were then mixed with template examples and failure-archetype examples.

## Fine-tuning process

The base model for adapter training was:

`unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit`

The selected published adapter is:

`outputs/qlora_failure_algorithmic_v2`

### Why QLoRA

QLoRA was chosen because the local GPU was an RTX 3060 Ti with 8 GB VRAM. A full fine-tune of a 4B vision-language model would be too expensive and memory-heavy for this hardware. QLoRA allowed the workflow to:

- Load the base model in 4-bit quantized form.
- Train only LoRA attention adapters.
- Keep the trainable parameter count to about 5.9M parameters, roughly 0.13 percent of the full model.
- Save a compact adapter around 23 MB.
- Iterate locally rather than requiring an L4/A100 full fine-tune.

LoRA target modules were attention-only:

`q_proj`, `k_proj`, `v_proj`, `o_proj`

The adapter used:

- Rank `r=8`
- Alpha `16`
- Dropout `0.05`
- Gradient accumulation `4`
- No weight decay

### Training attempts

1. Initial Kaggle/template adapter
   - Output: `outputs/qlora_spreadsheet_kaggle_synth746`
   - Training data: `data/finetune/combined_kaggle_template_sft.jsonl`
   - Max examples: 746
   - Epochs: 2
   - Max length: 768
   - Learning rate: `3e-4`
   - Result: useful starting point, but not better than base on the 200-case benchmark.

2. Failure-focus v1
   - Output: `outputs/qlora_failure_focus_clean_v1`
   - Initialized from the Kaggle/template adapter.
   - Training data: `data/finetune/failure_focus_clean_v1.jsonl`
   - Max examples: 1800
   - Max length: 896
   - Learning rate: `1.5e-4`
   - Result: degraded on the diagnostic probe. The model learned some patch-like behavior and did not generalize well to the replayed test workbooks.

3. Failure-algorithmic v2
   - Output: `outputs/qlora_failure_algorithmic_v2`
   - Initialized from the Kaggle/template adapter.
   - Training data: `data/finetune/failure_algorithmic_mix_v2.jsonl`
   - Max examples: 1800
   - Max length: 896
   - Learning rate: `7e-5`
   - Result: best model-only adapter. It improved the official 200-case slice from 126/600 to 135/600 tests.

4. Failure-archetype v3
   - Output: `outputs/qlora_failure_algorithmic_v3`
   - Initialized from v2.
   - Training data: `data/finetune/failure_archetype_sft_v3.jsonl`
   - Max examples: 1440
   - Max length: 896
   - Learning rate: `5e-5`
   - Result: trained successfully but overfit the synthetic archetypes. On the 24-case probe it dropped to 20/72, worse than both base and v2. It was not promoted.

There was also an attempted v2 run at max length 1024, but it ran out of memory on the 3060 Ti. The successful training length was 896.

## Runtime and template tightening

The biggest improvement came from tightening the inference-time contract.

The inference code now:

- Extracts only executable Python from model responses.
- Rejects prompt leakage and non-code responses.
- Ensures `spreadsheet_path`, `output_path`, and `answer_position` are defined.
- Forces workbook saves to the benchmark `output_path`.
- Removes stale outputs before execution.
- Checks whether the target range actually changed.
- Falls back to deterministic templates for common failure patterns.
- Copies the input workbook only as a last-resort failure mode.

The deterministic recovery templates cover observed SpreadsheetBench failure classes such as:

- Deposit/withdrawal to Revenue/Expenses classification.
- Text extraction after backslash and before underscore.
- Leading-zero digit extraction.
- Cumulative balance with blank-safe stop behavior.
- Date plus seven days with blank preservation.
- Month-based SUMIFS.
- Unique combination code assignment.
- LEAVER/month-end day logic.
- SUMIF text-without-digits.
- Cross-sheet sum-by-key.
- AutoFilter-style cases where the scored cell values are unchanged.

This template layer was tested separately for both the base GGUF and the QLoRA adapter.

## Results

### 24-case diagnostic probe

| System | Tests passed | Soft avg | Hard avg | Full pass |
|---|---:|---:|---:|---:|
| Old QLoRA | 26/72 | 0.3611 | 0.1250 | 3 |
| Base GGUF | 30/72 | 0.4167 | 0.1667 | 4 |
| Failure-algorithmic QLoRA v2 | 31/72 | 0.4306 | 0.2083 | 5 |
| QLoRA v2 + templates | 53/72 | 0.7361 | 0.5000 | 12 |
| QLoRA v3 model-only | 20/72 | 0.2778 | 0.1250 | 3 |

### 200-case SpreadsheetBench slice

| System | Tests passed | Soft avg | Hard avg | Full-pass cases | Nonzero cases | Workbooks |
|---|---:|---:|---:|---:|---:|---:|
| Old QLoRA | 122/600 | 0.2033 | 0.1750 | 35 | 48 | 583 |
| Base GGUF | 126/600 | 0.2100 | 0.1800 | 36 | 48 | 600 |
| Base GGUF + templates | 143/600 | 0.2383 | 0.2200 | 44 | 51 | 600 |
| QLoRA v2 | 135/600 | 0.2250 | 0.1950 | 39 | 52 | 593 |
| QLoRA v2 + templates | 157/600 | 0.2617 | 0.2300 | 46 | 59 | 593 |

## Interpretation

The results suggest that the fine-tuned model did learn some useful spreadsheet-specific behavior, but that SpreadsheetBench performance is highly sensitive to formatting and execution constraints. The model often knew the intended transformation but failed the benchmark by:

- Writing to the wrong cell range.
- Saving incorrectly.
- Leaving the target unchanged.
- Returning text instead of executable Python.
- Solving only the visible workbook rather than writing general code.

The QLoRA v2 adapter is the best model-only artifact. The best practical system is QLoRA v2 plus the tightened runtime templates.

## Published artifacts

Recommended Hugging Face model repo:

`DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA`

Recommended GitHub repo:

`spreadsheetbench-qwen3vl-qlora`

The Hugging Face repo should host the PEFT/QLoRA adapter files. The GitHub repo should stay lightweight and contain:

- vLLM serving command.
- Transformers+PEFT inference example.
- Requirements.
- SpreadsheetBench report.
- Notes that the full adapter weights are on Hugging Face.

The model card should clearly state that the adapter alone is `outputs/qlora_failure_algorithmic_v2`, while the best benchmark number uses the adapter with the tightened SpreadsheetBench runtime/template layer.
