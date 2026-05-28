# SpreadsheetBench Qwen3-VL QLoRA Runtime

Lightweight runtime package for the SpreadsheetBench QLoRA adapter:

`DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA`

The model weights live on Hugging Face. This repo intentionally contains only serving and inference helpers.

## Hugging Face model

https://huggingface.co/DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA

## GitHub repository

https://github.com/DrStrangel0ve/spreadsheetbench-qwen3vl-qlora

## vLLM serving

vLLM serves LoRA adapters with `--enable-lora` and `--lora-modules name=path_or_repo`.

```bash
bash serve_vllm.sh
```

The default command is:

```bash
vllm serve unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit \
  --enable-lora \
  --lora-modules spreadsheet=DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA \
  --max-model-len 4096
```

Depending on your vLLM version and GPU, you may need additional flags for the Unsloth 4-bit base model.

## Transformers + PEFT

For local adapter loading without vLLM:

```bash
python transformers_peft_example.py
```

## Benchmark note

The best SpreadsheetBench result uses the QLoRA adapter plus a tightened inference/runtime layer that enforces:

- code-only generation
- `openpyxl` workbook I/O
- exact `output_path` saving
- target range change checks
- deterministic templates for common spreadsheet failure cases

See `REPORT.md` for the full training and evaluation summary.
