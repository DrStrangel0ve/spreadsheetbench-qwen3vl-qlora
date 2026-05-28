# Publishing

The Hugging Face adapter repo is:

`DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA`

To publish this lightweight runtime package to GitHub:

```bash
cd release/github
git init
git add .
git commit -m "Add SpreadsheetBench QLoRA runtime"
git branch -M main
git remote add origin https://github.com/DrStrangel0ve/spreadsheetbench-qwen3vl-qlora.git
git push -u origin main
```

This repository was prepared as a lightweight companion for the Hugging Face adapter.
