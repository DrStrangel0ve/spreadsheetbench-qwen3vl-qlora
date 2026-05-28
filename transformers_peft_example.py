from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
import torch


BASE_MODEL = "unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit"
ADAPTER_MODEL = "DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA"

SYSTEM_PROMPT = (
    "You are a Python code generator for spreadsheet tasks. "
    "Return only executable Python using openpyxl. "
    "Load spreadsheet_path, write the requested workbook changes, and save output_path."
)


def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        device_map="auto",
        quantization_config=bnb_config,
    )
    model = PeftModel.from_pretrained(model, ADAPTER_MODEL)
    model.eval()
    return tokenizer, model


def generate_code(tokenizer, model, prompt, max_new_tokens=1536):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


if __name__ == "__main__":
    tokenizer, model = load_model()
    prompt = """Generate Python code for this spreadsheet task.

instruction:
Fill column E with Revenue when Description contains deposit and Expenses when it contains withdrawal.

spreadsheet_path:
/mnt/data/input.xlsx

answer_position:
E2:E20

output_path:
/mnt/data/output.xlsx
"""
    print(generate_code(tokenizer, model, prompt))
