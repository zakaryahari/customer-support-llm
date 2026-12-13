"""Inspect saved results and export the best full adapter. Never trains a model."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def select_adapter(root=ROOT):
    """Rank full runs by BERTScore, then ROUGE-L and BLEU (higher is better)."""
    comparison = root / "results/evaluation/model_comparison.csv"
    with comparison.open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["model"] in ("lora", "qlora")]
    if not rows:
        raise ValueError(f"No evaluated full adapters in {comparison}")
    rows.sort(key=lambda row: tuple(float(row[key]) for key in
              ("bertscore_f1", "rougeL", "bleu")), reverse=True)
    # Fail if the evaluated winner is missing; do not silently serve another model.
    winner = rows[0]
    name = winner["model"]
    adapter = root / "models" / name / "adapter"
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing trained adapter weights: {adapter}")
    if config["base_model_name_or_path"] != BASE_MODEL:
        raise ValueError(f"Unexpected base model in {adapter}")
    metrics = json.loads((root / "results" / name / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("test_mode") or metrics.get("completed_epoch", 0) < 10:
        raise ValueError(f"{name} is not a completed full training run")
    return adapter, winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Inspect only; no downloads or export")
    parser.add_argument("--output", type=Path, default=ROOT / "models/merged")
    args = parser.parse_args()
    adapter, winner = select_adapter()
    print(f"Selected {adapter}: {json.dumps(winner, indent=2)}")
    if args.check:
        return
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}. Choose a new --output directory.")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # CPU export also works without a GPU; allow about 8 GB of free RAM.
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload(safe_merge=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter))
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    (args.output / "selection.json").write_text(json.dumps({
        "base_model": BASE_MODEL, "adapter": str(adapter), "evaluation": winner,
    }, indent=2), encoding="utf-8")
    print(f"Merged model saved to {args.output}")


if __name__ == "__main__":
    main()
