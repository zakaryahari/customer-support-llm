"""Measure the same merged model with Transformers or the vLLM HTTP API."""
import argparse
import csv
import json
import os
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT = "You are a helpful customer support assistant."


def gpu_memory(index):
    output = subprocess.check_output([
        "nvidia-smi", f"--id={index}", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, stderr=subprocess.PIPE)
    return float(output.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["transformers", "vllm"])
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/merged")
    parser.add_argument("--prompts", type=Path, default=ROOT / "results/evaluation/lora_predictions.csv")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi GPU index")
    parser.add_argument("--base-url", default=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.max_tokens < 1:
        parser.error("samples and max-tokens must be positive")
    with args.prompts.open(encoding="utf-8") as file:
        questions = [row["instruction"] for row in csv.DictReader(file)][:args.samples]
    if len(questions) != args.samples:
        parser.error("Not enough prompts in the CSV")
    gpu_memory(args.gpu)  # Fail before a long run if memory monitoring is unavailable.
    if not (args.model_path / "selection.json").exists():
        parser.error("Export the selected adapter first using app/prepare_model.py")

    if args.backend == "transformers":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.generation.streamers import BaseStreamer

        if not torch.cuda.is_available():
            parser.error("CUDA is required for the Transformers comparison")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda").eval()

        class TokenTimer(BaseStreamer):
            """Observe tokens directly; text streamers can wait for whole words."""
            def __init__(self):
                self.prompt = True
                self.first = None

            def put(self, tokens):
                if self.prompt:
                    self.prompt = False
                elif self.first is None:
                    self.first = time.perf_counter()

            def end(self):
                pass

        def generate(question):
            torch.cuda.synchronize()
            start = time.perf_counter()
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": question}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            timer = TokenTimer()
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=args.max_tokens, do_sample=False,
                    use_cache=True, streamer=timer, pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            end = time.perf_counter()
            return end - start, timer.first - start, output.shape[1] - inputs.input_ids.shape[1]

        packages = {name: version(name) for name in ("torch", "transformers")}
    else:
        from openai import OpenAI

        client = OpenAI(base_url=args.base_url, api_key=os.getenv("VLLM_API_KEY", "local"),
                        timeout=180, max_retries=0)

        def generate(question):
            start = time.perf_counter()
            first = None
            tokens = None
            with client.chat.completions.create(
                model="customer-support",
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": question}],
                temperature=0, max_tokens=args.max_tokens, stream=True,
                stream_options={"include_usage": True},
            ) as stream:
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content and first is None:
                        first = time.perf_counter()
                    if chunk.usage:
                        tokens = chunk.usage.completion_tokens
            if first is None or tokens is None:
                raise RuntimeError("Server returned no text or no token usage; cannot benchmark")
            return time.perf_counter() - start, first - start, tokens

        packages = {"openai": version("openai"), "vllm_server": "Record server version separately"}

    print("Warming up (excluded from results)...")
    generate(questions[0])
    memory = [gpu_memory(args.gpu)]
    errors = []
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.1):
            try:
                memory.append(gpu_memory(args.gpu))
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                errors.append(str(error))
                return

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    rows = []
    start = time.perf_counter()
    try:
        for index, question in enumerate(questions):
            latency, ttft, tokens = generate(question)
            rows.append({"sample_id": index, "instruction": question,
                         "latency_seconds": latency, "ttft_seconds": ttft,
                         "output_tokens": tokens})
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        thread.join()
    memory.append(gpu_memory(args.gpu))
    if errors:
        raise RuntimeError(f"GPU monitoring failed: {errors}")
    result = {
        "backend": args.backend, "utc_time": datetime.now(timezone.utc).isoformat(),
        "selection": json.loads((args.model_path / "selection.json").read_text(encoding="utf-8")),
        "packages": packages, "samples": len(rows), "concurrency": 1,
        "max_new_tokens": args.max_tokens, "temperature": 0, "warmup_requests": 1,
        "gpu": subprocess.check_output(["nvidia-smi", f"--id={args.gpu}",
                "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
        "mean_latency_seconds": statistics.mean(row["latency_seconds"] for row in rows),
        "mean_ttft_seconds": statistics.mean(row["ttft_seconds"] for row in rows),
        "output_tokens_per_second": sum(row["output_tokens"] for row in rows) / elapsed,
        "requests_per_second": len(rows) / elapsed,
        "wall_seconds": elapsed, "peak_device_memory_mib": max(memory),
        "memory_scope": "Whole GPU, sampled every ~100ms; includes server KV allocation and other processes",
        "requests": rows,
    }
    destination = args.output or ROOT / "results/benchmark" / f"{args.backend}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "requests"}, indent=2))
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
