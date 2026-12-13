# Customer Support LLM

Customer support chatbot using fine-tuned **Qwen2.5-1.5B-Instruct**, vLLM,
and Streamlit. The five notebooks cover preprocessing, base inference, LoRA,
QLoRA, and evaluation. They are unchanged. Deployment requires no retraining.

## Model selection

Existing measured results from `results/evaluation/model_comparison.csv`, on
100 held-out examples:

| Model | BLEU | ROUGE-L | BERTScore F1 | Mean latency (s) |
|---|---:|---:|---:|---:|
| Base | 6.1218 | 0.2252 | 0.8663 | 0.6861 |
| LoRA | **25.5424** | **0.4134** | **0.9123** | 1.0610 |
| QLoRA | 23.4464 | 0.3905 | 0.9079 | 1.4097 |

LoRA wins every saved quality metric, including ROUGE-1 and ROUGE-2. Selection
uses BERTScore F1, then ROUGE-L and BLEU to break ties. Both full runs report
10 completed epochs and 19,419 training examples. Full and test adapters were
found locally under `models/{lora,qlora,lora_test,qlora_test}/adapter`.
Only full runs participate in selection. Human evaluation ratings are blank;
these are automatic metrics, not proof of production quality.

The notebook evaluated QLoRA with a 4-bit base and LoRA with BF16. Deployment
uses the winning LoRA weights merged into the BF16 base. Export merges weights
without retraining and leaves the original adapter untouched. vLLM then loads
the complete model without interpreting the newer PEFT adapter configuration.

**Adapters and datasets are excluded from Git.** On another machine, copy
`models/lora/adapter/` (all files) and `results/lora/metrics.json` from your training
machine, or copy an already exported `models/merged/`. The comparison CSV is
included in this commit. If the winning adapter is missing, export stops with
a missing-file error; it never falls back to the base model or a test adapter.

## Docker Compose (recommended)

Use Linux or Windows with WSL2 and Docker Desktop GPU support. Install an NVIDIA
driver, NVIDIA Container Toolkit on Linux, Docker, and Compose **2.30+** for
`gpus` support. An NVIDIA GPU supporting BF16 with at least 8 GB VRAM is a
practical starting point; actual capacity depends on other GPU users. Allow
roughly 8 GB free CPU RAM for export and several GB of disk for model weights
and images. First export downloads the base model from Hugging Face.

From the repository root:

```bash
docker compose version
nvidia-smi
docker compose config
docker compose build jupyter streamlit
docker compose run --rm --no-deps jupyter python app/prepare_model.py --check
docker compose run --rm --no-deps jupyter python app/prepare_model.py
docker compose up -d vllm streamlit
docker compose logs -f vllm
```

Open **http://localhost:8501**. The API is at **http://localhost:8000/v1**, with
model name `customer-support`. Streamlit waits for the API health check.
The first load may take several minutes. Stop with `docker compose down`.
Export refuses to overwrite an existing `models/merged` directory. If already
exported successfully, skip that step. Move an interrupted export aside before
retrying; do not serve incomplete weights.

vLLM uses the official pinned `vllm/vllm-openai:v0.11.0` image, BF16, a
2,048-token context, and 80% GPU memory utilization. Models are mounted read-only.
The lightweight Streamlit image installs only UI dependencies. The separate
Jupyter image keeps the existing training/evaluation packages and its original
PyTorch 2.14.0 CUDA 13.0 installation.
Notebook dependencies remain broadly versioned as in the original project;
rerunning training was outside this task.

Jupyter remains available with token authentication:

```bash
docker compose --profile notebooks up -d jupyter
docker compose logs jupyter
```

Open the logged token URL using host port **8889**. The repository is mounted
at `/app`; open notebooks from `/app/notebooks`. Notebook 01 has a historical
`/workspace/requirements.txt` install cell: dependencies are already installed,
so skip that cell (or use `%pip install -r /app/requirements.txt`). Avoid
training alongside vLLM on the same small GPU.

## Local execution without Docker

Use **Python 3.11 on Linux/WSL2** for GPU inference. Keep export/Transformers,
vLLM, and the UI in separate environments to avoid PyTorch conflicts.
Commands below use a Linux shell:

```bash
python3.11 -m venv .venv-model
source .venv-model/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r app/model-requirements.txt
python app/prepare_model.py --check
python app/prepare_model.py
deactivate

python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
pip install vllm==0.11.0
vllm serve ./models/merged --served-model-name customer-support \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 2048 \
  --gpu-memory-utilization 0.80 --generation-config vllm --no-enable-prefix-caching
```

In another terminal:

```bash
python3.11 -m venv .venv-ui
source .venv-ui/bin/activate
pip install -r app/requirements.txt
streamlit run app/app.py
```

`VLLM_BASE_URL` defaults to `http://localhost:8000/v1`, `VLLM_MODEL` to
`customer-support`, and `VLLM_API_KEY` to `local`. Compose uses the internal
URL `http://vllm:8000/v1`. No OpenAI account or cloud API key is needed.

The chat displays the full session history and sends the latest three completed
turns plus the current question to the model. Replies stream up to 128 tokens.
Long inputs may still exceed the context limit; the UI asks the user to shorten
or clear the chat. Failed or interrupted exchanges are not saved and can be
resubmitted. The sidebar includes a clear conversation button.

API smoke test:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"customer-support","messages":[{"role":"user","content":"How can I cancel my order?"}],"temperature":0,"max_tokens":128,"stream":true}'
```

## Vast.ai

Choose a Linux NVIDIA instance with BF16 support and sufficient RAM, disk, and
VRAM. Use an instance supporting Docker and NVIDIA Container Toolkit for Compose.
Some rented containers do not permit nested Docker; in that case use the local
execution environments above inside the instance.

Clone this repository, copy the ignored adapter and metrics (or merged model),
then use the same export and launch commands. Forward ports using the SSH host
and port provided by the instance:

```bash
ssh -p SSH_PORT -L 8501:127.0.0.1:8501 -L 8000:127.0.0.1:8000 root@SSH_HOST
```

Keep the tunnel open and visit `http://localhost:8501` on your computer.
Without Docker, launch Streamlit with `--server.address 127.0.0.1`.
Compose binds published ports to loopback: access the unauthenticated model API
and chat through SSH rather than exposing them publicly.

## KV Cache, PagedAttention, and Continuous Batching

**KV Cache:** the model saves attention keys and values for earlier tokens.
It reuses them when generating the next token instead of calculating them again.
Longer conversations use more cache memory.

**PagedAttention:** vLLM stores the KV cache in small blocks, like pages in
computer memory. A request can use blocks from different places in GPU memory.
This reduces wasted space and lets more requests fit in memory.

**Continuous Batching:** vLLM updates its active batch after generation steps.
When a reply finishes, another waiting request can join without waiting for all
the original replies to finish. This helps throughput with several users;
a single-user benchmark does not measure that benefit.

References: [PagedAttention paper](https://arxiv.org/abs/2309.06180),
[vLLM Docker guide](https://docs.vllm.ai/en/v0.11.0/deployment/docker.html), and
[OpenAI-compatible server](https://docs.vllm.ai/en/v0.11.0/serving/openai_compatible_server.html).

## Benchmark against Transformers

**No vLLM benchmark numbers were generated in this environment.** Notebook
latencies above compare model variants using Transformers; they are not a vLLM
comparison and do not contain TTFT or inference throughput.

`app/benchmark.py` measures both backends with the **same exported BF16 model**,
system prompt, first 20 evaluation questions, greedy decoding, and 128-token
limit. One warmup request is excluded. Run backends sequentially on the same
otherwise idle GPU; do not leave vLLM resident during the Transformers test.
After export:

```bash
docker compose stop streamlit vllm
docker compose run --rm --no-deps jupyter python app/benchmark.py transformers
docker compose up -d vllm
# Wait until curl http://localhost:8000/health succeeds.
docker compose run --rm --no-deps -e VLLM_BASE_URL=http://vllm:8000/v1 \
  jupyter python app/benchmark.py vllm
```

Without Docker, run `python app/benchmark.py transformers` in `.venv-model`;
after it exits, launch vLLM and run `python app/benchmark.py vllm` in `.venv-ui`.
The prompt CSV defaults to `results/evaluation/lora_predictions.csv`; copy it
from training or provide `--prompts questions.csv` with an `instruction` column.

Measurements go to `results/benchmark/{transformers,vllm}.json` with per-request
values, settings, model selection, GPU, driver, and client package versions.
Save `docker compose images` and vLLM startup logs for server version/config.
Options include `--samples`, `--max-tokens`, `--gpu` (physical monitoring index),
and `--output`.

| Measurement | Meaning |
|---|---|
| Mean latency | Request/tokenization start through completed response |
| Mean TTFT | First generated token (Transformers) or nonempty streamed text chunk (HTTP) |
| Output tokens/s | Total generated tokens divided by measured wall time |
| Requests/s | Completed requests divided by measured wall time |
| Peak GPU memory | Highest whole-device memory sampled with `nvidia-smi` |

HTTP TTFT includes network/serialization overhead; Transformers includes
tokenization. HTTP chunks can contain several tokens, so their TTFT is a client
observation. Memory sampling is about every 100 ms, can miss short peaks,
includes other processes and vLLM's preallocated KV pool, and is not a comparison
of PyTorch tensor allocations. Run the benchmark on the server host for meaningful
GPU readings. `--gpu` selects only the monitor; use `CUDA_VISIBLE_DEVICES` for
Transformers device selection and configure vLLM to use the same physical GPU.

This comparison uses concurrency 1. For a separate continuous batching load
test, use `vllm bench serve` and report concurrency/request rate separately.
Prefix caching is disabled in the supplied commands to reduce repeated prompt
reuse. Token counts can vary slightly between inference implementations.

## Tests and environment limits

```bash
pip install -r app/requirements.txt
python -m unittest discover -s tests -v
python -m compileall -q app tests
python app/prepare_model.py --check
docker compose config
```

Tests exercise selection/missing artifacts and Streamlit against a local mock
OpenAI-compatible streaming endpoint. Mock replies are fixtures only, never
model evaluation or benchmark results.

Development used native Windows, an RTX 2000 Ada (8 GB), Python 3.14, CPU-only
PyTorch, and no Docker on PATH or installed Transformers/PEFT/vLLM. Container
builds, model export, and actual GPU inference benchmarks still require
validation in Linux/WSL2/Vast.ai as described above.

Validation on 2026-12-14: all 8 unit/UI tests passed with Streamlit 1.68.0 and
OpenAI SDK 2.54.0. Compilation, `pip check`, model selection, and Compose YAML
service assertions passed. Docker Compose itself was unavailable, so YAML
parsing does not establish that images build or containers start successfully.
