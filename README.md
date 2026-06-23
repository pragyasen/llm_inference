# LLM Inference Benchmark & Observability Dashboard

A small toolkit for benchmarking local LLMs and visualizing the results in an interactive [Streamlit](https://streamlit.io/) dashboard.

It measures key inference metrics: **time to first token (TTFT)**, **end-to-end latency**, **tokens generated**, **tokens per second**

## Components

| File | Purpose |
|------|---------|
| `llm_benchmark.py` | Runs the benchmark suite against Ollama and writes `results.csv`. |
| `dashboard.py` | Streamlit + Plotly dashboard that visualizes `results.csv`. |
| `results.csv` | Generated output containing one row per inference run. |

### Models Compared
The benchmark compares the following models by default:
```bash
ollama pull tinyllama
ollama pull phi3
ollama pull qwen2.5:3b
ollama pull llama3.1:8b
```

To benchmark a different set, feel free to edit the `models` list in `llm_benchmark.py`.

## Steps

### 1. Run the benchmark

Make sure Ollama is running, then:

```bash
python llm_benchmark.py
```

This runs four experiments and saves all results to `results.csv`:

1. **Model comparison**: each model against a fixed set of prompts.
2. **Prompt scaling**: increasingly long prompts to observe how length affects latency.
3. **Concurrency test**: all models queried in parallel.
4. **Burst/batch simulation**: a burst of concurrent requests cycling through the models.

### 2. Launch the dashboard

```bash
python -m streamlit run dashboard.py
```

Then open the URL it prints (default: **http://localhost:8501**).

> Note: launch with `python -m streamlit run dashboard.py`, **not** `python dashboard.py`.

The dashboard lets you:

- Filter by model.
- Choose which metric to plot (`ttft_sec`, `latency_sec`, `tokens_per_sec`).
- View a box plot of the metric by model.
- View a scatter plot of latency vs. prompt length.
- Inspect the raw data table.

## Findings from the results

Observations from a sample run across the four models (`tinyllama`, `phi3`, `qwen2.5:3b`, `llama3.1:8b`):

### Throughput and latency scale with model size

- **`tinyllama` is the throughput leader** with roughly 3–5x faster tokens/sec than `llama3.1:8b` and the lowest end-to-end latency. It is the best choice when speed/cost matters more than answer quality.
- **`llama3.1:8b` is the slowest** on both latency and throughput, as expected for the largest model. Reserve it for tasks where quality justifies the cost.
- **`qwen2.5:3b` and `phi3` sit in the middle**, with `qwen2.5:3b` edging out `phi3` on throughput despite a smaller footprint.
<br>
Thus, we can see that there is a clear trade-off between model size and speed. Smaller models are dramatically faster, larger models are slower but generally more capable.

### Time-to-first-token (TTFT) is dominated by cold starts and contention

Median TTFT for every model is low (~2–5 s), but the box plots show large outliers (~70–105 s). These spikes line up with the **concurrency and burst experiments**, where multiple models are requested at once and Ollama must load/swap models into memory simultaneously. Takeaways:

- Steady-state TTFT is fast once a model is warm.
- Running several distinct models concurrently on one machine causes heavy memory contention and large first-token delays. For low-latency serving, keep a model warm and avoid loading multiple large models at the same time.

### Latency vs. prompt length

Within a single model, longer prompts increase latency, but **model size dominates prompt length** in this dataset. The longest prompts on `tinyllama` still finish faster than short prompts on `llama3.1:8b`. Choosing the right-sized model has more impact on latency than trimming prompt length.

### Practical guidance

- **Latency/throughput-sensitive workloads:** prefer `tinyllama` or `qwen2.5:3b`.
- **Quality-sensitive workloads:** use `llama3.1:8b`, accepting higher latency.
- **Mixed serving:** avoid concurrently loading multiple large models on a single host to keep TTFT predictable.
