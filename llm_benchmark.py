import requests
import time
import pandas as pd
import concurrent.futures
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/generate"
RESULT_FILE = "results.csv"

def run_inference(model, prompt):
    start_time = time.time()
    first_token_time = None

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": True
        },
        stream=True
    )

    full_text = []
    token_count = 0

    for line in response.iter_lines():
        if not line:
            continue

        if first_token_time is None:
            first_token_time = time.time()

        try:
            data = line.decode("utf-8")

            if '"response":"' in data:
                text = data.split('"response":"')[1].split('"')[0]
                full_text.append(text)
                token_count += 1
        except:
            pass

    end_time = time.time()

    ttft = first_token_time - start_time if first_token_time else None
    latency = end_time - start_time
    tps = token_count / latency if latency > 0 else 0

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "model": model,
        "prompt_length": len(prompt.split()),
        "ttft_sec": ttft,
        "latency_sec": latency,
        "tokens_generated": token_count,
        "tokens_per_sec": tps
    }

#Experiment 1: Model comparison
def model_experiment(models, prompts):
    results = []

    for model in models:
        for prompt in prompts:
            print(f"Running {model}")
            results.append(run_inference(model, prompt))

    return results

#Experiment 2: Prompt Scaling
def prompt_length_experiment(models):
    prompts = [
        "Explain transformers briefly.",
        "Explain transformers in detail." * 5,
        "Explain transformers with math, architecture, and attention." * 15
    ]

    results = []
    for model in models:
        for prompt in prompts:
            results.append(run_inference(model, prompt))

    return results

#Experiment 3: Concurrent requests
def concurrency_test(models, prompt):
    results = []

    def task(model):
        return run_inference(model, prompt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = [executor.submit(task, m) for m in models]

        for f in futures:
            results.append(f.result())

    return results

#Experiment 4: Burst/Batch Simulation
def burst_test(models, prompt, burst_size=5):
    results = []

    def task(model):
        return run_inference(model, prompt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=burst_size) as executor:
        futures = []

        for i in range(burst_size):
            model = models[i % len(models)]
            futures.append(executor.submit(task, model))

        for f in futures:
            results.append(f.result())

    return results

#models to compare
models = [
    "tinyllama",
    "phi3",
    "qwen2.5:3b",
    "llama3.1:8b"
]

if __name__ == "__main__":
    
    all_results = []

    print("Running model experiment...")
    prompts = [
        "Explain transformers briefly.",
        "Explain transformers in detail.",
        "Explain transformers with attention math."
    ]
    all_results += model_experiment(models, prompts)

    print("Running prompt scaling experiment...")
    all_results += prompt_length_experiment(models)

    print("Running concurrency test...")
    all_results += concurrency_test(models, "Explain transformers.")

    print("Running burst test...")
    all_results += burst_test(models, "Explain transformers.", burst_size=4)

    df = pd.DataFrame(all_results)

    df.to_csv(RESULT_FILE, index=False)

    print(f"Saved results to {RESULT_FILE}")
