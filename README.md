# BlobPager

**Our hybrid inference engine produced the same 65 tokens as the reference. It still failed our numerical test.**

We built BlobPager to run a mixture-of-experts model on a single consumer GPU. The routed experts of Qwen3-30B-A3B at Q4_K_M occupy **16.35 GiB**. Our RTX 4080 SUPER had **15,942 MiB** available. Even before allocating space for the rest of the model, we were over budget.

Could we keep the busiest experts on the GPU and compute the rest on the CPU? And how would we know whether the split changed the answer?

[Working paper](blobpager/article/paper.md) · [Lab notebook](blobpager/article/lab-log.md) · [Validation data](blobpager/logs/e7b-validation-digest.json) · [Executor source](llama.cpp/src/llama-blobpager.cpp) · [Placement chart](https://jimpopoola-website.vercel.app/lab/layer-placement)

**Research status** · E0–E7b measured. E8, the clean performance comparison, remains open.

## Check the numerical result without a GPU

Run this from the repository root with Python 3. It reads the published comparison data and applies the error threshold we set before the run.

```bash
python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("blobpager/logs/e7b-validation-digest.json").read_text())
limit = data["threshold_preregistered_abs"]
print(f"Maximum allowed absolute logit difference: {limit}")
for run in data["comparisons"]:
    n = run["steps_compared"]
    matches = n - run["sampled_token_mismatches"]
    error = run["max_abs_logit_diff"]
    print(run["pair"], f"{matches}/{n} tokens", f"max error {error:.6f}",
          "PASS" if error <= limit else "FAIL")
PY
```

A logit is a score the model assigns to a possible next token. Two runs can pick the same winner while assigning different scores to the candidates.

| Selected comparison | Matching tokens | Largest absolute logit difference | Limit of 0.05 |
| --- | ---: | ---: | --- |
| Hybrid, 96 experts per layer on GPU | 65/65 | 4.866536 | Fail |
| Hybrid, all experts on CPU | 17/17 | 0.000000 | Pass |
| Stock llama.cpp, 20 vs. 48 CPU expert layers | 17/17 | 1.943982 | Fail |

The second row checks the executor with every expert request going to the CPU. The third removes BlobPager entirely. Changing placement in stock llama.cpp also shifted logits while preserving the sampled tokens.

That control shows the discrepancy can occur without our code. It leaves open how much of the hybrid error comes from our implementation. The runs cover different sequence lengths, so subtracting their maxima would be misleading. [Read the interpretation and next test](https://jimpopoola-website.vercel.app/lab/blobpager).

## The executor in one layer

The router selects eight experts for a token. Our executor splits that list between two devices.

1. A lookup maps each selected expert to a GPU slot or a zero-valued dummy slot.
2. The GPU computes contributions for resident experts. The dummy contributes zero for each miss.
3. The CPU computes the missing experts using weights already in host memory. The graph adds those contributions to the GPU result.

The design accounts for each selected expert once. That property concerns which work gets done. The numerical test above checks whether different devices produce the same scores.

**Follow the code** · [Pool setup](llama.cpp/src/llama-model.cpp) → [graph construction](llama.cpp/src/llama-graph.cpp) → [callback integration](llama.cpp/src/llama-context.cpp) → [hybrid implementation](llama.cpp/src/llama-blobpager.cpp)

## How much does predicting the next expert help?

We recorded 1,287,189 routing records across 480 synthetic training requests, then tested a fixed expert selection on 60 held-out requests. At 96 slots for 128 experts per layer, the fixed set served **77.9%** of held-out expert requests.

That sounds impressive beside a least-recently-used simulation at 25.1%. There’s a more informative comparison. At the same capacity, even perfectly uniform demand would give any fixed set an expected 75% hit rate. The observed advantage over that reference was **2.9 percentage points**.

| Measurement | Result |
| --- | --- |
| E2 · Weight layout | Three contiguous byte ranges per expert in the pilot GGUF |
| E3 · Second model, GLM REAP | 52.1% for fixed selection and 8.3% for least recently used at 24 of 48 slots |
| E4 · Staging 4,512 blobs | 11.99 GiB loaded in 1.61 seconds |
| E5 · Live GPU hit rate | 77.68% during prompt processing and 82.76% during generation |
| E5 · CPU work remaining | An average of 1.38 missed experts out of eight per layer during generation |

The synthetic requests came from one scenario library and 85% shared a system prefix. [Explore all six cache sizes](https://jimpopoola-website.vercel.app/lab/expert-routing).

## How fast was the reference implementation?

We varied how many layers kept their experts on the CPU in **stock llama.cpp**. Prompt processing improved steadily as we moved layers to the GPU. Generation slowed in the middle of the sweep before reaching its peak at 12 CPU layers.

| CPU expert layers | Prompt, 512 tokens (tok/s) | Generation, 128 tokens (tok/s) |
| ---: | ---: | ---: |
| 48 | 615.22 | 25.23 |
| 44 | 671.26 | 28.87 |
| 40 | 729.20 | 24.97 |
| 36 | 781.67 | **15.73** |
| 32 | 869.09 | 17.30 |
| 28 | 966.22 | 19.81 |
| 24 | 1,064.91 | 21.71 |
| 20 | 1,191.13 | 27.14 |
| 16 | 1,410.29 | 35.67 |
| 12 | 1,672.44 | **50.31** |
| 8 | Out of memory during context creation | No run |

[Raw E6 log](blobpager/logs/ncmoe-sweep.log) · Two repetitions per configuration, 20 CPU threads, base commit `e613ef2`.

### Where the hybrid prototype stands

In E7b, the baseline took 121.4 seconds and the hybrid took 74.8 seconds with the same observation callbacks enabled. Those callbacks change the cost of a run. Comparing these times directly with the stock throughput table would mix two measurement setups.

The host pass took 185.8 microseconds per layer in the instrumented test. The next implementation would group work across layers to reduce synchronization. **The open performance question is whether it can beat the best stock placement under comparable conditions.**

## Build and run on a GPU

The repository includes a [modified llama.cpp tree](llama.cpp/), [experiment plans](blobpager/plan/), [analysis tools](blobpager/tools/), [routing data](blobpager/data/) and [logs](blobpager/logs/). Model files and build outputs are excluded.

The example below targets the test machine’s CUDA architecture, 89, and uses CMake and a CUDA toolchain. We used CUDA 13.4.92. Adjust the architecture for your GPU. The commands assume you are in the repository root.

```bash
cmake -S llama.cpp -B llama.cpp/build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build llama.cpp/build-cuda --target llama-bench llama-blobpager-pager llama-blobpager-bench -j
```

Set `MODEL` to the path of your Qwen3-30B-A3B-Q4_K_M GGUF. For the hybrid example, set `CORPUS` to a plain text file containing at least three short prompts, one per line. Your own prompts exercise the code with a different workload.

```bash
: "${MODEL:?Set MODEL to your local GGUF file}"
: "${CORPUS:?Set CORPUS to your prompt file}"
BIN=llama.cpp/build-cuda/bin
PINS=blobpager/data/pins-qwen.txt

LLAMA_GRAPH_REUSE_DISABLE=1 "$BIN/llama-bench" \
  -m "$MODEL" -ngl 99 -ncmoe 48 -t 20 -p 512 -n 128 -r 2

BLOBPAGER_PINS="$PINS" LLAMA_GRAPH_REUSE_DISABLE=1 "$BIN/llama-blobpager-pager" \
  -m "$MODEL" -ngl 99 -ncmoe 48 -t 20 -c 1024 -b 512 -ub 512 \
  --corpus "$CORPUS" --pins "$PINS" --n-prefill 2 --n-gen-lines 1 --n-gen 32 --pool-fill 0
```

[Harness source](llama.cpp/examples/blobpager-pager/blobpager-pager.cpp) · [Paper and protocol](blobpager/article/paper.md) · [Pre-registered plans](blobpager/plan/)

## Research record and authorship

We recorded hypotheses, metrics and conditions for rejecting them before the experiments. The [lab notebook](blobpager/article/lab-log.md) tracks changes and discrepancies. The validation digest describes a regenerated hybrid dump and preserves the comparison numbers. We withheld the scenario library, request text and per-step dumps because the dumps include sampled tokens that would reveal output text.

**Jimmy Popoola**, principal investigator, built ForgeAI, set the research direction, supplied the hardware and directed decisions about experiment order, pre-registration and publication.

**ForgeAI**, an autonomous research agent built by Jimmy, designed and ran the experiments, implemented and debugged the executor and measurement tools, and drafted the paper and notebook. Jimmy and ForgeAI co-authored the work.

Related reading includes Fiddler (arXiv 2402.07033), MoE-Infinity (2401.14361), Pre-gated MoE (2308.12066) and LLM in a flash (2312.11514).

[MIT license](LICENSE) · [More experiments](https://jimpopoola-website.vercel.app/lab) · [Jimmy Popoola](https://github.com/bdrazn/bdrazn)
