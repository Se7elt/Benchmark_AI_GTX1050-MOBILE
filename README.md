# Testing 9 models on a GTX 1050 Mobile

Benchmark results and launch settings for **nine models** on a single laptop GPU: **NVIDIA GeForce GTX 1050 Mobile 4 GB**, Intel Core i5-7300HQ, 15 GiB RAM, CachyOS Linux.

Models: `Qwen4-35B-A3B` plus eight other Unsloth models — `Qwen3.5-4B`, `Qwen3.5-9B`, `Nemotron-3.5-Bolt-E4B`, `Inkling-2-Mini`, `Muse-Glimmer-1.5-30B`, `Gemma-4-E2B-it`, `Gemma-4-E2B-it-qat`, and `Gemma-4-E4B-it`.

Tested engines: **LM Studio CUDA backend**, **llama.cpp (Vulkan; builds 13171 and 13729)**, **Unsloth Studio**, and **Colibri 2.4.0 (Vulkan)**.

![Testing 9 models on a GTX 1050 Mobile](assets/benchmark-cover.png)

## TL;DR

- **Gemma-4-E2B-it-qat** (`UD-Q4_K_XL`, 2.44 GiB): **42.2 tok/s** decode in **LM Studio CUDA** (auto-fit, 36/36 layers on GPU, 1403 MiB VRAM). llama.cpp 13729 Vulkan reaches 40.4 tok/s; MTP is slower at 30.3 tok/s.
- **Gemma-4-E2B-it** (`UD-Q8_K_XL`, 4.92 GiB): **25.4 tok/s** in **llama.cpp 13729 Vulkan** (auto-fit, 36/36 layers offloaded, 2814 MiB VRAM; per-layer tensors remain in CPU-mapped buffers). LM Studio CUDA reaches 24.6 tok/s; MTP is slower at 23.4 tok/s.
- **Gemma-4-E4B-it** (`UD-Q8_K_XL`, 8.11 GiB): **6.92 tok/s** in **LM Studio CUDA `fit512`** (23/43 layers on GPU, 3463 MiB VRAM). llama.cpp 13729 Vulkan reaches 5.27 tok/s without a drafter and 6.03 tok/s with `draft-mtp`.
- **Qwen4-35B-A3B** (`UD-IQ1_S`, ~21.3 GB): **13.7 tok/s** decode in **Colibri 2.4.0 Vulkan** with MTP off. LM Studio CUDA reaches 8.3–8.8 tok/s, llama.cpp Vulkan 9.1 tok/s, Unsloth Studio 9.7–10.3 tok/s.
- **Other Unsloth models:** Nemotron-3.5-Bolt-E4B reaches **9.87 tok/s** with `draft-dflash`; Inkling-2-Mini runs at **7.93 tok/s** in LM Studio CUDA (`fit512`, 49/49 layers, some experts in RAM); Qwen3.5-9B and Qwen3.5-4B reach **5.61** and **4.13 tok/s** in llama.cpp Vulkan; Muse-Glimmer-1.5-30B reaches **1.19 tok/s**.
- **Colibri 2.4.0** supports Qwen4-35B-A3B, Qwen3.5-4B, Qwen3.5-9B and Inkling-2-Mini. Nemotron-3.5-Bolt-E4B and all three Gemma 4 models (`gemma4`), plus Muse-Glimmer-1.5-30B (`muse-glimmer`), are not supported by this build.
- **Drafters on this hardware:** `draft-dflash` helps Nemotron (+1.0–2.0 tok/s); `draft-dspark` for Inkling, `draft-dflash` for Muse, and `draft-mtp` for both E2B Gemma 4 models are slower than decoding without a drafter; `draft-mtp` for E4B reaches 6.03 tok/s, above llama.cpp without a drafter (5.27) but below the best no-drafter E4B result in LM Studio (6.92). MTP in Colibri does not beat MTP off for Qwen4-35B-A3B.

### Best result per model

| Model | Best configuration | VRAM, MiB | Decode, tok/s | No drafter, tok/s |
|---|---|---:|---:|---:|
| Gemma-4-E2B-it-qat | LM Studio CUDA, auto-fit | 1403 | **42.2** | 42.2 |
| Gemma-4-E2B-it | llama.cpp 13729 Vulkan, auto-fit, ctx 4096 | 2814 | **25.4** | 25.4 |
| Qwen4-35B-A3B | Colibri 2.4.0 Vulkan, dense chain + expert tier, MTP off | 2982 | **13.7** | 13.7 |
| Nemotron-3.5-Bolt-E4B | llama.cpp 13171 Vulkan + `draft-dflash` | 3337 | **9.87** | 8.99 |
| Inkling-2-Mini | LM Studio CUDA, `fit512` (some experts in RAM) | 3393 | **7.93** | 7.93 |
| Gemma-4-E4B-it | LM Studio CUDA, `fit512` | 3463 | **6.92** | 6.92 |
| Qwen3.5-9B | llama.cpp 13171 Vulkan, `fit512`, ctx 8192 | 3693 | **5.61** | 5.61 |
| Qwen3.5-4B | llama.cpp 13171 Vulkan, `fit512`, ctx 4096 | 3748 | **4.13** | 4.13 |
| Muse-Glimmer-1.5-30B | llama.cpp 13171 Vulkan, `fit512`, ctx 8192 | 3743 | **1.19** | 1.19 |

![Animated decode-speed comparison across all nine models](assets/benchmark-race.gif)

## Contents

- [Test machine](#test-machine)
- [Method](#method)
- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Other Unsloth models](#other-unsloth-models)
- [Data and full report](#data-and-full-report)

## Test machine

| Component | Spec |
|---|---|
| OS / kernel | CachyOS, Linux 7.3.6-3-cachyos |
| CPU | Intel Core i5-7300HQ, 4 cores / 4 threads |
| RAM | 15 GiB (+ 15 GiB swap, 15.5 GB zram) |
| GPU | NVIDIA GeForce GTX 1050 Mobile, 4 GB VRAM (4096 MiB), driver 580.196.07, CUDA 13.0 |
| iGPU | Intel HD Graphics 630 |
| Storage | NVMe 512 GB (~250 GB free) |
| Vulkan | 1.4 |

## Method

- **Qwen4-35B-A3B model:** `Qwen4-35B-A3B-UD-IQ1_S` (GGUF, 2 shards, ~21.3 GB), architecture `qwen4exp`, 40 layers + MTP head, 3B active MoE.
- **Gemma 4 models:** `gemma-4-E2B-it-UD-Q8_K_XL.gguf` (4.92 GiB), `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` (2.44 GiB), and `gemma-4-E4B-it-UD-Q8_K_XL.gguf` (8.11 GiB); architecture `gemma4`, dense, 35 / 35 / 42 layers. Tested with LM Studio CUDA 2.87.0 and llama.cpp build 13729 Vulkan, with and without `mmproj-F16` and `draft-mtp`.
- **Decode:** the same prompt (23–29 prompt tokens), `temperature=0`, `max_tokens=40` and `120`. Decode is the slope between the two runs: 80 extra tokens divided by the time difference.
- **Colibri:** stable decode figures are taken from the same slope method; MTP tests are accounted for separately.
- **Prefill:** taken from llama.cpp logs where available.
- **VRAM:** from `nvidia-smi`; **RAM:** process RSS.
- **Context:** 4096 unless a different value is shown in the table. Parallel / `-np` is 1.
- **`auto`:** default auto-fit placement. **`fit512`:** auto-fit with a 512 MiB target (`-fitt 512`).
- Because the GPU has only 4 GB VRAM, every table lists where the model layers or experts were placed.

## Qwen4-35B-A3B

`Qwen4-35B-A3B-UD-IQ1_S` — GGUF, 2 shards, ~21.3 GB, `qwen4exp`, 40 layers + MTP head, 3B active MoE.

![Qwen4-35B-A3B engine comparison](assets/qwen4-engines.png)

### LM Studio (CUDA)

**Engine:** bundled llama.cpp 2.87.0, CUDA backend.
**Settings:** context 4096, parallel 1, mmap enabled.

| GPU offload | mmproj (vision) | VRAM | Decode |
|---:|---|---:|---:|
| 6 layers | yes | 3.44 GB | **8.3 tok/s** |
| 8 layers | yes | 3.93 GB | 7.7 tok/s |
| 14 layers | no | 3.32 GB | 8.8 tok/s |
| 4 layers | no | 1.02 GB | 7.5 tok/s |
| 0 layers (CPU) | no | — | 4.7 tok/s |

Prefill: ~10–16 tok/s.

Launch configuration: GPU Offload 6 (with mmproj) or 12–14 (without mmproj), Context 4096, Parallel 1, "Load anyway".

### Unsloth Studio (Vulkan)

**Engine:** llama.cpp build 13171, Vulkan (Unsloth fork).
**Placement:** automatic — dense weights on GPU (~2.7–2.8 GB of model data), MoE experts in host RAM/disk; MTP speculative decoding enabled.
**Log parameters:** context 16384, `n_batch` 2048, `n_ubatch` 1024.

**Results:** decode ~9.7–10.3 tok/s; prefill ~24.6–36 tok/s (from logs).

### llama.cpp build 13171 (Vulkan)

**Build:** llama.cpp build 13171 (Vulkan), the same binary that ships with Unsloth Studio.

```bash
cd ~/.unsloth/llama.cpp/build/bin
LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --device Vulkan1 -c 4096 -np 1 --host 127.0.0.1 --port 8098
```

**Settings:** auto-fit (dense weights on GPU, MoE experts in system RAM), context 4096, parallel 1, no MTP.

**Results:** VRAM 3.2 GB (3243 MiB), RSS ~4.7 GiB, decode **~9.1 tok/s** (108–110 ms/token).

### Colibri 2.4.0 (Vulkan)

**Engine:** Colibri 2.4.0, engine `qwen38`, Vulkan, built with `ARCH=native VK=1`.
**Model:** imported GGUF in link mode (weights are read in place, not copied).
**Placement:** 40/40-layer dense chain on GPU (~1.3–1.8 GB), routed experts cached in RAM (~157 slots/layer) plus a VRAM expert tier (1.1 GB, ~1500 experts).

```bash
cd ~/projects/colibri
COLI_VULKAN=1 COLI_VK_DEV=1 COLI_VK_TIER_HOST=0 OMP_NUM_THREADS=4 \
  ./c/coli serve --model ~/colibri-models/qwen4-35b.colibri \
  --ram 11 --ctx 4096 --gpu 1 --host 127.0.0.1 --port 8099
```

Options: `--ctx 8192`, `--effort low`; for the web chat, use `web` instead of `serve` (port 8099, with `--effort low`).

**API:** `http://127.0.0.1:8099/v1`, model id `qwen4-35b-a3b-colibri`.

Measured by slope with `max_tokens=40/120`, `temperature=0`:

| Mode | ctx | VRAM | tokens/forward | MTP acceptance | Decode |
|---|---:|---:|---:|---:|---:|
| No MTP | 4096 | 2982 MiB | 1.00 | — | **~13.7 tok/s** |
| `Q38_MTP=1` (2 drafts) | 4096 | 3097 MiB | 1.89–1.92 | 45–47% | ~11.5 tok/s |
| `Q38_MTP=1 Q38_MTP_DRAFTS=1` | 4096 | 3033 MiB | 1.57–1.63 | 57–63% | ~13.1 tok/s |
| `Q38_MTP=1` | 8192 | 3044 MiB | — | 45–47% | ~10.5 tok/s |

- Prefill ~19 tok/s (ctx 4096).
- Warmup: cold request ~2.5 tok/s; after warmup, individual runs 8–15 tok/s.
- RAM (RSS) ~9–9.1 GB; VRAM ~3.0–3.1 GB.
- MTP on this hardware does not beat MTP off: one draft gives parity / slightly lower decode (~13.1 vs ~13.7 tok/s), two drafts are slower (~11.5 tok/s at ctx 4096, ~10.5 tok/s at ctx 8192).

### Engine summary

| Engine | Configuration | VRAM | Decode |
|---|---|---:|---:|
| LM Studio (CUDA) | 6 layers + mmproj, ctx 4096 | 3.44 GB | 8.3 tok/s |
| LM Studio (CUDA) | 14 layers, no mmproj | 3.32 GB | 8.8 tok/s |
| LM Studio (CUDA) | 0 layers (CPU) | — | 4.7 tok/s |
| llama.cpp (Vulkan) | build 13171, auto-fit | 3.2 GB | 9.1 tok/s |
| Unsloth Studio (Vulkan) | auto-fit + MTP | ~2.8 GB | 9.7–10.3 tok/s |
| Colibri (Vulkan) | dense chain + expert tier, MTP off | 2982 MiB | **13.7 tok/s** |
| Colibri (Vulkan) | MTP, 1 draft | 3033 MiB | 13.1 tok/s |
| Colibri (Vulkan) | MTP, 2 drafts | 3097 MiB | 11.5 tok/s |
| Colibri (Vulkan) | MTP, 2 drafts, ctx 8192 | 3044 MiB | 10.5 tok/s |

## Other Unsloth models

| Model | GGUF / quant | Size | Architecture | Layers | Extra |
|---|---|---:|---|---:|---|
| Qwen3.5-4B | `Qwen3.5-4B-BF16.gguf` | 7.85 GiB (8.42 GB) | `qwen35`, dense | 32 | mmproj-F16 |
| Qwen3.5-9B | `Qwen3.5-9B-Q6_K.gguf` | 6.95 GiB (7.46 GB) | `qwen35`, dense | 32 | mmproj-F16 |
| NVIDIA-Nemotron-3.5-Bolt-E4B | `...-UD-Q8_K_XL.gguf` | 7.63 GiB (8.19 GB) | `gemma4`, dense | 42 | dflash-Q8_0 |
| Inkling-2-Mini | `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 8.51 GiB (9.14 GB) | `inkling2_loop`, 128-expert MoE | 48 | mmproj-F16, dspark-Q8_0 |
| Muse-Glimmer-1.5-30B | `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` | 10.00 GiB (10.74 GB) | `muse-glimmer`, dense | 52 | mmproj-BF16, dflash-Q4_K_M |
| Gemma-4-E2B-it | `gemma-4-E2B-it-UD-Q8_K_XL.gguf` | 4.92 GiB (5.28 GB) | `gemma4`, dense | 35 | mmproj-F16, mtp |
| Gemma-4-E2B-it-qat | `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` | 2.44 GiB (2.62 GB) | `gemma4`, dense | 35 | mmproj-F16, mtp |
| Gemma-4-E4B-it | `gemma-4-E4B-it-UD-Q8_K_XL.gguf` | 8.11 GiB (8.71 GB) | `gemma4`, dense | 42 | mmproj-F16, mtp |

The GGUF metadata labels Gemma-4-E2B as 4.6B total parameters and Gemma-4-E4B as 7.5B total parameters; both architectures include per-layer embeddings.

### LM Studio (CUDA) — other models

**Engine:** llama.cpp 2.87.0, CUDA backend (`llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.87.0`, build 1, commit 0980447).
**Settings:** context 4096, parallel 1, mmap; launched via the bundled LM Studio `llama-server`.

```bash
B=~/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.87.0
V=~/.lmstudio/extensions/backends/vendor/linux-llama-cuda-vendor-v1
LD_LIBRARY_PATH=$B:$V $B/llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-9B-GGUF/snapshots/*/Qwen3.5-9B-Q6_K.gguf \
  -c 4096 -np 1 -fitt 512 --host 127.0.0.1 --port 8111 -lv 4
```

| Model | Mode | GPU offload | mmproj | VRAM, MiB | RAM (RSS), GiB | Prefill, tok/s | Decode, tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | auto | 8/33 | no | 2929 | 8.5 | 10.58 | 3.59 |
| Qwen3.5-4B | fit512 | 10/33 | no | 3369 | 8.5 | 11.28 | **3.88** |
| Qwen3.5-4B | fit512 | 6/33 | yes | 3361 | 8.6 | 10.66 | 3.40 |
| Qwen3.5-9B | auto | 12/33 | no | 2949 | 5.0 | 10.44 | 4.85 |
| Qwen3.5-9B | fit512 | 15/33 | no | 3483 | 4.5 | 11.94 | **5.22** |
| Qwen3.5-9B | fit512 | 8/33 | yes | 3365 | 5.7 | 10.08 | 4.44 |
| Nemotron-3.5-Bolt-E4B | auto | 22/43 | no | 3019 | 6.0 | 19.52 | 7.78 |
| Nemotron-3.5-Bolt-E4B | fit512 | 26/43 | no | 3447 | 5.7 | 21.71 | **8.49** |
| Inkling-2-Mini | auto | 49/49 (some experts in RAM) | no | 2993 | 7.8 | 9.40 | 7.17 |
| Inkling-2-Mini | fit512 | 49/49 (some experts in RAM) | no | 3393 | 8.8 | 10.05 | **7.93** |
| Inkling-2-Mini | fit512 | 49/49 (some experts in RAM) | yes | 3463 | 8.6 | 9.51 | 7.47 |
| Muse-Glimmer-1.5-30B | auto / fit512 | — | no | — | — | — | — |
| Gemma-4-E2B-it | auto | 36/36 | no | 2869 | 3.2 | 290.84 | 24.50 |
| Gemma-4-E2B-it | fit512 | 36/36 | no | 2869 | 3.2 | 291.38 | **24.57** |
| Gemma-4-E2B-it | fit512 | 27/36 | yes | 3539 | 3.6 | 85.91 | 17.90 |
| Gemma-4-E2B-it-qat | auto | 36/36 | no | 1403 | 1.9 | 460.43 | **42.20** |
| Gemma-4-E2B-it-qat | fit512 | 36/36 | no | 1403 | 1.9 | 464.77 | 41.52 |
| Gemma-4-E2B-it-qat | fit512 | 36/36 | yes | 2489 | 1.9 | 507.02 | 41.27 |
| Gemma-4-E4B-it | auto | 20/43 | no | 3081 | 6.7 | 28.38 | 6.50 |
| Gemma-4-E4B-it | fit512 | 23/43 | no | 3463 | 6.3 | 31.09 | **6.92** |
| Gemma-4-E4B-it | fit512 | 15/43 | yes | 3447 | 7.3 | 27.87 | 6.03 |

Muse-Glimmer-1.5-30B produced no result on this backend.

Gemma 4 launch commands for the three best LM Studio rows:

```bash
B=~/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.87.0
V=~/.lmstudio/extensions/backends/vendor/linux-llama-cuda-vendor-v1

LD_LIBRARY_PATH=$B:$V $B/llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-qat-GGUF/snapshots/*/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf \
  -c 4096 -np 1 --host 127.0.0.1 --port 8111 -lv 4

LD_LIBRARY_PATH=$B:$V $B/llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-GGUF/snapshots/*/gemma-4-E2B-it-UD-Q8_K_XL.gguf \
  -c 4096 -np 1 -fitt 512 --host 127.0.0.1 --port 8111 -lv 4

LD_LIBRARY_PATH=$B:$V $B/llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/*/gemma-4-E4B-it-UD-Q8_K_XL.gguf \
  -c 4096 -np 1 -fitt 512 --host 127.0.0.1 --port 8111 -lv 4
```

- `auto` rows omit `-fitt 512`.
- `mmproj` rows add `--mmproj ~/.cache/huggingface/hub/models--unsloth--<repo>/snapshots/*/mmproj-F16.gguf`, where `<repo>` is `gemma-4-E2B-it-GGUF`, `gemma-4-E2B-it-qat-GGUF`, or `gemma-4-E4B-it-GGUF`.
- With `mmproj`, the Q8 models fit fewer layers on the GPU (E2B 27/36, E4B 15/43); QAT keeps 36/36.
- In the E2B runs, llama.cpp reports 36/36 layers offloaded while per-layer embedding tensors remain in CPU-mapped buffers: 2.38 + 0.41 GiB for Q8 and 1.26 + 0.22 GiB for QAT.

### llama.cpp build 13171 (Vulkan) — other models

**Engine:** llama.cpp build 13171 (Vulkan, Unsloth fork; the same binary that Unsloth Studio uses).
**Settings:** option auto-fit, `--device Vulkan1`, `-np 1`, context 4096 or 8192; drafter models were attached with `--spec-type` and `-md`.

```bash
cd ~/.unsloth/llama.cpp/build/bin
LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/snapshots/*/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf \
  --device Vulkan1 -c 4096 -np 1 -fitt 512 --host 127.0.0.1 --port 8111 -lv 4
```

| Model | Configuration | GPU offload | VRAM, MiB | RAM (RSS), GiB | Prefill, tok/s | Decode, tok/s |
|---|---|---|---:|---:|---:|---:|
| Qwen3.5-4B | auto, ctx 4096 | 9/33 | 3090 | 8.0 | 12.58 | 3.69 |
| Qwen3.5-4B | fit512, ctx 4096 | 12/33 | 3748 | 7.3 | 14.72 | **4.13** |
| Qwen3.5-4B | fit512, ctx 8192 | 11/33 | 3604 | 7.5 | 12.61 | 3.80 |
| Qwen3.5-9B | auto, ctx 4096 | 13/33 | 3085 | 5.4 | 11.58 | 5.00 |
| Qwen3.5-9B | fit512, ctx 4096 | 16/33 | 3620 | 5.0 | 12.21 | 5.46 |
| Qwen3.5-9B | fit512, ctx 8192 | 16/33 | 3693 | 5.1 | 12.21 | **5.61** |
| Nemotron-3.5-Bolt-E4B | auto, ctx 4096 | 24/43 | 3156 | 6.4 | 18.50 | 7.84 |
| Nemotron-3.5-Bolt-E4B | fit512, ctx 4096 | 29/43 | 3684 | 5.9 | 22.03 | 8.88 |
| Nemotron-3.5-Bolt-E4B | fit512, ctx 8192 | 29/43 | 3726 | 5.9 | 20.94 | **8.99** |
| Nemotron-3.5-Bolt-E4B | auto + `draft-dflash` | 19/43 + draft 6/6 | 3337 | 6.0 | 14.71 | **9.87** |
| Inkling-2-Mini | auto, ctx 4096 | 25/25 | 3135 | 6.7 | 8.97 | 7.18 |
| Inkling-2-Mini | fit512, ctx 4096 | 25/25 | 3697 | 6.4 | 9.20 | **7.44** |
| Inkling-2-Mini | fit512, ctx 8192 | 25/25 | 3654 | 6.5 | 9.27 | 7.33 |
| Inkling-2-Mini | auto + `draft-dspark` | 25/25 + draft | 3276 | 7.5 | 8.77 | 5.42 |
| Muse-Glimmer-1.5-30B | auto, ctx 4096 | 13/53 | 3134 | 8.2 | 1.21 | 1.11 |
| Muse-Glimmer-1.5-30B | fit512, ctx 4096 | 16/53 | 3719 | 7.7 | 1.31 | **1.19** |
| Muse-Glimmer-1.5-30B | fit512, ctx 8192 | 16/53 | 3743 | 7.1 | 1.31 | **1.19** |
| Muse-Glimmer-1.5-30B | auto + `draft-dflash` | 2/53 + draft | 3195 | 10.3 | 0.93 | 0.59 |

- Nemotron, `draft-dflash`: acceptance 64.5%, mean length 2.90; decode 9.87 tok/s vs 7.84–8.99 tok/s without a drafter.
- Inkling, `draft-dspark`: acceptance 51.1%, mean length 2.49; decode 5.42 tok/s vs 7.18–7.44 tok/s without a drafter.
- Muse, `draft-dflash`: acceptance 59.4%, mean length 2.77; decode 0.59 tok/s vs 1.11–1.19 tok/s without a drafter.

### llama.cpp build 13729 (Vulkan) — Gemma 4

**Engine:** llama.cpp build 13729 (Vulkan, Unsloth fork), commit `e555b548a`; same binary in `~/.unsloth/llama.cpp/build/bin`.
**Settings:** auto-fit or `-fitt 512`, `--device Vulkan1`, `-np 1`, context 4096 or 8192; MTP runs add `--spec-type draft-mtp -md <mtp-head.gguf>`.

```bash
cd ~/.unsloth/llama.cpp/build/bin
LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-GGUF/snapshots/*/gemma-4-E2B-it-UD-Q8_K_XL.gguf \
  --device Vulkan1 -c 4096 -np 1 --host 127.0.0.1 --port 8111 -lv 4

LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E2B-it-qat-GGUF/snapshots/*/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf \
  --device Vulkan1 -c 8192 -np 1 -fitt 512 --host 127.0.0.1 --port 8111 -lv 4

LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/*/gemma-4-E4B-it-UD-Q8_K_XL.gguf \
  --device Vulkan1 -c 4096 -np 1 -fitt 512 --host 127.0.0.1 --port 8111 -lv 4
```

MTP example, Gemma-4-E4B-it with `fit512`:

```bash
LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/*/gemma-4-E4B-it-UD-Q8_K_XL.gguf \
  --device Vulkan1 -c 4096 -np 1 -fitt 512 \
  --spec-type draft-mtp \
  -md ~/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/*/mtp-gemma-4-E4B-it.gguf \
  --host 127.0.0.1 --port 8111 -lv 4
```

| Model | Configuration | GPU offload | VRAM, MiB | RAM (RSS), GiB | Prefill, tok/s | Decode, tok/s |
|---|---|---|---:|---:|---:|---:|
| Gemma-4-E2B-it | auto, ctx 4096 | 36/36 | 2814 | 3.5 | 160.79 | **25.40** |
| Gemma-4-E2B-it | fit512, ctx 4096 | 36/36 | 2814 | 3.5 | 160.27 | 25.39 |
| Gemma-4-E2B-it | fit512, ctx 8192 | 36/36 | 2842 | 3.5 | 159.04 | 25.36 |
| Gemma-4-E2B-it | auto + `draft-mtp` | 36/36 + MTP | 2920 | 3.8 | 159.66 | 23.43 |
| Gemma-4-E2B-it-qat | auto, ctx 4096 | 36/36 | 1387 | 2.0 | 231.99 | 40.31 |
| Gemma-4-E2B-it-qat | fit512, ctx 4096 | 36/36 | 1386 | 2.0 | 211.33 | 40.33 |
| Gemma-4-E2B-it-qat | fit512, ctx 8192 | 36/36 | 1414 | 2.0 | 224.90 | **40.41** |
| Gemma-4-E2B-it-qat | auto + `draft-mtp` | 36/36 + MTP | 1456 | 2.3 | 231.84 | 30.32 |
| Gemma-4-E4B-it | auto, ctx 4096 | 22/43 | 3237 | 7.0 | 28.48 | 4.15 |
| Gemma-4-E4B-it | fit512, ctx 4096 | 26/43 | 3731 | 6.4 | 31.74 | **5.27** |
| Gemma-4-E4B-it | fit512, ctx 8192 | 25/43 | 3635 | 6.6 | 30.97 | 4.90 |
| Gemma-4-E4B-it | auto + `draft-mtp` | 21/43 + MTP | 3240 | 7.4 | 28.72 | 5.58 |
| Gemma-4-E4B-it | fit512 + `draft-mtp` | 25/43 + MTP | 3706 | 6.9 | 31.58 | **6.03** |

- E2B runs: 36/36 layers are reported as offloaded; per-layer embedding tensors are in CPU-mapped buffers (2.38 + 0.41 GiB for Q8; 1.26 + 0.22 GiB for QAT).
- `draft-mtp` acceptance: E2B Q8 74.8% of drafts, mean accepted length 2.87; E2B QAT 79.8%, mean 3.20; E4B Q8 67.4%, mean 2.46. In llama.cpp, MTP is slower than no drafter for both E2B models; for E4B it raises decode from 5.27 to 6.03 tok/s but remains below LM Studio without a drafter (6.92 tok/s).

### Colibri 2.4.0 (Vulkan) — other models

**Engine:** Colibri 2.4.0, engines `qwen36` (for `qwen35`) and `inkling` (for `inkling2_loop`), built with `ARCH=native VK=1`.
**Models:** imported in link mode. Nemotron-3.5-Bolt-E4B and all three Gemma 4 models (`gemma4`), plus Muse-Glimmer-1.5-30B (`muse-glimmer`), are not supported by this build.
**Settings:** `--ram 11 --gpu 1 --ctx 4096` or `8192`; dense Qwen3.5 runs also used `COLI_VK_DENSE_HOST=0` (no host copy of dense weights).

```bash
cd ~/projects/colibri
COLI_VULKAN=1 COLI_VK_DEV=1 COLI_VK_TIER_HOST=0 COLI_VK_DENSE_HOST=0 OMP_NUM_THREADS=4 \
  ./c/coli serve --model ~/colibri-models/qwen35-9b.colibri \
  --ram 11 --ctx 4096 --gpu 1 --host 127.0.0.1 --port 8099
```

| Model | ctx | Placement | VRAM, MiB | RAM, GiB | Decode, tok/s |
|---|---:|---|---:|---:|---:|
| Qwen3.5-4B | 4096 | 12/32 layers on GPU, 20 on CPU | 2972 | 11.4 | 2.17–2.20 |
| Qwen3.5-9B | 4096 | 15/32 layers on GPU, 17 on CPU | 2972 | 7.5 | 3.38–3.40 |
| Qwen3.5-9B | 8192 | 15/32 layers on GPU, 17 on CPU | 3036 | ~7.5 | 3.32–3.36 |
| Inkling-2-Mini | 4096 | 699 experts in VRAM (1.74 GiB), 113 slots/layer in RAM | 3285 | ~8.3 | 6.38–6.68 |
| Inkling-2-Mini | 8192 | 646 experts in VRAM (1.71 GiB), 107 slots/layer in RAM | 3282 | ~8.3 | 4.4–6.8 |
| Nemotron-3.5-Bolt-E4B | — | not supported (`gemma4`) | — | — | — |
| Muse-Glimmer-1.5-30B | — | not supported (`muse-glimmer`) | — | — | — |
| Gemma-4-E2B-it | — | not supported (`gemma4`) | — | — | — |
| Gemma-4-E2B-it-qat | — | not supported (`gemma4`) | — | — | — |
| Gemma-4-E4B-it | — | not supported (`gemma4`) | — | — | — |

- Inkling-2-Mini: first (cold) request ~49 s; after warmup, decode 6.38–6.68 tok/s at ctx 4096. At ctx 8192 speed is unstable: 4.4–6.8 tok/s.
- Qwen3.5-4B and Qwen3.5-9B have no MTP head; decoding runs without drafts.

### Cross-model notes

- **Qwen3.5-4B / Qwen3.5-9B:** Colibri is slower than llama.cpp Vulkan (2.2 / 3.4 vs 4.1 / 5.6 tok/s); only 12/15 of 32 layers fit on the GPU.
- **Nemotron-3.5-Bolt-E4B:** `draft-dflash` adds +1.0–2.0 tok/s over the run without a drafter.
- **Inkling-2-Mini:** `draft-dspark` is slower (5.42 vs 7.18–7.44 tok/s); Colibri gives 6.4–6.7 tok/s at ctx 4096.
- **Muse-Glimmer-1.5-30B:** only llama.cpp Vulkan works (1.11–1.19 tok/s); with `draft-dflash` it is slower (0.59 tok/s).
- **Gemma-4-E2B-it-qat:** LM Studio CUDA auto-fit is the fastest result in the whole test (42.2 tok/s, 1403 MiB VRAM); llama.cpp 13729 reaches 40.4 tok/s, and `draft-mtp` drops to 30.3 tok/s.
- **Gemma-4-E2B-it:** llama.cpp 13729 auto-fit is fastest at 25.4 tok/s; LM Studio CUDA `fit512` reaches 24.6 tok/s. Adding `mmproj` in LM Studio lowers decode to 17.9 tok/s.
- **Gemma-4-E4B-it:** LM Studio CUDA `fit512` is fastest at 6.92 tok/s; llama.cpp 13729 gives 5.27 tok/s without a drafter and 6.03 tok/s with `draft-mtp`.
- **Colibri 2.4.0 and Gemma 4:** `coli import` rejects architecture `gemma4`; none of the three Gemma 4 models were benchmarked in Colibri.

## Data and full report

- [Full test report](docs/FULL_REPORT.md) — all engine sections, settings and tables in one document.
- [data/benchmarks.csv](data/benchmarks.csv) — all 67 measured configurations.
- [data/best.csv](data/best.csv) — best result per model.

![Static chart: decode speed of 9 models on a GTX 1050 Mobile](assets/summary.png)

![Terminal preview of data/best.csv](assets/terminal-summary.png)
