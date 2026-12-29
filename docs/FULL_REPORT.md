# Testing 9 models on a GTX 1050 Mobile: engine settings and benchmark results

Date: December 17–18, 23, and 29, 2026
Main model: `Qwen4-35B-A3B-UD-IQ1_S` (GGUF, 2 shards, ~21.3 GB), `qwen4exp` architecture, 40 layers + MTP head, 3B active MoE.
Other Unsloth models: `Qwen3.5-4B`, `Qwen3.5-9B`, `NVIDIA-Nemotron-3.5-Bolt-E4B`, `Inkling-2-Mini`, `Muse-Glimmer-1.5-30B`, `Gemma-4-E2B-it`, `Gemma-4-E2B-it-qat`, `Gemma-4-E4B-it`.

---

## 1. Test machine

| Component | Spec |
|---|---|
| OS / kernel | CachyOS, Linux 7.3.6-3-cachyos |
| CPU | Intel Core i5-7300HQ, 4 cores / 4 threads |
| RAM | 15 GiB (+ 15 GiB swap, 15.5 GB zram) |
| GPU | NVIDIA GeForce GTX 1050 Mobile, 4 GB VRAM (4096 MiB), driver 580.196.07, CUDA 13.0 |
| iGPU | Intel HD Graphics 630 |
| Storage | NVMe 512 GB (~250 GB free) |
| Vulkan | 1.4 |

---

## 2. LM Studio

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

**Working configuration:** GPU Offload 6 (with mmproj) or 12–14 (without mmproj), Context 4096, Parallel 1, "Load anyway".

---

## 3. Unsloth Studio (Vulkan) — Qwen4

**Engine at the time of this test:** Unsloth Studio with llama.cpp build 13171 (Vulkan, Unsloth fork).
**Placement:** automatic — dense weights on GPU (~2.7–2.8 GB of model data), MoE experts in host RAM/disk; MTP speculative decoding enabled.
**Log parameters:** context 16384, n_batch 2048, n_ubatch 1024.

**Results:** decode ~9.7–10.3 tok/s; prefill ~24.6–36 tok/s (from logs).

The current Studio backend on build 13729 is covered for Gemma 4 in section 11.

---

## 4. llama.cpp directly

**Build:** llama.cpp build 13171 (Vulkan, same binary that ships with Unsloth Studio). The older build 12248 does not support the `qwen4` tokenizer.

**Launch command:**
```bash
cd ~/.unsloth/llama.cpp/build/bin
LD_LIBRARY_PATH=$PWD ./llama-server \
  -m ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --device Vulkan1 -c 4096 -np 1 --host 127.0.0.1 --port 8098
```

**Settings:** auto-fit (dense weights on GPU, MoE experts in system RAM), context 4096, parallel 1, no MTP.

**Results:** VRAM 3.2 GB (3243 MiB), RSS ~4.7 GiB, decode **~9.1 tok/s** (108–110 ms/token).

---

## 5. Colibri

**Engine:** Colibri 2.4.0 (`qwen38`, Vulkan, built with `ARCH=native VK=1`).
**Model:** imported GGUF in link mode (weights are read in place, not copied).
**Placement:** 40/40-layer dense chain on GPU (~1.3–1.8 GB), routed experts cached in RAM (~157 slots/layer) plus a VRAM expert tier (1.1 GB, ~1500 experts).

### Launch (server / API)
```bash
cd ~/projects/colibri
COLI_VULKAN=1 COLI_VK_DEV=1 COLI_VK_TIER_HOST=0 OMP_NUM_THREADS=4 \
  ./c/coli serve --model ~/colibri-models/qwen4-35b.colibri \
  --ram 11 --ctx 4096 --gpu 1 --host 127.0.0.1 --port 8099
```

Options: `--ctx 8192`, `--effort low`; for the web chat use `web` instead of `serve` (port 8099, with `--effort low`).

**API:** `http://127.0.0.1:8099/v1`, model id `qwen4-35b-a3b-colibri`.

### Results (measured by slope with `max_tokens=40/120`, `temperature=0`)

| Mode | ctx | VRAM | tokens/forward | MTP acceptance | Decode |
|---|---:|---:|---:|---:|---:|
| No MTP | 4096 | 2982 MiB | 1.00 | — | **~13.7 tok/s** |
| `Q38_MTP=1` (2 drafts) | 4096 | 3097 MiB | 1.89–1.92 | 45–47% | ~11.5 tok/s |
| `Q38_MTP=1 Q38_MTP_DRAFTS=1` | 4096 | 3033 MiB | 1.57–1.63 | 57–63% | ~13.1 tok/s |
| `Q38_MTP=1` | 8192 | 3044 MiB | — | 45–47% | ~10.5 tok/s |

- Prefill ~19 tok/s (ctx 4096).
- Warmup: cold request ~2.5 tok/s; after warmup, individual runs 8–15 tok/s.
- RAM (RSS) ~9–9.1 GB; VRAM ~3.0–3.1 GB.

---

## 6. Summary (Qwen4-35B-A3B)

| Engine | Configuration | VRAM | Decode |
|---|---|---:|---:|
| LM Studio (CUDA) | 6 layers + mmproj, ctx 4096 | 3.44 GB | 8.3 tok/s |
| LM Studio (CUDA) | 14 layers, no mmproj | 3.32 GB | 8.8 tok/s |
| LM Studio (CUDA) | 0 layers (CPU) | — | 4.7 tok/s |
| llama.cpp (Vulkan) | build 13171, auto-fit | 3.2 GB | 9.1 tok/s |
| Unsloth Studio (Vulkan) | auto-fit + MTP | ~2.8 GB | 9.7–10.3 tok/s |
| Colibri (Vulkan) | dense chain + expert tier, MTP off | 2982 MiB | **13.7 tok/s** |
| Colibri (Vulkan) | MTP, 1 draft | 3033 MiB | 13.1 tok/s |
| Colibri (Vulkan) | MTP, 2 drafts / ctx 8192 | ~3.1 GB | 11.5 / 10.5 tok/s |

**Notes:**
- All numbers are decode speed for the same model (`UD-IQ1_S`) on the same machine.
- For Colibri, the stable figures are from the slope method (80 extra tokens / time difference); single runs vary by 8–15 tok/s depending on expert cache/page-cache state.
- MTP on this hardware does not beat MTP-off: one draft gives parity (~13.1 vs ~13.7 tok/s), two drafts are slower (~11.5 tok/s).

---

## 7. Other Unsloth models: overview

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

**Method:** the same prompt (23–29 prompt tokens; 39 tokens after chat templating), `temperature=0`, `max_tokens=40` and `120`; decode is the slope between 40 and 120 tokens (80 extra tokens / time difference). The Unsloth Studio Gemma 4 runs use the same slope with a 55-token prompt. Prefill is taken from the llama.cpp log. VRAM is from `nvidia-smi`, RAM is process RSS. In the tables, `fit512` means auto-fit with a 512 MiB target (`-fitt 512`).

**Gemma 4 test run:** December 29, 2026, LM Studio CUDA 2.87.0, llama.cpp build 13729 (Vulkan), and Unsloth Studio with llama.cpp build 13729 (`b13729-mix-2232914`). Context 4096 unless shown. The three Gemma 4 models have `mmproj-F16` and MTP heads; both were tested separately. Studio's default variant for E2B/E4B is `UD-Q4_K_XL`; `UD-Q8_K_XL` rows were forced for a same-quant comparison. Colibri 2.4.0 does not support `gemma4`.

---

## 8. LM Studio (CUDA) — other models

**Engine:** llama.cpp 2.87.0, CUDA backend (`llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.87.0`, build 1 / commit 0980447).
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

**Gemma 4 launch commands (best LM Studio rows):**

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

---

## 9. llama.cpp build 13171 (Vulkan) — other models

**Engine:** llama.cpp build 13171 (Vulkan, Unsloth fork; the same binary that ships with Unsloth Studio).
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

---

## 10. llama.cpp build 13729 (Vulkan) — Gemma 4

**Engine:** llama.cpp build 13729 (Vulkan, Unsloth fork), commit `e555b548a`; the binary is in `~/.unsloth/llama.cpp/build/bin`.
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

- E2B rows: 36/36 layers are reported as offloaded; per-layer embedding tensors are in CPU-mapped buffers (2.38 + 0.41 GiB for Q8; 1.26 + 0.22 GiB for QAT).
- `draft-mtp` acceptance: E2B Q8 74.8% of drafts, mean accepted length 2.87; E2B QAT 79.8%, mean 3.20; E4B Q8 67.4%, mean 2.46.
- MTP vs no drafter in llama.cpp: E2B Q8 23.43 vs 25.40, E2B QAT 30.32 vs 40.41, E4B Q8 6.03 vs 5.27. E4B with MTP is still below LM Studio without a drafter (6.92 tok/s).

---

## 11. Unsloth Studio (Vulkan) — Gemma 4

**Engine:** Unsloth Studio, llama.cpp build 13729 (Vulkan, Unsloth fork), installed tag `b13729-mix-2232914`.
**Settings:** `max_seq_length=4096`, `n_parallel=1`, `gpu_memory_mode=auto`, `disable_vision=true`, `speculative_type=off` or `auto`. Studio launches `llama-server` with `--flash-attn on --no-context-shift -c 4096 -ngl -1 --device Vulkan1 --no-mmproj-auto`; full-offload rows use `--fit off`, while the E4B `UD-Q8_K_XL` rows use `--fit on --fit-ctx 4096 --fit-target 512` (26/43 and 25/43 layers). MTP runs add `--model-draft <mtp-head.gguf> --spec-draft-device Vulkan1 --spec-type draft-mtp --spec-draft-n-max 2`.
**Placement:** automatic; see GPU offload per row. **Context:** 4096, parallel 1. **Vision/mmproj:** disabled.

Load request used for Gemma-4-E2B-it-qat (Studio API):

```http
POST http://127.0.0.1:8888/api/inference/load
Content-Type: application/json
{"model_path":"unsloth/gemma-4-E2B-it-qat-GGUF","max_seq_length":4096,"n_parallel":1,"speculative_type":"off","disable_vision":true,"gpu_memory_mode":"auto"}
```

Use `unsloth/gemma-4-E2B-it-GGUF` or `unsloth/gemma-4-E4B-it-GGUF` for the other models, `speculative_type:"auto"` for MTP, and `"gguf_variant":"UD-Q8_K_XL"` to force Q8. Without `gguf_variant`, Studio loads `UD-Q4_K_XL` for E2B and E4B. Generation used `POST /v1/chat/completions`, `temperature=0`, `max_tokens=40` and `120`, `cache_prompt=false`, `stream=false`. Decode is the median slope over two pairs; prefill is taken from the first 55-token prompt in the llama-server log.

| Model | Quant | Mode | GPU offload | VRAM, MiB | RAM (RSS), GiB | Prefill, tok/s | Decode, tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| Gemma-4-E2B-it | `UD-Q4_K_XL` | auto-fit | 36/36 | 1662 | 2.35 | 111.06 | 33.17 |
| Gemma-4-E2B-it | `UD-Q4_K_XL` | auto-fit + MTP | 36/36 | 1765 | 2.56 | 116.09 | 30.12 |
| Gemma-4-E2B-it | `UD-Q8_K_XL` | auto-fit | 36/36 | 2816 | 3.45 | 104.38 | 25.37 |
| Gemma-4-E2B-it | `UD-Q8_K_XL` | auto-fit + MTP | 36/36 | 2920 | 3.66 | 121.33 | 24.93 |
| Gemma-4-E2B-it-qat | `UD-Q4_K_XL` | auto-fit | 36/36 | 1388 | 1.96 | 172.58 | 39.81 |
| Gemma-4-E2B-it-qat | `UD-Q4_K_XL` | auto-fit + MTP | 36/36 | 1458 | 2.15 | 181.15 | **44.45** |
| Gemma-4-E4B-it | `UD-Q4_K_XL` | auto-fit | 43/43 | 3306 | 3.02 | 57.77 | **18.04** |
| Gemma-4-E4B-it | `UD-Q4_K_XL` | auto-fit + MTP | 43/43 | 3413 | 3.25 | 59.62 | 16.64 |
| Gemma-4-E4B-it | `UD-Q8_K_XL` | auto-fit | 26/43 | 3729 | 6.42 | 33.39 | 5.29 |
| Gemma-4-E4B-it | `UD-Q8_K_XL` | auto-fit + MTP | 25/43 | 3704 | 6.88 | 33.10 | 5.41 |

- Studio's default variant for E2B/E4B is `UD-Q4_K_XL`; the `UD-Q8_K_XL` rows are forced for a same-quant comparison with LM Studio and llama.cpp. The Q4 rows are not same-quant comparisons against those Q8 results.
- The E4B `UD-Q8_K_XL` rows switch to `--fit on --fit-target 512`, so only 26/43 layers (no MTP) or 25/43 layers (MTP) fit on the GPU.
- MTP acceptance in Studio: E2B Q4 65.0% (mean accepted length 2.29), E2B Q8 69.7% (2.38), E2B QAT 67.3% (2.33), E4B Q4 61.3% (2.23), E4B Q8 58.2% (2.16).
- Studio MTP vs no drafter: E2B Q4 30.12 vs 33.17; E2B Q8 24.93 vs 25.37; E2B QAT 44.45 vs 39.81; E4B Q4 16.64 vs 18.04; E4B Q8 5.41 vs 5.29.

---

## 12. Colibri 2.4.0 (Vulkan) — other models

**Engine:** Colibri 2.4.0, engines `qwen36` (for `qwen35`) and `inkling` (for `inkling2_loop`), built with `ARCH=native VK=1`.
**Models:** imported in link mode. Nemotron-3.5-Bolt-E4B and all three Gemma 4 models (`gemma4`), plus Muse-Glimmer-1.5-30B (`muse-glimmer`), are not supported by this build. `coli import` rejects `gemma4`.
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

- Inkling: first (cold) request ~49 s; after warmup, decode 6.38–6.68 tok/s (ctx 4096). At ctx 8192 speed is unstable: 4.4–6.8 tok/s.
- Qwen3.5: the models have no MTP head; decoding runs without drafts.

---

## 13. Colibri model choice on this machine

### Measured Colibri candidates

The measured `UD-IQ1_S` is the locally imported GGUF; the catalog's own Qwen4 entries are `UD-Q4_K_XL` and GSQ-RCO `IQ3_XXS`.

| Model | Quant | ctx | Placement | VRAM, MiB | RAM, GiB | Decode, tok/s |
|---|---|---:|---|---:|---:|---:|
| Qwen4-35B-A3B | `UD-IQ1_S` | 4096 | 40/40 dense on GPU + expert tier, MTP off | 2982 | ~9.1 | **13.7** |
| Inkling-2-Mini | `UD-Q2_K_XL` | 4096 | 699 experts in VRAM, 113 slots/layer in RAM | 3285 | ~8.3 | 6.38–6.68 |
| Qwen3.5-9B | `Q6_K` | 4096 | 15/32 layers on GPU, 17 on CPU | 2972 | 7.5 | 3.38–3.40 |
| Qwen3.5-4B | `BF16` | 4096 | 12/32 layers on GPU, 20 on CPU | 2972 | 11.4 | 2.17–2.20 |

### Complete Colibri 2.4.0 catalog output for this machine

`./start-here.sh --list` printed the 29 entries below. The speed column is Colibri's estimate, not a measurement from this test.

| Model id | Size | Speed / status | Placement / budget |
|---|---:|---|---|
| `inkling2-mini-iq2` | 9 GB | ~8.1 tok/s Vulkan | the dense part and 0 GB of experts on the card, 7 GB in RAM |
| `bonsai-4b` | 1 GB | ~55.4 tok/s Vulkan | every weight on the card (1 of 2 GB) |
| `qwen3-coder-q3` | 14 GB | ~6.1 tok/s Vulkan | the dense part and 1 GB of experts on the card, 12 GB in RAM |
| `flint-q3` | 18 GB | ~5.53 tok/s Vulkan | the dense part and 0 GB of experts on the card, 11 GB in RAM, the rest from the disk |
| `flint` | 25 GB | ~3.24 tok/s Vulkan | the dense part and 0 GB of experts on the card, 11 GB in RAM, the rest from the disk |
| `bonsai-9b` | 3 GB | ~1.6 tok/s Vulkan | every weight in RAM (3 of 13 GB), the CPU |
| `qwen3-coder` | 18 GB | ~3.02 tok/s Vulkan | the dense part and 1 GB of experts on the card, 12 GB in RAM, the rest from the disk |
| `qwen4-35b-iq3` | 38 GB | ~2.13 tok/s Vulkan | the dense part and 10 GB of experts in RAM, the rest from the disk |
| `qwen38-27b-iq2` | 9 GB | ~1.1 tok/s Vulkan | every weight in RAM (9 of 13 GB), the CPU |
| `qwen3-coder-30b` | 19 GB | ~2.44 tok/s Vulkan | the dense part and 0 GB of experts on the card, 11 GB in RAM, the rest from the disk |
| `qwen4-35b` | 37 GB | ~1.35 tok/s Vulkan | the dense part and 10 GB of experts in RAM, the rest from the disk |
| `qwen36-35b` | 23 GB | ~1.22 tok/s Vulkan | the dense part and 10 GB of experts in RAM, the rest from the disk |
| `bonsai-27b` | 8 GB | ~0.5 tok/s Vulkan | every weight in RAM (8 of 13 GB), the CPU |
| `inkling2-mini` | 18 GB | ~0.95 tok/s Vulkan | the dense part and 10 GB of experts in RAM, the rest from the disk |
| `qwen38-flash-next-iq3` | 88 GB | ~0.71 tok/s Vulkan | the dense part and 4 GB of experts in RAM, the rest from the disk |
| `qwen38-flash-next-iq2xs` | 80 GB | ~0.73 tok/s Vulkan | the dense part and 4 GB of experts in RAM, the rest from the disk |
| `deepseek-v4-flash-reap` | 85 GB | ~0.18 tok/s CPU | the dense part and 5 GB of experts in RAM, the rest from the disk |
| `qwen-image-2.1-turbo` | 32 GB | tight | runs with a small expert cache (needs 12 GB, runs best with 18 GB) |
| `qwen-image-2.1` | 33 GB | tight | runs with a small expert cache (needs 12 GB, runs best with 18 GB) |
| `qwen38-27b` | 18 GB | needs-ram | needs 20 GB of RAM (dense part 17 GB plus the expert cache); this machine has 16.6 GB |
| `deepseek-v4-flash` | 167 GB | needs-ram | its dense part (19 GB) does not fit in RAM |
| `mimo-v2.6-flash` | 172 GB | needs-ram | needs 32 GB of RAM (dense part 24 GB plus the expert cache); this machine has 16.6 GB |
| `qwen38-flash-next` | 186 GB | needs-ram | needs 24 GB of RAM (dense part 8 GB plus the expert cache); this machine has 16.6 GB |
| `glm-5.3` | 419 GB | needs-disk | needs 430 GB free for the download; 239 GB free there |
| `glm-5.2` | 429 GB | needs-disk | needs 440 GB free for the download; 239 GB free there |
| `inkling` | 514 GB | needs-ram | needs 120 GB of RAM (dense part 49.4 GB plus the expert cache); this machine has 16.6 GB |
| `mimo-v2.6-pro` | 564 GB | needs-ram | needs 54 GB of RAM (dense part 32.4 GB plus the expert cache); this machine has 16.6 GB |
| `kimi-k3` | 1561 GB | needs-ram | needs 32 GB of RAM (dense part 20 GB plus the expert cache); this machine has 16.6 GB |
| `kimi-k3.1-pro` | 1561 GB | needs-ram | needs 32 GB of RAM (dense part 20.2 GB plus the expert cache); this machine has 16.6 GB |

### Recommendation

**Qwen4-35B-A3B `UD-IQ1_S` in Colibri 2.4.0 with MTP off** is the recommended balance on this machine: **13.7 tok/s**, 2982 MiB VRAM, ~9.1 GiB RSS, ctx 4096. It is the only 35B-class model measured above 10 tok/s on this GPU; the Qwen4-35B-A3B family also has the highest catalog capability rank among models that fit this machine: its catalog entries are rank 41 (`UD-Q4_K_XL`) and 40 (`IQ3_XXS`), versus Inkling-2-Mini 30 (`UD-Q4_K_XL`) and 25 (`UD-IQ2_XXS`), Qwen3-Coder-30B-A3B `UD-Q3_K_XL` 18, and Ternary-Bonsai-2-4B 12. Catalog rank is Colibri's own capability heuristic, not an accuracy score.

No answer-accuracy benchmark was run in this test, and `UD-IQ1_S` is a 1-bit expert quant. The measured fallback is **Inkling-2-Mini `UD-Q2_K_XL`** at 6.4–6.7 tok/s. The higher-precision Qwen4-35B-A3B option in the catalog is **GSQ-RCO `IQ3_XXS`** (3.25 bits/weight, 14 GB of weights, 38 GB download; ISTA-DASLab reports 99.6% of the base model's task average): Colibri estimates ~2.13 tok/s for it on this machine, and it was not measured here. `UD-Q4_K_XL` is estimated at ~1.35 tok/s and was not measured here.

---

## 14. Summary across all models

| Model | Best result | VRAM, MiB | Decode, tok/s | Best without draft, tok/s |
|---|---|---:|---:|---:|
| Gemma-4-E2B-it-qat | Unsloth Studio Vulkan, auto-fit, `UD-Q4_K_XL` + `draft-mtp` (`n-max 2`) | 1458 | **44.45** | 42.20 |
| Gemma-4-E2B-it | llama.cpp 13729 Vulkan, auto-fit, `UD-Q8_K_XL`, ctx 4096 | 2814 | **25.40** | 25.40 |
| Gemma-4-E4B-it | Unsloth Studio Vulkan, auto-fit, `UD-Q4_K_XL` | 3306 | **18.04** | 18.04 |
| Qwen4-35B-A3B | Colibri, dense chain + expert tier, MTP off | 2982 | **13.7** | 13.7 |
| Nemotron-3.5-Bolt-E4B | llama.cpp 13171 Vulkan + `draft-dflash` | 3337 | **9.87** | 8.99 |
| Inkling-2-Mini | LM Studio CUDA, fit512 | 3393 | **7.93** | 7.93 |
| Qwen3.5-9B | llama.cpp 13171 Vulkan, fit512, ctx 8192 | 3693 | **5.61** | 5.61 |
| Qwen3.5-4B | llama.cpp 13171 Vulkan, fit512, ctx 4096 | 3748 | **4.13** | 4.13 |
| Muse-Glimmer-1.5-30B | llama.cpp 13171 Vulkan, fit512, ctx 8192 | 3743 | **1.19** | 1.19 |

- Qwen3.5-4B/9B: Colibri is slower than llama.cpp (2.2 / 3.4 vs 4.1 / 5.6 tok/s); only 12/15 of 32 layers fit on the GPU.
- Nemotron: `draft-dflash` adds +1.0–2.0 tok/s over the run without a drafter.
- Inkling: `draft-dspark` is slower (5.42 vs 7.18–7.44 tok/s); Colibri gives 6.4–6.7 tok/s at ctx 4096.
- Muse-Glimmer: only llama.cpp Vulkan works (1.11–1.19 tok/s); with `draft-dflash` it is slower (0.59 tok/s).
- Gemma-4-E2B-it-qat: Unsloth Studio with MTP `n-max 2` gives 44.45 tok/s; without a drafter, LM Studio CUDA auto-fit gives 42.20 tok/s, Studio gives 39.81 tok/s, and llama.cpp 13729 gives 40.41 tok/s (its `draft-mtp` gives 30.32 tok/s).
- Gemma-4-E2B-it: llama.cpp 13729 auto-fit with `UD-Q8_K_XL` gives 25.40 tok/s; Studio with Q8 gives 25.37 tok/s and LM Studio CUDA `fit512` gives 24.57 tok/s. Studio with `UD-Q4_K_XL` gives 33.17 tok/s without MTP and 30.12 tok/s with MTP. Adding `mmproj` in LM Studio lowers Q8 decode to 17.90 tok/s.
- Gemma-4-E4B-it: Studio auto-fit with `UD-Q4_K_XL` gives 18.04 tok/s (43/43 layers); with MTP it gives 16.64 tok/s. At `UD-Q8_K_XL`, LM Studio CUDA `fit512` gives 6.92 tok/s, Studio gives 5.29 tok/s (5.41 with MTP), and llama.cpp 13729 gives 5.27 tok/s without a drafter and 6.03 tok/s with `draft-mtp`.
- Colibri 2.4.0: `gemma4` is not supported, so the three Gemma 4 models were benchmarked with LM Studio CUDA, llama.cpp Vulkan, and Unsloth Studio only.
