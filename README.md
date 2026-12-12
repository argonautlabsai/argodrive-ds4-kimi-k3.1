<p align="center"><a href="https://argonautlabs.ai/"><img src="tools/kimi-k3/images/argodrive-mark.svg" width="112" alt="Argonaut Labs"></a></p>

# Argodrive DS4 — Kimi K3.1 Pro, DeepSeek V4.1 Flash 1017, Qwen 4, Qwen3.8-Flash-Next and Amazon Ergo

Run Kimi K3.1 Pro (2.8T) and DeepSeek V4.1 Flash 1017 locally, on one or two NVIDIA RTX PRO 6000 cards or on a MacBook Pro
M5 Max, with the experts streamed from NVMe drives, and run Qwen3.8-Flash-Next on one or two RTX PRO 6000 cards. On
two cards Kimi decodes at 5.55 tok/s with a small drafter, and DeepSeek writes JSON at 111 tok/s with its own.
Qwen3.8-Flash-Next fits one card; with both cards working on every token (tensor parallel) it decodes at 203 tok/s
with its own drafter, and at 476 when most of the answer is a copy of the prompt. The engine is built on Salvatore
Sanfilippo's [ds4](https://github.com/antirez/ds4) and includes the CUDA and Metal ports, the expert caches and the
weight-preparation tools. It is a source release: model weights, drivers and build tools are separate.

**Qwen 4 (Qwen4-35B-A3B), released 3 December, updated 5 December.** It runs on the same Qwen path as
Qwen3.8-Flash-Next, from llama.cpp's 4-bit file with its values unchanged, in an `--exact` mode (FP32-accurate prompt
pass and generation), and now reads images (`--vision`, on CUDA and Apple Metal). One RTX PRO 6000 generates 233 tok/s
and two 261, 365 with the model's MTP drafter in full tensor parallelism and 754 when the answer copies the prompt;
llama.cpp on the same file and cards does 191 and 188. **Full tensor parallelism**: each card holds only its own heads
and experts, 10.8 GiB of weights, so the model also runs on two 24 GB cards. A MacBook Pro M5 Max generates 105 tok/s
(llama.cpp 97.7). The same output bit for bit in every card mode. [Results](#results),
[how to run it](tools/qwen4/README.md), [what changed](tools/qwen4/README.md#what-changed-on-5-december-2026),
[images](tools/qwen4/README.md#images), [full tensor parallelism](tools/qwen4/README.md#full-tensor-parallelism).

**New on 3 December 2026: Amazon Ergo (1.1T parameters) on a MacBook Pro and on two RTX PRO 6000.** Our engine runs
the released 583 GiB 4-bit files as they are, with the experts read from NVMe as the router picks them. On two RTX PRO
6000 it generates up to 7.0 tok/s (6.1 from a cold start) and reads a 2,947-token prompt at 76 tok/s; on an M5 Max
with 128 GB it generates 2.4 tok/s with three NVMe drives (1.4 from the internal drive alone). Each engine gives the
same output in every run. Separate programs for now (Metal and CUDA): [results](#results),
[how to run it](tools/ergo/README.md#running), [on NVIDIA cards](tools/ergo/README.md#on-nvidia-cards-cuda).
**4 December: a 2-bit variant**, 391 GiB, the most used 20 % of experts kept as released: 11.3 tok/s from a cold
start, 13.0 repeated, on the same two cards, and **3.1 / 3.3 tok/s on the M5 Max with three drives** (the release:
2.4) ([Hugging Face](https://huggingface.co/argonautlabsai/Ergo-2bit-Argodrive),
[how it is made and measured](tools/ergo/README.md#the-2-bit-variant), [on Apple Metal](tools/ergo/README.md#on-apple-metal)).
To try it: `./download_model.sh ergo-2bit` fetches it and prints the command to run it ([quick start](tools/ergo/README.md#quick-start)).
**6 December: the fastest setting.** The 2-bit variant with an optional 8-bit spine (`--spine q8`, labelled not
exact), the drafter, 52 GiB of host memory for experts and a second drive: **14.9 tok/s from a cold start, 18.7
repeated and 16.1 over a 2,000-token reply** on two RTX PRO 6000 (7.4 on one card); a 2,947-token prompt is read at
74.5 tok/s ([the fastest setting](tools/ergo/README.md#the-fastest-setting)).

## Results

**Amazon Ergo (1.1T, 583 GiB of released safetensors read in place, 535 GiB of them MXFP4 experts). The same output
in every run.**

| Hardware | Workload | Prefill tok/s | Decode tok/s | Date |
|---|---|---|---|---|
| **2× RTX PRO 6000** (192 GB, CUDA), both cards on every token, a RAID 0 of three NVMe drives and a fourth drive | Chat, 65-token prompt, 47 output; drafter with its confidence cut; cold start / the same request repeated | 8.3 / 10.7 | **6.1 / 7.0** | [3 Dec](tools/ergo/README.md#measured-two-rtx-pro-6000-blackwell-max-q-the-model-on-a-raid-0-of-three-pcie-5-nvme-drives) |
| 2× RTX PRO 6000, the RAID only, no drafter | Same | 6.7 / 8.5 | 5.3 / 6.0 | [3 Dec](tools/ergo/README.md#measured-two-rtx-pro-6000-blackwell-max-q-the-model-on-a-raid-0-of-three-pcie-5-nvme-drives) |
| **2× RTX PRO 6000, the 2-bit variant, the fastest setting** (8-bit spine, drafter, 52 GiB host tier, two drives) | Chat, cold / repeated; a 2,000-token reply | 10.4 (2,947-token prompt: 74.5) | **14.9 / 18.7; 16.1** | [6 Dec](tools/ergo/README.md#the-fastest-setting) |
| 1× RTX PRO 6000, the same setting | Chat, cold / repeated | 10.3 (2,947-token prompt: 51.0) | 7.4 / 7.5 | [6 Dec](tools/ergo/README.md#the-fastest-setting) |
| 2× RTX PRO 6000 | Long prompt, 2,947 tokens | **76.0** | – | [3 Dec](tools/ergo/README.md#measured-two-rtx-pro-6000-blackwell-max-q-the-model-on-a-raid-0-of-three-pcie-5-nvme-drives) |
| 1× RTX PRO 6000 (96 GB, CUDA) | Chat as above, cold / repeated; long prompt, 2,947 tokens | 6.7 / 7.0; 51.5 | 2.9 / 3.1 | [3 Dec](tools/ergo/README.md#measured-two-rtx-pro-6000-blackwell-max-q-the-model-on-a-raid-0-of-three-pcie-5-nvme-drives) |
| **MacBook Pro M5 Max** (128 GB, Metal), internal SSD and two Thunderbolt NVMe drives | Chat, 65-token prompt, 47 output, from a cold start; 60 GiB of experts in memory | 4.1 | **2.40–2.41** | [3 Dec](tools/ergo/README.md#measured-macbook-pro-m5-max-128-gb) |
| MacBook Pro M5 Max, the same three drives | Same; 56 GiB of experts in memory (the default) | 4.1 | 2.32–2.33 | [3 Dec](tools/ergo/README.md#measured-macbook-pro-m5-max-128-gb) |
| MacBook Pro M5 Max, three drives, **the 2-bit variant** (391 GiB, [Hugging Face](https://huggingface.co/argonautlabsai/Ergo-2bit-Argodrive)) | Same chat, cold / repeated; 60 GiB of experts | 4.9 / 6.1 | **3.14 / 3.27** | [4 Dec](tools/ergo/README.md#on-apple-metal) |
| MacBook Pro M5 Max, internal SSD and one NVMe drive, the 2-bit variant **with the 8-bit spine** (option, not exact) | Same chat, cold / repeated; 78 GiB of experts (60 without the spine: 2.71 / 2.83) | 4.6 / 6.3 | **3.32 / 3.50** | [6 Dec](tools/ergo/README.md#an-8-bit-spine-optional-not-exact) |
| MacBook Pro M5 Max, internal SSD and one Thunderbolt NVMe drive | Same; 56 GiB | 3.3 | 1.90–1.91 | [3 Dec](tools/ergo/README.md#measured-macbook-pro-m5-max-128-gb) |
| MacBook Pro M5 Max, internal SSD only | Same; 56 GiB | 2.5 | 1.40 | [3 Dec](tools/ergo/README.md#measured-macbook-pro-m5-max-128-gb) |
| MacBook Pro M5 Max | A token whose experts are already in memory | – | 5.4 | [3 Dec](tools/ergo/README.md#measured-macbook-pro-m5-max-128-gb) |

Each line measured twice. The model is larger than the machine: a generated token reads its missing experts from
the drives (about 7 GiB on the Mac, 3.8 GiB on two cards), which is most of its time. The engines are separate programs
(`ds4-ergo` on Metal, `ds4-ergo-cuda` on NVIDIA cards) with a chat command and an OpenAI-style endpoint over them;
the model's drafter is built into the CUDA engine. Both are checked against our CPU reference, which follows the
published `transformers` implementation. Scored against Amazon's hosted Ergo on the ds4 project's test (112 prompts,
2,591 answer tokens), the CUDA engine with the released files picks the hosted model's first-choice answer token
98.7 % of the time (answer perplexity 1.058 against the hosted model's 1.040), the 2-bit variant 96.7 % (1.140)
([2-bit variant](tools/ergo/README.md#the-2-bit-variant)). On one test reply the
Metal engine parts from the reference where the reference's choice is clear; the CUDA engine does not (details in the
[Ergo README](tools/ergo/README.md#checks)). What was measured,
tried and left out: [Ergo README](tools/ergo/README.md).

**Kimi K3.1 Pro (2.8T, 1.45 TB of experts streamed from NVMe). Same output as plain decoding.**

| Hardware | Workload | Prefill tok/s | Decode tok/s | Date |
|---|---|---|---|---|
| **2× RTX PRO 6000** (192 GB, CUDA) | Raw text, 6 prompt / 512 output, Qwen drafter | – | **5.54–5.56** | [25 Nov](tools/kimi-k3/README.md#experts-placed-by-measured-disk-reads-25-november-2026-evening) |
| 2× RTX PRO 6000 | Same, drafts copied from context (no draft model) | – | 3.71 | [24 Nov](tools/kimi-k3/README.md#copy-drafts-images-and-both-cards-on-every-layer-24-november-2026) |
| 2× RTX PRO 6000 | Chat / code question, 256 output, Qwen drafter | – | 3.04 / 2.85–2.86 | [25 Nov](tools/kimi-k3/README.md#experts-placed-by-measured-disk-reads-25-november-2026-evening) |
| 2× RTX PRO 6000 | Long prompt, 21,873 tokens | **194** | 1.90 | [25 Nov](tools/kimi-k3/README.md#long-prompts-layer-by-layer-25-november-2026) |
| 1× RTX PRO 6000 (96 GB, CUDA) | Raw text, Qwen drafter / 6,769-token prompt | 120 | 3.87 | [19 Nov](tools/kimi-k3/README.md#two-cards-19-november-2026) / [11 Nov](tools/kimi-k3/README.md#wider-drafter-blocks-and-long-prompt-read-ahead-11-november-2026) |
| MacBook Pro M5 Max (128 GB, Metal) | Raw text, Qwen drafter / 512-token prompt | 9.0–10.4 | 2.49 | [11 Nov](tools/kimi-k3/README.md#apple-silicon-metal) |

Prefill "–" = prompt too short to measure meaningfully. All runs, settings and older results: [Kimi README](tools/kimi-k3/README.md).
Equivalence to Moonshot’s reference implementation remains unvalidated.

**DeepSeek V4.1 Flash 1017 (501.6 GB, MXFP4 experts streamed from NVMe). Same output with or without the drafter.**

| Hardware | Workload | Prefill tok/s | Decode tok/s | Date |
|---|---|---|---|---|
| **2× RTX PRO 6000** (192 GB, CUDA) | 6,051-token prompt, 600-token JSON answer, DSpark drafter | 1,688–1,701 | **111.2–111.9** | [22 Nov](tools/deepseek-v41/README.md#prompts-of-6000-tokens-22-november-afternoon) |
| 2× RTX PRO 6000 | Same, no drafter | **1,717–1,727** | 79.9–80.5 | [22 Nov](tools/deepseek-v41/README.md#prompts-of-6000-tokens-22-november-afternoon) |
| 1× RTX PRO 6000 (96 GB, CUDA) | 1,556-token prompt | 114.5 | 21.0 | [18 Nov](tools/deepseek-v41/README.md#cuda-two-gpus-the-layers-split-between-them) |
| MacBook Pro M5 Max (128 GB, Metal) | 512-token prompt, 200 output, three drives | 72.8 | 22.5 | [13 Nov](tools/deepseek-v41/README.md#the-current-numbers-13-november-2026) |

All runs, switches and older results: [DeepSeek README](tools/deepseek-v41/README.md). For readers:
[Kimi K3.1 Pro on one and two GPUs](https://argonautlabs.ai/research/kimi-k31-single-gpu.html) and
[DeepSeek V4.1 Flash at 111 tokens per second on two GPUs](https://argonautlabs.ai/research/deepseek-v41-two-gpus.html).

**Qwen 4 (Qwen4-35B-A3B, llama.cpp's 37 GB Q4_K_M file, weights resident). `--exact`; the same output in every card
mode and with every drafter (tested on RTX PRO 6000 and M5 Max).**

| Hardware | Workload | Prefill tok/s | Decode tok/s | Date |
|---|---|---|---|---|
| **2× RTX PRO 6000** (192 GB, CUDA) | Code rewrite, 2,000 output, MTP + lookup drafters (both cards on every token) | – | **753.9** | [5 Dec](tools/qwen4/README.md#results) |
| 2× RTX PRO 6000, full tensor parallelism | Same, MTP drafter / no drafter | – | **364.8** / 249.3 | [5 Dec](tools/qwen4/README.md#full-tensor-parallelism) |
| 2× RTX PRO 6000 | Decode at 2K of context; a 32K prompt | **5,270** | **260.8** | [5 Dec](tools/qwen4/README.md#results) |
| 1× RTX PRO 6000 (96 GB, CUDA) | Code rewrite, MTP + lookup / MTP / no drafter | – | 524.8 / 297.8 / 228.8 | [5 Dec](tools/qwen4/README.md#results) |
| 1× RTX PRO 6000 | Decode at 2K of context; a 2K prompt | 2,556 | 232.7 | [5 Dec](tools/qwen4/README.md#results) |
| **MacBook Pro M5 Max** (128 GB, Metal) | Code rewrite, MTP + lookup / MTP / no drafter | – | **246.8** / 128.3 / 100.5 | [4 Dec](tools/qwen4/README.md#macbook-pro-m5-max-128-gb-metal) |
| MacBook Pro M5 Max | Decode at 2K of context; a 2K prompt | 1,385 | **105.0** | [4 Dec](tools/qwen4/README.md#macbook-pro-m5-max-128-gb-metal) |

Medians of three runs. llama.cpp on the same file: 191.3 tok/s on one card, 188.0 on two (`-sm layer`), 97.7 on the
Mac (tg128).

**Qwen3.8-Flash-Next (165 GiB Q4 pack, weights resident in VRAM). Same output as plain decoding on one card.**

| Hardware | Workload | Prefill tok/s | Decode tok/s | Date |
|---|---|---|---|---|
| **2× RTX PRO 6000** (192 GB, CUDA) | Code rewrite, 2,863 output, MTP + lookup drafters | – | **475.7** | [2 Dec](tools/qwen38/README.md#results-2-december-2026) |
| 2× RTX PRO 6000 | Same, MTP drafter / no drafter | – | 262.6 / 173.0 | [2 Dec](tools/qwen38/README.md#results-2-december-2026) |
| 2× RTX PRO 6000 | 23,936-token prompt, 512-token summary, MTP drafter / no drafter | 7,460 | 202.8 / 171.7 | [2 Dec](tools/qwen38/README.md#results-2-december-2026) |
| 2× RTX PRO 6000, layers split | Same prompt, MTP drafter | **7,492** | 177.7 | [2 Dec](tools/qwen38/README.md#the-layer-split) |
| 1× RTX PRO 6000 (96 GB, CUDA) | Code rewrite, MTP + lookup / MTP / no drafter | – | 318.3 / 212.4 / 143.6 | [2 Dec](tools/qwen38/README.md#results-2-december-2026) |
| 1× RTX PRO 6000 | 23,936-token prompt, summary, MTP drafter / no drafter | 5,136 | 163.9 / 143.8 | [2 Dec](tools/qwen38/README.md#results-2-december-2026) |

Medians of three runs; a short prompt's prefill is "–".

All runs, the card modes and the switches: [Qwen README](tools/qwen38/README.md).

<p align="center"><img src="tools/kimi-k3/images/workstation.jpg" width="760" alt="Inside the workstation: two NVIDIA RTX PRO 6000 Blackwell cards above a Hyper M.2 x16 Gen5 card"></p>
<p align="center"><em>The workstation behind these numbers: two RTX PRO 6000 Blackwell cards (96 GB each) above an M.2 card for the NVMe drives.</em></p>

## Get started

**Kimi K3.1 Pro:** the [installation guide](https://argonautlabs.ai/guides/install-kimi-k31.html) covers the build, the
weight download and preparation, the first run and troubleshooting; switches and tools are in the
[Kimi README](tools/kimi-k3/README.md). **DeepSeek V4.1 Flash 1017:** the model file, the streaming switches and the
two-card setup are in the [DeepSeek README](tools/deepseek-v41/README.md). **Qwen3.8-Flash-Next:** the download, the
commands for one card, both cards and the layer split, and the switches are in the
[Qwen README](tools/qwen38/README.md). **Qwen 4:** the download, the one-line
relayout of llama.cpp's file and the commands are in the [Qwen 4 README](tools/qwen4/README.md). **Amazon Ergo:** on a Mac with 128 GB, `make ergo-ref ds4-ergo` builds the
CPU reference and the Metal engine, which read the released shards where they are, and
`python3 tools/ergo/ergo_chat.py MODEL_DIR "your question"` asks the model; on Linux with NVIDIA cards
`make ds4-ergo-cuda` builds the CUDA engine, and `--engine ./ds4-ergo-cuda` points the chat command at it; the rest is
in the [Ergo README](tools/ergo/README.md#running). No separate ds4 install or Argodrive Mac app is needed.

    git clone --branch main https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1.git
    cd argodrive-ds4-kimi-k3.1
    make ds4 CUDA_ARCH=sm_120      # on a Mac with Apple silicon: make ds4

Run Qwen3.8-Flash-Next on two cards, with both drafters (leave out the two `DS4_CUDA_` variables and the `--gpu`
options for one card):

    ./download_model.sh qwen38-q4k
    DS4_CUDA_STREAM_SPLIT=auto DS4_CUDA_TP2=1 DS4_QWEN4_COPY=1 ./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf \
        --gpu-devices 0,1 --gpu-vram auto --ctx 32768 --mtp --prompt-file P -n 512

Qwen needs the 165 GiB Q4 file and one 96 GB card: 70 GiB of weights stay in VRAM and the 95 GiB n-gram table is read
from NVMe. A second card makes it faster.

What Kimi needs:

- 1.45 TB of experts (82,432 MXFP4 files, exactly as in Moonshot's checkpoint, not re-quantized) and a 62 GB Q8_0 spine
  for the other weights; fp32 activations, no expert skipping.
- About 1.5 TB of NVMe to run (one drive is enough; more drives decode faster) and about 3.5 TB free to prepare the
  weights.
- Tested on one or two RTX PRO 6000 (96 GB each) with 70–87 GiB of host RAM, and on a MacBook Pro M5 Max with 128 GB.
  These are the tested setups, not minimum requirements.

## The code

Kimi starts in [`ds4_kimi_k3.c`](ds4_kimi_k3.c) and [`ds4_kimi_k3.h`](ds4_kimi_k3.h); the [server](ds4_k3_serve.c) and
[draft verification](ds4_k3_draft.cuh) are in the `ds4_k3_*` files, and the Metal port is
[`ds4_metal_k3.inc`](ds4_metal_k3.inc) with [`metal/k3.metal`](metal/k3.metal). DeepSeek V4.1 Flash runs on ds4's own
engine with this fork's streaming switches. Qwen3.8-Flash-Next runs on ds4's Qwen graph; the two-card modes, the
lookup drafter and CUDA expert streaming are in [`ds4.c`](ds4.c), [`ds4_cuda.cu`](ds4_cuda.cu) and
[`ds4_qwen4_cuda.cuh`](ds4_qwen4_cuda.cuh). Amazon Ergo is on its own for now: [`ds4_ergo.h`](ds4_ergo.h) reads the
released safetensors and holds the model's arithmetic, [`ds4_ergo_metal.m`](ds4_ergo_metal.m) is the Metal engine,
[`ds4_ergo_cuda_host.c`](ds4_ergo_cuda_host.c) with [`ds4_ergo_cuda.cu`](ds4_ergo_cuda.cu) the CUDA engine,
[`ds4_ergo_dspark.h`](ds4_ergo_dspark.h) the model's drafter, and [`tools/ergo`](tools/ergo) has the CPU reference,
the tokenizer, the chat command and the API server. The default branch is `main`; for a fixed reproduction target use a release
tag, [k31-cuda-20261125](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1/tree/k31-cuda-20261125) on CUDA or
[k31-metal-20261111](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1/tree/k31-metal-20261111) on a Mac.
[Updating an old `kimi-k3` clone](tools/kimi-k3/BRANCH-MIGRATION.md).

## Credits

Built on [Salvatore Sanfilippo’s ds4](https://github.com/antirez/ds4); the Kimi port started from its commit c97964b. The
Qwen3.8 kernels include Tom Fairfield's work from [fairfieldt/ds4](https://github.com/fairfieldt/ds4) (MIT). The original
README, model instructions and acknowledgements are in [UPSTREAM_README.md](UPSTREAM_README.md), and the
[license](LICENSE) is unchanged.
