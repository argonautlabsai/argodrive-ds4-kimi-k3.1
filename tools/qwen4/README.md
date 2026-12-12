# Qwen 4 (Qwen4-35B-A3B)

Qwen released [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on 3 December 2026: a mixture of experts with
35 billion parameters, about 3.8 billion used by a token, 40 layers (three gated delta-net layers, then one attention
layer, repeated), 256 routed experts of which a token uses 8, hyper-connections, an n-gram table, a multi-token
prediction (MTP) block and a 1M-token context. It is the architecture of Qwen3.8-Flash-Next (`qwen4exp`) at smaller
widths, so it runs on the same DS4 path: the [Qwen3.8 README](../qwen38/README.md) describes the engine, the two-card
modes and the drafters, and this page what is new for Qwen 4 and what was measured.

We run llama.cpp's 4-bit file from [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).
Its values are the reference: nothing is re-quantized.

## Getting the model ready

**ggml-org replaced its files on 7 December** (revision `a13293c9`): the Q4_K_M model now comes in three parts, the
MTP block only in Q4_0, Q8_0 or BF16, and the n-gram table is stored in IQ4_NL, which the engine does not read
(`qwen4_gguf_repack.py` now says so instead of stopping with `KeyError: 20`). So take the n-gram table from Qwen's
original BF16 weights. These steps were reported and tested on an Apple M1 Max in
[Discussion #10](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1/discussions/10):

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf \
    Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir qwen4
llama-gguf-split --merge qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
# the n-gram rows in BF16: shards 1-11 and 33 of Qwen/Qwen4-35B-A3B and its index (about 13 GB)
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir qwen4/hf-src \
    --include "model.safetensors.index.json" "model-0000[1-9]-of-00033.safetensors" "model-0001[01]-of-00033.safetensors" \
    "model-00033-of-00033.safetensors"
python3 gguf-tools/qwen4_native_ngrams.py --model qwen4/Qwen4-35B-A3B-Q4_K_M.gguf --source qwen4/hf-src \
    --output qwen4/Qwen4-35B-A3B-Q4_K_M-bf16ngram.gguf --source-revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
    --source-repository Qwen/Qwen4-35B-A3B
python3 gguf-tools/qwen4_gguf_repack.py --model qwen4/Qwen4-35B-A3B-Q4_K_M-bf16ngram.gguf \
    --mtp qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf --out qwen4/Qwen4-35B-A3B-Q4_K_M-ds4.gguf --bf16 keep
```

The result is a 63.3 GB file (the n-gram table in BF16 is the larger part; the engine reads its rows from the drive).
The figures on this page were measured with ggml-org's earlier single file, `Qwen4-35B-A3B-Q4_K_M.gguf` (36.0 GB, its
n-gram table in Q5_0, which the engine reads as it is) with `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (1.29 GB), revision
`13973011`, which ggml-org no longer serves. With today's files the n-gram rows are Qwen's own BF16 values and the MTP
block is Q8_0, so speeds may differ a little; `--exact` still gives plain decoding's output for the file you run.

`qwen4_gguf_repack.py` changes the layout, not the numbers: every quantized tensor is copied byte for byte,
llama.cpp's merged projections (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) are split back into their
parts by rows, the BF16 weights stay BF16 (`--bf16 keep`), the n-gram table moves to the end of the file (the engine
reads its rows from the drive), and the MTP block is appended. Each tensor is checked against the source after it is
written.

## Running it

```sh
make ds4 ds4-server ds4-bench CUDA_ARCH=sm_120     # on a Mac with Apple silicon: make ds4 ds4-server ds4-bench
./ds4 -m qwen4/Qwen4-35B-A3B-Q4_K_M-ds4.gguf --exact --temp 0 --ctx 32768 -p "..."
# both cards, every weight on both, the second card helping on every token:
DS4_CUDA_STREAM_SPLIT=auto DS4_CUDA_TP2=1 ./ds4 -m ... --exact --gpu-devices 0,1 --gpu-vram auto ...
# drafters: --mtp (the model's MTP block); DS4_QWEN4_COPY=1 adds the lookup drafter (copies from the context)
# the API: /v1/models lists qwen4-35b-a3b and its -chat (thinking off) and -reasoner aliases; a request may name any model
./ds4-server -m qwen4/Qwen4-35B-A3B-Q4_K_M-ds4.gguf --exact --ctx 32768
```

`--exact` is the setting every figure below uses (new for Qwen 4):

| setting | prompt pass | generation |
|---|---|---|
| default | expert products from half-precision tiles: fastest, **not exact** (it leaves the FP32 result: top-1 changes at 2–5 % of prompt positions over 40 layers) | the decode kernels |
| `--quality` | FP32-accurate tiles | slower decode attention as well |
| **`--exact`** | `--quality`'s prompt pass, bit for bit | the default decode kernels, which are FP32-accurate already: identical to `--quality`'s decode up to 128 keys, float-equal beyond |

On Metal, `--exact` also uses FP32 tiles for the experts' prompt products and the FP32 attention kernel for the
prompt's rows (Metal's `--quality` path stages some operands in half precision).

## What changed on 5 December 2026

The text output is the previous release's, bit for bit, in every card mode and with every drafter (the checks are
listed under [full tensor parallelism](#full-tensor-parallelism)).

- **Decode on one card and in the helper mode: 784 kernel launches a token instead of 1,044.** The BF16 residual
  combine folded into the FFN-side norm (also for the MTP verify rows); the K-quant GDN front in one launch, with the
  q/k norm and the output norm inside the scan; the K-quant and BF16 weight rows staged before the dependency wait;
  the router's GEMV and its top-k in one launch; the attention merge computing each split's weight once a head.
  Decode at 2K: 208.7 → 232.7 tok/s on one card, 231.4 → 260.8 with both cards.
- **Full tensor parallelism.** A decode step's experts read the router's ids through each card's expert window (no
  renumbering kernel); the shared expert runs on a side stream beside the routed experts, and the experts' hand-over
  and weighted sum are one kernel; MTP verify and lookup blocks choose their tokens on the cards. The prompt pass
  computes only each card's rows of the dense products (cuBLASLt kernels checked at first use to give the rows of the
  whole product bit for bit), sums the experts by halves of the model width, divides the shared expert and the output
  projections, and runs a card's rows of a weight tile as one product. Decode at 2K 225.9 → 251.3, the code rewrite
  with MTP 319.3 → 364.8, the 32K prompt pass 3,417 → 4,026. An expert placement file (`DS4_QWEN4_FTP_PLACEMENT`, off
  by default) is new.
- **Images** with `--vision` and ggml-org's mmproj ([Images](#images)).
- `ds4-server`'s `/v1/models` names the model `qwen4-35b-a3b` (with `-chat` and `-reasoner`), no longer with
  Qwen3.8-Flash-Next's ids.

## Results

### Two RTX PRO 6000 Blackwell Max-Q (96 GB each), CUDA

`--exact`, greedy, 5 December 2026; the median of three runs, tokens per second of generation. `ds4` command line,
`--ctx 32768`; every run of a prompt gave the same answer, byte for byte (the code rewrite 27 times, the summary 18:
one card, both cards in the helper mode and in full TP, each drafter, three rounds).

| test | one card | both cards, helper | both cards, full TP |
|---|---|---|---|
| code rewrite (2,925-token prompt, 2,000 tokens, thinking off), MTP + lookup | 525 | **754** | 660 |
| code rewrite, MTP | 298 | 302 | **365** |
| code rewrite, no drafting | 229 | **258** | 249 |
| prose summary (3,771-token prompt, 414 tokens), MTP | 264 | 270 | **317** |
| prose summary, no drafting | 227 | **257** | 249 |

`ds4-bench`, decode with the context filled to 2K / 8K / 32K (the prompt in 2,048-row chunks at 8K and 8,192-row
chunks at 32K), and the prompt pass:

| test | one card | both cards, helper | both cards, full TP |
|---|---|---|---|
| decode at 2K / 8K / 32K | 232.7 / 231.9 / 226.4 | **260.8** / 263.5 / 257.5 | 251.3 / 250.4 / 245.2 |
| prompt pass, 2K / 8K / 32K tokens | 2,556 / 2,493 / 2,707 | 2,527 / 4,800 / **5,270** | **3,505** / 3,692 / 4,026 |

llama.cpp on the same file and cards (pinned c59af87, `llama-bench` tg128, `-ngl 99`): 191.3 tok/s on one card,
188.0 with `-sm layer` on both; DS4 `--exact` decodes 22 % faster on one card and 39 % faster on both (at 2K of
context, where llama-bench's tg128 starts from an empty one).

**Why both cards add 12 % and not 2×.** A generated token reads 2.6 GB of weights, about 1.45 ms at the card's
bandwidth, but it is a chain of 784 dependent kernels: a token is 4.3 ms on one card, most of it the chain of
launches. The second card holds every weight and takes whole pieces of a token (the attention queries, half of the
output head and, new for Qwen 4, the shared expert while the first card runs the routed ones), each computed with the
kernel one card would use, so the output is the same bit for bit. The larger Qwen3.8-Flash-Next reads 6.6 GB a token
and gains more from the second card (144 → 172).

### MacBook Pro M5 Max (128 GB), Metal

`--exact`, greedy, 4 December 2026; the median of three runs, tokens per second, the model in memory (unified memory,
128 GB), the page cache warmed before each run.

| test | tok/s |
|---|---|
| decode at 2K / 8K of context | **105.0** / 103.1 |
| prompt pass, 2K / 8K tokens | 1,385 / 1,349 |
| code rewrite (as above), no drafting / MTP / MTP + lookup | 100.5 / 128.3 / **246.8** |
| prose summary (as above), no drafting / MTP | 101.2 / 118.8 |

llama.cpp's Metal build on the same file (`llama-bench` tg128): 97.7 tok/s; DS4 decodes 7 % faster. In the morning of
4 December the same DS4 path decoded at 79.7: the hyper-connections' BF16 projections, the Q6_K mat-vec and the
experts' down projections got kernels of their own, each giving the same output bit for bit. The exact prompt pass
on Metal uses FP32 tiles for the experts and the FP32 attention kernel for the prompt's rows (Metal's `--quality`
tiles stage their operands in half precision).

## Full tensor parallelism

`DS4_QWEN4_FULL_TP=1` divides every layer between the two cards: each card holds only the weights it computes and
computes its share in full, so a model twice the size of one card's memory fits, and two smaller cards can run this
one. Qwen4-35B-A3B fits one card, so the helper mode above stays the default and full TP is an opt-in for capacity.

```sh
DS4_CUDA_STREAM_SPLIT=auto DS4_QWEN4_FULL_TP=1 ./ds4 -m qwen4/Qwen4-35B-A3B-Q4_K_M-ds4.gguf --exact \
    --gpu-devices 0,1 --gpu-vram auto --temp 0 --ctx 32768 -p "..."
# --mtp and DS4_QWEN4_COPY=1 as on one card; ds4-bench takes the same variables and options
```

| piece | how it is divided | each card holds |
|---|---|---|
| GDN layers (30) | by key heads: 8 of 16, with the 16 value heads that read them (value head h reads key head h mod 16) | its rows of the qkv and gate projections, its conv taps, its conv history and recurrent state |
| attention layers (10, and the MTP block's) | by query heads: 8 of 16, with the KV head they read | its rows of the q/gate, k and v projections and that head's KV cache |
| routed experts | whole experts | 128 of 256 (which ones: `DS4_QWEN4_FTP_PLACEMENT`, below) |
| output head | by vocabulary rows | 124,160 of 248,320 |
| everything else | replicated: hyper-connection weights, norms, router, alpha/beta, the indexer, the n-gram layer's projections, the MTP block's own projections, the shared experts and the layers' output projections (`DS4_QWEN4_FTP_OUT_WHOLE=0` divides the latter by rows, `DS4_QWEN4_FTP_SHEXP_BOTH=0` keeps each shared expert on one card) | all of it |
| embedding, n-gram table | on the host, as on one card | — |

Each card holds **10.87 GiB** of weights, 1.01 GiB of them replicated (of the repacked file, 13.1 GiB are the n-gram
table read from the drive and 0.27 GiB the embedding read on the host; 20.7 GiB of weights live on the cards). A
card's rows of a matrix sit back to back in its weight cache under the matrix's own file offset, so the kernels run
on them as on a narrower model.

**Exactness.** Nothing is summed across the cards: every output element is computed whole on one card, with the
kernel one card uses for it, in the one-card order, and the cards hand each other finished pieces.
- Decode: the GEMVs choose their kernel by the whole matrix's row count (as the helper mode does).
- Prompt pass: one card's K-quant projections are cuBLAS FP32 GEMMs, and cuBLAS rounds a half-height GEMM differently
  from the same rows of the whole one. cuBLASLt, though, offers for the whole shape a kernel equal to cublasGemmEx bit
  for bit, and that kernel run on a card's rows alone gives those rows bit for bit. Each card picks it per shape at
  first use and checks it on random data against cublasGemmEx (the whole product, and its halves against the whole);
  a shape without such a kernel falls back to the whole shape's GEMM with only the card's rows unpacked
  (`DS4_QWEN4_FTP_LT=0` forces that).
- Experts: in decode each card sends the other its experts' rows and both form the weighted sum of all eight in the
  one-card order. In a prompt chunk the sum is split by elements: each card sums its half of the model width whole, in
  the same order, and hands the sums over.

**The hand-overs.** A card's kernel writes the rows into the other card's memory through the peer mapping and stores a
counter there once every block has written; the other card holds until the counter arrives (each card is fed by its
own host thread). A layer hands over twice: the GDN or attention heads' output, and the experts' rows. In decode:
- the experts' hand-over and the sum are one kernel (all its blocks resident: a block sends its columns, the grid
  posts, then each block waits and sums);
- the shared expert runs on a side stream of the card that owns it (alternating by layer), beside the routed experts,
  and posts its own card a flag, so the routed rows leave first;
- the rows of an MTP verify or lookup block stay on the cards: each card takes the best of its vocabulary rows and
  only the chosen ids come to the host.
In a prompt chunk the expert down kernel writes the other card's half of the elements straight to it, the shared
expert is split as well (half its FF rows on each card, the SwiGLU halves swapped, then each card its half of the
width), and the output projections are split by rows with the halves exchanged. `DS4_QWEN4_FTP_STATS=1` prints the
hand-overs' sizes and waits every 256 tokens.

**Expert placement.** Which experts a card owns decides how evenly the cards share the experts' work. With the default
halves the cards' expert time differs a lot per layer, and in the same pattern for a given kind of text (a 2K chunk of
the Italian bench prompt: the slower card has 13.6 % more expert work; the faster one waits). `DS4_QWEN4_FTP_PLACEMENT`
names a file with a per-layer order of the experts (the first card owns the first half): the weights are installed in
that order and the router's choices are renamed (one small kernel a layer), so the slots, their weights and the sum are
unchanged and the output is the same. To make one:
```sh
DS4_QWEN4_FTP_ROUTE_COUNTS=counts.txt ds4-bench ... --prompt-file my-calibration-text   # counts the router's choices
python3 tools/qwen4/ftp_placement.py counts.txt placement.txt                           # splits each layer evenly
```
It pays only for text like the calibration text: calibrated on English docs, Italian prose (not the bench text) and C
code, the bench prompt's excess falls to 5.0 % and the prompt pass gains 2–3 % (table below); calibrated on C code
alone, the excess on the Italian bench grows to 15.9 %. Decode loses 1 % to the extra kernel. Off by default.

**Two 24 GB cards.** With each card filled up to 24.00 GiB of free memory by another process, full TP ran the
teacher-forced decode and prompt-pass sets, the 12K prompt and the 2K and 8K bench hashes bit-identical to one card,
using at most 13.0 GiB a card at 8K (measured on 4 December, before this release's changes). Today's `ds4-bench` peaks:
13.1 GiB a card at 8K in 2,048-row chunks, 17.0 GiB at 32K in 8,192-row chunks.

**Larger models.** A card holds the replicated 5 % of the weights and half of the rest. With about 89 GiB of a 96 GB
card left for weights (a 32K context, 8,192-row prompt chunks), two such cards hold a model of this architecture with
up to about 170 GiB of weights on the cards, eight times this file's 20.7 GiB (the n-gram table and the embedding stay
on the host). The layer split holds a little more (about 178 GiB: it replicates nothing) and is the fair comparison for
that case.

`--exact`, greedy, the median of three runs, the RTX PRO 6000 pair above, 5 December 2026:

| test | one card | both cards, helper | layer split | **full TP** | full TP + placement |
|---|---|---|---|---|---|
| weights a card | 20.9 GiB | 20.9 GiB each | 9.5 / 10.1 GiB | **10.87 GiB each** | 10.87 GiB each |
| card memory at 32K (`ds4-bench` peak) | 26.8 GiB | 26.8 GiB each | 15.5 / 16.2 GiB | **17.0 GiB each** | 17.0 GiB each |
| decode at 2K / 8K / 32K | 232.7 / 231.9 / 226.4 | **260.8 / 263.5 / 257.5** | 238.1 / 237.0 / 231.5 | 251.3 / 250.4 / 245.2 | 248.8 / 247.9 / 243.1 |
| prompt pass, 2K / 8K / 32K tokens | 2,556 / 2,493 / 2,707 | 2,527 / **4,800 / 5,270** | 2,583 / 3,921 / 4,289 | **3,505** / 3,692 / 4,026 | 3,593 / 3,769 / 4,140 |
| code rewrite, no drafting | 228.8 | **258.3** | — | 249.3 | — |
| code rewrite, MTP | 297.8 | 301.6 | — | **364.8** | — |
| code rewrite, MTP + lookup | 524.8 | **753.9** | — | 659.8 | — |
| prose summary, no drafting / MTP | 227.3 / 263.7 | **257.0** / 270.1 | — | 248.9 / **317.0** | — |

`ds4-bench` decode with the context filled to 2K / 8K / 32K (the prompt pass in 2,048-row chunks at 8K and 8,192-row
chunks at 32K, as in the table above), and the code rewrite and the summary of the table above through `ds4`; every
run of a test gave the same answer in all modes; the placement is the mixed one above.

**Where it stands.** Decode in full TP is 8 % faster than one card and 4 % slower than the helper mode, which keeps
every weight on both cards and hands over less. Two of the decode changes above, the K-quant GDN front in one launch
and the router's GEMV and top-k in one launch, do not apply in full TP yet: it runs its own GDN front (a card's heads)
and experts' step. With MTP full TP is the fastest of the three (365 against 302 on the code rewrite, 317 against 270 on the
summary): a 2- or 3-row verify step reads more expert bytes, and those are what full TP divides. With the lookup
drafter the helper mode is faster, because it divides a wide block's rows between two cards that hold every weight,
while full TP runs the replicated per-row work (hyper-connections, router, indexer) for all of them on both cards.
The prompt pass is fastest in full TP at 2K and stays below the helper and the layer split from 8K on: they overlap
whole chunks or layers instead of handing over twice a layer.

Switches, all on by default: `DS4_QWEN4_FTP_SIDE`, `_FUSED`, `_SIDE_SELF` (decode), `DS4_QWEN4_FTP_DEVICE_VERIFY`
(MTP), `DS4_QWEN4_FTP_LT`, `_OUT_SPLIT`, `_ESPLIT`, `_PEER_DOWN`, `_SHSPLIT`, `_SHEXP_BOTH`, `_MERGE` (prompt pass);
`=0` turns one off. Off by default: `DS4_QWEN4_FTP_PLACEMENT=file`.

Checked bit-identical to one card `--exact` at the previous release, on this build, on one card, in the helper mode
and in full TP (and in full TP with the placement): decode on the five test sets (3,585 teacher-forced steps, every
row's bytes), the prompt pass of the five sets in 128-row chunks (3,590 rows), a 12K-token prompt with sparse
attention and eight decode steps, `ds4-bench`'s prompt and step hashes at 2K, 8K (2,048-row chunks) and 32K
(8,192-row chunks), and the CLI answers (prose summary and code rewrite; no drafting, MTP, MTP + lookup). An image
request and a text-only request through `ds4-server` give the one-card answers in the helper mode and in full TP, with
and without `--mtp`.

Not supported with full TP yet: session snapshots (save/load), directional steering, `--ssd-streaming`, the MTP draft
vocabulary file (the full head is used), batched sessions. It needs even GDN key, query and KV head counts.
Qwen3.8-Flash-Next's Q8_0 projections would need the 4–32-row tensor-core products chosen by the whole matrix's rows
first.

## Images

Qwen4-35B-A3B sees with the vision tower of Qwen3.8-Flash-Next (Qwen3-VL: 27 layers, 1,152 wide, 16 heads, patches of
16 pixels merged 2 × 2, no deepstack); only its merger's output differs, 2,048 wide for this model. DS4 runs it with
the same CUDA and Metal encoder as Qwen3.8 ([Qwen3.8 vision](../../docs/QWEN38_FLASH_NEXT.md#vision)). The encoder file
is ggml-org's `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (614 MB, ggml-org/Qwen4-35B-A3B-GGUF revision `06c1bf24`):

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir qwen4
./ds4-server -m qwen4/Qwen4-35B-A3B-Q4_K_M-ds4.gguf --exact --ctx 32768 --vision qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf
# the server takes OpenAI image_url parts (PNG or JPEG data URLs) and Anthropic image blocks; the CLI takes /read FILE
```

An image enters the prompt as Qwen 4's chat template and llama.cpp place it: `<|vision_start|>`, one `<|image_pad|>`
per image token, `<|vision_end|>`, where the image part is. Its rows replace those tokens' embeddings, the n-gram layer
hashes `<|image_pad|>` at those positions (the file's `ple.image_token_id`), and the rows take 3D rope positions
(start, start + row, start + column; sections 11/11/10, interleaved); the text after the image continues at the
image's start plus the larger of its rows and columns. An image is resized to multiples of 32 pixels (the HF
processor's smart_resize, rounding as Python does) within 64 and **1,024 image tokens** by default;
`DS4_QWEN4_IMAGE_MAX_TOKENS` raises the cap (llama.cpp's default is 4,096). An mmproj made for the other model (Qwen3.8's
projects to 2,560) is refused when the model loads. With `--vision`, `/v1/models` lists `image` in `input_modalities`.
Text is not affected: a text-only request gives the same answer, byte for byte, with and without `--vision`.

One RTX PRO 6000, `--exact`, 5 December 2026; an A4 page of 1414 × 2000 pixels (JPEG):

| | 1,024-token cap (default) | 4,096-token cap |
|---|---|---|
| image tokens | 988 | 2,728 |
| encoder alone | 85 ms | 365 ms |
| encode with JPEG decoding and resizing | 148 ms | 423 ms |
| time to first token (encode + a 1,039- / 2,779-token prompt pass) | 0.61 s | 1.48 s |
| decode after it | 244 tok/s | 233 tok/s |
| card memory of `ds4-server` (32K context), peak above a server without `--vision` | +1.0 GiB | +1.8 GiB |

The encoder's weights take 0.57 GiB of that; the rest is its working memory, which grows with the largest image
encoded. A 12-megapixel phone photo takes 394 ms to decode and resize on the CPU (0.84 s to the first token).

**Reading test (synthetic invoices).** Invoices made for the test, with invented names, sort codes and account
numbers: a clean A4 page, another page photographed (rotated 4.5°, shaded, noisy, JPEG quality 65), that photo at 12
megapixels, a 1024 × 1440 PNG, and a page sent with its PDF text. Through `ds4-server` with OpenAI `image_url` parts,
greedy, thinking off: the sort code and the account number were exact in all five at both caps (10 of 10), and so were
the supplier, the bank, the invoice number and the total. A bar chart (highest and lowest day) and a table screenshot
(largest amount due) were read correctly; asked which invoices were due on or before 1 December, the model added one
due on 2 December. Two images in one message with a system prompt, and a follow-up turn that adds their figures:
correct.

**A misread.** The 640 × 480 fixture `tests/vision-fixtures/qwen38/orbit.png` ("ORBIT 4729", 300 image tokens) is read
as "ORBIT 47299" by DS4 and by llama.cpp alike: the model's reading of this image with these files, not the engine's.

**Against Transformers and llama.cpp.** On five images that no engine resizes (`orbit.png`, `maple.png`, the chart,
the table and the invoice PNG; 300 to 1,440 image tokens), DS4's image rows agree with Transformers' Qwen3.5 vision
tower, run in FP32 on the CPU with the same Q8_0 weights dequantized, to a worst row cosine of 0.99999 (relative RMS
difference 4e-5 to 1.9e-4). llama.cpp (the pinned c59af87, `llama-mtmd-cli`, the same files) is further from that
reference: median row cosine 0.998–0.9993, 3–14 % of the rows under 0.99, its worst rows at 0.53–0.89, a relative RMS
difference of 6–18 %. Its quantized products take 8-bit activations, as in the text model (above). The greedy answers
of the two engines at a 4,096-token cap: the same text for the chart, the table and the photographed invoice (both
sizes); the same values with other JSON indentation for the invoice PNG; on the clean page, llama.cpp writes the total
without its £ sign; on `orbit.png` both read "47299" in differently worded sentences; on `maple.png` llama.cpp
describes "the flag of the Philippines" and writes "MAPLE8153". On these cards llama.cpp at c59af87 stops with "invalid
argument" in its expert product (`mmq.cu:344`) for any batch of more than one token, so it ran with `-ub 1`.

The two-card modes and `--mtp`, on one image (the clean invoice page) and a text-only request through `ds4-server`:
the helper mode and full TP, each with and without `--mtp`, and one card with `--mtp` give the one-card answers byte
for byte (MTP's drafts at image positions see the `<|image_pad|>` token, which can only change how many drafts are
kept, not the output). On Metal (MacBook Pro M5 Max) the invoices' sort codes and account numbers are read exactly too,
and text answers are bit-identical with and without `--vision`.

## Checks

- **Against a CPU reference.** `ds4 --cpu` decodes the same file with ggml's own dequantization and double sums.
  CUDA's and Metal's `--exact` paths agree with it to a KL divergence of about 1e-6 with the same top choice at every
  position of the chat and code sets, until the first router near-tie (below).
- **Against llama.cpp.** On the same file llama.cpp scores 89–99.6 % the same top token as our engine, and exactly as
  far from our CPU reference as from our engine: the gap is llama.cpp's 8-bit activations, not our kernels.
- **Router near-ties.** Where the router's 8th and 9th experts differ by about 5e-5 in a layer, any two paths that are
  not bit-identical can pick differently, and the rest of that text then drifts. On our mixed test text the first such
  tie is at position 19 (layer 20, a gap of 4.7e-5). "Exact" here means FP32-accurate, never reduced precision; it does
  not mean bit-identical to another engine.
- **Card modes and drafters.** One card, both cards (helper and full TP), the layer split, MTP and MTP + lookup print the same tokens and
  the same logit hashes: drafts are kept only where plain decoding would have produced them.

## Not done yet

- Fewer kernel launches a token: the decode step as a CUDA graph; in full TP, the K-quant GDN front and the router's
  one-launch GEMV and top-k that one card and the helper mode use.
- Images: a wider test on two cards and with `--mtp` (one image so far, above).
