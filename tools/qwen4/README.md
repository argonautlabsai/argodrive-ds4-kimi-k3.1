# Qwen 4 (Qwen4-35B-A3B)

Qwen released [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on 3 December 2026: a mixture of experts with
35 billion parameters, about 3.8 billion used by a token, 40 layers (three gated delta-net layers, then one attention
layer, repeated), 256 routed experts of which a token uses 8, hyper-connections, an n-gram table, a multi-token
prediction (MTP) block and a 1M-token context. It is the architecture of Qwen3.8-Flash-Next (`qwen4exp`) at smaller
widths, so it runs on the same DS4 path: the [Qwen3.8 README](../qwen38/README.md) describes the engine, the two-card
modes and the drafters, and this page what is new for Qwen 4 and what was measured.

We run llama.cpp's 4-bit file, [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
`Qwen4-35B-A3B-Q4_K_M.gguf` (36.0 GB) with its MTP file `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (1.29 GB), revision
`13973011`. Its values are the reference: nothing is re-quantized.

## Getting the model ready

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf mtp-Qwen4-35B-A3B-Q4_K_M.gguf --local-dir qwen4
python3 gguf-tools/qwen4_gguf_repack.py --model qwen4/Qwen4-35B-A3B-Q4_K_M.gguf \
    --mtp qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf --out qwen4/Qwen4-35B-A3B-Q4_K_M-ds4.gguf --bf16 keep
```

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
```

`--exact` is the setting every figure below uses (new for Qwen 4):

| setting | prompt pass | generation |
|---|---|---|
| default | expert products from half-precision tiles: fastest, **not exact** (it leaves the FP32 result: top-1 changes at 2–5 % of prompt positions over 40 layers) | the decode kernels |
| `--quality` | FP32-accurate tiles | slower decode attention as well |
| **`--exact`** | `--quality`'s prompt pass, bit for bit | the default decode kernels, which are FP32-accurate already: identical to `--quality`'s decode up to 128 keys, float-equal beyond |

On Metal, `--exact` also uses FP32 tiles for the experts' prompt products and the FP32 attention kernel for the
prompt's rows (Metal's `--quality` path stages some operands in half precision).

## Results

### Two RTX PRO 6000 Blackwell Max-Q (96 GB each), CUDA

`--exact`, greedy, 4 December 2026, commit 547cd8f; the median of three runs, tokens per second of generation.
`ds4` command line, `--ctx 32768`; the answers are byte-identical in all 18 runs of each prompt (one card and both
cards, plain / MTP / MTP + lookup, three rounds).

| test | one card | both cards |
|---|---|---|
| code rewrite (2,925-token prompt, 2,000 tokens, thinking off), MTP + lookup | 532 | **741** |
| code rewrite, MTP | 289 | 291 |
| code rewrite, no drafting | 204 | 230 |
| prose summary (3,771-token prompt, 414 tokens), MTP | 255 | 260 |
| prose summary, no drafting | 204 | 229 |

`ds4-bench`, decode with the context filled to 2K / 8K / 32K, and the prompt pass:

| test | one card | both cards |
|---|---|---|
| decode at 2K / 8K / 32K | 208.7 / 208.0 / 204.4 | **231.4** / 229.9 / 225.7 |
| prompt pass, 2K / 8K / 32K tokens | 2,603 / 2,551 / 2,760 | 2,565 / 4,872 / **5,353** |

llama.cpp on the same file and cards (pinned c59af87, `llama-bench` tg128, `-ngl 99`): 191.3 tok/s on one card,
188.0 with `-sm layer` on both; DS4 `--exact` decodes 9 % faster on one card and 23 % faster on both (at 2K of
context, where llama-bench's tg128 starts from an empty one).

**Why both cards add 11 % and not 2×.** A generated token reads 2.6 GB of weights, about 1.45 ms at the card's
bandwidth, but it is 1,044 dependent kernels, and the card spends about 4.3 µs on each: a token is 4.8 ms on one card,
most of it the chain of launches. The second card holds every weight and takes whole pieces of a token (the attention
queries, half of the output head and, new for Qwen 4, the shared expert while the first card runs the routed ones),
each computed with the kernel one card would use, so the output is the same bit for bit. The larger Qwen3.8-Flash-Next
reads 6.6 GB a token and gains more from the second card (144 → 172).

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
| routed experts | whole experts | 128 of 256 |
| shared expert | whole, on one card, alternating by layer (the MTP block's on both) | 20 of 40 |
| output head | by vocabulary rows | 124,160 of 248,320 |
| everything else | replicated: hyper-connection weights, norms, router, alpha/beta, the indexer, the n-gram layer's projections, the MTP block's own projections, and the layers' output projections (0.18 GiB; `DS4_QWEN4_FTP_OUT_WHOLE=0` divides them by rows) | all of it |
| embedding, n-gram table | on the host, as on one card | — |

Each card holds **10.84 GiB** of weights, 0.98 GiB of them replicated (of the repacked file, 13.1 GiB are the n-gram
table read from the drive and 0.27 GiB the embedding read on the host; 20.7 GiB of weights live on the cards). A
card's rows of a matrix sit back to back in its weight cache under the matrix's own file offset, so the kernels run
on them as on a narrower model.

**Exactness.** Nothing is summed across the cards: every output element is computed whole on one card, with the
kernel one card uses for it, and the cards hand each other finished pieces. The GEMVs of a decode step choose their
kernel by the whole matrix's row count (as the helper mode does). The prompt pass's K-quant projections are cuBLAS
FP32 GEMMs, and cuBLAS rounds a half-height GEMM differently from the same rows of the whole one (tested on these cards,
every shape we use), so a card runs the whole matrix's GEMM shape with only its own rows unpacked. After the experts,
each card sends the other its experts' rows, and both cards form the weighted sum of all eight in the one-card order.

**The hand-overs.** A card's kernel writes the rows into the other card's memory through the peer mapping and stores a
counter there once every block has written; the other card's queue holds until the counter arrives (each card is fed
by its own host thread, and each counts its own posts and waits). A layer hands over twice: the GDN or attention
heads' output (8 KiB each way a token), and the experts' rows (on average 4 of the 8 experts and the shared expert on
every other layer: about 36 KiB each way). A token: 81 hand-overs, about 1.7 MiB each way (`nvidia-smi dmon` beside a
decode run: 0.6 GB/s out of and 0.9 GB/s into each card), and 0.2–0.25 ms a card spent waiting, most of it the uneven
split of a token's 8 experts between the cards. `DS4_QWEN4_FTP_STATS=1` prints these figures every 256 tokens.

**Two 24 GB cards.** With each card filled up to 24.00 GiB of free memory by another process, full TP ran the checks
below bit-identical to one card, using at most 13.0 GiB a card (10.84 GiB of weights, the CUDA context and the working
tensors of an 8K context in 2,048-row chunks); `ds4-bench` decoded at 226 tok/s at 2K and 224 at 8K there, every
step's logits hashed. At 32K in 8,192-row chunks a card peaks at 16.8 GiB.

**Larger models.** A card holds the replicated 5 % of the weights and half of the rest. With about 89 GiB of a 96 GB
card left for weights (a 32K context, 8,192-row prompt chunks), two such cards hold a model of this architecture with
up to about 170 GiB of weights on the cards, eight times this file's 20.7 GiB (the n-gram table and the embedding stay
on the host). The layer split holds a little more (about 178 GiB: it replicates nothing) and is the fair comparison for
that case.

`--exact`, greedy, the median of three runs, the RTX PRO 6000 pair above, 4 December 2026 (evening):

| test | one card | both cards, helper | layer split | **full TP** |
|---|---|---|---|---|
| weights a card | 20.9 GiB | 20.9 GiB each | 9.5 / 10.1 GiB | **10.84 GiB each** |
| card memory at 32K (`ds4-bench` peak) | 26.8 GiB | 26.8 GiB each | 15.5 / 16.2 GiB | **16.8 GiB each** |
| decode at 2K / 8K / 32K | 208.6 / 207.6 / 203.8 | **231.5** / 229.8 / 225.5 | 206.0 / 205.2 / 201.5 | 225.9 / 223.7 / 220.8 |
| prompt pass, 2K / 8K / 32K tokens | 2,610 / 2,546 / 2,756 | 2,566 / 4,811 / **5,299** | 2,608 / 3,962 / 4,322 | **3,094** / 3,169 / 3,417 |
| code rewrite, no drafting | 204.1 | **229.8** | — | 224.2 |
| code rewrite, MTP | 288.3 | 291.8 | — | **319.3** |
| code rewrite, MTP + lookup | 529.8 | **741.6** | — | 605.7 |

`ds4-bench` decode with the context filled to 2K / 8K / 32K (the prompt pass in 2,048-row chunks at 8K and 8,192-row
chunks at 32K, as in the table above), and the code rewrite of the table above through `ds4` (2,000 tokens, thinking
off); every run of a test gave the same logit hashes or the same answer in all modes. With the layers' output
projections divided by rows (`DS4_QWEN4_FTP_OUT_WHOLE=0`, 10.75 GiB a card) decode at 2K is 220.3 and the 2K prompt
pass 3,061.

**What it costs.** Decode is 8 % faster than one card and 2–3 % slower than the helper mode, which keeps every weight
on both cards and hands over less. The prompt pass gains less than the helper's and the layer split's from 8K on:
each card still runs the whole matrix's GEMM for the dense projections (the exactness rule above), and a 2,048-row
chunk sends about 70 MiB of expert rows each way a layer. With MTP full TP is the fastest of the three (319 against
292): a 2- or 3-row verify step reads more expert bytes, and those are what full TP divides. With the lookup drafter
the helper mode is faster, because it divides a wide block's rows between two cards that hold every weight.

Checked bit-identical to one card `--exact` on the same build: decode on the five test sets (3,585 teacher-forced
steps), the prompt pass of the five sets in 128-row chunks (3,590 rows), a 12K-token prompt with sparse attention and
eight decode steps, `ds4-bench`'s prompt and step hashes at 2K, 8K (2,048-row chunks) and 32K (8,192-row chunks) (the
helper mode and the layer split give the same hashes), and the CLI answers (prose summary and code rewrite; no
drafting, MTP, MTP + lookup; lookup alone before the rebase). With each card limited to 24 GiB: the teacher-forced
decode and prompt-pass sets, the 12K prompt and the 2K and 8K bench hashes again.

Not supported with full TP yet: session snapshots (save/load), directional steering, `--ssd-streaming`, the MTP draft
vocabulary file (the full head is used), batched sessions; images and `ds4-server` are untested. It needs even GDN key,
query and KV head counts. Qwen3.8-Flash-Next's Q8_0 projections would need the 4–32-row tensor-core products chosen by
the whole matrix's rows first.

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
- **Card modes and drafters.** One card, both cards, the layer split, MTP and MTP + lookup print the same tokens and
  the same logit hashes: drafts are kept only where plain decoding would have produced them.

## Not done yet

- Fewer kernel launches a token: the decode step as a CUDA graph, and fused paths for this file's K-quant and BF16
  weights.
- Images (the model's vision encoder).
