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

- Full tensor parallelism (each card holding only its own heads and experts, for models larger than one card and for
  two smaller cards) is being built.
- Fewer kernel launches a token: the decode step as a CUDA graph, and fused paths for this file's K-quant and BF16
  weights.
- Images (the model's vision encoder).
