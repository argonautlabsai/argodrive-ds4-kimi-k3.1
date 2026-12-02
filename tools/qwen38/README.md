# Qwen3.8-Flash-Next on one and two NVIDIA cards

[Back to README](../../README.md) · [ds4's Qwen3.8 page](../../docs/QWEN38_FLASH_NEXT.md) (download, Metal, vision, validation)

Qwen3.8-Flash-Next runs in ds4 from one GGUF file. Its Q4 pack (`qwen38-q4k`, 165.11 GiB) keeps 69.74 GiB of weights
resident, so it fits one 96 GB card, and reads a 95.37 GiB n-gram table from the drive, 16 rows a token. This page
documents what this fork adds for NVIDIA cards:

- **Both cards on one token.** Every weight on both cards; the second card computes parts of each step.
- **A layer split** for a model that does not fit one card: half the layers on each card, with a pipelined prompt pass.
- **Routed experts streamed from NVMe on CUDA**, for cards that cannot hold the whole model.
- **A lookup drafter** that copies drafts from the context and verifies them in one wide step, beside the model's own
  MTP drafter.
- **The n-gram table in free VRAM**, for prompts of text not read before.
- **Tom Fairfield's Qwen kernel work** ([fairfieldt/ds4](https://github.com/fairfieldt/ds4), MIT), merged with its
  history: dependent launch (PDL) for every Qwen kernel, fused decode and prefill kernels, session batches on CUDA.

**The rule for everything on this page: the output is the output of plain decoding on one card.** No weight is
re-quantized, no expert is skipped or approximated, and a draft is kept only when it equals the model's own first
choice. How this was checked is in [Exactness](#exactness).

## Results, 2 December 2026

Two RTX PRO 6000 Blackwell Max-Q (96 GB each), PCIe 5.0 x16 each, peer access, no NVLink; a VM with 32 vCPUs and
83 GiB of RAM; the model on an NVMe array. `ds4` command line, greedy (`--temp 0`), `--ctx 32768`, one chat, default
settings, a fresh process for every run. Tokens per second of generation only: the median of three runs, with the
three runs in brackets. The nine runs of a test (three card modes, three runs each) all produced the same answer text.

| test | one card | layer split | both cards | both / one |
|---|---|---|---|---|
| code rewrite (2,863 tokens, thinking off), MTP + lookup | 319.0 (322.7 / 319.0 / 319.0) | 338.2 (338.5 / 338.2 / 338.2) | **476.5** (476.5 / 476.7 / 476.2) | 1.49 |
| code rewrite, MTP | 212.9 (216.3 / 212.9 / 212.2) | 229.9 (230.0 / 229.8 / 229.9) | **258.1** (259.1 / 258.1 / 258.0) | 1.21 |
| code rewrite, no drafting | 144.1 (146.4 / 144.1 / 143.6) | 154.6 (154.8 / 154.6 / 154.5) | **170.7** (171.3 / 170.7 / 170.7) | 1.18 |
| prose summary (23,936-token prompt, 512 tokens), MTP | 164.3 (167.1 / 164.3 / 164.0) | 177.8 (178.3 / 177.8 / 177.4) | **198.9** (198.6 / 199.1 / 198.9) | 1.21 |
| prose summary, no drafting | 144.3 (146.2 / 144.3 / 144.2) | 153.1 (153.1 / 153.2 / 153.1) | **169.3** (166.8 / 169.4 / 169.3) | 1.17 |

The code rewrite asks for a source file back with one identifier renamed, so most of the answer is a copy of the
prompt and the lookup drafter keeps 96.9–97.7 % of what it drafts. The prose summary has little to copy; there the MTP
drafter decides, and 61–67 % of its first drafts are accepted (97.8 % on the code rewrite). Earlier single runs of the
same day: a longer code rewrite (9,009 tokens) with MTP + lookup 415–427 on both cards against 287 on one; an essay of
3,381 tokens 205 with MTP and 172 without, on both cards.

**Prompt pass** (tokens per second):

| prompt | one card | layer split | both cards |
|---|---|---|---|
| 23,936 tokens, `ds4`, the six prose runs above of each mode (2 December): median (range) | 5,139 (4,775–5,218) | **7,502** (7,489–7,582) | 6,879 (6,796–6,944) |
| 16,384 tokens of text not read before, `ds4-bench` (1 December) | 5,184–5,202 | 6,761–6,794 | 8,080–8,287 |

**Experts streamed from the drive** (code rewrite, no drafting, a cold start, 2 December):

| experts cached in VRAM | one card | layer split |
|---|---|---|
| 6,000 a card | 15.5 | 30.5 |
| 2,500 a card | – | 10.1 (17.0 + 16.9 GB of VRAM) |
| 1,000 a card | 6.8 (17.9 GB) | 7.1 (13.2 + 12.9 GB) |

With ranked preload lists and a 16 GiB RAM tier (1 December, 6,000 experts cached, 256 generated tokens, the logits
of the resident run): one card 358 tok/s prompt and 51.4 decode on a 2,048-token prompt, 967 and 55.4 on an
8,192-token prompt; the layer split with 12,000 slots 522 and 93.7. The engine holds about 10–11 GB a card before any
expert is cached (32K context), so cards of 8 GB do not run this model today.

**Several chats at once** (`ds4-server --batched-session N`, plain greedy decoding, 256 tokens each, tokens per second
in total, 1 December): one card 147 (1 chat), 203 (2), 252 (4), 296 (8), 380 (16); a server on each card 290 (1 + 1),
599 (8 + 8), 744 (16 + 16). Each server needs its own `DS4_LOCK_FILE`.

## How to run

Build and download as on [ds4's Qwen3.8 page](../../docs/QWEN38_FLASH_NEXT.md):

    make ds4 ds4-server ds4-bench CUDA_ARCH=sm_120
    ./download_model.sh qwen38-q4k

One card, weights resident:

    CUDA_VISIBLE_DEVICES=0 ./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf --ctx 32768 --temp 0 --mtp --prompt-file P -n 512

Both cards, every weight on both (the fastest mode when the model fits one card):

    DS4_CUDA_STREAM_SPLIT=auto DS4_CUDA_TP2=1 ./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf \
        --gpu-devices 0,1 --gpu-vram auto --ctx 32768 --temp 0 --mtp --prompt-file P -n 512

Layer split, half the layers on each card (the mode for a model too large for one card):

    DS4_CUDA_STREAM_SPLIT=auto ./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf \
        --gpu-devices 0,1 --gpu-vram auto --ctx 32768 --temp 0 --mtp --prompt-file P -n 512

Experts streamed from the drive (add the two-card variables above for the layer split):

    DS4_CUDA_HOST_EXPERT_CACHE_GB=16 ./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf \
        --ssd-streaming --ssd-streaming-cache-experts 6000 --ctx 32768 --temp 0 --prompt-file P -n 512

Add `DS4_QWEN4_COPY=1` for the lookup drafter (with or without `--mtp`), `--nothink` to answer without thinking, and
`--vision gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` for images (the encoder runs on the first card in both two-card
modes). `ds4-server` takes the same variables and options. The two test prompts of the table above are built from
files of this repository: the first 81,920 bytes of `speed-bench/promessi_sposi.txt` followed by
`Riassumi il testo qui sopra in cinque frasi.`, and lines 83–200 of `ds4_k3_copy.h` followed by
`Rewrite the complete C code above with every occurrence of the identifier k3_copy_ref renamed to k3_copy_record. Output only the code, nothing else.`

## The limit a single card runs into

A plain token on one card launches about 830 kernels and takes 6.4 ms. Almost all of that time is reading weights:

| kernel (launches a token) | µs each | µs a token | bytes read each |
|---|---|---|---|
| GDN input projections with the conv (36) | 33.2 | 1,196 | 45.5 MB |
| gate/up of the routed and shared experts (48) | 17.5 | 842 | 21.9 MB |
| GDN output, attention query and output projections (62) | 13.4 | 831 | 16.7–33.4 MB |
| hyper-connection down projection (97) | 5.7 | 555 | 6.6 MB |
| down of the same experts (48) | 11.4 | 546 | 10.4 MB |
| residual combine and norm (97) | 5.0 | 489 | small |
| output head (1) | 449 | 449 | 675 MB |
| hyper-connection up projection and mix (97) | 3.6 | 351 | 6.6 MB |
| everything else (about 300) | 1.6–15 | 1,296 | small |

A token reads 6.64 GB of weights. The output head reads its 675 MB in 449 µs, 1.5 GB a millisecond, and the other
large kernels run at 0.9–1.5. At that rate one card cannot pass about 226 plain tokens a second, and it runs at
157–165 in steady state. Merging kernels on one card therefore cannot go much further; the second card and the
drafters can.

## Both cards on one token

`DS4_CUDA_TP2=1` with `DS4_CUDA_STREAM_SPLIT=auto` loads every weight on both cards. The first card walks the layers
and keeps all state (GDN conv history and recurrent state, attention caches). The second card helps, and every row
and every expert is computed whole by one card with the kernel a one-card step uses for it:

| piece | how it is divided | applies to |
|---|---|---|
| output head | by vocabulary rows, half each; the helper writes its half straight into the first card's tensor | single token, MTP draft head |
| routed experts | by weight bytes: the first card takes (row, expert) pairs until it holds half the step's expert bytes | 1 to 3 rows |
| GDN input projections | the gate rows (37 % of the bytes, no state) on the helper, as the same blocks of the same kernel | 1 to 3 rows |
| attention query projection | by output rows | single token |
| lookup blocks (4 to 16 rows) | the helper runs the upper half of the rows through both hyper-connection mixers, the GDN projections, the layer's output projection, the router, the experts, their sum and the output head, and keeps those rows' residual streams from layer to layer; conv, scan, attention and state stay on the first card | wide verify blocks |

**The hand-over.** A piece of a layer takes 5–35 µs, and a hand-over through a driver event (`cudaEventRecord` on one
card's stream, `cudaStreamWaitEvent` on the other's) took 10–19 µs for a round trip. Here the marking card stores a
counter into the other card's memory through the peer mapping, and the waiting card's queue holds in a kernel that
spins on its own memory until the counter is there:

| test | result |
|---|---|
| two long kernels exchanging 5 KiB each way, no host | 2.4 µs an exchange (12 KiB 3.8, 24 KiB 6.2, 48 KiB 11.0) |
| the engine's pattern (writer, mark, wait, reader as four kernels a card) with counters | 6.0–6.3 µs |
| the same with driver events | 12.8–13.3 µs |
| correctness | 300,000–400,000 exchanges a size, every value checked, none wrong |

The copy and the mark are one launch (every thread fences its stores with `__threadfence_system()` before the counter
is stored), the wait can be taken by the consuming kernel into its own start, and the mark kernels sit in the
dependent-launch chain. A PTX `ld.global.cv` load did not see the other card's store; a C `volatile` load does.
`DS4_CUDA_PAIR_SPIN=0` goes back to driver events.

**The prompt pass.** The cards take alternate chunks in pairs: the first card runs its chunk as a one-card pass
would, and after each layer what the layer keeps goes to the other card's copy; the second card runs the next chunk
one layer behind. Each card's layers are queued by its own host thread. `DS4_QWEN4_TP_BALANCE=1` cuts the prompt into
equal chunks (7,852 tok/s instead of 6,387 on the 23,936-token prompt; the chunk boundaries then differ from the
one-card default, like another `--prefill-chunk`).

Where the time is now (both cards): on a plain token the first card is 96 % busy and the helper about a third; in a
16-row lookup block the first card is 97 % busy and the helper 56 %. A token's layers are a chain and the state lives
on the first card, which is why the helper waits.

## The layer split

`DS4_CUDA_STREAM_SPLIT=auto` without `DS4_CUDA_TP2` gives each card half the layers; the hidden state crosses once a
forward. The prompt pass is a two-stage pipeline over the chunks: while the second card runs chunk c's upper layers
the first already runs chunk c+1's lower layers. A layer's state lives on the card that runs it, so nothing is
mirrored. Measured bit-identical to one card: 8,192 tokens in 2,048-row chunks 6,817 tok/s (one card 4,423), 32,768
tokens in 8,192-row chunks 8,168 (5,227). The pipeline runs with resident weights, with or without `--mtp`
(`DS4_QWEN4_MTP_PREFILL=on` and streamed experts take the unpipelined pass). The split itself runs with `--mtp`, the
lookup drafter and streamed experts.
With resident weights it is about 5 % faster than one card on generation; with streamed experts it is twice as fast,
because each card caches its own layers' experts.

## The drafters

**MTP** (`--mtp`) is the model's own predictor: one or two chained drafts, verified in a 2- or 3-row step. In this
fork a draft is scored over the first 65,536 rows of the output head while at least seven of the last eight first
drafts were accepted, and over the whole vocabulary otherwise (acceptance on prose 61 % → 67 %);
`DS4_QWEN4_MTP_DRAFT_ROWS` fixes the row count. The depth policy can engage two drafts again after leaving them.

**The lookup drafter** (`DS4_QWEN4_COPY=1`): when the last three tokens occurred earlier in the context, the tokens
that followed there are drafted, up to 16, and verified in one step whose kernels round every row like a single-token
step. The drafts that equal the model's own choice are kept; when one is turned down the state returns to the block's
start and the kept rows run again. Under sampling a copied draft is kept while it is the model's first choice, the
rule MTP drafts follow by default; `--mtp-exact-sampling` or `DS4_QWEN4_COPY_SAMPLING=0` keeps it to greedy decoding.

## The n-gram table in VRAM

`DS4_QWEN4_NGRAM_VRAM=auto` (or GiB a card) loads the table, or the part of it that fits, into the VRAM the model
leaves free: all of it with one card for the model and a second card idle, or on the layer split; 32.5 % with every
weight on both cards. It loads in the background at about 15 GiB/s. It helps a prompt of text not read before (one
card 4,711 → 5,184 tok/s) and does not change generation speed (486 against 483, 199 against 193, 172 against 171):
a token's 16 rows are read while the first layer runs.

## Switches

All have working defaults; none changes the arithmetic.

| switch | default | what it does |
|---|---|---|
| `DS4_CUDA_TP2=1` | off | every weight on both cards (with `DS4_CUDA_STREAM_SPLIT=auto`, `--gpu-devices 0,1`) |
| `DS4_QWEN4_TP_DECODE` | 63 | pieces of a step shared with the helper: 1 experts, 2 GDN gate rows, 4 attention query, 8 output head, 16 drafted rows' experts, 32 lookup-block rows; 64 a layer's output projection (no gain, off) |
| `DS4_CUDA_PAIR_SPIN` | 1 | 0: hand-overs through driver events |
| `DS4_QWEN4_TPD_MOE_PCT` | 50 | the first card's share of a step's expert bytes |
| `DS4_QWEN4_TPD_BLOCK_ROWS`, `_PCT` | 4, 50 | lookup blocks from this many rows are divided; the first card's share of the rows |
| `DS4_QWEN4_TPD_MTP_ROWS=1` | off | divide 2- and 3-row MTP steps by rows too (slower: 198 → 190) |
| `DS4_QWEN4_TP_BALANCE=1` | off | equal chunks for the two-card prompt pass |
| `DS4_QWEN4_SPLIT_PIPE=0` | on | layer split: the unpipelined prompt pass |
| `DS4_QWEN4_COPY=1` | off | the lookup drafter |
| `DS4_QWEN4_MTP_DRAFT_ROWS` | adaptive | output-head rows an MTP draft is scored over |
| `DS4_QWEN4_EXACT_GROUPED=0` | on | wide verify blocks without the grouped expert kernels |
| `DS4_QWEN4_NGRAM_VRAM` | off | the n-gram table in free VRAM (`auto` or GiB a card); `_RESERVE_GB` (3), `_WAIT=1` |
| `DS4_QWEN4_NGRAM_READERS` | 64 | readers of a prompt batch's n-gram rows (upstream 16) |
| `DS4_QWEN4_STREAM_DEFAULTS=0` | on | streamed experts with upstream's reader settings instead of the tuned ones |
| `DS4_QWEN4_NGRAM_STATS=1`, `DS4_QWEN4_TIMING=3` | off | n-gram traffic counters; host time per stage group |

## Measured and left out

- Experts divided by weight bytes instead of by rows in a 2-row MTP step: the same. At three rows it is +5 %.
- The attention query projection on both cards: +0.4 %.
- The n-gram table in VRAM for generation: no difference (above).
- The output head for each card's own rows in a lookup block: +0.8 %; 8 MB of logits cross the link.
- The first card's share of a lookup block's rows other than 44–50 %: 38 % gives 460, 56 % gives 443, against 482.
- Two MTP drafts on prose: 178 against 199 with one.
- The draft rows of an MTP verify step on the helper: slower (198 → 190 on prose, 260 → 257 on code). A 2-row step is
  bound by one read of the weights, not by the rows' arithmetic.
- A layer's output projection shared between the cards for a single token: 183.2 → 183.8 steady. Left as bit 64, off.
- Sharing every product of a layer through driver events (1 December): 1–5 % slower than not sharing.

## Exactness

- **Plain decoding:** all 248,320 logits of every decode position are hashed. 256 and 400 steps give the same hashes
  on one card, on both cards with every piece on, and on both cards with driver events. The layer split, the
  two-card prompt passes and streamed experts give the one-card logits too.
- **Drafted decoding, greedy:** the answer text of whole runs is compared with plain greedy decoding: identical in
  every card mode and with every switch above.
- **Wide verify blocks:** a prompt pass in chunks of 3 to 16 rows on the block's kernels gives the hash of one-row
  chunks, on one card and on both.
- **Sampling** (temperature 0.7, fixed seed): plain sampling gives the same text on one card and on both. With the
  drafters on, the text from both cards differs from the one-card text in 6 of 121 lines of the code rewrite. The
  difference is there with every shared piece switched off as well, and its cause is not established.
- The vision encoder taken from fairfieldt/ds4 is not bit-identical to the earlier kernels (his figure: worst
  per-token cosine 0.999998 against the Metal tower); an image prompt gives the same answer text in all three card
  modes.

## Not tested

Only the hardware above. The Q2 pack, the 8-bit n-gram table and ROCm were not run with the two-card modes. The
many-chats server (`--batched-session`) runs on one card per server and was measured with plain decoding only.

## Credits

Qwen3.8-Flash-Next support, the GGUF packs and the MTP drafter are Salvatore Sanfilippo's
[ds4](https://github.com/antirez/ds4). The dependent-launch kernels, the fused decode and prefill kernels, CUDA
session batches, device-side argmax and the tensor-core vision encoder are Tom Fairfield's
([fairfieldt/ds4](https://github.com/fairfieldt/ds4), branches `qwen-1-ngram` to `qwen-12-prefill-fusion` and
`nvidia-discrete-gpu-fixes`, MIT), merged here with their history. The end-of-turn fix for the server's chat cache is
upstream's pull request 1325.
