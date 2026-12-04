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
- **Tom Fairfield's Qwen kernel work** ([fairfieldt/ds4](https://github.com/fairfieldt/ds4), MIT), adapted to two
  cards: dependent launch (PDL) for every Qwen kernel, fused decode and prefill kernels, session batches on CUDA.

**The rule for everything on this page: the output is the output of plain decoding on one card.** No weight is
re-quantized, no expert is skipped or approximated, and a draft is kept only when it equals the model's own first
choice. How this was checked is in [Exactness](#exactness).

## Results, 2 December 2026

Two RTX PRO 6000 Blackwell Max-Q (96 GB each), PCIe 5.0 x16 each, peer access, no NVLink; a VM with 32 vCPUs and
83 GiB of RAM; the model on an NVMe array. `ds4` command line, greedy (`--temp 0`), `--ctx 32768`, one chat, default
settings, a fresh process for every run. Tokens per second of generation only, the median of three runs; every run
is in the [runs file](https://argonautlabs.ai/research/qwen38-2026-12-02.json). The nine runs of a test (three card
modes, three runs each) all produced the same answer text.

| test | one card | layer split | both cards | both / one |
|---|---|---|---|---|
| code rewrite (2,863 tokens, thinking off), MTP + lookup | 318 | 338 | **476** | 1.49 |
| code rewrite, MTP | 212 | 230 | **263** | 1.24 |
| code rewrite, no drafting | 144 | 155 | **173** | 1.20 |
| prose summary (23,936-token prompt, 512 tokens), MTP | 164 | 178 | **203** | 1.24 |
| prose summary, no drafting | 144 | 153 | **172** | 1.19 |

The code rewrite asks for a source file back with one identifier renamed, so most of the answer is a copy of the
prompt and the lookup drafter keeps 96.9–97.7 % of what it drafts. The prose summary has little to copy; there the MTP
drafter decides, and 61–67 % of its first drafts are accepted (97.8 % on the code rewrite). Earlier single runs of the
same day: a longer code rewrite (9,009 tokens) with MTP + lookup 415–427 on both cards against 287 on one; an essay of
3,381 tokens 205 with MTP and 172 without, on both cards.

**Prompt pass** (tokens per second):

| prompt | one card | layer split | both cards |
|---|---|---|---|
| 23,936 tokens, `ds4`, the six prose runs above of each mode (2 December), median | 5,136 | **7,492** | 7,460 |
| the same prompt with its n-gram rows not in the machine's memory, single runs | not measured | not measured | 6,030–6,090 |
| the same prompt with the pairs following each other without a wait (evening build, three runs) | – | – | 7,741 |
| 30,000 tokens (two pairs of chunks), `ds4-bench` | 5,089 | – | 8,963 |
| 16,384 tokens of text not read before, `ds4-bench` (1 December) | 5,184–5,202 | 6,761–6,794 | 8,080–8,287 |

The n-gram rows of a prompt are 16 small drive reads a token. The runs in the first row repeat one prompt, so the
machine still holds those rows in memory and a chunk's rows take 0.04 s; a prompt it has not just read takes 0.45 to
0.5 s a chunk of 8,192 tokens from the drive. One card hides most of that behind the card's work. Both cards did
not until the afternoon of 2 December: the rows of a pair of chunks were read before either card started, so the
same prompt took 4.6 to 5.0 s (4,800–5,200 tok/s) whenever its rows had left memory, against 3.5 s when they had not.
The second row is with the pass as it is now (see "The prompt pass" below).

**Long context** (2 December, single runs; the text is the novel followed by the engine's own sources). The native
context is 262,144 tokens; beyond it `DS4_QWEN4_YARN_FACTOR=2` or `4` is needed, as upstream describes. A token of
context takes 42 KB on each card with both cards on every token, so that mode holds about 480,000 tokens; the layer
split holds a million.

| context | mode | prompt pass tok/s | decode tok/s, no drafter | with MTP | memory used a card |
|---|---|---|---|---|---|
| 100,000 | both cards | 9,400–9,700 | – | – | 82 GB |
| 250,000 | both cards | 9,500–9,800 | 162–167 | 181 | 88 GB |
| 440,000 (YaRN ×2) | both cards | 9,804 | – | – | 96 GB |
| 250,000 | layer split | 9,601 | – | – | 48–49 GB |
| 828,000 (YaRN ×4) | layer split | 9,244 | 137 | 160 | 67–70 GB |
| 1,000,000 (YaRN ×4) | layer split | 9,226 | 137 | – | 66–69 GB |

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
equal chunks (9,149 tok/s instead of 8,444 on a 17,000-token prompt; the chunk boundaries then differ from the
one-card default, like another `--prefill-chunk`, and so do the logits).

Two things used to hold the cards in a pair, and a per-layer timeline of each card
(`DS4_QWEN4_LAYER_TRACE=1`: the card's own clock from timed events in its queue, next to the host's) showed both.

- *The n-gram rows.* Both chunks' rows were read before either card started, and a last single chunk read its own
  with the card idle: 1.3 s of 4.7 s on the 23,936-token prompt when the rows came from the drive. Now one worker
  reads the rows of the whole pass in order from the moment the pass begins; the first chunk waits for its own rows
  only, its card starts as soon as it is staged, and later chunks' rows arrive while the cards work.
- *The copies between the cards.* A layer's state went through the copy engine (`cudaMemcpyPeerAsync`), which takes
  its place in both cards' queues in the order the host issued it. With a host thread per card, each card stopped at
  the other's copies until that card got there: 0.2 to 0.5 s of a pair, different from run to run. The copies are
  now made by a kernel of the sending card through the peer mapping (12 attention layers' keys and values of 8,192
  rows: 6 ms in all), and the receiver orders itself by the marks it already waited for. A pair then takes 1.70 s
  where one chunk alone takes 1.57 s.

- *The wait between pairs* (2 December, evening). The first card finishes its chunk about 100 ms before the second,
  and the next pair was only staged once both were done. Now the pass waits for the first card alone and starts its
  next chunk, which waits layer by layer for the second card's mark of the chunk before it (a pair's second chunk
  marks its layers too); the second card is waited for when its own next chunk is staged. A last single chunk follows
  the same way. Three runs each, with and without: 24,000 tokens 7,622 against 7,404 tok/s, 30,000 tokens 9,182
  against 8,930, 100,000 tokens 9,714 against 9,404; single runs: 250,000 tokens 9,613–9,734 against 9,458–9,505,
  440,000 tokens 9,683 against 9,494. Not with the predictor (its cold preparation needs both cards after every
  pair), and only where the caller's progress callback does not read the session
  (`ds4_session_set_prefill_pipeline`: the command-line tool and the benchmark; the server keeps the wait).

`DS4_QWEN4_TP_ROWS_AHEAD=0`, `DS4_QWEN4_TP_STAGE_EARLY=0`, `DS4_QWEN4_TP_PUSH_KERNEL=0` and `DS4_QWEN4_TP_PIPE=0` give
the earlier behaviour back one at a time. Prompts of up to 8,192 tokens are one chunk and still run on one card.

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

## What an exact verify block costs

`DS4_QWEN4_ORACLE_ROWS=N` (with `DS4_QWEN4_COPY=1`, without `--mtp`) is a measurement: every block gets the model's
own next N-1 tokens as its drafts (found by plain steps that are then undone) and only the block is timed, with the
snapshot it takes. It is what a drafter that is always right and costs nothing would get, and it checks that a block
row and a plain step choose the same token. No draft was turned down in more than 1,000 blocks and the answers equal
plain decoding. Milliseconds a block, 2 December:

| rows in a block | both cards, prose with 24k of context | both cards, essay, short context | one card, 24k of context |
|---|---|---|---|
| 1 (a plain step) | 6.15 | 5.90 | 6.96 |
| 2 | 7.9 | 7.4 | 9.5 |
| 3 | 10.0 | 9.5 | – |
| 4 | 10.7 | 10.1–10.3 | 15.5 |
| 5 | 13.8 | – | – |
| 6 | – | 13.3 | – |
| 8 | 17.9 | 16.4 | 26.1 |

Four rows on both cards are 10.7 ms, so four tokens a block is 372 tok/s and the bound for any drafter of three
tokens on this build. A row past the first costs 2.3 to 3.0 ms on one card: its ten experts a layer are its own,
while the dense matrices are read once for all rows. On both cards a block of four is two rows a card, each card
reading the dense matrices as well. A drafter that keeps 2.8 tokens a block would give at most 263 tok/s on prose
before its own time, against 203 with MTP today.

### Where a block's time goes

`DS4_QWEN4_BLOCK_TRACE=1` puts timed points in each card's queue and prints the mean card time of every stage. Short
context, milliseconds a forward, 2 December. A forward that is not divided:

| stage | a plain token, one card | a plain token, both cards | two rows, one card | four rows, one card |
|---|---|---|---|---|
| mixers (both sides of every layer) | 1.77 | 1.73 | 2.00 | 3.03 |
| GDN and attention blocks | 2.78 | 2.47 | 3.43 | 4.81 |
| experts | 1.90 | 1.66 | 3.05 | 5.84 |
| output mixer, head, first choices | 0.46 | 0.23 | 0.51 | 0.62 |
| all | 6.98 | 6.17 | 9.09 | 14.42 |

A four-row block divided two rows a card:

| stage | first card | helper |
|---|---|---|
| its rows' attention-side mixer and projections | 2.19 | 2.39 (with the sends) |
| waiting for the other card | 0.89 | 2.22 |
| the part that carries state, all four rows | 1.79 | – |
| output projection (first card: with the send) | 1.31 | 0.97 |
| FFN-side mixer | 0.88 | 0.85 |
| experts | 2.82 | 2.88 |
| output mixer, head, first choices | 0.53 | 0.51 |
| all | 10.79 | 10.34 |

On one card a row past the first costs 2.5 ms: 1.3 ms for its own experts, and the rest because rows that must round
like single-token steps go through the dense kernels in sub-batches of two. Divided, each card carries two rows at
about the two-row cost of one card; the first card stands 0.9 ms waiting for the helper's rows and the helper 2.2 ms
waiting for the part that carries state. The points cost about a millisecond a block themselves, so the figures
compare stages; the block time without them is in the table above.

### A draft that is turned down

A block used to keep a copy of the state at its start, and a turned-down draft sent it back there to run the kept
rows again. The recurrent kernels can write their state after a given row while the block runs (an MTP verify step
does that for its first two rows), so a block now takes those two snapshots itself: with one or two rows kept the
state after that row is swapped in at no cost, and with more only the kept rows past the second run again. The copy of
the block's start is no longer made, which pays for the snapshots. With the predictor a rejection past the second
kept row still returns to the block's start, because the predictor's own cache can follow the rows only from there.
`DS4_QWEN4_BLOCK_ROW_SNAPS=0` gives the earlier behaviour.

The oracle can make drafts wrong on purpose (`DS4_QWEN4_ORACLE_REJECT=k` or `cycle`) or replay a list of drafts
kept a cycle (`DS4_QWEN4_ORACLE_KEPT=file`), so the way back is timed and checked too. With a rejection at every
position in turn the answers equal plain decoding at 2, 3, 4, 8 and 16 rows, on one card, on both and with the
layer split. Both cards, four rows, a draft wrong in three cycles of four: 11.7 ms a cycle against 16.1.

Replaying, cycle by cycle, what the DFlash2 drafter's drafts would have kept (counted offline on plain greedy
transcripts of this file, `DS4_QWEN4_FEAT_DUMP`), four rows, both cards, the drafter's own time not included:

| answer | tokens a cycle | ms a cycle | before | MTP on the same prompt, tok/s |
|---|---|---|---|---|
| a Python function | 3.60 | 10.5 | 11.7 | 258–263 |
| a Python class with tests | 3.57 | 10.6 | 11.7 | 272 |
| a Rust function | 3.41 | 10.6 | – | 260 |
| a worked sum | 3.50 | 10.9 | 12.2 | 249 |
| two more worked sums | 3.32, 3.52 | 10.9, 10.8 | – | 247, 265 |

A drafter that costs 1.5 ms a cycle would therefore write these at 267 to 299 tok/s, one that costs 1.0 ms at 278
to 312. Eight rows a block are slower than four on every one of them. On prose the same drafter keeps 2.2 to 2.5
tokens a cycle and stays under MTP.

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
| `DS4_QWEN4_TPD_BLOCK_DEFER=1` | off | divided blocks: the helper's rows of the state part at the layer's end (slower: 480 → 465) |
| `DS4_QWEN4_TP_BALANCE=1` | off | equal chunks for the two-card prompt pass |
| `DS4_QWEN4_TP_ROWS_AHEAD=0` | on | two-card prompt pass: each chunk reads its own n-gram rows when it is staged |
| `DS4_QWEN4_TP_STAGE_EARLY=0` | on | two-card prompt pass: both chunks of a pair staged before either card starts |
| `DS4_QWEN4_TP_PUSH_KERNEL=0` | on | two-card prompt pass: a layer's state to the other card through the copy engine |
| `DS4_QWEN4_TP_PIPE=0` | on | two-card prompt pass: both cards are waited for after every pair |
| `DS4_QWEN4_SPLIT_PIPE=0` | on | layer split: the unpipelined prompt pass |
| `DS4_QWEN4_COPY=1` | off | the lookup drafter |
| `DS4_QWEN4_MTP_DRAFT_ROWS` | adaptive | output-head rows an MTP draft is scored over |
| `DS4_QWEN4_EXACT_GROUPED=0` | on | wide verify blocks without the grouped expert kernels |
| `DS4_QWEN4_NGRAM_VRAM` | off | the n-gram table in free VRAM (`auto` or GiB a card); `_RESERVE_GB` (3), `_WAIT=1` |
| `DS4_QWEN4_NGRAM_READERS` | 64 | readers of a prompt batch's n-gram rows (upstream 16) |
| `DS4_QWEN4_STREAM_DEFAULTS=0` | on | streamed experts with upstream's reader settings instead of the tuned ones |
| `DS4_QWEN4_NGRAM_STATS=1`, `DS4_QWEN4_TIMING=3` | off | n-gram traffic counters; host time per stage group |
| `DS4_QWEN4_LAYER_TRACE=1` | off | a prompt chunk's layers on the card's own clock and the host's, a line a layer |
| `DS4_QWEN4_BLOCK_ROW_SNAPS=0` | on | a block keeps a copy of its start and runs the kept rows again after a turned-down draft |
| `DS4_QWEN4_ORACLE_ROWS=N` | off | measurement: verify blocks of N rows with the model's own next tokens as drafts |
| `DS4_QWEN4_ORACLE_REJECT=k`, `cycle`; `DS4_QWEN4_ORACLE_KEPT=file` | off | measurement: drafts made wrong on purpose, or a list of drafts kept a cycle replayed |
| `DS4_QWEN4_BLOCK_TRACE=1` | off | measurement: a decode forward's stages on each card's own clock, means at the end |
| `DS4_QWEN4_FEAT_DUMP=path` | off | measurement: token and layer outputs 5, 15, 25, 35, 45 of every position (one card, plain decoding); `DS4_QWEN4_FEAT_LAYERS=a,b,c,d,e` for other layers |
| `DS4_QWEN4_STAGE_HASH=layer` | off | measurement: one row's values after each stage of a layer in a prompt pass's first chunk |
| `DS4_QWEN4_TPD_BLOCK_PROMPT=1` | off | test: the chunks of a serial prompt pass are divided like verify blocks |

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
- More readers for a first-seen prompt's n-gram rows: 64, 128 and 256 readers all read a 24,000-token prompt at
  6,000 to 6,040 tok/s (7,450 with the rows in memory). The drive path of the VM is the limit, not the reader count.
- Huge pages, or pages made in advance, for the memory the read-ahead rows are written to: no gain at 24,000 to
  32,768 tokens, and a gigabyte made in advance costs a 100,000-token prompt 8 %.
- Part of a chunk's rows on the other card: other logits. The dense kernels of a prompt pass round a row by the
  number of rows in its batch: row 0 of the first layer has the same mixer, projection and gate values in batches
  of 8,192 and 7,000 rows, others at 6,000, others again from 5,000 down to 4,096, and others at 3,000, 2,048,
  1,024 and 256. A card that took some of a chunk's rows would run a batch of another size. One chunk on one card
  spends its time so: GDN blocks 39 %, experts 28 %, attention 16 %, the two mixers 16 %.
- Cutting a prompt into equal chunks so that no chunk runs alone: other logits. A row's bits depend on the chunk it
  is in from the first layer on (`DS4_QWEN4_STAGE_HASH`): between chunks of 8,192 and 8,000 rows every stage of
  layer 0 agrees until the GDN scan over the chunk's rows; between 8,192 and 4,096 the hyper-connection mixer
  already differs. The sparse attention is not the cause.
- A block drafter in place of the predictor (DFlash2, 603 M parameters, measured outside the engine on 2 December).
  Its drafts keep 3.3 to 3.6 tokens of a four-row block on new code and maths and 2.2 to 2.5 on prose, counted on
  plain transcripts of this engine. The reference implementation on the helper card takes 4.9 ms a cycle in float32
  and 6.9 ms in BF16; its kernels alone run for 2.7 ms in BF16 (0.8 ms of that is the output head for three rows),
  3.5 ms with 2,047 context positions. A four-row verify cycle with its snapshots is 10.5 to 10.9 ms, so 300 tok/s
  on new code leaves 1.3 to 1.5 ms for the whole drafter. At 2.5 ms a cycle it gives 261 to 276 tok/s where the
  predictor gives 249 to 272: no gain worth a port. On prose it is below the predictor at any cost.
- The sparse indexer's query projection left out while every block is still read (Metal does this): not on CUDA.
  With the predictor the query is always needed, and without it only the first chunk of a prompt and plain decoding
  below 8,196 tokens would save one of four small projections a layer.
- In a divided block, the helper's rows of the state part at the layer's end instead of a wait for them
  (`DS4_QWEN4_TPD_BLOCK_DEFER=1`): slower. The first card's wait does go (0.89 → 0.19 ms of a four-row block), but
  the state part costs by the call and not by the row, so two calls a layer cost more than the wait: four rows
  10.5 ms against 9.8, sixteen rows 29.0 against 28.0, the code rewrite 465 against 480 tok/s.

## Exactness

- **Plain decoding:** all 248,320 logits of every decode position are hashed. 256 and 400 steps give the same hashes
  on one card, on both cards with every piece on, and on both cards with driver events. The layer split, the
  two-card prompt passes and streamed experts give the one-card logits too.
- **Drafted decoding, greedy:** the answer text of whole runs is compared with plain greedy decoding: identical in
  every card mode and with every switch above.
- **Wide verify blocks:** a prompt pass in chunks of 3 to 16 rows on the block's kernels gives the hash of one-row
  chunks, on one card and on both. With the model's own next tokens as drafts (`DS4_QWEN4_ORACLE_ROWS`), blocks of
  2, 3, 4, 5, 6, 8 and 16 rows turned none down.
- **Blocks divided between the cards:** with `DS4_QWEN4_TPD_BLOCK_PROMPT=1` a serial prompt pass in chunks of 4, 5,
  6, 7, 8, 12 and 16 rows takes the divided path; the logits after it and of the 16 steps that follow have the
  hashes of one card in one-row chunks, also with the rows shared 25 : 75 and 75 : 25 (2 December).
- **The two-card prompt pass of 2 December (rows read ahead, kernel copies):** the logits after prompts of 17,000,
  24,000 and 30,000 tokens and of the 16 steps after them have the hashes of one card. With the pairs following each
  other without a wait: the same at 17,000, 20,000, 24,000, 30,000, 50,000 and 100,000 tokens, and at 60,000,
  250,000 and 440,000 tokens the hashes of the pass with the wait.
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
`nvidia-discrete-gpu-fixes`, 69 commits as of 1 December 2026, MIT). The end-of-turn fix for the server's chat cache is
upstream's pull request 1325.
