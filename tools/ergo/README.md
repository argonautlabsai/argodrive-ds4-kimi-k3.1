# Amazon Ergo

Amazon Ergo (Hugging Face `Amazon-FMR/Ergo`, released 1 December 2026) is a mixture-of-experts model of
1.1 trillion parameters, 55 billion of them used by a token. This directory and a few files at the top of the tree
run its 4-bit build straight from the released files, on a CPU, on Apple Metal and on NVIDIA cards (one or two). It
is not yet a model family of the `ds4` program: the programs below are their own, and take token ids; a chat command
and an OpenAI-style endpoint sit on top of them.

## Quick start

```
git clone https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1 && cd argodrive-ds4-kimi-k3.1
./download_model.sh ergo-2bit      # the 2-bit variant, 391 GiB, into ./gguf/Ergo-2bit-Argodrive
./download_model.sh ergo           # or the release as Amazon published it, 583 GiB, into ./gguf/Ergo-mxfp4

# Apple silicon with 128 GB:
make ds4-ergo
python3 tools/ergo/ergo_chat.py gguf/Ergo-2bit-Argodrive "What is the capital of France?"

# NVIDIA cards (Linux), two cards:
make ds4-ergo-cuda
DS4_ERGO_ARGS="--tp --tp-dense own" python3 tools/ergo/ergo_chat.py gguf/Ergo-2bit-Argodrive --engine ./ds4-ergo-cuda
```

The download needs the Hugging Face command (`python3 -m pip install -U huggingface_hub hf_xet`) and a fast NVMe
drive with room for the model and 17 GiB more (the first run writes `ergo-transposed.bin`, 16 GiB). Set
`DS4_GGUF_DIR=/path/on/that/drive` to download elsewhere. The script checks the space first, fetches a fixed revision
(the files listed in `tools/ergo/ergo-2bit-files.tsv` and `ergo-mxfp4-files.tsv`), keeps the files already complete
if it is run again, checks every file's size, and prints the commands to run it with the directory filled in.
`python3 tools/ergo/ergo_download_check.py verify tools/ergo/ergo-2bit-files.tsv DIR --sha256` also checks the SHA-256
of the large files. Without a message, `ergo_chat.py` is a conversation. More drives, the drafter, the endpoint and
the speeds: below.

| File | What it is |
|---|---|
| `ds4_ergo.h` | The reader for the released files and the model's arithmetic, in stages. Shared by all the programs. |
| `tools/ergo/ergo_ref.c` | The reference: the whole model on the CPU, one token at a time. `make ergo-ref` |
| `ds4_ergo_metal.m` | The engine on Apple Metal. `make ds4-ergo` |
| `ds4_ergo_cuda_host.c`, `ds4_ergo_cuda.cu`, `ds4_ergo_cuda.h` | The engine on NVIDIA cards (Linux), one card or two. `make ds4-ergo-cuda` |
| `ds4_ergo_dspark.h` | The model's drafter (`Amazon-FMR/Ergo-dspark`) for the CUDA engine, with exact verification. |
| `ds4_ergo_cuda_mock.c` | The CUDA engine without a card: its kernels on the CPU in their documented order. `make ds4-ergo-cuda-mock` |
| `tools/ergo/ergo_cuda_test.c`, `ergo_cuda_verify.sh` | The kernels against the CPU; the engine's tokens against reference token files. |
| `tools/ergo/ergo_dspark_test.c`, `ergo_dspark_compare.py` | The drafter on its own, from an export of the model's streams. |
| `tools/ergo/ergo_read_test.c` | What the drives give the engine's kind of reads, without the engine. `make ergo-read-test` |
| `tools/ergo/ergo_tok.py` | The tokenizer and the chat prompt in plain Python (no packages). |
| `tools/ergo/ergo_cache_sim.py` | How many experts a token reads from disk for a given amount of memory, from a run's routes. |
| `tools/ergo/ergo_hot_sim.py`, `ergo_block_sim.py` | Replays behind two entries of "Tried and left out": a hot list made beforehand, and drafted blocks. |
| `tools/ergo/ergo_chat.py` | `ergo_chat.py MODEL_DIR ["message"]`: one turn, or a conversation with the engine kept up; the reply is printed as it is generated. |
| `tools/ergo/ergo_server.py` | An OpenAI-style chat endpoint over one engine that stays up. Standard library only. |

## The model as the files hold it

65 safetensors shards, 583 GiB. Nothing is converted: both programs map the shards where they are (they may sit on
two drives, with links in one directory).

| Part | Size | Form |
|---|---|---|
| Routed experts: 63 layers x 256, a token uses 8 a layer | 535.5 GiB, 34 MiB each | MXFP4: 4-bit values two to a byte, one scale byte for 32 inputs |
| Attention: one projection to 64 query + 8 key + 8 value heads of 128, and an output projection | 18 GiB | bfloat16 |
| Shared expert of each layer (8192 -> 8192 -> 8192) | 15.75 GiB | bfloat16, stored input-major |
| Token embedding / output head (262,144 x 8192) | 8 GiB / 4 GiB | float32 / bfloat16 |
| Layer 0's dense MLP (8192 -> 32768 -> 8192), norms, routers | 1.3 GiB | bfloat16, float32 |

The arithmetic follows the published implementation (`transformers`, `models/ergo/modeling_ergo.py`): the stream and
every RMSNorm in float32; the branches in bfloat16 (operands rounded to bfloat16, sums in float32, results rounded);
rotary positions and a 512-token window on three layers of four, the whole context and no positions on every fourth;
relu(x)^2 as the activation; each expert's output through its own RMSNorm scale before the weighted sum; after each
branch `h = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * h`.

## Running

Needed: a Mac with Apple silicon and 128 GB of memory (the engine keeps 39 GiB of the model and a pool of experts
locked in memory), the Xcode command line tools, Python 3, and the 4-bit build of the model from Hugging Face
(`Amazon-FMR/Ergo`, 583 GiB; `./download_model.sh ergo` fetches it) on a fast drive. Nothing is converted.

```
make ergo-ref ds4-ergo
M=~/Models/Amazon-Ergo/Ergo-mxfp4                     # the directory with the 65 shards and tokenizer.json

python3 tools/ergo/ergo_chat.py $M "What is the capital of France?"       # one turn
python3 tools/ergo/ergo_chat.py $M                                        # a conversation: type a line a turn
python3 tools/ergo/ergo_chat.py $M --mirror /Volumes/NVME2/Ergo-mxfp4     # a second copy of the shards on another drive
```

The reply is printed as it is generated, the model's reasoning first. With token ids instead of text:

```
IDS=$(python3 tools/ergo/ergo_tok.py $M chat "What is the capital of France?")
./ds4-ergo $M --ids "$IDS" --gen 64 > out.ids
python3 tools/ergo/ergo_tok.py $M decode "$(cat out.ids)"
```

`ergo_tok.py MODEL_DIR chat TEXT` writes the chat prompt's ids (the default system turn, the reasoning block open;
`chat-nothink` closes it; `encode` is plain text). Generation is greedy and stops at `<eos>` or `<ctrl100>`.

`ds4-ergo` options: `--gen N`, `--experts-gib G` (memory for experts; by default the machine's memory less 72 GiB, 56 at most), `--repeat N` (the same run N
times; from the second pass its experts are in memory), `--mirror DIR` (another copy of the shards on another drive, up to three
of them), `--routes FILE`, `--stream`, `--serve` with `--ctx N` (below), `--dump PREFIX`, `--check PREFIX` (compare the stream
after every layer with a reference run's dump), `--spine q8` (NOT exact, off by default:
[an 8-bit spine](#an-8-bit-spine-optional-not-exact)). `ergo-ref` options: `--gen N`, `--score` (how the model rated each prompt
token's successor), `--dump PREFIX`.

The first run of `ds4-ergo` writes `ergo-transposed.bin` (16 GiB, once, about a minute) next to the model: the
shared experts' and routers' matrices are stored input-major, which a GPU kernel would have to walk column by
column, so they are used from a transposed copy.

## How the Metal engine holds the weights

- The 39 GiB every token needs are not copied: Metal buffers are laid over the mapped files, and the pages are locked
  in memory. Without the lock the system gives them away between tokens, because it does not see the GPU's use of
  them, and each token reads them from the drive again.
- An expert is read from its shard into a slab of a Metal buffer when the router first picks it (parallel uncached
  reads of 512 KiB pieces of its four planes) and keeps the slab until `--experts-gib` worth are in memory and another needs it. The slabs are locked in memory as well: under memory pressure the system otherwise compresses them between
  tokens, and a token whose experts are all in memory then takes seconds instead of 0.2 s.
- The matrix products run on the GPU, a simdgroup of 32 threads a row; norms, rotary positions, the attention over
  the cached keys and values and the router's choice run on the CPU between them (three GPU waits a layer).

## Staying up between the turns of a chat

`ds4-ergo MODEL_DIR --serve` reads requests from standard input, a line `gen N ids 1,2,3` each: the whole
conversation's ids so far and the number of tokens to generate. The reply's ids are written one to a line, then
`end`. The engine keeps the keys and values of the positions it has computed (`--ctx N` of them, 4096 by default,
0.5 MiB each) and the experts in memory, and for a new request computes only the positions from the first one that
differs. `ergo_chat.py MODEL_DIR` without a message is a conversation over it.

Second turn of a two-turn chat, two drives: its 18 new prompt tokens took 8.3 s with the 112 positions before them
kept; a fresh engine given the same 130 tokens took 28.6 s after 15 s of starting up. The same tokens and the same
stream hash as the fresh run.

## An API over it

```
python3 tools/ergo/ergo_server.py MODEL_DIR [--mirror DIR]... [--port 8091] [--ctx 8192] [--engine PATH]
curl http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 200}'
```

`POST /v1/chat/completions` (with `"stream": true` the reply comes as server-sent events), `GET /v1/models`,
`GET /health`. The server starts one engine with `--serve` and passes it each request's whole conversation; the
engine computes only what the requests before did not.

- Generation is greedy; `temperature`, `top_p` and `seed` are accepted and ignored.
- The reasoning comes back as `reasoning_content` beside `content`. An assistant message sent back WITH its
  `reasoning_content` is recognised by the engine as already computed (second turn of a test chat: 13 new prompt
  tokens read, 108 positions kept); without it the earlier reply is rendered with an empty reasoning block, as the
  model's chat template does, and computed again from there. `"enable_thinking": false` closes the reasoning block.
- Text in messages is literal: a control token's spelling in a message stays text and cannot end a turn.
- One request at a time, the others wait. Tools and images are refused. It listens on 127.0.0.1 unless `--host`
  says otherwise, and has no authentication of its own.

## Reading from several drives

With `--mirror DIR` (once for each further copy of the shards) all the drives read a layer's experts together. The
reads of a layer are one list of 512 KiB pieces; every drive has reader threads of its own (18 for the first, 9
for each further one; `DS4_ERGO_READERS=18:9:9`) and each thread takes the next piece off the list when it is
free. So each drive reads as fast as it can at that moment, no rates are set, and all finish together. A copy that
lacks a shard or fails a read is passed over for those pieces. A copy is whole files, checked when it is written;
single reads are not checked against a checksum.

Measured alone with scattered uncached reads, the internal drive gives 12.8 GiB/s and a WD_BLACK SN8100 in a
Thunderbolt 5 enclosure 6.6 GiB/s; together they add up (19.4 GiB/s with one, 26.0 GiB/s with two). In generation,
where a layer's list is 34 to 270 MiB, three drives delivered 23 GiB/s: a list takes 0.5 ms plus its bytes at
25.5 GiB/s (`DS4_ERGO_READ_TRACE=FILE` writes every list's bytes and microseconds).

## Measured (MacBook Pro M5 Max, 128 GB)

The same chat each time: a 65-token prompt, 47 tokens generated from a cold start, the same stream hash in every
run. Each figure was measured twice, with 56 GiB of experts in memory (the default on this machine).

| The shards on | Prompt | Generation |
|---|---|---|
| the internal drive | 26.1-26.3 s = 2.5 tok/s | 1.40 tok/s |
| the internal drive and one Thunderbolt NVMe drive | 19.4-20.0 s = 3.3 tok/s | 1.90-1.91 tok/s |
| the internal drive and two | 15.8-15.9 s = 4.1 tok/s | **2.32-2.33 tok/s** |

Memory for experts, three drives (`--experts-gib`; all of it is locked in memory, beside the 39 GiB every token
needs):

| Memory for experts | Experts read per generated token | Generation |
|---|---|---|
| 48 GiB | 235 of 504 | 2.20 tok/s |
| 56 GiB (the default with 128 GiB) | 214 | 2.32-2.33 tok/s |
| 60 GiB | 206 | **2.40-2.41 tok/s** |

60 GiB was the most this machine could lock; with 64 GiB the system refused part of it (2.02 tok/s on two drives,
against 1.90 with 56 and 1.75-1.78 with 48). A run with 56 GiB locks 95 GiB of the machine's 128.

| | |
|---|---|
| A token whose experts are in memory | 0.19 s = **5.4 tok/s** (experts and MLPs 0.11 s, attention projections 0.055 s, output head 0.01 s) |
| What a generated token waits for, three drives | reading 70-75 %, GPU 18-21 % |
| After a layer's last read | the GPU is done 0.32 ms later (20 ms a token): the work for the experts that were read ran while the others were still being read. An expert's up projection is in memory 0.8 ms before the whole expert. |
| CPU reference | 9-10 s a token with the model on a USB drive, nearly all of it reading |

How the figures got there, the same 48 tokens each time:

| | Prompt | Generation |
|---|---|---|
| 49 of the 65 shards on a USB SSD (about 1.1 GB/s) | 625 s | 0.093 tok/s |
| All shards on the internal drive | 61 s | 0.75-0.83 tok/s |
| + GPU keep-alive | | 1.02 tok/s |
| + the shared expert and the experts in memory run while the others are read | | 1.12 tok/s |
| + 48 GiB for experts instead of 40, and the expert put out chosen by use and age | | 1.26 tok/s |
| + the prompt a layer at a time, each expert read once | 39 s | |
| + reader threads for each drive; the prompt handed to the GPU in batches; each expert computed as it arrives | 26.6 s | 1.36-1.38 tok/s |
| + a second drive | 19.7 s | 1.87 tok/s |
| + a third drive | 16.4-17.9 s | 2.16-2.26 tok/s |
| + the prompt's bfloat16 products for 8 tokens at once | 15.6 s | 2.20 tok/s |
| + 56 GiB for experts | 15.8 s | 2.32-2.33 tok/s |
| + 60 GiB for experts | 15.9 s | 2.40-2.41 tok/s |

The prompt is read a layer at a time for all its tokens. Read token by token, the 65-token prompt had 15,459
experts read from disk, the same ones again and again as they passed through the cache; a layer at a time an
expert is read once for every token that uses it: 7,603 experts. The GPU gets a layer's work in batches: all the
tokens' query/key/value projections, then their attention outputs, then the experts, with the shared expert and
the experts in memory sent while the reads start and every other expert sent, for all the tokens that use it, as
soon as its last piece is read. The bfloat16 products take 8 tokens to a kernel (a row of the weights is read once
for all 8). Each token's arithmetic is unchanged (a token attends to the earlier ones of the same layer, whose
keys and values are stored before it): the prompt pass, the token-by-token order
(`DS4_ERGO_PROMPT_BY_TOKEN=1`) and every setting of the switches print the same hash of the computed streams.

In generation too an expert that had to be read is sent to the GPU as soon as it is in, not after the layer's last
read (`DS4_ERGO_WAVES=0` for the old order: 2.07 against 2.18-2.21 tok/s on three drives).

The keep-alive is the Kimi K3 Metal path's: a GPU whose work comes in pieces with waits between them is taken for
idle by its power manager, which lowers its clocks. With every expert in memory and a 10 ms pause a layer where a
read would be, a token's GPU time went from 0.18 s to 1.0 s, whether the CPU slept or span in the pause. One
threadgroup of arithmetic-only work on a queue of its own brings a cold token's GPU time from 0.45 s to 0.22 s.
`DS4_ERGO_KEEPALIVE=0` turns it off, `=1` runs it only during reads.

The model is larger than the machine: 112 tokens of that chat used 9,403 different experts (312 GiB). Replaying its
routes against other amounts of memory for experts (least recently used out):

| Memory for experts | Read from disk per generated token |
|---|---|
| 40 GiB | 9.1 GiB |
| 64 GiB | 6.9 GiB |
| 150 GiB | 3.2 GiB |
| 200 GiB | 2.2 GiB |
| 312 GiB (everything the chat used) | 1.3 GiB (experts not used before) |

So on this machine the speed of a reply is the drives': about 8 GiB a token at their combined rate, plus 0.11 s.

Which expert gives up its slab: the one with the least `sqrt(uses) / (1 + age in tokens / 4)`. On the test chat
this reads 7 % fewer experts than putting out the least recently used (`DS4_ERGO_CACHE=lru`), at every cache size
tried; putting out the least often used reads 7 % more.

## On NVIDIA cards (CUDA)

`ds4-ergo-cuda` is the port of the Metal engine to Linux and NVIDIA cards: the same stages of `ds4_ergo.h`, the same
rounding points, the same cache of experts and the same order of work, with the matrix products, the router's sums
and the attention over the cached keys and values on the cards.

```
make ds4-ergo-cuda                      # asks nvidia-smi for the card; elsewhere: make ds4-ergo-cuda CUDA_ARCH=sm_120
M=/path/to/Ergo-mxfp4
IDS=$(python3 tools/ergo/ergo_tok.py $M chat "What is the capital of France?")
./ds4-ergo-cuda $M --ids "$IDS" --gen 64                          # one card
./ds4-ergo-cuda $M --tp --tp-dense own --ids "$IDS" --gen 64      # two cards, both on every token
python3 tools/ergo/ergo_chat.py $M --engine ./ds4-ergo-cuda       # a conversation
python3 tools/ergo/ergo_server.py $M --engine ./ds4-ergo-cuda --engine-arg=--tp --engine-arg=--tp-dense --engine-arg=own
```

Tested on one setup only: two RTX PRO 6000 Blackwell Max-Q (96 GB each), driver 595.99, CUDA 13.3 (`nvcc` 13.3),
gcc 15, Linux, 32 CPU threads and 83 GiB of host memory. The kernels use plain `fmaf` and warp shuffles, so other
cards should build with `CUDA_ARCH=sm_XX`; that is untested. `--fmad=false` and `-ffp-contract=off` in the Makefile
are required: they make the documented order of additions the one that runs. `-march=native` makes the binary for
the CPU it was built on.

**How it holds the model.** The 39 GiB every token needs are copied to the cards at the start. An expert is read when
the router first picks it (uncached `O_DIRECT` reads into page-locked staging, then a copy to the card) and stays in a
pool in card memory; the expert that leaves is the one with the least `sqrt(uses) / (1 + age in tokens / 4)`, as on
Metal. The shared expert and the experts already in the pool are computed while the others are read, each of those
as soon as it lands. `--host-gib G` adds a second tier in page-locked host memory (at most 26 GiB) for experts that
fall out of the cards. `--mirror DIR` reads from further copies of the shards on other drives at the same time.

**Two cards:**

| Option | What each card holds | Experts in card memory |
|---|---|---|
| `--gpu 0,1` | the layers split: 0-31 on one card, 32-63 on the other, each with its own layers' experts | about 147 GiB |
| `--tp` | every product's rows split between the cards; the dense weights on both; each expert on one card | about 108 GiB |
| `--tp --tp-dense own` | as `--tp`, but each card holds only its rows of the dense weights | about 147 GiB |
| `--tp --tp-experts both` | every expert on both cards (for comparison) | about 55 GiB |

A row is computed by the same kernel wherever it falls, so every mode prints the same hash of the computed streams
as one card does. Memory: one card needs the 39 GiB, 1.25 GiB and room for at least 16 experts; `--tp --tp-dense own`
needs 19.5 GiB a card and the same. The engine refuses a card on which another program holds more than 1.5 GiB unless
`--share-cards`.

**The host tier.** `--host-gib` is at most 26 and the engine page-locks at most 30 GiB in all;
`DS4_ERGO_HOST_MAX_GIB=G` raises the cap to G (and the total to G + 4) on a machine that may lock more. Its slabs are
the cards' slabs: with the 2-bit variant a 2-bit expert takes one (18.75 MiB) and an MXFP4 expert an aligned pair.

**The drafter.** `--draft` loads `Amazon-FMR/Ergo-dspark` (from `Ergo-dspark` beside the model's directory, or
`--drafter FILE` for its `model.safetensors`; 5.9 GiB on the card with more room) and checks its 8 proposed tokens with the model in one pass.
The model's own choice after each position decides; the result is exactly plain greedy decoding (the same tokens and
the same hash, checked with real, perfect and deliberately wrong drafts). `--draft-n conf` submits only as many drafts
as the drafter's confidence makes worth their cost.

### Measured (two RTX PRO 6000 Blackwell Max-Q, the model on a RAID 0 of three PCIe 5 NVMe drives)

The same chat as on the Mac: a 65-token prompt, 47 tokens generated. "Cold" is the first request of a new process;
"repeat" is the same request again in the same process (it still reads: the request passes more experts through the
pool than the pool holds). Every row prints the same tokens and the same hash of the streams.

| | Prompt, cold / repeat | Generation, cold / repeat |
|---|---|---|
| One card | 6.7 / 7.0 tok/s | 2.9 / 3.1 tok/s |
| Two cards, layers split | 6.7 / 8.5 | 5.1 / 5.7 |
| Two cards, `--tp` | 6.7 / 7.7 | 4.3 / 4.7 |
| Two cards, `--tp --tp-dense own` | 6.7 / 8.5 | 5.3 / 6.0 |
| The same, `--host-gib 24` | 6.2 / 9.0 | 5.6 / 6.3 |
| The same, `--mirror` a second copy on a fourth NVMe drive | 8.3 / 10.5 | 5.5 / 6.2 |
| The same, `--draft --draft-n conf` | 6.7 / 8.5 | 5.3 / 6.3 |
| **`--tp --tp-dense own --mirror ... --draft --draft-n conf`** | **8.3 / 10.7** | **6.1 / 7.0** |
| A token whose experts are all in memory (first 12 layers, scaled to 64) | | about 21 (`--tp`), 14 (one card) |

A long prompt, 2,947 tokens: **76.0 tok/s** with `--tp --tp-dense own`, 51.5 tok/s on one card (it reads every expert
once, 535.7 GiB at about 26 GiB/s).

Reading is what a generated token waits for: 75-88 % of its time in every mode, against 7-30 ms on the cards. The
best row reads 3.8 GiB from the drives for each emitted token, at about 31 GiB/s from the two sources. The drafter
submitting all 8 drafts is slower when reads dominate (3.9 / 4.5 tok/s in `--tp --tp-dense own`): a block reads the
experts of positions that are then thrown away. With the confidence cut it is not.

### An 8-bit spine (optional, NOT exact)

`--spine q8` holds the big matrices of the spine (everything that is not a routed expert) in 8 bits instead of the
released bfloat16, and gives the card memory that frees to the pool of experts. It is a labelled option that changes
the model's results, as the 2-bit variant does; it is off by default, and without it every run prints the released
model's stream hashes (checked below).

| In 8 bits (Q8_0) | bfloat16 | 8 bits | Weight error |
|---|---|---|---|
| attention: query/key/value projection (`qkv`), 64 layers | 10.00 GiB | 5.31 GiB | 0.0055 |
| attention: output projection (`wo`), 64 layers | 8.00 GiB | 4.25 GiB | 0.0054 |
| shared experts: up (`sup`) and down (`sdown`), 63 layers | 15.75 GiB | 8.36 GiB | 0.0057 / 0.0059 |
| layer 0's dense MLP (`up0`, `down0`) | 1.00 GiB | 0.53 GiB | 0.0055 |
| output head (`head`) | 4.00 GiB | 2.12 GiB | 0.0054 |
| **all** | **38.75 GiB** | **20.59 GiB** | |
| kept as released: routers, norms, the embedding (a lookup on the host) | | | |

The weight error is sqrt(sum (w - w')^2 / sum w^2) over the group. Q8_0 is GGML's: a float16 scale for each 32
inputs of a row and 8-bit codes, the codes and the scales in planes of their own (`ds4_ergo_q8.h` says it in full).
The activations round where they always do: operands rounded to bfloat16, sums in float32.

```
make ergo-spine8 ds4-ergo-cuda
./ergo-spine8 $M [--out FILE] [--keep LIST]     # 20.6 GiB, MODEL_DIR/ergo-spine-q8.bin by default; 26 s on the RAID
./ds4-ergo-cuda $M --tp --tp-dense own --spine q8 [--spine-file FILE] [--spine-keep LIST] --ids "$IDS" --gen 64
```

The converter reads the released bytes (uncached) and writes the file beside the model or to `--out`; the shared
experts are turned first, so that a row is an output. `--keep LIST` leaves matrices out of the file, and the engine
uses those at released precision; `--spine-keep LIST` does the same at run time, `--spine-use LIST` uses only the
listed ones. A list: `qkv wo attn sup sdown shared up0 down0 mlp0 head all`, each with an optional `:L` or `:A-B`,
comma-separated. The engine checks that every matrix of the file was made from the model it is given (its name,
shape and a hash of its source bytes). The 2-bit variant's spine is the released bytes, so the release's file
serves it too.

**Memory.** With `--tp --tp-dense own` a card holds 10.4 GiB of weights instead of 19.5, and the pool of experts
grows by what that frees, without being told: 2,491 released experts a card instead of 2,218 (82.7 GiB instead of
73.6), 165.4 GiB over two cards instead of 147; for the 2-bit variant 4,518 slabs a card instead of 4,022 (with the
drafter on it, 4,191 instead of 3,695).

**Speed** (5 December, the first measurement). The chat of the figures above (65-token prompt, 47
generated), each run a fresh process and its second pass (`--repeat 2`), the spine off and on with the same build,
interleaved, two rounds (the second in reverse order); the RAID read 20.3 GiB/s before and 20.4 after
(`ergo_read_test`, 12 readers of 4 MiB). "2-bit" is the variant with the most used 20 % kept (the published one's
3,226 experts, as an index over the released shards and the 2-bit layer files on the same array).

| | Prompt, cold | Generation, cold | GiB read a generated token | Second pass | GiB a token |
|---|---|---|---|---|---|
| 2-bit, `--tp --tp-dense own --draft --draft-n conf --host-gib 24` | 8.5 s | 10.81 tok/s | 1.41 | 12.55 tok/s | 1.04 |
| the same with `--spine q8` | 7.6 s | **12.13 tok/s (+12 %)** | 1.24 | **14.60 tok/s (+16 %)** | 0.83 |
| 2-bit, `--tp --tp-dense own` | 7.0 s | 7.87 tok/s | 1.54 | 9.03 tok/s | 1.22 |
| the same with `--spine q8` | 7.0 s | **9.36 tok/s (+19 %)** | 1.22 | **10.96 tok/s (+21 %)** | 0.91 |
| release, `--tp --tp-dense own` | 9.8 s | 5.22 tok/s | 3.30 | 5.92 tok/s | 2.77 |
| the same with `--spine q8` | 9.8 s | **5.82 tok/s (+12 %)** | 2.94 | **6.70 tok/s (+13 %)** | 2.41 |

The two rounds agree within 1 %, except the drafter's runs without the spine (11.05 and 10.57 cold, 12.81 and 12.28
in the second pass; the figures are their means). Most of the gain is
the larger pool (fewer reads); the rest is the products: the cards' time for the 47 tokens fell from 0.97 s to
0.82 s. One 8-bit product of 8192 x 32768 takes 0.18 ms against 0.35 ms in bfloat16 (one vector); with 9 vectors at
once the two are level (0.66 / 0.63 ms), so a prompt is not slower.

**Quality, group by group.** Each group alone in 8 bits (`--spine-use`), the quick held-out set (the second chat
sequence and the plain prose, 5,070 positions) against the release, as the 2-bit work measured (`DS4_ERGO_LOGITS`,
`ergo_kl_table.py`); with the spine off the same run gives KL 0.00000 and the reference's stream hashes.

| In 8 bits | Saves | Mean KL | Same top token | KL, positions the model writes | Same top token there | Prose perplexity (4.904) |
|---|---|---|---|---|---|---|
| all | 18.16 GiB | 0.0852 | 93.29 % | 0.0583 | 94.14 % | 4.935 |
| qkv | 4.69 GiB | 0.0821 | 93.33 % | 0.0589 | 94.16 % | 4.919 |
| wo | 3.75 GiB | 0.0809 | 93.27 % | 0.0545 | 94.16 % | 4.918 |
| sup | 3.70 GiB | 0.0862 | 93.12 % | 0.0582 | 93.87 % | 4.925 |
| sdown | 3.70 GiB | 0.0847 | 93.33 % | 0.0630 | 94.22 % | 4.923 |
| mlp0 (layer 0 only) | 0.47 GiB | 0.0818 | 93.43 % | 0.0580 | 94.30 % | 4.904 |
| attention of layers 0-3 | 0.52 GiB | 0.0843 | 93.55 % | 0.0605 | 94.44 % | 4.930 |
| shared experts of layers 1-4 | 0.47 GiB | 0.0819 | 93.65 % | 0.0557 | 94.55 % | 4.938 |
| attention of layers 60-63 | 0.52 GiB | 0.0003 | 99.72 % | 0.0001 | 99.79 % | 4.904 |
| shared experts of layers 60-63 | 0.47 GiB | 0.0002 | 99.74 % | 0.0001 | 99.82 % | 4.905 |
| head | 1.88 GiB | 0.0001 | 99.68 % | 0.0001 | 99.67 % | 4.910 |
| for scale: one cold expert in 2 bits | | 0.0318 | 96.86 % | 0.0180 | 97.56 % | 4.903 |
| for scale: layer 1's experts in 2 bits | | 0.0939 | 92.98 % | 0.0714 | 93.79 % | 4.925 |

The cost is not the size of what is changed but where: anything in 8 bits early in the model (even layer 0's MLP, a
quarter of a percent of the spine) costs what the whole spine costs, the KL of a changed choice of experts in every
layer after it ("How the quality is measured" above); the head and the last layers' matrices, with few or no routers
after them, cost next to nothing.

**The yardstick: no 8 bits at all.** `DS4_ERGO_BF16_REVERSE` (testing only) keeps the spine in bfloat16 and changes
nothing but the order in which each product adds its 256-element chunks (descending instead of ascending): exact
products, another rounding of their sums, as another engine or card would have. On the same quick set:

| | Mean KL | Same top token | KL, positions the model writes | Prose perplexity (4.904) |
|---|---|---|---|---|
| all of the spine in 8 bits | 0.0852 | 93.29 % | 0.0583 | 4.935 |
| all of the spine in bfloat16, additions in another order | 0.0877 | 93.12 % | 0.0631 | 4.891 |
| layer 0's MLP in 8 bits | 0.0818 | 93.43 % | 0.0580 | 4.904 |
| layer 0's MLP in bfloat16, additions in another order | 0.0833 | 93.33 % | 0.0587 | 4.932 |

So what the 8-bit spine costs on this measure is what any change of the arithmetic's rounding costs this model: the
KL is the router's sensitivity, not damage that the 8 bits do. The prose perplexity moves by +0.6 % with the 8 bits
and by -0.3 % with the other order: noise of that size.

**Where it starts.** The spine in 8 bits from layer L to 63 (attention and shared experts) and the head, the rest as
released (`--spine-use attn:L-63,shared:L-63,head`), quick set:

| From layer | Saves | Mean KL | Same top token | KL, positions the model writes | Prose perplexity |
|---|---|---|---|---|---|
| head only | 1.88 GiB | 0.0001 | 99.68 % | 0.0001 | 4.910 |
| 56 | 3.87 GiB | 0.0007 | 99.19 % | 0.0005 | 4.908 |
| 48 | 5.86 GiB | 0.0028 | 98.68 % | 0.0019 | 4.911 |
| 40 | 7.85 GiB | 0.0060 | 97.81 % | 0.0044 | 4.905 |
| **32** | **9.84 GiB** | **0.0134** | **96.94 %** | **0.0099** | **4.910** |
| 16 | 13.83 GiB | 0.0539 | 94.14 % | 0.0382 | 4.911 |
| 0 (all) | 18.16 GiB | 0.0852 | 93.29 % | 0.0583 | 4.935 |

There is no sharp knee: the KL grows 2 to 4 times for every 8 layers further forward, up to the level any change of
the rounding gives. From layer 32 on (the "mixed" spine below: `--spine-keep attn:0-31,shared:0-31,mlp0`) it stays
under half of the floor of one cold expert in 2 bits (0.032) with 54 % of the memory saved.

**The finalists on the whole held-out set** (12,435 positions; 11,913 the model writes itself), as the 2-bit
variants were measured. "Other order" is the yardstick above (no 8 bits) on the whole set.

| Against the release | Spine on the cards | Mean KL | Same top token | KL, positions the model writes | Same top token there | Prose perplexity (4.904) |
|---|---|---|---|---|---|---|
| release + all of the spine | 20.6 GiB | 0.0855 | 93.62 % | 0.0625 | 94.45 % | 4.935 |
| release + mixed spine (layers 32-63, head) | 28.9 GiB | 0.0104 | 97.47 % | 0.0076 | 97.83 % | 4.910 |
| release, other order | 38.75 GiB | 0.0851 | 93.70 % | 0.0623 | 94.53 % | 4.891 |
| release, one cold expert in 2 bits (the floor of any change) | 38.75 GiB | 0.0407 | 96.33 % | 0.0280 | 97.00 % | 4.903 |
| 2-bit (most used 20 % kept) | 38.75 GiB | 0.1868 | 88.65 % | 0.1578 | 89.44 % | 5.183 |
| **2-bit + all of the spine** | 20.6 GiB | **0.1903** | **88.83 %** | **0.1625** | **89.55 %** | 5.203 |
| 2-bit + mixed spine | 28.9 GiB | 0.1885 | 88.74 % | 0.1583 | 89.50 % | 5.187 |
| 2-bit, other order | 38.75 GiB | 0.1859 | 88.97 % | 0.1578 | 89.68 % | 5.247 |

| Against the 2-bit variant itself | Mean KL | Same top token | KL, positions the model writes | Prose perplexity (5.183) |
|---|---|---|---|---|
| 2-bit + all of the spine | 0.0786 | 94.30 % | 0.0598 | 5.203 |
| 2-bit + mixed spine | 0.0102 | 97.55 % | 0.0072 | 5.187 |
| 2-bit, other order | 0.0761 | 94.23 % | 0.0578 | 5.247 |

On the release, all of the spine in 8 bits moves the results exactly as far as another order of additions does
(0.0855 against 0.0851). On the 2-bit variant it hardly moves them further from the release (0.1903 against 0.1868;
another order: 0.1859): the variant has already changed the routers' choices everywhere, and the spine's changes
fall inside that. The prose perplexity moves by -0.3 % (release) and +1.2 % (2-bit) under the yardstick; the 8
bits' +0.6 % and +0.4 % lie inside that range.

**Checks** (5 December):
- With the switch off, the release's and the 2-bit variant's stream hashes are the published ones (chat1:
  aa4ccb7e8cd11c70 and 4a832349075c9dc8, plain and with the drafter); the quick held-out set gives KL 0.00000 and
  the reference's hashes (50ce680fe3cd225e, 4cd72cd6a60fc3cd).
- In spine mode one card, two cards with the layers split, `--tp`, `--tp --tp-dense own`, and the drafter (with and
  without a host tier, real drafts and drafts all made wrong) give the same tokens and the same hash
  (d72d275940ca55c8 on chat1, the release with all of the spine); on the 2-bit variant the drafter's run equals the
  plain one (ed127de7f3fb5bd7).
- `make ergo-q8-test`: every result of `eg_q8` (1 to 9 vectors, all rows and a card's half of them, three flag
  settings, random matrices with zero and subnormal-scale blocks and two released matrices) has the bits of
  `q8_row()`, the documented order on the CPU (8.5 million results).
- The engine without a card (`ds4-ergo-cuda-mock`, every kernel on the CPU in its documented order) and the card,
  the first two layers and the head with the spine: the same tokens and the same hash (581568d2cdd96fd6).

**The finalists' speed** (6 December). The same chat, the same method (fresh process, second pass; the spine off,
all of it and mixed, interleaved, two rounds, the second in reverse order; the RAID read 21.5 GiB/s before and 19.2
after). Generation in tokens a second, cold / second pass, and what a cold generated token read:

| Setting | Model | Spine off | All of the spine | Mixed (`--spine-keep attn:0-31,shared:0-31,mlp0`) |
|---|---|---|---|---|
| two cards, `--tp --tp-dense own` | release | 5.23 / 5.95 (3.30 GiB) | **5.84 / 6.72** (+12 / +13 %; 2.94 GiB) | 5.61 / 6.41 (+7 / +8 %; 3.06 GiB) |
| | 2-bit | 7.93 / 9.09 (1.54 GiB) | **9.44 / 11.03** (+19 / +21 %; 1.22 GiB) | 8.70 / 10.06 (+10 / +11 %; 1.36 GiB) |
| the same, `--draft --draft-n conf --host-gib 24` | release | 5.83 / 6.98 (3.26 GiB) | **6.39 / 7.40** (+10 / +6 %; 2.93 GiB) | 6.31 / 7.11 (+8 / +2 %; 2.87 GiB) |
| | 2-bit | 11.24 / 12.94 (1.41 GiB) | **12.19 / 15.36** (+8 / +19 %; 1.23 GiB) | 10.69 / 13.90 (-5 / +7 %; 1.47 GiB) |
| one card, `--gpu 0` | release | 2.88 / 3.03 (7.22 GiB) | **3.31 / 3.54** (+15 / +17 %; 6.21 GiB) | 3.06 / 3.24 (+6 / +7 %; 6.77 GiB) |
| | 2-bit | 3.69 / 3.88 (4.90 GiB) | **4.51 / 4.80** (+22 / +24 %; 3.82 GiB) | 4.09 / 4.31 (+11 / +11 %; 4.30 GiB) |

Experts' memory: two cards 2,218 / 2,491 / 2,366 released experts a card (4,022 / 4,518 / 4,291 slabs); one card
1,630 / 2,177 / 1,927 (54.1 / 72.3 / 64.0 GiB; 2,956 / 3,948 / 3,494 slabs). Every pair of rounds agreed within 2 %.
The spine changes the reply: with all of it the 48 tokens part from the released spine's after 33 (release) and 32
(2-bit), with the mixed one after 11 (release) and not at all (2-bit), so the runs do not read quite the same
experts. The drafter's runs also differ in passes: the 2-bit variant with the mixed spine needed 13 passes of the
model for the 47 tokens instead of 12 (34 of 42 drafts kept against 35 of 35), which is why that one cold run is
slower. The cold gain with the drafter was +12 % in the first measurement (10.81 -> 12.13, 5 December) and +8 % here
(11.24 -> 12.19).

Not measured yet: upstream's hosted benchmark with the spine (it will use the settings of the table "Against the
hosted model").

**What it is for.** The 2-bit variant is already a change of the model's results; all of the spine in 8 bits moves
them no further from the release than another order of additions does, and makes it 8-24 % faster in every mode.
For the release, all of the spine costs what a change of the arithmetic's rounding costs this model (the same KL as
another engine would show) for +6 to +17 %; the mixed spine costs about a quarter of the floor of any change of one
expert (KL 0.010 against 0.041) for about half of that gain.

**On Apple Metal** (6 December). `ds4-ergo` takes the same option and the same file; `ergo-spine8` now builds on
macOS too (uncached reads with `F_NOCACHE`, as macOS has no `O_DIRECT`):

```
make ergo-spine8 ds4-ergo
./ergo-spine8 $M [--out FILE] [--keep LIST]     # once: MODEL_DIR/ergo-spine-q8.bin by default, 20.6 GiB
./ds4-ergo $M --spine q8 [--spine-file FILE] [--spine-keep LIST] [--spine-use LIST] --ids "$IDS" --gen 64
```

- A labelled option, NOT exact and off by default, as on the cards: without it every result is the released
  model's, to the bit.
- The products: `ds4_ergo_q8_metal.h`, in the order `ds4_ergo_q8.h` documents (a simdgroup a row, lane l the blocks
  32 c + l, explicit fma, the lane sums as the documented tree). `make ergo-q8-metal-test` compares every result,
  one vector and 1 to 8 at once, three flag settings, the spine's shapes, with `q8_row()` on the CPU: all 8.3
  million equal to the bit on the M5 Max. The CUDA kernels give the same bits (`make ergo-q8-test`), so the quality
  figures above apply.
- Memory: 20.8 GiB of weights are kept in memory instead of 39.0. The default `--experts-gib` grows by the 18.2 GiB
  that frees; the pool of the 2-bit variant's slabs may now pass 75 GiB.

Measured on the M5 Max (128 GB): the 2-bit variant, the test chat (65-token prompt, 47 generated), the internal SSD
and a copy of the expert files on one NVMe drive (`--mirror`), a fresh process and then the same request again:

| | Experts in memory | Decode, cold | Decode, repeat | GiB read a generated token (cold) |
|---|---|---|---|---|
| spine as released | 60 GiB | 2.71 tok/s | 2.83 tok/s | 4.26 |
| `--spine q8` | 78 GiB | **3.32 tok/s (+23 %)** | **3.50 tok/s (+24 %)** | 3.63 |

The 18 GiB the spine frees went to the experts (`--experts-gib 60` against 78). Of the 3.2 s the cold run saved
on its 47 tokens, 1.8 s were reads and 1.4 s the GPU (3.8 s -> 2.4 s). Without the option the run prints the
variant's stream hash (7a7e013d5e9cd992); with it the hash is d34ebf3be484466b in every run, and the reply parts
from the released spine's after 7 tokens.

### The fastest setting

The 2-bit variant (the most used 20 % as released) with all of the spine in 8 bits, the drafter, a 52 GiB host tier
and a second copy of the 2-bit expert files on a second drive. Two RTX PRO 6000 Blackwell Max-Q, 83 GiB of host
memory, the model on a RAID 0 of three PCIe 5 NVMe drives and the copy on one PCIe 5 NVMe drive. The chat is the one
of the tables above (each figure the mean of two runs; "repeat" is the same request again in the same process):

| | Prefill: 65-token chat prompt (cold) | Prefill: 2,947-token prompt | Decode: the chat, cold / repeat | Decode: a 2,000-token reply |
|---|---|---|---|---|
| one card | 10.3 tok/s | 51.0 tok/s | 7.4 / 7.5 tok/s | - |
| two cards (`--tp --tp-dense own`) | 10.4 tok/s | 74.5 tok/s | **14.9 / 18.7 tok/s** | **16.1 tok/s** |

The 8-bit spine frees 9 GiB a card for experts; the host tier, now in the cards' 18.75 MiB slabs, holds about 2,400
experts in 52 GiB; the second drive reads beside the first. What a generated token still waits for is the latency of
each layer's few reads, not the drives' bandwidth. The output is the 2-bit variant's with the 8-bit spine: a labelled
option, not the released model's results (above); every run gives the same tokens.

```
make ds4-ergo-cuda ergo-spine8
M=gguf/Ergo-2bit-Argodrive
./ergo-spine8 $M                                   # once: $M/ergo-spine-q8.bin, 20.6 GiB
DS4_ERGO_HOST_MAX_GIB=56 ./ds4-ergo-cuda $M --tp --tp-dense own --spine q8 --draft --draft-n conf \
    --drafter /path/to/Ergo-dspark/model.safetensors --host-gib 52 --mirror /second/drive/Ergo-2bit-Argodrive \
    --ids "$IDS" --gen 2000
```

`--mirror` names a directory whose `experts/` holds a copy of the expert files; one card: `--gpu 0` in place of
`--tp --tp-dense own`. With `--host-gib 52` the engine page-locks about 53 GiB, 56 with a 2,947-token prompt.

## Checks

- Tokenizer: `ergo_tok.py` against the `tokenizers` library on 1,018 texts (code, mixed scripts, control tokens,
  whitespace runs, random strings): identical ids and identical text back.
- CPU reference: "The capital of France is" continues " Paris.", and rates the prompt's own next tokens sensibly.
- Every run prints a hash of the streams it computed (`streams ...`): two runs with the same hash computed the same
  numbers to the bit. The engine's own variants (prompt by layer or by token, keep-alive on or off, any cache size
  or policy, a second drive) all print the same hash for the same input.
- The engines against each other and the CPU reference. The streams of two engines are not equal to the bit and
  cannot be: they add a product's terms in a different order, the results are rounded to bfloat16 (8 bits), and a
  difference of one rounding step grows through the layers. Each engine gives the same tokens on every run of the
  same input (`--repeat` checks it). On the test chats the CUDA engine and the Metal engine generate the same first
  48 tokens of one reply; on two longer replies they part after 50 and 22 tokens. At the first, the two candidates
  were within 0.02 of each other in the CUDA engine's logits: a near tie. At the second they were not: the CPU reference (the whole model, one
  token at a time) agrees with the CUDA engine, and ranks the Metal engine's word fourth (log-probability -4.4
  against -0.26). So the Metal engine is further from the reference than rounding should make it on that reply; it
  is being looked into with `--check`, which compares the streams after every layer with a reference run's dump.
- The CUDA kernels: every bfloat16 and MXFP4 product is bit-equal to the documented order computed on the CPU
  (`make ergo-cuda-test`), for one token and for blocks. The drafter on its own matches the reference
  implementation's acceptance on a recorded reply (4.6 of 8 drafts kept on average).

## Tried and left out

- Metal buffers laid directly over each expert's pages in the mapped shard, with the file cache as the expert cache:
  the pages did not stay in memory from one token to the next, and the GPU's first use of them was slow.
- Keep-alive work that reads memory (a few rows of a real product) and runs only during the reads: the GPU time of
  a cold token did not change. The arithmetic-only job above, running throughout, is what works.

- Reading a layer's experts ahead of its router. `DS4_ERGO_LOOKAHEAD_STATS=1` measures two early guesses made with
  the layer's own router on an earlier state of the stream. From the layer's input (before its attention): 77 % of
  the experts the layer had to read were named, and 68 % of what the guess would have had read was used. A layer
  earlier: 65 % and 60 %. The drive is the limit here, so a wasted read costs its full time (2.8 ms an expert)
  while a right one gains at most the attention's 1.5 ms: reading ahead would lose.
- A fixed share of every layer's bytes asked of a second copy on a USB SSD (the first form of `--mirror`): with
  8 % of the bytes asked of the USB drive the chat's generation fell from 1.26 to 0.81 tok/s, with 5 % to 0.97. A
  layer waited for its slowest read. The readers described above replaced it; a USB drive was not measured again.
- Other read sizes (`DS4_ERGO_READ_KB`): with one drive 256 KiB to 16 MiB are within a tenth of each other; with
  three drives 512 KiB gave 2.2 tok/s, 2 MiB 1.9 and 256 KiB 2.0.
- A list of hot experts made beforehand, as the DeepSeek path's ranking file is (`ergo_hot_sim.py`, two chats on
  different subjects, 48 GiB): with the cache as it is, filled on demand, 46-51 % of the experts a generated token
  needs are in memory; with a fixed list made from the other chat 36-37 %; with the best list for the very tokens
  generated, known only afterwards, 61-63 %. The two chats share 938 of their 1,445 most used experts. Loading the
  other chat's list before the prompt changes nothing for the reply: the prompt alone passes 252 GiB of experts
  through the 48 GiB.
- Naming a layer's misses from the tokens before (`DS4_ERGO_LOOKAHEAD_STATS` gives the router's own guess, see
  above): none of the experts a generated token has to read was picked at the same layer by the token before or
  the two before, 4 % by one of the four before, 26 % by one of the eight before. What was just used is in memory.
- Checking drafted tokens in blocks while the experts come from disk (`ergo_block_sim.py`): with every drafted
  token accepted, the best case, blocks of 8 read 9.4-9.7 GiB a token against 8.3-9.1 GiB one token at a time. A
  drafter saves GPU time, not reads; it is for a machine that holds the experts in memory. (The model accepts 4.6
  of the drafter's 8 tokens on average, measured on a 299-token reply with the drafter's reference implementation
  fed this engine's streams.)
- The experts' products for 8 tokens at once in the prompt pass (`DS4_ERGO_PROMPT_EXPERT_TOKENS=8`): three times
  slower than one token at a time on the 65-token prompt, where an expert serves four tokens on average; they no
  longer fitted under the reads (prompt 20.7 s -> 26.3 s).

## Not built yet

- A model family of `ds4` and `ds4-server` (chat, API): the tokenizer in C, sessions, sampling.
- Reading a layer's experts during its attention in the prompt pass. Measured (`DS4_ERGO_LOOKAHEAD_STATS=1`): the
  layer's router run on its input, for all the prompt's tokens, names 90 % of the experts the layer then reads, and
  87 % of what it would have had read is used; from attention to routing the drives idle for 4.0 s of a 20 s prompt.
- A checksum for every read (the Kimi path has one for its further copies).
- On Metal, a long prompt's products still take about 0.2 s a token (an 816-token prompt: 6.3 tok/s on three drives).
- The drafter on Metal (on the CUDA engine it is built, above).
- On CUDA: more than two cards (untested), and other cards than the one setup above.

## The 2-bit variant

A separate, re-quantized build of the model for machines that read experts from a drive: the most used routed
experts keep their released MXFP4 bytes, the others are quantized to about 2 bits with an importance matrix collected
by the CUDA engine on calibration prompts. Everything that is not a routed expert (attention, shared experts,
routers, norms, embedding, head: 47.5 GiB) is byte for byte as released. The 4-bit model and the engine's results
on it do not change: the released shards are read as before and print the same stream hashes.

| File | What it is |
|---|---|
| `ds4_ergo_q2.h` | The two 2-bit matrix types and the importance file's format; the kernels' order of additions on the CPU. |
| `ds4_ergo_cuda.cu` (`eg_q2`, `eg_q2_tok`) | The 2-bit products on a card. |
| `tools/ergo/ergo_calib.py` | Calibration and held-out prompts in Ergo's chat format, from `gguf-tools/imatrix/dataset/`. |
| `tools/ergo/ergo_quantize.c` | MXFP4 to 2 bits, with the importance; per expert the error. `make ergo-quantize` |
| `tools/ergo/ergo_2bit_pack.py` | Which experts keep their MXFP4 bytes; a variant to measure (an index over the released shards), or the model as published. |
| `tools/ergo/ergo_imx_stats.py`, `ergo_kl_table.py` | Routing counts of an importance file; the quality table from runs' KL files. |
| `tools/ergo/ergo_q2_test.c` | The 2-bit kernels against their CPU order, to the bit. `make ergo-q2-test` |

### The layout (format `ergo-argodrive-experts`, version 1)

A model directory of the 2-bit variant holds:

- `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `tokenizer.model`,
  `chat_template.jinja`, `LICENSE.md`: as released.
- `model-0000i-of-0000N.safetensors` and `model.safetensors.index.json`: every tensor of the release except the
  routed experts' four tensors of layers 1-63 (`layers.L.feed_forward.up_proj`, `up_proj_scale`, `down_proj`,
  `down_proj_scale`), with the release's names, dtypes, shapes and bytes.
- `experts/layer-01.bin` ... `experts/layer-63.bin`: a layer's 256 expert blobs in expert order, each at a multiple
  of 4096 bytes (zeros between), so that they can be read with uncached I/O.
- `experts/index.json`: a JSON object with `"format": "ergo-argodrive-experts"`, `"version": 1`, `"files"` (file
  names relative to the `experts` directory; file i is entry i), and `"experts"`: one object for each of the 16,128
  routed experts with `"layer"` (1-63), `"expert"` (0-255), `"up"` and `"down"` (the types of its two matrices) and
  `"parts"`: a list of `[file, offset, bytes]`. A reader ignores other keys (the published index has `"tokens"`,
  the expert's calibration tokens, and for a 2-bit expert `"err"`, its two matrices' errors).

An expert's blob is the bytes of its parts one after the other (one part in the published layout): its up matrix
(4096 rows x 8192 columns; rows are outputs) and then its down matrix (8192 x 4096). A matrix of `rows` x `cols`:

| Type | Bytes | Layout |
|---|---|---|
| `mxfp4` | rows x cols x 17 / 32 | As released: codes `[rows][cols / 2]` (element 2k in the low half of byte k; E2M1, 0, 0.5, 1, 1.5, 2, 3, 4, 6, bit 3 the sign), then scales `[rows][cols / 32]` (E8M0: 2^(e - 127)). Value: E2M1(code) x scale. 4.25 bits a weight. |
| `iq2_xxs` | rows x cols / 256 x 66 | GGML's `block_iq2_xxs` for every 256 elements of a row: float16 d, then for each 32 elements 8 bytes: four indices into GGML's `iq2xxs_grid` (256 entries of 8 magnitudes, each 8, 25 or 43), and a little-endian uint32 whose bits 7k..7k+6 index GGML's `ksigns_iq2xs` (8 sign bits; bit j set: element j of the group of 8 is negative) and whose bits 28-31 are a scale s. Value: d x (2 s + 1) / 8 x magnitude x sign. 2.0625 bits a weight. |
| `q2_k` | rows x cols / 256 x 84 | GGML's `block_q2_K` for every 256 elements of a row: 16 scale bytes (low 4 bits a scale, high 4 bits a minimum, for 16 elements each), 64 bytes of 2-bit codes, float16 d, float16 dmin. Element e: code q = (qs[32 (e / 128) + e % 32] >> 2 ((e % 128) / 32)) & 3, sc = scales[e / 16], value d x (sc & 15) x q - dmin x (sc >> 4). 2.625 bits a weight. |

The two GGML tables are in `ds4_ergo_q2.h`. An expert of the published variant is `mxfp4`/`mxfp4` (35,651,584
bytes) or `iq2_xxs`/`q2_k` (up 8,650,752 + down 11,010,048 = 19,660,800 bytes). The arithmetic around the
experts is the model's: the up product's input is the FFN-normed stream, relu(x)^2 follows, and each expert's output
gets its own RMSNorm scale before the router's weighted sum.

A variant made to be measured (`ergo_2bit_pack.py index`) is the same index over links to the released shards: a
kept expert has four parts there, the planes of the four expert tensors where the shard holds them.

### How it is made

```
make ergo-quantize ds4-ergo-cuda
M=/models/Ergo-mxfp4
python3 tools/ergo/ergo_calib.py $M calib                         # calib.requests, heldout.requests, manifest.json
DS4_ERGO_IMATRIX=ergo.imx ./ds4-ergo-cuda $M --serve --ctx 8192 --tp --tp-dense own < calib/calib.requests
python3 tools/ergo/ergo_imx_stats.py ergo.imx                     # experts reached, how the uses spread
./ergo-quantize $M ergo.imx q2 --threads 24                       # q2/layer-NN.q2: every expert in 2 bits
python3 tools/ergo/ergo_2bit_pack.py pack $M q2 Ergo-2bit --keep 0.2
```

`DS4_ERGO_IMATRIX=FILE` makes the engine's layer-at-a-time passes add, for every expert and every token routed to
it, the squares of the up matrix's input columns, and the squares of the down matrix's input columns weighted by
(route weight / rms(expert output))^2: an expert's output passes its own RMSNorm, so what an error in its down
product weighs in the layer's output is that error divided by the output's rms, times the route weight. The
quantizer uses for each expert (its sums + 16 x the layer's mean per token) / (its tokens + 16), so an expert that
calibration rarely reached gets the layer's average shape. `DS4_ERGO_LOGITS=PREFIX` (with `DS4_ERGO_LOGITS_REF`)
writes every prompt position's distribution and its KL against a reference run.

### Running it

`./download_model.sh ergo-2bit` fetches it ([Quick start](#quick-start)). The CUDA engine recognises the directory by
`experts/index.json`; everything else is as for the released model:

```
./ds4-ergo-cuda /models/Ergo-2bit --ids "$IDS" --gen 64 --tp --tp-dense own
```

A card's pool of experts is cut into slabs of the smaller expert's size (18.75 MiB): a 2-bit expert takes one, an
MXFP4 expert an aligned pair, so the same memory holds 1.8 times as many 2-bit experts. A slab that a pair leaves
free is taken first; a pair goes where the experts it puts out are worth least by the engine's rule (the larger
of the two). `--tp-experts both` is not for this variant.

### On Apple Metal

The Metal engine recognises the directory the same way, with the same options:

```
make ds4-ergo
M=~/Models/Ergo-2bit-Argodrive
python3 tools/ergo/ergo_chat.py $M "What is the capital of France?"
./ds4-ergo $M --ids "$IDS" --gen 64 --mirror /Volumes/NVME2/Ergo-2bit-Argodrive
```

- The first run writes `ergo-transposed.bin` next to the model, as for the release. The dense tensors are the
  released bytes, so the release's copy of that file does as well (a link to it).
- The pool of experts in memory is cut into slabs as on a card: 18.75 MiB, a 2-bit expert one, an MXFP4 expert an
  aligned pair, placed and put out by the CUDA engine's rule. `--experts-gib` counts the same bytes as for the
  release: 60 GiB hold 3,276 slabs against 1,807 released experts.
- `--mirror DIR`: a further copy of the expert files, in `DIR/experts/` under their names in the index (for an
  index made by `ergo_2bit_pack.py index`, also the released shards it names). A copy may lack some of the files:
  their pieces are read from the first drive.
- The products: `ds4_ergo_q2_metal.h`, IQ2_XXS and Q2_K in the order `ds4_ergo_q2.h` documents (a simdgroup a row,
  lane l the groups 32 c + l, explicit fma, the lane sums as the documented tree). `make ergo-q2-metal-test` gives
  them `ergo_q2_test.c`'s inputs and compares every result, one vector and 1 to 8 at once, with and without the
  rounding flags, to `q2_row()` on the CPU: all equal to the bit on the M5 Max, also for a real expert of the
  published files (`--expert FILE OFFSET`); with the lane sums added by `simd_sum` instead, 66 % of the results
  differ, so the test sees the order. A layer's 8 experts take 0.91 ms of the GPU, against 1.49 ms in MXFP4.
- The released model is read and computed as before: the same reads, slabs and kernels, and the same stream hash
  (the test chat on three drives: deb4bae2cbec8a59, as before the change).
- The placement of experts in slabs was replayed on the CPU (the engine's own functions) over recorded routes: every
  invariant held after each of 21,924 lists, and with the released model's sizes it reads exactly what the engine
  read on the test chat (6.83 GiB a generated token with 60 GiB).

Checked on the test chat (the 65-token prompt, 48 tokens), M5 Max:

- The published folder of the variant with 20 % kept, and an index over the released shards and the 2-bit layer
  files made with `ergo_2bit_pack.py index --keep 0.2` (the same 3,226 experts kept): the same tokens and the same
  stream hash (7a7e013d5e9cd992).
- Against the CUDA engine. Its kernels on the CPU in their documented order (`ds4-ergo-cuda-mock`, built on the Mac)
  followed the card's 48 tokens of each model and wrote every position's streams; the Metal engine computed the
  same 112 positions. The mean difference of the stream relative to its size, after layer 0 / 15 / 39 / 63:

  | | after layer 0 | 15 | 39 | 63 | the same first-choice tokens as the card |
  |---|---|---|---|---|---|
  | the release (4-bit) | 0.00020 | 0.013 | 0.040 | 0.202 | 48 of 48 |
  | the most used 20 % as released | 0.00018 | 0.015 | 0.039 | 0.180 | 10, then a near tie |
  | every expert in 2 bits | 0.00019 | 0.016 | 0.043 | 0.164 | 7, then a near tie |

  The 2-bit products are as close to the CUDA engine's as the 4-bit ones: the difference grows through the layers
  in the same way for all three (it is the bfloat16 rounding of two orders of addition, as in "Checks" above).
  Where the Metal engine's reply took another token than the card's, the CUDA order preferred the card's token by
  0.11 (20 % kept) and 0.55 (all 2-bit) in the logits, the Metal engine its own by 0.022 and 0.004: near ties. Both replies read as the card's do ("I'll respond to the user's request to write a Python
  function that checks whether a number is prime and to explain it briefly. I'll produce code that is correct and
  efficient."). The mock on the Mac is the card's kernels, not its bits: it computes exp and log of the host's
  steps with the Mac's C library, so it prints other hashes than the card (also on the release, where all 48
  tokens agree), and on the all-2-bit model it takes another token than the card at 4 of the 48 positions; at 3
  of those the Metal engine sides with the card.

Speed on the M5 Max (128 GB), 4 December 2026: the test chat (65-token prompt, 47 tokens generated), a fresh process
(cold) and then the same request again; 60 GiB for experts; generation and prompt in tokens a second, and what a
generated token reads from the drives. The internal SSD is the first drive, a WD_BLACK SN8100 in a Thunderbolt 5
enclosure each further one.

| drives | the release (4-bit) | the most used 20 % as released (published) | every expert in 2 bits |
|---|---|---|---|
| 1 | 1.43 / 1.52 (prompt 2.4 / 2.8) | 2.13 / 2.27 (prompt 3.3 / 4.1) | 3.10 / 3.32 (prompt 3.9 / 5.1) |
| 2 | 1.99 / 2.09 (prompt 3.4 / 4.0) | 2.85 / 3.00 (prompt 4.4 / 5.5) | 3.91 / 4.14 (prompt 5.1 / 6.7) |
| 3 | 2.40 / 2.51 (prompt 4.1 / 4.7) | **3.14 / 3.27** (prompt 4.9 / 6.1) | **4.05 / 4.24** (prompt 5.5 / 6.9) |
| GiB read a generated token | 6.83 / 6.36 | 4.26 / 3.91 | 2.52 / 2.24 |

- The published variant generates 1.3 times as fast as the release on three drives, every expert in 2 bits 1.7 times.
  On two RTX PRO 6000 the variants gain more (11.3 against 5.8 cold): the cards hold 147 GiB of experts, the Mac's
  pool 60 GiB, so on the Mac a token still reads 4.3 GiB of the variant against 1.5 on the cards.
- The release's row was measured with the build of this change and with the build before it in the same session:
  2.40 / 2.50 both times, the same as the 3 December figure (2.40-2.41).
- With 56 GiB for experts (the default) the variant gives 2.00 / 2.14, 2.62 / 2.77 and 3.02 / 3.11 on one, two and
  three drives.
- The second drive was also being read by an upload during these runs, and the third held only the odd layers of the
  2-bit files (it served 18 % of the variant's bytes against 26 % of the release's): the two- and three-drive figures
  of the variants are, if anything, low.

### Calibration

`ergo_calib.py` built 80,820 tokens of calibration prompts in Ergo's chat format (reasoning on and off; code review,
agent transcripts with tool calls, prose tasks, translation, maths and science questions, long context; several
languages) from `gguf-tools/imatrix/dataset/prompts.jsonl`, packed into 11 sequences of up to 8,192 tokens, and a
held-out set from other documents: 11,506 tokens of chat transcripts in two sequences and 933 tokens of plain English
prose. The importance run (three runs of the engine, `--serve --ctx 8192 --tp --tp-dense own`, 64 tokens a second
with the collection on) saw 80,758 positions:

| | |
|---|---|
| Experts reached | 16,126 of 16,128 (every layer 255-256 of 256) |
| Tokens an expert, a layer's median | 1,350-2,200; the most used expert of a layer 9,000-41,500 |
| The most used 10 / 20 / 30 % of all experts | 35.2 / 51.8 / 64.0 % of all expert uses |
| A layer's most used 10 % of its experts | 24-47 % of its uses (layer 2 the flattest, layer 23 the steepest) |

The quantizer takes about 9.5 s of a thread an expert (IQ2_XXS about two thirds of it, Q2_K one third): 16,128
experts in 2 h 41 min on 28 threads beside other work. Its errors, sqrt(sum imp (w - w')^2 / sum imp w^2) over a
matrix, token-weighted over a layer: up (IQ2_XXS) 0.23-0.38 by layer, 0.33 on average; down (Q2_K) 0.05-0.17, 0.13
on average, lowest in the first and last ten layers (the down matrix's importance is concentrated on few columns;
unweighted its error is about 0.33).

### How the quality is measured, and what any change costs

`DS4_ERGO_LOGITS` runs of the engine on the held-out prompts, the 4-bit model and a variant with the same engine
and options, give for every position the KL divergence of the variant's next-token distribution from the 4-bit
one (over the 4-bit run's 64 most likely tokens and the rest as one), whether the most likely token is the same, and
the perplexity. Every expert read through an index as released gives KL 0.00000 and the same perplexity: the
measurement itself adds nothing.

This model's results move under any change at all. One expert in 2 bits, a cold one (layer 14, 67 of 80,758
calibration tokens), already gives a mean KL of 0.032 and the same top token at 96.9 % of positions; the layer's
most used expert (37 % of its tokens) 0.064. The router's choice is close between its eighth and ninth expert often
(a difference of one rounding step changes it in about one token-layer of seven, see "Checks"), and a changed
choice moves the positions where the next token is uncertain. The KL sits on those positions: 40 % of positions
have less than 0.001, the median is 0.003, and the worst 1 % carry 40 % of the sum; chat-template positions (a turn's
label, `<ctrl0>`, `<ctrl100>`) much of it, which is why the table also gives KL and top-1 over the positions whose
next token the model writes itself. Plain prose moves little (KL 0.008 where the chat transcripts have 0.09).

One layer in 2 bits, measured on the held-out set's second sequence and the prose (5,070 positions):

| Layer 1 | KL | same top token | KL, positions the model writes |
|---|---|---|---|
| one cold expert of layer 14 (the floor of any change) | 0.032 | 96.9 % | 0.018 |
| up IQ2_XXS, down Q2_K, the importance as above | 0.094 | 93.0 % | 0.071 |
| the up matrix as released, down Q2_K | 0.084 | 93.2 % | 0.060 |
| up IQ2_XXS, the down matrix as released | 0.088 | 93.1 % | 0.068 |
| up Q2_K (weight error 0.19 instead of 0.35; 2.25 MiB more an expert) | 0.085 | 93.5 % | 0.059 |
| no calibration (uniform importance) | 0.091 | 92.9 % | 0.067 |
| the down importance without route weight and norm | 0.091 | 92.9 % | 0.065 |

Within this resolution the recipe hardly matters for one layer, and the importance matrix could not be shown to
help there; layers 1-3 together (0.094) and layers 4-6 together (0.096) cost what layer 1 alone does. What changes
the result is how many experts are in 2 bits: the variants below keep the most used ones as released.

Over the whole model the importance matrix does help. Every expert quantized to 2 bits once with the importance and
once without it (uniform weights), the same held-out set:

| All experts in 2 bits | Mean KL, positions the model writes | Top-1 the same there | Plain-text perplexity (4-bit 4.904) |
|---|---|---|---|
| with the importance matrix | 0.232 | 87.8 % | 5.354 (+9.2 %) |
| without it | 0.305 | 86.5 % | 5.504 (+12.2 %) |

### Quality: how many experts keep their released bytes

The whole held-out set (12,435 positions; 11,913 of them with a next token the model writes itself, the rest
put in by the chat template), every variant against the 4-bit model with the same engine (`--tp --tp-dense own`).
The experts kept as released are the most used in calibration (`ergo_2bit_pack.py --keep F`).

| Variant | Size | Experts as released (their share of expert uses) | Plain prose perplexity (4-bit: 4.904) | KL, positions the model writes | Same top token there | KL, all positions | Same top token |
|---|---|---|---|---|---|---|---|
| any change at all: one cold expert in 2 bits | 583.0 GiB | 16,127 | 4.903 | 0.028 | 97.0 % | 0.041 | 96.3 % |
| every expert in 2 bits | **342.8 GiB** | 0 | 5.354 (+9.2 %) | 0.232 | 87.8 % | 0.275 | 86.8 % |
| the most used 10 % as released | **366.8 GiB** | 1,613 (35.2 %) | 5.276 (+7.6 %) | 0.173 | 89.1 % | 0.205 | 88.2 % |
| the most used 20 % as released | **390.9 GiB** | 3,226 (51.8 %) | 5.183 (+5.7 %) | 0.158 | 89.4 % | 0.187 | 88.7 % |
| the most used 30 % as released | **414.9 GiB** | 4,838 (64.0 %) | 5.145 (+4.9 %) | 0.139 | 90.7 % | 0.166 | 90.0 % |
| 10 %, and all of layer 1 | 370.4 GiB | 1,850 (36.4 %) | 5.276 | 0.175 | 89.3 % | 0.210 | 88.5 % |
| 10 %, ranked by tokens x error^2 instead | 366.8 GiB | 1,613 (34.7 %) | 5.263 | 0.175 | 89.3 % | 0.207 | 88.5 % |

The 4-bit model is 583.0 GiB; everything but the experts is 47.5 GiB of each variant. Over the floor of the first
row, keeping the most used 10 % of the experts removes 29 % of the 2-bit model's KL at the positions the model writes, 20 % removes 36 % and 30 % 45 %;
keeping a whole sensitive layer, or ranking by the experts' errors, adds nothing that this measurement can see. The
upstream 2-bit build of this model (the recipe of the second row, 343 GiB) reports +4.2 % perplexity on a text of
its own of 190 tokens; on this held-out prose the same recipe is +9.2 %. The texts differ, and these results do not
show the second row to be better than it; the rows below it are measurably better at 7-21 % more size. Upstream's
own benchmark against the hosted model is in the next section.

Perplexity on the held-out chat transcripts is left out of the table: the 4-bit model itself is unsure on many of
their positions (they are converted from another model's transcripts), and the 2-bit model even scores 6 % lower
there, all of it on one long sequence. KL against the 4-bit model and the prose are the measures used.

### Against the hosted model: upstream's benchmark

Upstream's fixture for Ergo (antirez/ds4, branch `ergo`, `gguf-tools/quality-testing/data/ergo-1.0-morph-fp4-20261202`,
MIT licence) holds 112 prompts: 100 short and 12 long, the longest request 25,945 tokens with the hosted reasoning.
Every prompt has an opening slice of up to 24 sampled reasoning tokens, and 111 have an answer slice that follows
the hosted reasoning and `<ctrl2>`. All were sampled from Amazon's hosted Ergo (OpenRouter, Morph FP4, temperature 1),
with the hosted model's own top-five log probabilities for the answers. `ergo_hosted_score.py requests` turns the
manifest into one `--serve` request a row (the rendered prefix as it is, then the target as plain text). `score`
pools the engine's per-position output (`DS4_ERGO_LOGITS` with `DS4_ERGO_LOGITS_LAST=26`: each target token's
negative log likelihood under the full softmax, in double, and the most likely token) by the definitions of
upstream's scorer, `score_official.c`. `paired` compares row by row with upstream's per-row results. None of
upstream's code is run.

Our tokenizer gives upstream's prompt and target token counts on all 223 rows (2,688 opening and 2,591 answer
tokens), and every answer token has the hosted token's bytes. Our hosted column reproduces upstream's: 1 of 12,955
hosted alternatives maps to no single token, as upstream reports. Upstream's per-row files reproduce its published
table.

The engine ran on two cards with `--serve --ctx 26624 --tp --tp-dense own --host-gib 24`. Hosted answer perplexity is
1.041 / 1.031 / 1.040 (short / long / all) in every row. Openings are 2,400 / 288 / 2,688 tokens and answers
2,303 / 288 / 2,591.

| Model | Size | Prompts | Opening PPL | Answer PPL | Same first-choice answer token | Extra nats per answer token |
|---|---:|---|---:|---:|---:|---:|
| 4-bit, as released (exact) | 583.0 GiB | Short | 1.329 | 1.060 | 2273/2303 (98.7%) | 0.018 |
| | | Long | 1.342 | 1.042 | 285/288 (99.0%) | 0.010 |
| | | **All** | **1.330** | **1.058** | **2558/2591 (98.7%)** | **0.017** |
| the most used 20 % as released | 390.9 GiB | Short | 1.530 | 1.148 | 2221/2303 (96.4%) | 0.098 |
| | | Long | 1.489 | 1.075 | 284/288 (98.6%) | 0.042 |
| | | **All** | **1.525** | **1.140** | **2505/2591 (96.7%)** | **0.092** |
| the most used 10 % as released | 366.8 GiB | Short | 1.563 | 1.164 | 2212/2303 (96.0%) | 0.112 |
| | | Long | 1.505 | 1.091 | 283/288 (98.3%) | 0.057 |
| | | **All** | **1.557** | **1.156** | **2495/2591 (96.3%)** | **0.106** |
| every expert in 2 bits | 342.8 GiB | Short | 1.659 | 1.226 | 2184/2303 (94.8%) | 0.164 |
| | | Long | 1.671 | 1.136 | 281/288 (97.6%) | 0.097 |
| | | **All** | **1.660** | **1.215** | **2465/2591 (95.1%)** | **0.156** |
| upstream's IQ2_XXS/Q2_K GGUF, its published row | 343 GiB | Short | 1.814 | 1.315 | 2148/2303 (93.3%) | 0.234 |
| | | Long | 1.669 | 1.127 | 281/288 (97.6%) | 0.089 |
| | | **All** | **1.798** | **1.292** | **2429/2591 (93.7%)** | **0.218** |

The table below pairs the results case by case: ours less upstream's. Upstream's per-row results count each row
once, Metal's for the three cases every backend ran, as its table pools them. The intervals are 95 % over 10,000
resamples of the 112 cases. A negative difference means ours is closer to the hosted model.

| Ours less upstream's GGUF | Opening, nats a token | Answer, nats a token | Same first choice, points |
|---|---|---|---|
| 4-bit, as released | -0.301 [-0.368, -0.238] | -0.200 [-0.252, -0.152] | +5.0 [+3.8, +6.2] |
| the most used 20 % as released | -0.164 [-0.211, -0.119] | -0.126 [-0.163, -0.091] | +2.9 [+1.9, +4.0] |
| the most used 10 % as released | -0.144 [-0.187, -0.101] | -0.112 [-0.149, -0.075] | +2.5 [+1.6, +3.6] |
| every expert in 2 bits | -0.080 [-0.121, -0.040] | -0.061 [-0.094, -0.029] | +1.4 [+0.6, +2.2] |

What the two measurements do not share:

- **The engine.** Upstream's row comes from its DS4 engine. Three machines (Metal, CUDA and ROCm) each scored part
  of the cases. Ours comes from this CUDA engine. On the three cases all of upstream's backends scored (72 tokens of
  each kind), its answer perplexity ranges from 1.195 to 1.217 and its opening perplexity from 1.415 to 1.443. That
  is about 0.02 nats a token from arithmetic alone.
  - In this repository's copy of DS4 (the DeepSeek path; upstream's Ergo branch was not read), the CUDA IQ2_XXS and
    Q2_K kernels take the experts' inputs quantized to 8 bits (Q8_K). The Metal ones take float32.
  - This engine's 2-bit kernels take the bfloat16 values as float32.
- **How the targets are fed.** `score_official` prefills the prefix and then feeds the target one token at a time
  through decode. Ours computes prefix and target in one teacher-forced prompt pass. The definitions are the same;
  each engine's arithmetic order is its own. How far this engine's decode and prompt-pass results differ was not
  measured here.
- **The weights.** Upstream's GGUF was not downloaded; only its published numbers are compared. Its recipe (every
  expert's up matrix IQ2_XXS, down Q2_K) and its size match the 2-bit row of this table. Its importance matrix and
  calibration text are its own. Whether its non-expert tensors are the released bytes was not checked.
- **Tokenization.** The token counts of every row and the bytes of every answer token are checked. The prompts'
  token ids were not compared one by one, because upstream publishes counts, not ids.
- **The context size.** Upstream allocated 8,192 tokens for short and 32,768 for long prompts; ours allocated 26,624
  for every row.
- **The floor.** Upstream has no 4-bit row on this fixture, so its 2-bit row cannot be set over its own engine's
  floor as ours can (0.017 nats).

At the same size and recipe, every expert in 2 bits fits the hosted text better than upstream's published GGUF row
on the 100 short prompts (answers 1.226 against 1.315). On the 12 long prompts the two are level: answers 1.136
against 1.127, openings 1.671 against 1.669.

Over all cases the paired difference is -0.061 nats a token on answers and -0.080 on openings. That is three to four
times the spread of upstream's own backends. But that spread comes from three cases, and an arithmetic difference
of this size between DS4 and this engine is not ruled out.

A statement of the measured numbers, with the engines named, is fair. "Better than upstream's 2-bit quantization"
holds only once both files are scored by one engine. The 10 % and 20 % rows gain more but are 7 % and 14 % larger.

### Speed

The chat of the 4-bit figures (a 65-token prompt, 47 tokens generated) on two RTX PRO 6000 Blackwell Max-Q, every
file on the same array (it read 25.7 GiB/s before the runs and 21.5 after: 12 uncached readers of 4 MiB,
`ergo_read_test`), all in one session: each run a fresh process (cold) and its second pass (`--repeat 2`), the 4-bit
model first and last. The 4-bit runs printed their usual stream hash; every variant printed the same tokens and hash
in both modes.

`--tp --tp-dense own`:

| | Experts' memory on each card | Prompt, cold | Generation, cold | GiB read a generated token | Second pass: prompt | generation | GiB a token |
|---|---|---|---|---|---|---|---|
| 4-bit, as released | 2,218 experts | 9.8-10.4 s | 5.11-5.20 tok/s | 3.30 | 7.7 s | 5.88 tok/s | 2.77 |
| every expert in 2 bits (343 GiB) | 4,022 slabs | 5.9 s | **11.73 tok/s** | 0.71 | 1.8 s | **13.30 tok/s** | 0.54 |
| the most used 10 % as released (367 GiB) | 4,022 slabs | 6.3 s | **9.29 tok/s** | 1.12 | 3.2 s | **10.72 tok/s** | 0.85 |
| the most used 20 % as released (391 GiB) | 4,022 slabs | 6.9 s | **7.87 tok/s** | 1.54 | 4.2 s | **9.01 tok/s** | 1.22 |

With the drafter and a host tier, `--tp --tp-dense own --draft --draft-n conf --host-gib 24` (tokens a pass of the
model in brackets):

| | Generation, cold | GiB a token | Second pass | GiB a token |
|---|---|---|---|---|
| 4-bit, as released | 5.79 tok/s (2.24) | 3.27 | 6.88-6.92 tok/s | 2.40 |
| every expert in 2 bits | **15.24 tok/s** (3.36) | 0.75 | **17.52 tok/s** | 0.48 |
| the most used 10 % as released | **13.05 tok/s** (4.27) | 1.13 | **14.26 tok/s** | 0.78 |
| the most used 20 % as released | **11.34 tok/s** (3.92) | 1.41 | **13.02 tok/s** | 1.05 |

A card's slabs hold 1.8 times as many 2-bit experts, and a 2-bit expert is read in 55 % of the time: the bytes read
a generated token fall 2.1 to 4.6 times, and generation is 1.5 to 2.3 times as fast plainly, 2 to 2.6 times with the
drafter. (`--draft-n conf` gives the model more drafts when its passes are cheaper; about 87 % of the drafts are
kept in every row.) These figures were measured with host slabs of one size, 34 MiB, in which a 2-bit expert left
45 % empty; the host tier's slabs are now the cards' (18.75 MiB, an MXFP4 expert an aligned pair). The cards' time was about 1 s for the 47 tokens in every row. An earlier session with the 2-bit files on a
second drive of 5.6 GiB/s gave 7.72 / 5.89 / 5.13 tok/s cold for the three variants: what a token waits for is reads.

A conversation's worth: one `--serve` process, the eight test chats (chat1, chat2, mix1-6) and then the same eight
again, 150 tokens each, the drafter and a 24 GiB host tier as above. Fresh is the first request, warm unseen the
next seven, repeat the second round (every repeat gave the same tokens as the first round):

| | Fresh | GiB a token | Warm unseen | GiB a token | Repeat | GiB a token | Tokens a pass |
|---|---|---|---|---|---|---|---|
| 4-bit, as released | 6.39 tok/s | 3.19 | 6.45 tok/s | 2.68 | 6.62 tok/s | 2.58 | 2.25 |
| every expert in 2 bits | **14.97 tok/s** | 0.90 | **15.54 tok/s** | 0.55 | **16.10 tok/s** | 0.53 | 2.91 |
| the most used 20 % as released | **11.94 tok/s** | 1.41 | **11.22 tok/s** | 1.10 | **11.79 tok/s** | 1.05 | 2.80 |

### Replies

Replies read side by side with the 4-bit model's (`--gen 200-300` on chat prompts: a Python function, arithmetic,
a translation into French and German, a short story), the variant with 20 % kept: the code is correct (the same
`isqrt` loop as the 4-bit model writes), the arithmetic gives the same figures (28,700 and 30,340), the translations
are sound; once, in the story's reasoning, a stray word in another script appeared ("Title необов? I'll avoid a
title"), which the 4-bit model's reply does not have.

### Published

The variant with the most used 20 % kept as released is on Hugging Face:
[argonautlabsai/Ergo-2bit-Argodrive](https://huggingface.co/argonautlabsai/Ergo-2bit-Argodrive) (390.9 GiB). It was
quantized a second time on an Apple M5 Max with `make ergo-quantize` from the same importance file: all 63 layer files
came out byte for byte the same as the first build's, and `ergo_2bit_pack.py pack ... --keep 0.2` chose the same
3,226 experts.

### What is not done

- The variant on Metal reads its experts as the release does; the read-ahead and pool rules were not tuned for the
  smaller experts.
