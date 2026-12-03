# Amazon Ergo

Amazon Ergo (Hugging Face `Amazon-FMR/Ergo`, released 1 December 2026) is a mixture-of-experts model of
1.1 trillion parameters, 55 billion of them used by a token. This directory and a few files at the top of the tree
run its 4-bit build straight from the released files, on a CPU, on Apple Metal and on NVIDIA cards (one or two). It
is not yet a model family of the `ds4` program: the programs below are their own, and take token ids; a chat command
and an OpenAI-style endpoint sit on top of them.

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
(`Amazon-FMR/Ergo`, 583 GiB) on a fast drive. Nothing is converted.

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
after every layer with a reference run's dump). `ergo-ref` options: `--gen N`, `--score` (how the model rated each prompt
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
