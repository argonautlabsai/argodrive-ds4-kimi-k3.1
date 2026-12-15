# DeepSeek V4.1 Flash on a Mac: streaming from one, two or three drives

DeepSeek V4.1 Flash does not fit in the memory of a 128 GB Mac: the October checkpoint
(`DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf`, 501.6 GB) keeps 9.4 GiB of weights resident and streams its
15,360 routed experts (17.9 MiB each) from disk into a cache. With `--ssd-streaming` the engine does that out of the
box. This directory documents the switches in this fork that make the streaming faster on Apple silicon, the numbers
they give on a MacBook Pro M5 Max, and the tools used to measure them.

All of the switches are off unless set. None of them changes a kernel, a weight or the arithmetic: every run reported
here produced the same text as the same binary without switches.

## The current numbers: 13 November 2026

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/decode-drives-dark.svg">
    <img src="images/decode-drives-light.svg" width="760" alt="DeepSeek V4.1 Flash, steady decode in tokens per second on a MacBook Pro M5 Max: ds4 without the switches on the internal SSD 13.0; this fork on the internal SSD 18.4; with one Thunderbolt 5 NVMe drive 20.7; with two 22.5.">
  </picture>
</p>

MacBook Pro M5 Max (128 GB), every switch of this page on including `DS4_ARGODRIVE_DECODE_PIPELINE=4`, 4,368 cached
experts, 512-token prompt, 200 generated tokens. One session with the other applications closed: one, two and three
drives in turn, three times, every run a fresh process with the page cache of the model files dropped. All nine runs
produced the same text.

| setup | prefill (three runs) | steady decode (three runs) |
|---|---|---|
| internal SSD | 44.4 tok/s (44.0 / 44.4 / 44.5) | 18.4 tok/s (17.9 / 18.4 / 18.4) |
| internal SSD + one Thunderbolt 5 NVMe drive | 59.5 tok/s (59.6 / 59.4 / 59.5) | 20.7 tok/s (20.7 / 20.8 / 20.7) |
| internal SSD + two Thunderbolt 5 NVMe drives | 72.8 tok/s (72.8 / 73.2 / 72.7) | 22.5 tok/s (22.4 / 22.5 / 22.6) |

The same engine without any switch, on the internal SSD with its 3,600-expert cache: 17.6 tok/s prefill and 13.0
decode (12 November). `make_decode_chart.py` draws the chart. The sections below are the measurements of 12 November
that led here; they were taken without the decode pipeline unless they say otherwise.

## Measured on a MacBook Pro M5 Max (128 GB), 12 November 2026

`ds4-bench`, prompt `speed-bench/promessi_sposi.txt`, 200 generated tokens, every arm a fresh process with the page
cache of the model files dropped first, other applications open but idle. Decode is the steady rate after the first
token. Medians of three runs for the rows with switches on the internal SSD, single runs for the others; the three
runs of a row lay within 0.3 % of each other.

| setup | prompt | prefill | decode |
|---|---|---|---|
| no switches, internal SSD, 3,600 cached experts | 512 tokens | 17.6 tok/s | 13.0 tok/s |
| switches, internal SSD | 512 tokens | 41.8 tok/s | 16.4 tok/s |
| switches, internal SSD + one Thunderbolt 5 NVMe drive | 512 tokens | 55.7 tok/s | 18.3 tok/s |
| switches, Thunderbolt 5 NVMe drive only | 512 tokens | 19.2 tok/s | 11.3 tok/s |
| no switches, internal SSD | 2,048 tokens | 70.1 tok/s | 11.9 tok/s |
| switches, internal SSD | 2,048 tokens | 118.4 tok/s | 14.8 tok/s |
| switches, internal SSD + one Thunderbolt 5 NVMe drive | 2,048 tokens | 160.7 tok/s | 16.7 tok/s |
| switches, Thunderbolt 5 NVMe drive only | 2,048 tokens | 52.9 tok/s | 9.8 tok/s |
| no switches, internal SSD | 4,096 tokens | 126.9 tok/s | 12.2 tok/s |
| switches, internal SSD + one Thunderbolt 5 NVMe drive | 4,096 tokens | 249.2 tok/s | 16.5 tok/s |
| no switches, internal SSD | 8,192 tokens | 234.1 tok/s | 13.1 tok/s |
| switches, internal SSD + one Thunderbolt 5 NVMe drive | 8,192 tokens | 410.8 tok/s | 17.3 tok/s |

The rows with switches run a cache of 4,368 experts in the memory the 3,600-expert row uses (see *Memory* below).
The 4,096- and 8,192-token rows are single runs with 100 generated tokens, a 16,384-token context and 4,000 cached
experts (3,600 without switches). Up to 2,048 prompt tokens the pass reads only the experts the prompt routes to;
above that it stages whole layers, which was faster than selective reading at both sizes (249 against 236 tok/s and
411 against 357).
Without switches the same file on the Thunderbolt 5 drive alone gave 7.5 to 8.6 tok/s prefill and 8.2 to 8.5 tok/s
decode on 11 November: the drive under the model matters as much as the switches. These numbers move with the
machine: while other applications were busy on the same laptop, the two-drive decode fell from 18.3 to between 14.8
and 15.3 tok/s for a few minutes and came back.

A third drive was added later the same day: an experts-only copy on a second Thunderbolt 5 NVMe drive (see *Two or
three drives*), weights 14:6:7, with the conditional table described under *The ranking file*. The laptop was in
light use by then, which cost every arm of that session about a tenth of its decode speed, so the comparison is
within the session:

| setup (same session, 4,368 cached experts) | 512-token prompt | 2,048-token prompt |
|---|---|---|
| switches, internal SSD + one Thunderbolt 5 drive | 59.1 tok/s prefill, 16.4 decode | 163.7 prefill, 15.5 decode |
| switches, internal SSD + two Thunderbolt 5 drives | 72.3 tok/s prefill, 17.5 decode (71.9 / 72.9 / 72.3; 17.1 / 17.5 / 17.5) | 186.4 prefill, 16.5 decode |

Prompt pass only, with a 2,400-expert cache: 45.5 tok/s from the internal SSD alone, 62.3 with one Thunderbolt 5
drive, 78.2 to 78.6 with two; 129.6 at 1,024 tokens, 213.3 at 2,048 and 319.5 at 4,096 with two (102.7, 163 to 172
and 229.0 with one). The larger cache costs the prompt pass about 8 %: more experts are copied into it per layer.

A three-turn chat through `ds4-server` (831, 1,626 and 1,638 prompt tokens; 160, 160 and 80 generated; temperature 0)
took 21.5, 23.0 and 17.4 s per turn with the switches on two drives and 49.8, 51.6 and 41.7 s without switches on the internal
SSD. The three answers were identical in both runs. The server re-reads the whole conversation on every turn (the
thinking tokens are not part of the next prompt), so in a chat the prompt pass is most of the time.

## The switches

Reading (`argodrive_read.h`, the reader in `ds4_metal.m`):

| switch | effect |
|---|---|
| `DS4_ARGODRIVE_PRIMARY_NOCACHE=1` | routed experts are read uncached through their own descriptor instead of through the page cache |
| `DS4_ARGODRIVE_PRIMARY_NOCACHE=cached` | the same reader on its own descriptor, page cache kept: the staged prompt pass without giving up the page cache in decode (the better choice on a 64 GB M1 Max, see `m1max-one-drive.env.example`) |
| `DS4_METAL_STREAM_HOTNESS_DECAY_TOKENS=N` | decode tokens between halvings of the route hotness that picks the expert to evict (default 16); 64 is 7% faster decode on a 64 GB M1 Max |
| `DS4_METAL_STREAM_WAKE_NUDGE=3` | while missing experts are read, commit a 4-byte fill every `DS4_METAL_STREAM_WAKE_NUDGE_MS` (default 1.0) so the GPU stays clocked up for the routed step; output unchanged, +3-6% decode on a 64 GB M1 Max |
| `DS4_METAL_STREAM_CACHE_ROUTE=swap` | **changes the output**, off by default: a chosen expert that is not cached and has under `DS4_METAL_STREAM_CACHE_ROUTE_WEIGHT` (default 0.13) of the router weight is replaced by the best cached one in the router's top `DS4_METAL_STREAM_CACHE_ROUTE_RANK` (default 48) instead of being read; +34% decode on a 64 GB M1 Max at a mean KL of 0.029 from the exact model (measurements in `m1max-one-drive.env.example`) |
| `DS4_ARGODRIVE_REPLICAS=/abs/path*W[,/abs/path*W]` | up to two byte-identical copies of the model file on other drives; every expert read is split across the drives in 256 KiB blocks in proportion to the weights |
| `DS4_ARGODRIVE_PRIMARY_WEIGHT=W` | the first drive's weight (default 2) |
| `DS4_ARGODRIVE_DECODE_WEIGHTS=a,b[,c]` | a different split for decode loads |

Prompt pass (staging the routed experts of each layer into two staging sets):

| switch | effect |
|---|---|
| `DS4_ARGODRIVE_PREFILL_SPLIT=1` | the staged prompt pass; needs the reader (one of the two switches above) |
| `DS4_ARGODRIVE_PREFILL_SELECTIVE=1` | read only the experts the prompt routes to, after the router has run |
| `DS4_ARGODRIVE_PREFILL_SELECTIVE_MAX=N` | selective up to N prompt tokens in one chunk (default 512; 2,048 measured here) |
| `DS4_ARGODRIVE_PREFILL_AHEAD=1`, `DS4_ARGODRIVE_PREFILL_LANES=8` | read the next layer while this one computes; reads in flight per staged tensor |
| `DS4_ARGODRIVE_PREFILL_HOT=384`, `DS4_ARGODRIVE_HOTLIST=<file>` | before the router's answer is known, read the next layer's likeliest experts in the order of a ranking file |
| `DS4_ARGODRIVE_COOC=<file>` | order that read-ahead by what this prompt routed to in the layer before, from a table of layer-to-layer counts; the ranking file stays the fallback |
| `DS4_ARGODRIVE_PREFILL_CACHE_COPY=1` | experts the cache already holds are copied from memory instead of read again |
| `DS4_ARGODRIVE_ENGRAM_PREFETCH_MIN=1`, `DS4_ARGODRIVE_ENGRAM_BATCH_READERS=128` | start the Engram table reads early and keep more of them in flight |

Decode:

| switch | effect |
|---|---|
| `DS4_ARGODRIVE_CACHE_SHARE=1` | the staging sets stay allocated and lend their 768 expert positions to the cache between prompt passes |
| `DS4_ARGODRIVE_GAP_KEEPALIVE=2`, `DS4_TP_KEEPALIVE_TGS=1`, `DS4_TP_KEEPALIVE_ITERS=300000` | a small kernel keeps the GPU out of its low-power states between the command buffers of a token |
| `DS4_ARGODRIVE_DECODE_PIPELINE=4` | the decode step stops ending its command buffer at every layer's router, so the GPU is no longer left waiting for the host; see *The decode pipeline* |

`m5max-two-drives.env.example` is the set used for the two-drive rows. For one drive, leave out the two lines that
name the replica; for three, name both replicas in `DS4_ARGODRIVE_REPLICAS`, separated by a comma.

## Two or three drives

A replica must hold the same bytes as the model file: the reader checks size and identity of the file, not content,
and a read is assembled from blocks of every drive. Copy the file, then compare a checksum of the copy with the
published one before using it. Weights should follow what the drives deliver together; 7 for an M5 Max internal SSD
against 3 for an 80 Gb/s Thunderbolt 5 NVMe enclosure was the best of the splits tried here, for the prompt pass and
for decode alike, and 14:6:7 with a second, slightly faster enclosure.

A replica does not need the whole file. The reader only ever asks a replica for bytes of the routed expert tensors,
288.8 GB of the 501.6 GB here, so `make_replica.py` writes a sparse file of the model's size that holds exactly
those tensors at their own offsets, reads every range back and compares it with the source:

```
python3 tools/deepseek-v41/make_replica.py /path/to/model.gguf /Volumes/ThirdDrive/model.gguf
```

A hole in a sparse file reads as zeros without an error, so the reader looks for holes when it opens a replica and,
if it finds any, refuses every read that touches one: the run stops instead of computing with zeroed weights. A
replica that is all holes fails at the first layer of the prompt pass.

## Memory

A decode step is about 30 ms of GPU work, which is close to what the memory bandwidth of the machine allows for
13 GB of weights per token, plus about 1.2 ms for every expert that is not in the cache. The cache size is therefore
the remaining lever, and it is bounded by memory:

| cached experts | experts loaded per decode token |
|---|---|
| 3,600 | 20.1 |
| 4,368 | 14.9 |
| 4,800 | 12.3 |
| 5,200 | 10.5 |
| 6,000 | 7.8 |

(route replay of a 512-token prompt and 600 generated tokens with `route_cache_sim.py`; the engine measured 20.4 and
15.6 at the first two sizes.)

The staged prompt pass needs two staging sets, 13.45 GiB for this model. Without `DS4_ARGODRIVE_CACHE_SHARE` they
are allocated on top of the cache for every prompt pass. With it, `--ssd-streaming-cache-experts N` is the whole
budget: the prompt pass runs with N − 768 cached experts, decode with N, and the resident size does not move between
the two (86.5 GiB here at N = 4,368: 76.5 GiB of experts, 9.4 GiB of resident weights, the rest buffers). Choose N so
that this fits beside whatever else the machine runs; a cache that pushes the system into swap is slower than a
smaller one.

There is a second bound. The engine keeps the resident weights locked in memory only while they and the cache
together stay under seven eighths of Metal's recommended working set less the context buffers, rounded down to a
GiB: 92 GiB on this machine at a 4,096-token context, which is 4,719 experts (4,434 at a 16,384-token context).
Measured on the 512-token benchmark with two drives:

| cached experts | prefill | decode | |
|---|---|---|---|
| 4,368 | 55.7 tok/s | 18.3 tok/s | the rows above |
| 4,700 | 55.6 tok/s | 19.1 tok/s | 93.5 GiB planned; needs about 7 GiB more free memory than 4,368 |
| 4,800 | 31.0 tok/s | 19.3 tok/s | past the bound: the resident weights become pageable and the prompt pass slows |

## The decode pipeline

A streamed decode step has to know which six experts a layer's router chose before it can bind them. The stock step
therefore ends its command buffer at every router, waits for the GPU, reads the ids and opens a new buffer. Each of
those 40 round trips a token leaves the GPU without work while the host wakes and the next buffer is scheduled, and
when an expert is missing the GPU also waits for the read while the host searches the cache for an entry to give up.

`DS4_ARGODRIVE_DECODE_PIPELINE=<level>` removes those waits. The levels are cumulative:

| level | what changes |
|---|---|
| 1 | a one-thread kernel behind the router copies the six ids to a mailbox; the host commits the buffer without waiting for it and polls the mailbox, while the GPU goes on with the shared expert |
| 2 | the routed experts are committed as soon as they are encoded, and the host encodes the next layer meanwhile |
| 3 | when some of the six experts have to be read, the gate/up work of the cached ones is committed before the reads start and runs during them |
| 4 | the cache's search for the entry to give up runs while the host waits for the mailbox; a miss then takes the entry the search would have chosen at that moment |

No weight, id, kernel or order of operations changes. At level 3 the cached experts' gate/up work is the stock
kernel dispatched over fewer of its six slots, which are independent of each other in that kernel. The ids the host
acted on are compared with a per-layer record the GPU wrote, once all of a token's command buffers have completed,
and a difference fails the step. If the mailbox has not filled after 50 ms the step waits for the GPU and reads the
ids the stock way. Cached experts stay protected the way the engine already protects them: an entry bound in a
committed buffer cannot be evicted until that buffer has been waited for.

Checked on 12 November: the hash of every decode step's full logits (`DS4_BENCH_DECODE_LOGITS_HASH=1`) is the same
with level 4 as from the build without this code, on the 512-token benchmark prompt (200 and 600 generated tokens),
at 2,048 and 4,096 prompt tokens, on English prose and on C code, 1,500 steps in all, and at each of the levels 1 to
3 on the benchmark prompt. The three-turn chat gave the same three answers. Over all runs of the day the mailbox
was polled 364,000 times and fell back to the stock readback twice, in runs whose logits were among those compared;
every layer's ids matched the GPU's record.

Measured the same day, off and on alternating from one binary, 512-token prompt, 200 generated tokens, steady
decode. With the 4,368-expert cache of the tables above:

| drives | switch off | `DS4_ARGODRIVE_DECODE_PIPELINE=4` |
|---|---|---|
| internal SSD + one Thunderbolt 5 drive | 17.1 / 17.2 tok/s | 20.1 / 20.2 tok/s |
| internal SSD + two Thunderbolt 5 drives | 19.3 / 18.0 tok/s | 21.4 / 21.5 tok/s |

(prefill 59.2 to 59.7 tok/s on two drives and 69.1 to 72.6 on three, the same with and without.) And with a
2,400-expert cache, measured earlier when the laptop had about 64 GiB free:

| drives | switch off | `DS4_ARGODRIVE_DECODE_PIPELINE=4` |
|---|---|---|
| internal SSD | 10.9 tok/s | 11.9 tok/s |
| internal SSD + one Thunderbolt 5 drive | 12.6 tok/s (12.5 / 12.6 / 12.6) | 14.4 tok/s (14.4 / 14.4 / 14.4) |
| internal SSD + two Thunderbolt 5 drives | 13.8 tok/s (13.7 / 13.8 / 13.9) | 16.3 tok/s (16.1 / 16.3 / 16.4) |
| the same, 2,048-token prompt | 13.5 tok/s | 15.2 tok/s |

By level, on two drives: 12.5 off, 13.1 at level 1, 13.2 at level 2, 13.7 at level 3, 14.3 at level 4. The time spent
waiting for the router's answer fell from 33 to 26 ms a token and the eviction search from 2 ms to nothing; the
expert reads (40 ms a token at this cache size, 34 loads) are untouched, which is why the gain grows with the number
of drives. The prompt pass does not change. The three-turn chat went from 25.2, 28.7 and 20.0 s a turn to 23.6, 26.6
and 19.1 s (2,400-expert cache, two drives), and took 19.9, 21.9 and 15.4 s on three drives. The first table of
this page was measured without the switch.

Two things to know. While a token is computed one CPU core polls the mailbox instead of sleeping. And the keep-alive
kernel is still needed: with the pipeline on and the keep-alive off the same run fell from 13.7 to 10.7 tok/s.

## The ranking file

`hotlists/deepseek-v4.1-flash-1017-readahead.txt` ranks each layer's experts by how often 22 prompts of 512 tokens
routed to them: nine slices of *I Promessi Sposi* from 100 KB into the book onward, eight slices of the two English
long-context prompts in `tests/`, three C sources, the Makefile and a Metal shader, all from this repository. None
overlaps a measured prompt (the benchmark reads the head of the book). It only decides the order of the read-ahead; a
different list changes speed, never output. With it the read-ahead had 41 % of a layer's experts in place before the
router answered on the benchmark prompt, 36 % on English prose and 34 % on C code.

`hotlists/deepseek-v4.1-flash-1017-cooc.bin` is the conditional table for `DS4_ARGODRIVE_COOC`, built from the same
22 prompts: for every pair of consecutive layers, how often a token that routed to an expert of one layer routed to
each expert of the next. While a layer computes, the engine scores the next layer's experts with the counts of the
experts this prompt has just routed to, so the read-ahead follows the prompt instead of an average over all text. On
the three held-out prompts it had 37 %, 29 % and 34 % of the routed experts in place against 31 %, 25 % and 24 % for
the ranking alone, and the prompt pass (two drives, measured on 12 November in a later session with a 2,400-expert
cache, prompt pass only) went from 57.3 to 58.6 tok/s up to 62.2 to 62.4 on the benchmark prompt, from 51.3 to 56.4
on C code, from 48.6 to 50.1 on English prose and from 97.3 to 102.7 at 1,024 tokens; at 2,048 tokens two pairs gave
162.8 against 172.2 and 163.6 against 163.8. The text was the same in every pair. The table above was measured
without it.

To build one for another model or corpus:

```
python3 tools/deepseek-v41/make_corpus.py . /tmp/corpus
# for each file: one 512-token prompt pass with DS4_ARGODRIVE_PREFILL_IDS_DUMP=/tmp/dumps/<name>.txt
python3 tools/deepseek-v41/make_hotlist.py my-ranking.txt /tmp/dumps/*.txt
# the conditional table needs per-token dumps: DS4_ARGODRIVE_PREFILL_TOKENS_DUMP=/tmp/tokens/<name>.txt
python3 tools/deepseek-v41/make_cooc.py my-table.bin 40 384 /tmp/tokens/*.txt     # needs NumPy
```

Never include a prompt you are going to measure.

## Tools

- `make_corpus.py`, `make_hotlist.py`, `make_cooc.py`: the ranking and the conditional table, as above.
- `make_replica.py`: an experts-only sparse replica for a second or third drive, verified against the source.
- `make_cuda_preload.py`: the two preload lists of the CUDA caches (VRAM and host RAM) from a ranking.
- `make_weather_prompt.py`: the synthetic 6,000-token table prompt of the 22 November benchmark (seeded, so it rebuilds
  the same text).
- `make_decode_chart.py`: the decode chart at the top of this page, as one SVG for light and one for dark pages.
- `route_cache_sim.py`: replays a recorded run (`DS4_ARGODRIVE_PREFILL_TOKENS_DUMP`, `DS4_MOE_RECORD_SELECTED_IDS`)
  through a model of the expert cache, to size a cache or compare eviction rules without running the engine. It
  reproduced the engine's loads per token within 1 % at three cache sizes.

## CUDA: one GPU that streams its experts

The CUDA backend carries the switches that have served a DeepSeek V4.1 Flash endpoint on one RTX PRO 6000 (96 GB)
since October 2026. They are off unless set, and with none set the expert loader takes upstream's path.

| switch | effect |
|---|---|
| `DS4_CUDA_HOST_EXPERT_CACHE_GB=N`, `DS4_CUDA_HOST_TIER_LOAD=<ranking>`, `DS4_CUDA_HOST_TIER_DUMP=<file>` | a pinned host-RAM tier of routed experts behind the VRAM cache, preloaded from a ranking; the dump writes the ranking a session observed |
| `DS4_CUDA_POOL_FIRST=1`, `DS4_CUDA_POOL_EVICT_BIAS=N` | a miss is served from the host tier before the drive; experts the tier still holds are evicted from VRAM first |
| `DS4_CUDA_PARALLEL_EXPERT_READ=1`, `DS4_CUDA_EXPERT_READERS=N`, `DS4_CUDA_READ_THREADS=N`, `DS4_CUDA_STAGE_RING=N`, `DS4_CUDA_UPLOAD_ON_READY=1` | several readers per load, a larger staging ring, and the upload issued by the reader that finished the read |
| `DS4_CUDA_REPLICAS=/abs/path*W`, `DS4_CUDA_PRIMARY_WEIGHT=W` | reads split between the model file and a full or partial copy on a second drive |
| `DS4_CUDA_SHARED_ASYNC=1` | the shared expert runs on a side stream while the host loads the routed ones |
| `DS4_CUDA_PREFILL_WAVES=1`, `DS4_CUDA_PREFILL_COLD=1` | prompt pass: resident experts first, and prompt-pass fills marked cold for the decode cache |
| `DS4_CUDA_MOE_Q4_MMA_WIDE=1` | the wide tensor-core tile kernels for Q4_K experts |
| `DS4_CUDA_VRAM_RESERVE_MB=N`, `DS4_STREAMING_CACHE_IGNORE_HOST_BUDGET=1` | how much VRAM stays free, and a VRAM cache sized by VRAM instead of by host RAM |

Checked on 11 November 2026 on the RTX PRO 6000 with the Q4_K file (518.6 GB) and a 3,869-expert VRAM cache: three
300-token chat prompts and one 1,556-token prompt at temperature 0 gave the same text from the build that had been
serving, from this tree with the same switches, from this tree without the side stream, and from this tree with no
switches. Decode on the three short prompts:

| build | decode |
|---|---|
| the build that had been serving (upstream of 14 September plus these changes) | 10.98 / 10.71 / 10.23 tok/s |
| this tree, the same switches | 11.99 / 11.68 / 10.60 tok/s |
| this tree, without `DS4_CUDA_SHARED_ASYNC` | 11.29 / 10.99 / 10.34 tok/s |
| this tree, no switches (the engine fits the VRAM cache to host RAM: 1,330 experts) | 3.18 / 2.94 / 2.47 tok/s |

The 1,556-token prompt took 25.5 to 25.7 s to process with the switches and 47.8 s without. The Kimi K3.1 path gave
the logits of its published references on the same binary (840 positions).

## CUDA: two GPUs, the layers split between them

DeepSeek V4.1 Flash runs its 40 layers one after the other, so two cards need not share a layer. With
`DS4_CUDA_STREAM_SPLIT` the first card holds the embedding and the layers below the cut, the second the layers from
the cut on and the output head; the residual stream crosses from one card to the other once per token, and once per
sweep of the prompt pass. Each card has its own cache of routed experts, so two 96 GB cards keep 9,152 of the model's
15,360 experts in VRAM where one keeps 3,890, and a host-RAM tier can hold more behind them.

```
DS4_CUDA_STREAM_SPLIT=1 DS4_STREAMING_CACHE_IGNORE_HOST_BUDGET=1 \
DS4_CUDA_PARALLEL_EXPERT_READ=1 DS4_CUDA_EXPERT_READERS=8 DS4_CUDA_READ_THREADS=4 \
DS4_CUDA_STAGE_RING=16 DS4_CUDA_UPLOAD_ON_READY=1 \
./ds4-server -m DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf --cuda --ssd-streaming \
    --ssd-streaming-cache-experts 9200 --gpu-devices 0,1 --gpu-vram auto --ctx 8192
```

| switch | effect |
|---|---|
| `DS4_CUDA_STREAM_SPLIT=<cut>` | with `--ssd-streaming --gpu-devices 0,1`: the layers below the cut on the first card, the rest on the second. The cut is 2, 8, 14 or 20 (the layers that own a compressed-KV cache); `1` or `auto` is 20. `--ssd-streaming-cache-experts` is then the total for both cards, divided by their share of the layers and capped by each card's free memory less the reserve |
| `DS4_CUDA_VRAM_TIER_LOAD=<list>`, `DS4_CUDA_HOST_TIER_LOAD=<list>` | experts to load into the VRAM caches and into the host-RAM tier (`DS4_CUDA_HOST_EXPERT_CACHE_GB`) before the first prompt; with the split each card takes the experts of its own layers. `make_cuda_preload.py` writes both lists |
| `DS4_CUDA_PREFILL_LAYER_SHARE=0` | turns off the prompt pass's per-layer share of the cache, which is on with the split (`=1` turns it on for one card) |
| `DS4_CUDA_MXFP4_DOWN_TILE_ROWS=16\|32\|64`, `DS4_CUDA_MXFP4_GATE_TILE_ROWS=32\|64` | the larger blocks the MXFP4 routed-expert kernels used for short batches before this change |
| `DS4_CUDA_STREAM_SPLIT_COPY=full`, `DS4_CUDA_NO_PEER_ACCESS=1`, `DS4_V41_LAYER_HASH=<n>`, `DS4_V41_STAGE_HASH=<layer>`, `DS4_CUDA_PREFILL_LAYER_SHARE_STATS=1` | checks: copy every working tensor at a crossing, cross through host memory, print a hash of every layer's (or one layer's every stage's) output, print what each prompt pass found in the caches |

Three changes besides the split account for the speed:

- **Kernel blocks sized for decode.** The MXFP4 routed-expert kernels ran a decode token in blocks sized for a prompt
  batch: one layer's down projection was 80 blocks and its gate and up projections 216, which leaves most of a large
  card idle. For batches of up to 8 tokens they now use blocks of 8 rows (down) and 16 rows (gate and up), 640 and
  864 blocks a layer. Each row's arithmetic and its order are unchanged. Decode with every expert resident went from
  35.5 to 51.3 tok/s on one card.
- **A share of the cache for every layer in the prompt pass.** A 1,600-token prompt routes to about 285 of a layer's
  384 experts, more than a layer's share of the cache (about 228 slots). Evicting the oldest expert whatever its
  layer, each layer's loads pushed out what the next prompt would need first, and a second 1,600-token prompt loaded
  as much as the first (33 s each from one NVMe drive). The prompt pass now evicts inside the layer first and keeps
  each layer to its share; the next prompt finds 170 to 200 experts per layer in place and takes 12 to 16 s there.
- **Caches loaded before the first prompt.** See below.

**Preloading the caches.** `make_cuda_preload.py` turns a ranking into two lists: every ranked expert, the best of
each layer first, for the VRAM caches, and the experts that follow each layer's first 220 for the RAM tier. With the
DSpark drafter loaded the VRAM caches hold about 202 experts per layer; `--vram-per-layer 202` then starts the RAM list
where the VRAM caches stop.

```
python3 tools/deepseek-v41/make_cuda_preload.py DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf \
    tools/deepseek-v41/hotlists/deepseek-v4.1-flash-1017-readahead.txt preload --ram-gb 48
# then, added to the command above:
DS4_CUDA_VRAM_TIER_LOAD=preload.vram.txt DS4_CUDA_HOST_TIER_LOAD=preload.ram.txt \
DS4_CUDA_HOST_EXPERT_CACHE_GB=48 DS4_CUDA_POOL_FIRST=1 DS4_CUDA_POOL_EVICT_BIAS=50
```

`ds4-server` loads them once its sessions exist and before it accepts a request, `ds4-bench` before the timed prompt
pass: 22 s here for 160 GiB into the two caches and 48 GiB pinned and read into RAM. A cache takes the card memory
that is free when it is built, less the reserve the prompt pass works in, which is why this happens after the
session's own allocations and not when the model is opened. The ranking can also be a session's own request counts
(`DS4_CUDA_REQ_HIST_DUMP=<file>`). A RAM tier loaded from a list stays as loaded: filling leftover slots on demand
costs one serial read per miss and keeps what VRAM has just loaded, which VRAM evicts long after the tier dropped it.

**Measured on 18 November 2026.** Two RTX PRO 6000 Blackwell cards (96 GB each) in an Ubuntu VM with 16 cores and
80 GiB of RAM, the model file on a RAID0 of three NVMe drives read at about 15 GiB/s. `ds4-bench`, greedy, every run
a fresh process, the head of *I Promessi Sposi* as the prompt; prefill is the prompt pass and decode the steady rate
after the first token. Three runs per row where a range is given. Every row uses
`DS4_STREAMING_CACHE_IGNORE_HOST_BUDGET=1` and asks for 4,600 cached experts per card.

| setup | 512-token prompt: prefill tok/s | decode tok/s | 1,556-token prompt: prefill tok/s | decode tok/s |
|---|---|---|---|---|
| one card, serial reads | 46.7 | 17.0 | 112.8 | 16.3 |
| one card, parallel expert reads | 54.0 to 54.2 | 21.6 to 21.9 | 114.5 | 21.0 |
| two cards, parallel expert reads | 53.1 to 53.3 | 44.6 to 44.7 | 112.2 to 112.6 | 45.6 to 45.9 |
| two cards, the caches and a 48 GiB RAM tier preloaded | **144.8 to 149.0** | **47.7 to 47.8** | **219.0 to 220.2** | **49.1 to 49.2** |

The two-card row without a preload was measured on the commit before the preload was added. The decode kernels of
21 November raise the last row to 54.8 to 56.0 and 58.1 to 58.4 tok/s (below). A 3,000-token prompt in an
8,192-token context: 182.0 / 42.9 on two cards, 304.9 / 47.3 with the preload. With every expert of a token already in VRAM (a prompt of one repeated token) the two cards decode at
57.0 tok/s: what is left between that and the table is expert loading, about three loads a token.

Through `ds4-server` (8,192-token context), five chat prompts of about 1,600 tokens in a row on different text took
15.1 s and then 7.0 to 7.4 s to process on two cards, and 8.5 s and then 4.6 to 4.9 s with the preload; the first
of the five is the one that follows a start.

The preload lists came from the ranking this directory ships. Lists made from one session's request counts on other
chapters of the same book gave 47.4 to 47.8 and 49.7 to 49.8 tok/s decode, and with the shipped ranking the English
long-context prompt of `tests/` (1,200 tokens, 200 generated) decoded at 43.9 tok/s against 39.8 without a preload.

**The output is the one-card build's.** Every decode step of every row above has the logits, compared by hash, of the
one-card run of the tree before these changes: 4,796 steps in 21 runs. So have the runs that cross through host
memory, copy every working tensor at a crossing, cut at layer 14, cache a single expert, or use the previous kernel
blocks. The server returned the same text for three chat requests on one card, on two and on two with the preload,
and `tests/test_deepseek41_prefill --cuda` (two sessions, mixed appends, snapshots, cancel, restore) passes on one
card and on two (`DS4_TEST_GPU_DEVICES=0,1`). Three things had to be made equal for that: the quantised MXFP4
kernels and the token-tile attention, which multi-GPU configurations turned off, stay on with the split; and each
card's weights are laid out on 256-byte boundaries, because cuBLAS sums a matrix that starts elsewhere in a
different order.

**Exact decode kernels (21 November 2026).** With its experts in place a decode token spent about 16.7 ms in kernels
on the two cards, in some 64 launches per layer, and much of it in kernels that wait on memory one load at a time or
use a few of the card's 188 multiprocessors. These kernels now do the same work with more of the card:

- The RMS norms (5,120, 1,280 and 512 wide) issue every load of the row at once: 12 to 17 µs became 2.2 µs for the
  5,120-wide ones, and the 20,480-wide norm of the HC streams went from 7.0 to 4.3 µs.
- A single-row Q8_0 projection that is rounded to BF16 rounds at its own store instead of in a launch of its own.
- The Engram gate keeps sixteen iterations of loads in flight (52 to 18 µs), rope runs one head per block so that
  its double-precision cos/sin of eight heads no longer queue on one multiprocessor, and the router's f32 projection
  (5,120 × 384) takes 6.7 µs instead of 10.4.
- The attention finalize ran one block per head, each reading every value row, on 64 multiprocessors. Its softmax
  is unchanged in a kernel of its own; the value sums run in 512 one-warp blocks of two heads: 18.8 to 13.5 µs with
  478 rows, 23.6 to 14.4 µs with 640.
- The MXFP4 down projection of a decode token sums its six experts on six half-warps and adds them in the old order
  (29.7 to 26.1 µs).
- About fifteen fewer launches per layer: the shared expert's gate, up and SwiGLU in one kernel on one quantisation of
  the input; the HC split, weighted sum and norm in one block; the q_a and kv projections on one quantisation and
  their two norms in one launch; the addition of the routed and shared experts, its rounding, the HC expansion and
  its rounding in one launch; a projection input's BF16 rounding together with its Q8_0 quantisation.

None of this changes a result. Each new kernel performs the old one's operations in the same order: the same values
per thread, the same order inside a thread, the same reduction trees and the same products fused into the same FMAs.
Where the compiler could fuse either of two products, the generated code was checked (one fused kernel rounded
differently until its multiply was made explicit). Every kernel was compared with the launches it replaces on random
inputs, about 25 million values without a difference, and the engine with and without them: the decode logits of 14
benchmark runs (3,096 steps against the one-card reference), the QA guide's state test on two cards, and four
6,000-token server requests that returned the same text. `DS4_CUDA_KFAST=0` restores the previous kernels.

The other changes were measured and left out: a Q8_0 projection that quantises its input in every block (the large
projections already run at 1.3 to 1.6 TB/s of the card's 1.79, and the quantisation cost what the launch saved); the
staged MXFP4 gate/up kernel written for DGX Spark (68 µs against 53 on this card); value sums of the attention
finalize with the next rows' loads issued early (slower).

**Limits.** Each layer runs on one card; for both cards on every layer see [below](#cuda-two-gpus-both-on-every-layer). Requests are served one at a time:
decoding several sessions' rows in one batch is off with the split. DSpark and the decode read-ahead are not part of
it. Prompts of up to 63,000 tokens (a 64k context) run on two cards since the fix of 25 November: before it, a
prompt pass on the second card stopped once the context passed about 24,000 tokens ("token-tile union builder
failed: invalid argument", layer 20). And the model still does not fit: with 9,152
experts in VRAM and 2,739 in the RAM tier, 3,469 stay on the drive.

## CUDA: two GPUs, both on every layer

With the layers split, one card works while the other waits. `DS4_CUDA_TP2=1` puts both cards on every layer of every
token instead. Add it to the two-card command above (it needs `DS4_CUDA_STREAM_SPLIT`, `--ssd-streaming` and
`--gpu-devices 0,1`); everything else stays as it is, the preload lists included.

It keeps the output of the one-card build because no value is ever split: each is computed whole, on one card, by the
kernel the one-card build uses for it. Matrices are divided by heads, by groups or by output rows, and the cards
exchange finished halves, never partial sums. Each card keeps its own copy of the KV caches. Since 25 November a
restored session (a snapshot, as `ds4-bench` takes between frontiers, or the server's disk cache) copies the restored
caches to the other card too; before, that card kept what generation had left there and its next prompt pass parted
from one card.

- **Decode.** q_b and the attention run by heads (32 on each card), out_a by its groups, out_b and the shared and
  routed experts by output rows. The HC mixes, the norms, the router and the KV stores run on both cards from the same
  inputs. A layer has four exchanges, each closed by an event barrier between the cards, and each card replays its
  part of a layer from CUDA graphs.
- **Experts.** Each card caches the row half of the experts it holds (gate and up rows 0–1,151 on one card and
  1,152–2,303 on the other, down rows 0–2,559 and 2,560–5,119), for all 40 layers, with the same number of slots on
  both so that their evictions stay in step. A missing expert is read once from the drive into pinned host memory, and
  each card uploads its half over its own link.
- **Prompt pass.** The routed experts are divided by rows over both cards; the rest of a layer stays on the card the
  split gives it, and the KV caches are copied to the other card afterwards. A prompt pass mostly waits for expert
  reads, so three things go after them: the missing experts of a batch are read by 16 threads that each take the next
  read as soon as they finish one (19 GB/s became 28); the experts both cards already hold are computed while the
  others load; and at a layer's first batch, where 84 % of the reads fall, the next layer's router runs on the same
  rows and the experts it predicts (80 % of the next layer's reads) are read ahead whenever no other read is waiting.

Two changes help both layouts. The routed experts' MMQ grid was sized as if one expert could take every row of a
batch, so 60 to 75 % of each launch were empty blocks; it is now sized by the largest number of rows any expert takes,
and only when the old and the new grid both give each tile one block, so every element keeps its full-K sum. And the
F16 projections of the compressed attention and its indexer, which run one cuBLAS call per row so that the cache keys
do not depend on how a prompt is chunked, are now issued from four threads with their own streams and cuBLAS handles;
each shape is checked bit for bit against the main handle the first time it runs.

| switch | effect |
|---|---|
| `DS4_CUDA_TP2=1` | both cards on every layer; 128 transfer slots (2.4 GB of pinned host memory) are set up when the engine opens |
| `DS4_TP2_RA=0` | no read-ahead of the next layer's predicted experts |
| `DS4_TP2_WAVES=0`, `DS4_TP2_WAVES_POOL=0` | no first wave of the experts already held; experts of the RAM tier left out of it |
| `DS4_TP2_SLOTS=N`, `DS4_TP2_READERS=N` | transfer slots (default 128) and reader threads (default 16) |
| `DS4_TP2_GRAPHS=0` | decode without CUDA graphs |
| `DS4_TP2_XFER=0` | each card reads its own half of a missing expert from the drive |
| `DS4_TP2_CHECK=1` | check: after every decode layer, both cards' HC streams must be the same bits |
| `DS4_MMQ_TIGHT_GRID=0`, `DS4_F16_LAUNCHERS=1` | the old expert MMQ grid; the F16 row projections from one thread (both also apply with the layers split) |

**Measured on 21 November 2026**, same machine and method as the layer-split table above: `ds4-bench`, every run a
fresh process with the caches and the 48 GiB RAM tier preloaded, three runs with `DS4_CUDA_TP2=1` and two with the
layers split (one at 3,000 tokens), in one session. Every decode step of every run has the logits of the one-card
reference, compared by hash, and so does the prompt pass's own last position at 512, 1,556 and 3,000 tokens.

| setup | 512 + 200: prefill tok/s | decode tok/s | 1,556 + 300: prefill tok/s | decode tok/s | 3,000 + 48: prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|
| layers split | 145.6–147.3 | 58.7–58.8 | 232.2–232.5 | 62.1–62.4 | 328.1 | 60.9 |
| both cards on every layer | **234.4–243.3** | **66.6–67.1** | **386.7–395.9** | **68.1–68.6** | **542.2–543.2** | **66.4–67.1** |

Through `ds4-server` (32,768-token context, image input on), four requests of about 6,000 tokens in a row, two JSON
extractions with 600-token answers and two 400-token commentaries, took 12.3, 12.5, 11.7 and 11.3 s against 15.4,
15.1, 13.7 and 14.3 s with the layers split; the first token came after 3.7 to 4.1 s instead of 5.5 to 6.6 s. The
answers were the same text, and so were an invoice image (869 tokens, 24 s) and short chat prompts. Commentary decodes
at about the same speed in both layouts: after a long prompt it waits mostly on expert reads from the drive (about
1.3 ms each), which a second card does not shorten.

**Measured and left out.** Reading ahead in decode with the next layer's router (it predicts 57 % of the decode
reads, but one layer, 0.3 to 0.5 ms, is less time than a read takes); several rows in one cuBLAS call for the F16
projections (cuBLAS then picks other kernels and the result differs in the last bits); keeping the predicted experts
out of the eviction scan until their layer (no change); running the prompt pass's dense projections and attention on
both cards as well (estimated at about zero: the exchanges cost what the split saves).

**Limits.** Decode rows that carry an image run without the CUDA graphs.
Requests are served one at a time. Each card holds the dense weights of all 40 layers, so the two caches hold about
6 % fewer experts than with the layers split. Prompts of up to 63,000 tokens (a 64k context) have run with
`DS4_CUDA_TP2` since the fix of 25 November, also with the DSpark drafter at 31,500 tokens.

### The decode work of 21 November (night)

Decode with both cards on every layer was 66 to 69 tok/s on the evening of 21 November. The changes below take it to
72 to 78 tok/s and make the prompt pass 55 to 90 % faster. None of them changes the arithmetic: each value is still
computed whole, on one card, in the one-card build's order, and each change can be turned off.

- **Preloaded experts age by their rank.** The VRAM preload list gave every expert it loads the same age. With both
  cards on every layer a prompt pass installs its experts a few at a time, and with all ages equal the evictions went
  down the list from the top, the most requested experts first; decode then read them back from the drives (72 to
  83 % of its drive reads after 512- and 1,556-token prompts were preloaded experts). With
  `DS4_CUDA_SEED_RANK_AGE=N` a preloaded expert's age follows its line in the list, one step per `N` lines, so the
  least requested go first.
- **The head on both cards.** Each card computes half of the vocabulary rows of the output head, with the one-card
  kernel on the same normed input, and the host reads both halves.
- **The Engram projection on both cards.** On the two Engram layers each card computes half of the projection's
  output rows, and a fifth exchange gives each card the other half before the layer starts.
- **Five exact kernels.** The HC Sinkhorn split on 16 lanes of a warp instead of one thread, each row's and column's
  sum gathered by shuffles and added in the original order; the HC input's weighted sum and norm on 8 blocks plus one
  for the split, where the last block to arrive adds the 256 partial sums with the one-block kernel's tree; the
  attention score tile with all its loads issued before its first store; the Engram gate on 256 threads per row and
  stream, its chains run by one warp in the original order; and the indexer's top-k bitonic sort with the steps under
  32 elements apart done in registers.
- **Scheduling.** Both cards start installing, and so uploading, a layer's missing experts before either runs its MoE
  kernels, and each layer's HC expand runs at the start of the next layer's first graph, one graph fewer per layer.

| switch | effect |
|---|---|
| `DS4_CUDA_SEED_RANK_AGE=N` | preloaded experts age by their line in the VRAM list, one step per `N` lines (off by default; 40 below) |
| `DS4_TP2_ENGRAM_SPLIT=1` | the Engram projection on both cards (off by default) |
| `DS4_TP2_HEAD_SPLIT=0`, `DS4_TP2_MERGE=0` | the head on one card; the HC expand as a graph of its own |
| `DS4_CUDA_K7=0`, `DS4_CUDA_K8=0`, `DS4_CUDA_K10=0`, `DS4_CUDA_K11=0`, `DS4_CUDA_K12=0` | the previous kernel for the Sinkhorn split, the HC input, the score tile, the Engram gate, the top-k |

`N` sets how far apart the preloaded experts' ages lie: a card's 8,616 slots span 8,616 / `N` steps, and the clock
moves 40 steps per token. Keep that span well under `DS4_CUDA_POOL_EVICT_BIAS` (counted in tokens, 50 here), the head
start the RAM tier's experts get: `N` from 8 to 40 measured alike, and `N = 1` was slower.

**Measured on 21 November 2026 (night)**, same method as above: `ds4-bench`, every run a fresh process with the
caches and the 48 GiB RAM tier preloaded, in one session three runs of the new build with `DS4_TP2_ENGRAM_SPLIT=1
DS4_CUDA_SEED_RANK_AGE=40` and two of the evening's build (one at 3,000 tokens). Every decode step of every run has
the logits of the one-card reference, compared by hash, and so does the prompt pass's own last position at 512 tokens.

| setup | 512 + 200: prefill tok/s | decode tok/s | 1,556 + 300: prefill tok/s | decode tok/s | 3,000 + 48: prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|
| both cards on every layer, 21 November evening | 231.8–238.9 | 65.5–66.6 | 391.4–394.0 | 68.2–68.8 | 546.4 | 66.9 |
| with the night's decode work | **370.9–386.5** | **75.8–77.6** | **729.6–741.2** | **71.9–72.7** | **927.6–944.3** | **68.2–68.4** |

The preloaded experts' ages give most of the decode gain after a 512-token prompt and all of the prompt pass's. The
same build with and without them, two runs each (512 and 1,556 tokens in one session, 3,000 in another):

| `DS4_CUDA_SEED_RANK_AGE` | 512 + 200: prefill tok/s | decode tok/s | 1,556 + 300: prefill tok/s | decode tok/s | 3,000 + 48: prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|
| off | 230.4–233.0 | 68.9–69.9 | 390.8–391.2 | 72.1–72.4 | 546.5–551.1 | 71.3–72.4 |
| 8 | 366.9–393.2 | 76.1–77.9 | 736.5–739.1 | 72.1–72.3 | 937.5–942.8 | 68.7–69.0 |

Through `ds4-server`, the four requests of about 6,000 tokens described above decode at 74.6–75.0 tok/s (the JSON
extractions) and 56.9–57.9 (the commentaries) against 70.7–71.1 and 53.9–55.4 for the evening's build, and finish in
10.5 to 11.7 s instead of 11.2 to 12.4 s, with the same answers. Their prompt passes gain little (first token after
3.6 to 3.8 s against 3.7 to 4.1 s): the server's preload lists were made from requests like these, so a prompt pass
finds most of its experts loaded and evicts few.

**Limits.** After a 3,000-token prompt the preloaded experts' ages cost decode about 4 % (68.7–69.0 against
71.3–72.4 tok/s) while the prompt pass is 70 % faster: a long prompt evicts more of the list, and decode needs some of
what it evicted. That is why the switch is off by default.

**Measured and left out.** Flags in device memory instead of events for the exchanges (3.5 to 3.9 µs against 4.4 µs
per exchange: the PCIe round trip sets the cost either way); programmatic dependent launch inside the decode graphs
(it runs, with no gain); reading ahead in decode two or three layers early, which would give a read the time it needs
(routers run that early name only 11 to 29 % of the experts decode then reads from the drives); keeping the preloaded
experts ahead of the prompt's own (decode reuses the prompt's experts, and 1,556-token runs got slower).

### The DSpark drafter on both cards (22 November)

DeepSeek's own drafter, DSpark, now runs with both cards on every layer. It is made from the checkpoint's `mtp.*`
weights (`gguf-tools/deepseek41_dspark.py`, shards 44 to 46 of `deepseek-ai/DeepSeek-V4.1-Flash-1017`): its three
stages guess up to five tokens, and the model checks them in one pass over several rows. The check computes every row
with the arithmetic of one-token decode, so the answer is the one you get without the drafter, token for token and
logit for logit. Every run below was compared that way, position by position.

Until 25 November that held only for the prompts we had tested, of about 6,000 tokens. With a longer prompt the
drafter kept the last 128 rows in the prompt pass's later layers where plain decoding keeps one, which moved the
pass's chunk boundaries, and from 12,000 tokens on the answer drifted. Since the fix the drafter takes the rows the
plain pass computes: prompts of 6,000, 12,000, 20,000, 26,000 and 31,500 tokens now give the same logits at all
300 answer positions with and without it, at the same speed.

A guess only pays if the check costs less than the tokens it confirms, and a check began at about 110 ms for six rows
against 13 to 17 ms for one token. These changes bring it to about 53 ms:

- **Both cards check.** The rows run through each layer on both cards with the same four exchanges as decode; the
  drafter itself runs on one card.
- **One attention launch for all rows.** The multi-row form of decode's exact score kernel, each row with its own
  window and its own compressed keys. The rows' keys first go into a straight copy of the 128-key window: written into
  the ring, a later row's key would hide an older key from an earlier row.
- **Weights read once for all rows.** The Q8 projections take up to seven rows in one pass with the per-row
  reductions of one row; the router's F32 rows run as one launch of the one-row kernel; the hyper-connection mixes go
  to cuBLAS as one call where that was checked bit for bit against one call per row (`DS4_F16_ROW_GROUP=8`; a shape
  that differs, like the Engram projection's, stays one row per call).
- **Each card its own index lists.** The shared list lived in the other card's memory.
- **The drafter's experts on demand.** 148 slots on one card (2.6 GiB) instead of all 384 experts (6.4 GiB) leave
  that much more room for the model's own expert cache. `DS4_DSPARK_EXPERT_PRELOAD` fills them at start from a usage list, most used first, which
  `DS4_DSPARK_EXPERT_USAGE` writes; `dspark-experts-example.txt` here was made from JSON-extraction and commentary
  requests.
- **A time rule.** Every four drafted steps are compared with what the same tokens cost without the drafter, and a
  losing window pauses it for 32 tokens, four times longer after each further loss, up to 1,024. Prose usually ends up
  paused; structured output keeps drafting.

| switch | effect |
|---|---|
| `--dspark --mtp-model FILE` | the drafter, for `ds4`, `ds4-server` and `ds4-bench` |
| `DS4_F16_ROW_GROUP=8` | F16 row projections in one cuBLAS call for up to 8 rows, only where checked bit for bit |
| `DS4_DSPARK_EXPERT_SLOTS=N` | the drafter's expert slots (default 128; 148 below) |
| `DS4_DSPARK_EXPERT_PRELOAD=FILE`, `DS4_DSPARK_EXPERT_USAGE=FILE` | fill the slots at start from lines `stage expert count`; append such lines at exit |
| `DS4_DT_SKIP_FIRST=16`, `DS4_DT_PAUSE0=32`, `DS4_DT_PAUSE_MAX=1024` | the time rule (defaults 3, 16 and 256); `DS4_DT_SCHED=0` turns it off |
| `DS4_DS41_LOGITS_HASH=1` | prints a hash of the full logits of every position, plain and checked, to compare runs |
| `DS4_DT_CHECK2=0`, `DS4_DT_ROWS_ATTN=0`, `DS4_DT10=0`, `DS4_DT_F32_ROWS=0` | the check on one card; row-by-row attention, gathers and router |

**Measured on 22 November 2026** through `ds4-server` (32,768-token context, image input on, the preload lists and
RAM tier of the tables above, `DS4_CUDA_VRAM_RESERVE_MB=5120`), the drafter with the settings in the table, both rows
in one session. Prompts of about 6,000 tokens, a table of daily figures; the answers were the same text with and
without the drafter.

| 6,000-token prompt | prefill tok/s | decode tok/s |
|---|---|---|
| JSON extraction, 600 tokens | 1,515 | 76.4 |
| the same with the drafter | 1,428 | **103.4** |
| commentary, 400 tokens | 1,490 | 56.9 |
| the same with the drafter | 1,477 | 56.9 |

Shorter prompts through the server, decode without and with the drafter: a JSON list of cities 69.2 and 91.0 tok/s,
Python code 53.0 and 56.2, an English essay 54.0 and 52.8, Italian prose 66.9 and 63.3, an invoice image (869 tokens)
21.9 s and 20.8 s for the whole request. On `ds4-bench`'s novel prompt the drafter mostly pauses: 512 + 200 decodes at
67.3 against 70.9 tok/s and 1,556 + 300 at 63.3 against 65.9, so the bench tables above are left as they are.

**Limits.** The drafter's own memory, about 2.6 GiB on each card, comes out of the expert
cache, so text that drafts poorly decodes 0 to 7 % slower; the 5 GiB reserve instead of 8 gives the cache that room
back (at least 1.8 GB stayed free with a 25,000-token prompt). Requests are served one at a time.

#### Prompts of 6,000 tokens (22 November, afternoon)

A prompt of about 6,000 tokens reads at 1,300 to 1,700 tokens per second, and a JSON answer written with the drafter
comes out at 111 tokens per second. `ds4-bench`, every run a fresh process, both rows in one session, with the settings
of the server table above and a 55 GiB RAM tier (its list made with `--vram-per-layer 202`). Two prompts: the table
prompt below with a 600-token JSON answer (two runs, three with the drafter), and the novel of the tables above at
6,000 tokens with 300 generated (two runs each).

| setup | 6,051-token table, JSON answer: prefill tok/s | decode tok/s | 6,000-token novel: prefill tok/s | decode tok/s |
|---|---|---|---|---|
| two cards | 1,717–1,727 | 79.9–80.5 | 1,309–1,311 | 68.8–69.1 |
| the same with the DSpark drafter | 1,688–1,701 | **111.2–111.9** | 1,288–1,297 | 65.0–66.4 |

The table prompt is synthetic and anyone can rebuild it: `python3 tools/deepseek-v41/make_weather_prompt.py 67
weather.txt` writes 67 days of weather readings for three cities and asks for one city's rows as JSON, 6,051 tokens
with the chat template. Run it with `--chat-prompt-file weather.txt --ctx-start 6051 --ctx-max 6051 --ctx-alloc 8192
--gen-tokens 600`, plus `--dspark --mtp-model <DSpark file>` for the second row. With and without the drafter, every
position of the answer had the same logits (`DS4_DS41_LOGITS_HASH=1` with `ds4`; `ds4-bench` prints no text in chat
mode). One of the three drafter runs read its prompt at 839 tok/s with the same expert reads as the other two; the
range above leaves it out. On the novel the drafter mostly pauses, and its memory costs about 5 % there.

**Measured and left out.** A lower confidence threshold than the CUDA default of 0.7 (0.5, 0.3 and 0: more rows
checked, more of them rejected, slower on prose); splitting each expert read into 3 or 6 parts over 16 threads (a read
still takes about 1.2 ms); the multi-row tensor-core path for the Q8 rows (exact, but slower at these sizes).

## What was measured and left out

- A host-RAM tier filled on demand on CUDA, not from a list: no hit in 8,310 loads with a 24 GiB tier, because
  VRAM evicts an expert long after a smaller tier has dropped it. The tier is worth its memory only when it is
  loaded from a ranking.
- Committing the rest of a reading layer's routed work before the reads return, behind a kernel that waits on the
  GPU for the host's release (the engine's inline tensor-parallel gate, used for reads): 14.35 / 14.43 / 13.92 tok/s
  against 14.22 / 14.05 / 14.23 without it, same text. Under 1 % and inside the spread of the runs, for a kernel
  that reads memory the host is writing; left out.
- Splitting the down projection so that the cached experts' share runs during the reads: the six experts are summed
  lane by lane inside one kernel, so a split needs two new kernels whose rounding order would have to be shown equal
  to the fused one's, for about 1 %. Not built.

- An eviction rule that ages use counts continuously: 3 to 8 % fewer loads than the engine's rule on three recorded
  runs, more loads with a long half-life on English prose. The engine's rule stays. Evicting with knowledge of the
  future (Belady's bound) would load about 40 % fewer experts, so the gap is foresight, not the rule.
- Reading a layer's experts one layer early: guessing them from co-occurrence statistics named 1 % of the experts
  that were missing; applying the next layer's router to this layer's input named 41 % of them, and 77 % of the
  experts it would have fetched went unused.
- More staging lanes than 8, more decode reader threads than the default 9, and decode splits other than the prompt
  pass's: no gain.
- DSpark on Metal (on CUDA with two cards it runs, see above): with the MXFP4-experts file and SSD streaming its verify step stops
  with "model range is not covered by mapped model views", in unmodified ds4 of 3 November as well as in this tree
  (the batched verify reads cached experts only for the Q2 file). ds4 also states that DSpark's output can differ
  from one-token decode, and `--dspark-strict` keeps target-only decode, so it lies outside the same-output rule
  the switches here follow. The support file for the October checkpoint converts and verifies with
  `gguf-tools/deepseek41_dspark.py` from shards 44 to 46 of `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- The two-wave routed MoE of the earlier fork: with two drives the 512-token prompt pass reads 151 GB in 8.2 s on
  drives that deliver about 18 GB/s together, so the drives are busy the whole time and there is nothing left for
  it to overlap; on one drive it measured 19.2 against 19.1 tok/s.
