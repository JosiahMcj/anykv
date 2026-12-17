# anykv

[![test](https://github.com/JosiahMcj/anykv/actions/workflows/test.yml/badge.svg)](https://github.com/JosiahMcj/anykv/actions/workflows/test.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-lightgrey)](https://github.com/ml-explore/mlx)
[![mlx-lm](https://img.shields.io/badge/mlx--lm-0.32-orange)](https://github.com/ml-explore/mlx-lm)
[![architectures](https://img.shields.io/badge/architectures%20tested-147-brightgreen)](#what-any-model-means-exactly)

Long context on a Mac for **any [mlx-lm](https://github.com/ml-explore/mlx-lm) model**,
with most of the attention K/V cache on the SSD instead of in memory. By default the
output stays **token-for-token identical** to stock mlx-lm, or anykv refuses the model
with a clear error. There are two exceptions, both spelled out below. A layer with more K/V
than anykv can gather at once (6% of free memory, at least 2 GB) is computed in fp32 and can
flip a near-tie, and the opt-in `--sparse` mode is approximate.

I built it after reading [merc](https://huggingface.co/ayaangazali/merc), which
does this for one model (Qwen4-35B-A3B) and leans on that model's own sparse
attention. I wanted the same thing for every model I run. That means the older
families (Llama, Qwen, Mistral, Gemma, Phi, gpt-oss, the MoEs, hybrids such as
Qwen3.5) and the newer compressed-attention ones (DeepSeek-V3 and V3.2, Kimi K2.5
and K3, GLM-4.7-Flash, Mistral 4). No new weights, no retraining.

For the newest models, whose attention already picks a few past tokens at each step
(Qwen4, DeepSeek-V3.2, GLM-5, GLM-5.3-Flash), anykv does what merc does for Qwen4:
it reads only the picked tokens from the SSD. Decoding stays exact and close to stock
speed even when most of the K/V is on the SSD. On Qwen4, with the same 2.7 GiB K/V
pool merc uses on a 32 GB Mac, anykv and merc decoded at the same speed within
run-to-run noise at 128k, 400k and 1M tokens, and both gave output identical to
stock.

At 981,732 tokens on Qwen2.5-7B-Instruct-1M, stock mlx-lm peaked at 60.0 GiB and
anykv at 14.7 GiB, with identical output tokens. When the context outgrows RAM,
`--sparse 8` keeps decoding at 110 tok/s at 30k tokens (stock runs at 156) and
93 tok/s at 116k, within 1% of exact on the quality test below.

```bash
anykv run  -m mlx-community/Qwen3-1.7B-4bit book.txt -p "Who betrays the captain, and why?"
anykv chat -m mlx-community/Llama-3.2-3B-Instruct-4bit contract.txt
anykv verify -m mlx-community/Qwen3-1.7B-4bit --context 32000    # token-identical to stock?
anykv bench  -m mlx-community/Qwen3-1.7B-4bit --context 32000 --kv-ram-gb 0.5
```

## Install

```bash
git clone https://github.com/JosiahMcj/anykv
cd anykv && ./install.sh     # makes ./.venv, runs the tests, adds ~/.local/bin/anykv
```

It needs Apple Silicon, macOS 14 or later, and [uv](https://docs.astral.sh/uv/).
Models download to the normal Hugging Face cache the first time you use them.
`-m` takes any mlx-lm model, as a Hugging Face repo id or a local folder.

Some newer models are only in [mlx-vlm](https://github.com/Blaizzy/mlx-vlm), not
mlx-lm: GLM-5.3-Flash, Inkling, MiniMax-M3, Step-3.7, Hunyuan-V4 and others. For
them, add mlx-vlm to anykv's environment with
`uv pip install --python .venv/bin/python 'mlx-vlm>=0.7.4,<0.8'`. anykv runs their
text half only. If the [oMLX](https://github.com/jundot/omlx) app is installed,
anykv runs GLM-5.3-Flash on oMLX's own model code with oMLX's Python, with nothing
else to install. The real GLM-5.3-Flash runs below used oMLX. The plain mlx-vlm
route has passed my tiny-model tests only. On that route mlx-vlm also keeps its own
expanded copy of the first 32,768 tokens of K/V of each sparse-attention layer in RAM,
outside `--kv-ram-gb`, as stock mlx-vlm does (up to about 22 GiB for the full model).
The oMLX route keeps no such copy. Qwen4 needs mlx-lm's current main branch until the next mlx-lm
release, and `--model-type qwen4_exp`.

In `anykv chat`, follow-up questions reuse the cache instead of reading the file
again. Models with recurrent layers (Qwen3.5, Qwen4, GLM-5.3-Flash) cannot rewind
those layers, so they reuse the cache only when the new turn extends exactly what was
read before. When the chat template rewrites an earlier turn, that turn reads the whole
conversation again, as stock mlx-lm would. The chat commands are `/stats`, `/reset` and `/quit`, and Ctrl-C stops a
reply. A file argument can be a pipe, as in `anykv run -m ... <(pdftotext a.pdf -)`.

### Options worth knowing

| option | default | what it does |
|---|---|---|
| `--kv-ram-gb G` | 35% of the memory free once the model has loaded (1 to 64 GB) | most K/V kept in RAM. A context that fits runs at stock speed and writes nothing to the SSD. Only the excess goes to the SSD. It is a ceiling, so RAM is used only as the context grows. For a model that picks its own keys this holds when the budget can hold `--max-context` tokens. A smaller budget is taken in full at the first reply to cache the blocks the model picks, and every token is written to the SSD. The startup line says which applies, and a lower `--max-context` keeps a shorter context in RAM. A large value competes with other big jobs for memory |
| `--kv-dir DIR` | `~/Library/Caches/anykv` | where spilled K/V is written |
| `--no-native` | native picking on | for a model that picks its own keys (Qwen4, DeepSeek-V3.2, GLM-5, GLM-5.3-Flash), use the generic modes instead of reading only its picks. Native picking is exact and much faster past the budget, so this is for comparisons |
| `--sparse N` | off (exact) | approximate decoding, for when the context is too long to decode exactly at a useful speed. Each step attends to the recent tokens plus the N best blocks (256 tokens each) of the rest, ranked with the query from two tokens earlier so the choice is ready without waiting on the GPU, and kept in a small RAM cache. 8 to 16 is the range I use |
| `--lookup K` | off | prompt-lookup decoding. Guesses up to K (1 to 7) next tokens from earlier text and checks them in one pass. Faster when the answer repeats the context. The same tokens as plain decoding, except where two choices tie within rounding. Refused, before the prompt is read, for sliding-window and recurrent models and with native picking, because their caches cannot drop rejected guesses |
| `--draft MODEL` | none | speculative decoding with a small model that shares the tokenizer. The same tokens as plain decoding except at rounding ties, with fewer SSD passes. Refused, like `--lookup`, for sliding-window and recurrent models and with native picking, because their caches cannot rewind rejected draft tokens |
| `--max-context N` | 1,048,576 | refuse a prompt whose length plus `--max-tokens` is more than this. A prompt longer than the model was trained for gets a warning |
| `--prefill-step N` | 4096, or 16384 for a prompt that spills when the RAM budget has room | prompt tokens processed per chunk. Each chunk rereads the spilled K/V, so bigger chunks prefill a spilling prompt faster |
| `--trust-remote-code` | off | let a model that ships its own Python code (ERNIE-5.5, for one) run it. That code runs with your permissions, so I read it first. Without the flag such a model is refused with a message that says so |
| `--os-cache` | off | let macOS cache the K/V file in RAM. Rereads get faster and the memory saving gets less real |

## How this differs from other SSD caches on the Mac

[oMLX](https://github.com/ml-explore/mlx/discussions/3203),
[LM Studio's MLX engine](https://lmstudio.ai/blog/mlx-engine-agentic-workloads) and
mlx-lm's own prompt cache all write K/V to disk. As far as I can tell, they use
it to restore a previous prefix quickly, and attention still runs over a cache
held in memory. anykv answers from the cache while most of it sits on the SSD,
which is what caps memory during a long prompt. merc does that for one model. I
did not find a tool that does it for arbitrary mlx-lm models with an
exactness check, but I have not searched exhaustively.

## What "any model" means, exactly

I tested every architecture in mlx-lm 0.32.2. `tests/arch_sweep.py` builds a tiny
random-weight model of each of the 126 and compares anykv with stock mlx-lm logit
by logit, with the K/V forced onto the SSD. It also checks that each tiny model's
output really depends on the earlier tokens. Seven of them (Granite, MiniCPM,
BitNet, talkie, Baichuan-M1) ignored them at first because of zero or tiny
untrained weights, so a wrong cache would have passed. I made the sweep fill in those
weights, and it would flag any model like that as `WEAK` instead of passing it.
With `--sparse 2` the same 118 run cleanly. The 96 normal-mode ones decode sparsely,
and the 22 full-K/V ones decode exactly, because sparse decoding does not apply to
them. Sparse decoding is approximate, so the sweep checks that it engages and stays
finite rather than matching stock.

| result | count | examples |
|---|---|---|
| identical to stock, normal mode | 96 | Llama, Qwen 2/3/3.5, Mistral, Mixtral, Gemma 1/3, Phi, DeepSeek-V2, gpt-oss, GLM-4, OLMoE, Jamba, Falcon-H1 |
| identical to stock, full-K/V mode | 22 | DeepSeek-V3 and V3.2, Kimi K2.5/K3/Linear/VL, GLM-4.7-Flash, GLM sparse attention, Mistral 4, LongCat, Gemma 2, Gemma 3n, Gemma 4 shared-K/V, StableLM, PLaMo 1/2 |
| runs as stock, nothing on the SSD | 6 | DeepSeek V4.1, Mamba 1/2, RWKV-7, RecurrentGemma, PLaMo 3 |
| refused | 0 | |
| wrong output | 0 | |
| not testable | 2 | `olmo` needs an extra package, `phi3small` crashes stock MLX itself on a tiny config, with no anykv code loaded |

* **Mixed models.** Only plain full-attention layers move to the SSD.
  Sliding-window layers (Gemma 3, gpt-oss) and linear or recurrent layers
  (Qwen3.5) stay in RAM exactly as stock mlx-lm keeps them. They are small and
  bounded.
* **Full-K/V mode** covers models that change K/V after the cache (the
  compressed-latent MLA family, StableLM, PLaMo), attend in their own code
  (Gemma 2), or share one layer's K/V with another (Gemma 3n and 4). I made anykv
  pick it automatically when the normal mode does not match stock. For the MLA family,
  peak memory while reading a long prompt is no better than stock, because the
  model itself expands per-head keys over the whole history. The saving shows
  while decoding and between turns.
* **DeepSeek V4.1** keeps a sliding window plus a compressed, top-k indexed cache
  of about 3 KB per token, roughly 3 GB at its full 1M context, so it needs no
  help with its K/V. What keeps it off my 256 GB Mac is its 432 GB or more of
  weights. anykv runs it as stock wherever it fits.
* **How a mode is chosen.** On every load anykv runs the model on a few tokens
  twice, once with stock mlx-lm and once with everything forced onto the SSD. It
  tries the normal mode first and full-K/V mode second, and uses a mode only if
  its logits match stock. If neither matches, it refuses with a clear error.
  Guards on every forward pass catch the known bypass patterns. Native picking gets
  its own check on every load: a prompt just long enough that the model starts
  picking, then a few decoding steps, read back from the SSD through a block cache
  too small to hold everything. If any logit differs from stock, anykv says so and
  uses the generic modes instead.
* **Models that pick their own keys** (Qwen4, DeepSeek-V3.2, GLM-5, GLM-5.3-Flash)
  use native picking, described under How it works. It is on by default and
  `--no-native` turns it off. The table above is the sweep of the generic modes, so
  DeepSeek-V3.2 and GLM-5 appear there under full-K/V mode, which is their fallback.
  Their native picking passes my tiny-model tests with the released models' picking
  sizes. Their weights (350 GB or more) do not fit this Mac, so I have not run them
  for real.
* **Architectures mlx-lm cannot load** fall back to mlx-vlm when it is installed.
  `tests/arch_sweep_vlm.py` runs the same check on the 33 text models that
  mlx-lm 0.32.2 cannot load and mlx-vlm 0.7.12 can. 29 are identical to stock
  with their K/V on the SSD, 19 in normal mode and 10 in full-K/V mode: Inkling,
  MiniMax-M3, Step-3.7, MiMo-V2, Hunyuan-V4, Mistral-Large-3, LongCat-Flash-Sparse,
  GLM-5.3-Flash, ERNIE-4.5-VL, GLM-4V, LFM3, Kolibri-1, MiniCPM-V 4.7, Raon-1 and
  the rest. 4 keep their own kind of cache and run as stock with nothing on the
  SSD: DeepSeek-V4, Mistral-Large-4, Z1T, and mlx-vlm's copy of Qwen4, which
  loads through mlx-lm anyway. None give wrong output. A cache that holds
  something anykv cannot store, such as GLM-5.3-Flash's one-byte-per-token mask,
  stays in RAM as the model's own. When the oMLX app is installed, anykv runs
  GLM-5.3-Flash on oMLX's own model code, which also loads oMLX's quantized
  checkpoints. I pin `mlx-lm 0.32.x` because anykv hooks into mlx-lm internals.
  Qwen4 needs mlx-lm's current main branch, which is still 0.32.x.
* **Not included from merc.** merc's "Lite" streams MoE expert weights from the
  SSD, and its "Turbo" uses Qwen's own multi-token prediction head. Both are
  Qwen-specific. `--draft` fills the Turbo role with any small model that shares
  the tokenizer. Model weights still have to fit in memory.

## How it works

I give each full-attention layer an SSD-backed cache in place of mlx-lm's
`KVCache`. The layout below is per layer.

```
token positions:  [0 .......... pool) [pool ............ spilled) [spilled ....... now]
lives in:          RAM                  SSD only                     RAM (recent "tail")
```

* New tokens go into a RAM tail. When the tail passes its budget, its oldest
  tokens move into the pool, the oldest part of the context kept in RAM, until
  the pool is full. Only after that does a background writer put blocks of 256
  tokens on the SSD.
* **While nothing is SSD-only,** attention is a zero-copy view handed to MLX's
  fused kernel, the same work stock mlx-lm does. Output and speed match stock.
* **Once some K/V is SSD-only,** each layer reads its SSD blocks in 4 MB pieces
  with eight parallel readers, and starts reading the next layer's blocks while
  it computes. It runs the same fused kernel with the model's own mask. That
  layer's copy is freed before the next layer starts, so peak memory grows with
  one layer's K/V, not all of them.
* **Full-K/V mode.** Some models change their K/V after the cache returns it.
  The MLA family rebuilds per-head keys from a compressed latent. Others attend
  in their own code, or share one layer's K/V with another. For these anykv
  hands the model its true full K/V, rebuilt from RAM and the SSD one layer at a
  time, and the model runs its own code unchanged. The output is the same as
  stock by construction, and the startup probe confirms it before the mode is
  used. `--sparse` does not apply in this mode.
* **Models with no standard K/V cache** (DeepSeek V4.1's compressed window
  cache, Mamba, RWKV, RecurrentGemma) I run exactly as stock mlx-lm, with nothing
  on the SSD. Their caches are already small or fixed in size.
* **Native picking.** Some newer models choose, at every step, which past tokens
  each attention layer reads: Qwen4 ranks blocks of keys, and DeepSeek-V3.2, GLM-5
  and GLM-5.3-Flash rank single tokens or small pools with an indexer. For these I
  keep the oldest tokens in a RAM prefix laid out like stock's cache, write the rest
  to the SSD one row per token, and cache the blocks the model picks in RAM (least
  recently used out first). A layer's picks are read back while the next layer is
  being built, and the missing blocks are read from the SSD before the GPU runs that
  layer's attention. So each step reads exactly what the model asked for, and the
  output is bit-identical to stock. When the whole context fits in the block cache,
  steps skip the read-back entirely. The budget split is automatic. If the RAM budget
  holds the longest allowed context, everything stays in the prefix and decoding is
  stock decoding. Otherwise the whole budget caches picked blocks, and the prompt's
  own picks decide which blocks are loaded before the first step.
* **`--sparse N` decoding.** I keep per-block min and max key bounds for each SSD
  layer (the method from Quest). While token t is computed, all layers rank their
  blocks against their queries in one batch on the GPU, and token t+2 uses that
  ranking. By then it has finished, so no step waits on the GPU, and the blocks it
  picks that are not already in a small RAM cache of recent blocks are read in
  the background. Consecutive tokens mostly want the same blocks, so about nine in
  ten come from that cache. The first token after a prompt uses the blocks the
  prompt's last query picks. Each layer then attends to its RAM part plus its N
  chosen blocks. Long prompt chunks are read exactly. A chunk of 16 tokens or fewer
  (a short follow-up message, or the last bit of a prompt) is read sparsely too.
* A single layer with more K/V than anykv gathers at once is streamed in chunks instead,
  with the online-softmax merge from FlashAttention. The gather limit is 6% of the memory
  free once the model has loaded, between 2 and 32 GB, so on a 256 GB Mac a 14B model's layers gather up
  to about 2.6M tokens. The streamed path computes in fp32, so it is mathematically exact
  but not bit-identical to stock, and greedy output can differ where two tokens are
  nearly tied. It is also about 3x slower. `anykv verify --stream` tests it.
  Plain decoding on every other path is bit-identical. `--lookup` and `--draft`
  check several tokens in one batch, which rounds differently from one token at a
  time, so they can flip a near-tie too. When `verify` finds a difference it shows
  how far apart stock's top two tokens were, so I can tell a tie from a bug.
* The K/V files are unlinked as soon as they are created and kept open. The space
  comes back the moment anykv exits, even after a crash or `kill -9`, so nothing
  piles up.
* The files use `F_NOCACHE`, so spilled K/V really leaves RAM instead of moving
  into the file cache.

## What I measured

I ran everything on an M5 Ultra with its internal SSD in December 2026.

**30k tokens.** I gave Qwen3-1.7B-4bit (112 KiB of K/V per token) a
30,334-token prompt. Stock and every anykv row ran in the same session, 64
generated tokens each. The forced rows use `--kv-ram-gb 0.5`, so 2.8 GiB of K/V
spills to the SSD.

| | decode | peak GPU memory | output |
|---|---|---|---|
| stock mlx-lm | 156 tok/s | 4.71 GiB | |
| anykv, default budget (fits in RAM) | 168 tok/s | 4.94 GiB | nothing written to the SSD |
| anykv, exact, forced to the SSD | 4.4 tok/s | 2.76 GiB | 64/64 tokens identical to stock |
| anykv, `--sparse 8`, forced to the SSD | 110 tok/s | 3.16 GiB | approximate |
| anykv, `--sparse 16`, forced to the SSD | 96 tok/s | 3.68 GiB | approximate |

At 116,079 tokens with the same 0.5 GB budget (12 GB on the SSD), `--sparse 8`
still decoded at 93 tok/s.

**How approximate is `--sparse`.** I read 24,000 tokens of *Pride and Prejudice*,
then scored the next 256 real tokens of the book one at a time. Lower loss is
better.

| | loss on the next 256 tokens | same top guess as exact |
|---|---|---|
| exact | 3.918 | |
| `--sparse 4` | 4.022 (+2.7%) | 84.0% |
| `--sparse 8` | 3.948 (+0.8%) | 87.9% |
| `--sparse 16` | 3.938 (+0.5%) | 91.4% |
| `--sparse 32` | 3.933 (+0.4%) | 92.6% |

On a needle test at 32k tokens (a code planted at 10%, 37%, 60% and 90% depth),
`--sparse 8`, 16 and 32 found it every time. `--sparse 4` missed it once.

**1M tokens.** I gave Qwen2.5-7B-Instruct-1M (56 KiB of K/V per token) a
981,732-token prompt with `--kv-ram-gb 4 --prefill-step 16384`, then ran
stock mlx-lm on the same prompt as the reference.

| | prefill | decode | peak GPU memory | K/V on SSD | output |
|---|---|---|---|---|---|
| stock mlx-lm | 361 tok/s (45 min) | 21.6 tok/s | 60.0 GiB | none | `<\|im_start\|><\|im_end\|>` |
| anykv, exact | 322 tok/s (51 min) | 0.4 tok/s | 14.7 GiB | 49.3 GiB, freed on exit | identical tokens |

Both give the same empty answer. Past about 256K tokens this model needs Qwen's
dual-chunk attention, which mlx-lm does not implement. So the run shows that
anykv is exact and fits in a quarter of the memory at 1M tokens. It does not show
that the model can use that much context.

**GLM-5.3-Flash at up to 1M tokens.** I used a 169 GiB 4-bit quantization of
GLM-5.3-Flash in oMLX's oQ4e format, run on oMLX's own model code. I used merc's long-context task (a
public-domain corpus with one planted sentence, the same question, greedy decoding,
256 new tokens), one process per run. Another job of mine shared the GPU at times,
so speeds vary by a few percent between runs.

| context | stock decode | anykv, 64 GB budget | anykv, 1 GB budget | output |
|---|---|---|---|---|
| 32k | 55.5 tok/s | 55.0 tok/s | 53.9 tok/s | all three identical, needle found |
| 128k | 51.6 tok/s | 51.4 tok/s | 37.6 tok/s | all three identical, needle found |
| 400k | 42.7 tok/s | 43.3 tok/s | 29 to 32 tok/s | all three identical, needle found |
| 1M | 31.9 tok/s | 32.6 tok/s | 22.1 tok/s | see below |

With the 1 GB budget, 1.1% of each step's picks missed the block cache at 128k and
2.5% at 400k, because decoding starts with the blocks the prompt itself picked most.
Before I added that warm start the miss rate was 4.8% at both lengths. At 128k one
run before it decoded at 31.6 tok/s and one after at 37.6, single runs on a shared
GPU. At 400k a back-to-back comparison showed no clear speed change. The 400k range
is three runs. At 1M the warm start cut
misses from 11.9% to 3.8% without changing the decode speed. This model keeps only about 11 KiB of K/V per token, so its K/V is
small next to its weights: at 1M tokens the 1 GB budget saved 10.6 GiB of peak
memory (177.9 vs 188.6 GiB). Reading a long prompt costs more under a small budget,
because the model's own prompt code reads every earlier token's K/V for each chunk
(1,026 s vs 791 s at 1M, while two downloads were writing to the same SSD).

At 1M tokens the three runs gave different answers, and none found the planted
sentence. Stock is not repeatable there either: two stock runs through mlx-lm's
generation loop gave different first tokens (522 and 532), and two anykv runs gave
2 and 785. Running two stock copies side by side in one process, their logits agreed
on every full 8192-token prompt chunk and then differed on the last, shorter chunk
(7,823 tokens), by up to 5.6. Run step by step, which is repeatable, anykv with the 64 GB
budget matched stock bit for bit at 1M: every logit of all 127 prompt chunks and
30 decode steps, and every token the indexer picked. With the 1 GB budget, where
almost every K/V row lives on the SSD, I compared anykv with stock in the same
process. Every prompt chunk before the last gave identical logits and every K/V row
anykv wrote for those chunks was identical. On the last chunk anykv differed from
stock, as the second stock copy did. Across separate step-by-step runs stock's own
first-step logits moved by up to 8.2, and its first token was 522 in one run and 2
in another. Both 1 GB anykv runs gave the same tokens (2, 26779, 29, 10056, 18291,
16, 13, 17854), which match that second stock run for the first seven tokens. At
this length I can show anykv matches stock up to the last prompt chunk, and that
past it stock does not agree with itself.

**A second GLM-5.3-Flash quantization.** I repeated the 32k, 128k and 400k runs on
Jundot/GLM-5.3-Flash-oQ4e-mtp, a public 169.6 GiB oQ4e quantization, one process per
run. Stock, the 64 GB budget and the 1 GB budget decoded at 53.9, 53.2 and 52.1 tok/s
at 32k, at 50.3, 48.7 and 36.1 tok/s at 128k, and at 41.3, 42.2 and 28.9 tok/s at 400k.
At 32k and 128k all three runs gave the same 257 tokens. All nine runs found the
planted sentence, but at 400k the three runs began their answers with different
tokens. Stock does the same there: three stock processes gave three different
first-token distributions, while two stock copies in one process agreed bit for bit.
Run step by step in one process at 409,448 tokens with the 1 GB budget, anykv matched
stock exactly on every prompt chunk, every K/V row it wrote to the SSD, every row it
read back and the first decode step. I also ran `anykv run` with a 1 GB budget on a
240,792-token book with one planted sentence (2.53 GiB written to the SSD, prompt at
1,489 tok/s, decode at 35.2 tok/s) and a two-turn `anykv chat` whose second turn read
only 18 new tokens. On that prompt, run step by step in one process, stock, a second
stock copy and anykv with the 1 GB budget gave identical logits for every chunk and the
same 64 decoded tokens, with 11,302 of 360,976 picked blocks read back from the SSD.
The model itself is not a reliable reader at this length. In the chat it quoted the
planted sentence and then decided it was not in the document.

**GLM-4.7-Flash at 196k tokens** (mlx-community/GLM-4.7-Flash-4bit, close to its
202,752-token limit, `anykv bench`). It compresses its K/V but does not pick, so
anykv serves it in full-K/V mode.

| | prefill | decode | peak GPU memory | K/V on SSD | output |
|---|---|---|---|---|---|
| stock mlx-lm | 260 tok/s | 26.9 tok/s | 90.2 GiB | none | |
| anykv, default budget | 265 tok/s | 27.0 tok/s | 91.3 GiB | none | 64/64 tokens identical |
| anykv, 2 GB budget | 243 tok/s | 1.4 tok/s | 82.7 GiB | 8.2 GiB | identical (32 tokens) |

Its whole K/V is about 10 GB at that length, so the default budget keeps it in RAM
and anykv runs at stock speed. The peak comes from the model's own prompt code,
which expands per-head keys over the whole history, and anykv cannot lower it. With
the K/V forced onto the SSD, every step rereads the whole history, which is why
decoding drops to 1.4 tok/s. Models that pick their own keys avoid exactly that.

**Speed against stock, measured 2026-12-14 on this Mac** (M5 Ultra, `anykv bench`,
greedy, 128 to 200 new tokens, nothing else on the GPU).

| model, context | where the K/V is | stock decode | anykv decode | stock prefill | anykv prefill |
|---|---|---|---|---|---|
| Qwen3-1.7B-4bit, 8k | in the RAM budget (default) | 313 tok/s | 313 tok/s | 22,600 tok/s | 22,600 tok/s |
| Qwen3-1.7B-4bit, 32k | in the RAM budget (default) | 172 tok/s | 172 tok/s | 13,000 tok/s | 13,000 tok/s |
| Qwen3-1.7B-4bit, 32k | forced onto the SSD (2 GB budget, 1.7 GiB spilled), exact | 172 tok/s | 7.5 tok/s | 13,000 tok/s | 8,300 tok/s |
| Qwen3-1.7B-4bit, 32k | forced onto the SSD (2 GB budget), `--sparse 8` | 172 tok/s | 274 to 293 tok/s | 13,000 tok/s | 6,500 tok/s |
| ERNIE-5.5-Flash-Preview, 8k | in the RAM budget (default) | 32.7 tok/s | 32.8 tok/s | 830 tok/s | 840 tok/s |
| ERNIE-5.5-Flash-Preview, 32k | in the RAM budget (default) | 32.8 tok/s | 32.6 tok/s | 720 tok/s | 730 tok/s |

So while the K/V fits the budget (35% of free memory, up to 64 GB, which is about
600k tokens for Qwen3-1.7B and millions for ERNIE), anykv runs at stock speed. Past
it, exact decoding is bound by the SSD, and `--sparse` is the fast option. The two
forced rows show that cost on purpose. The default budget would keep this 32k context
in RAM, as the row above them shows. With 1.7 GiB on the SSD, each new token rereads
all of it, so 7.5 tok/s means about 12.7 GiB read from the SSD every second.

**The trade-off.** Exact decoding has to read every spilled token once per
generated token, so its speed is limited by how fast the SSD can reread the
spilled K/V. That is why the default keeps as much in
RAM as the budget allows. A context that fits never touches the SSD and runs at
stock speed. Past the budget you choose between exact (slow), `--draft` (the same
tokens except at rounding ties, and a little faster) and `--sparse` (approximate, close to stock speed). merc is
fast past RAM because Qwen4's attention picks a few blocks by design. For
ordinary models `--sparse` is the equivalent, and it is an approximation.

## Tested models

I checked each of these against stock mlx-lm greedy output with the K/V forced
onto the SSD.

| model | kind | layers on SSD | result |
|---|---|---|---|
| mlx-community/Llama-3.2-1B-Instruct-4bit | dense GQA | 16/16 | identical, multi-turn reuse identical |
| same, at 122,681 tokens | long context | 16/16 | identical on the gather and `--stream` paths, peak 1.85 vs 5.20 GiB |
| mlx-community/Qwen3-1.7B-4bit, with Qwen3-0.6B draft | dense GQA, speculative | 28/28 | identical at 30k tokens and with `--draft` |
| mlx-community/Qwen2.5-7B-Instruct-1M-4bit | 7B dense, head size 128 | 28/28 | identical at 30k and at 981,732 tokens |
| mlx-community/Qwen2.5-14B-Instruct-1M-4bit | 14B dense, 192 KiB of K/V per token | 48/48 | identical at 593,730 tokens with a 32 GB budget: 80 GiB on the SSD, peak 49 vs 120 GiB, and both answer correctly. At 241k with a 4 GB budget `anykv run` answers correctly from 41 GiB on the SSD. At 990,055 tokens anykv prefills in 2 h 9 min with 152 GiB on the SSD, but the model gives no answer. Its card says accuracy drops past 262,144 tokens without Qwen's own dual-chunk attention, which mlx-lm does not have |
| mlx-community/gemma-3-1b-it-4bit | sliding window + global | 4/26 | identical, `--draft` refused |
| mlx-community/Qwen3.5-0.8B-4bit | hybrid linear + full attention | 6/24 | identical |
| mlx-community/OLMoE-1B-7B-0125-Instruct-4bit | MoE | 16/16 | identical, multi-turn reuse identical |
| mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx | MoE, key width 192, value width 128 | 27/27 | identical |
| mlx-community/gpt-oss-20b-MXFP4-Q4 | MoE, attention sinks, alternating sliding window | 12/24 | identical |
| Mihai-LeanZero/ERNIE-5.5-Flash-Preview-MLX-LeanZero, with `--trust-remote-code` | 155 GB MoE, compressed and sparse attention | 12/86 | identical. Only its 6 sparse-attention layers keep a growing K/V (8.2 KiB per token), so the saving is small |
| mlx-community/Qwen4-35B-A3B-4bit-text (mlx-lm main) | MoE, picks blocks of keys each step | native picking | identical at 128k, 400k and 1M tokens with the K/V mostly on the SSD |
| GLM-5.3-Flash, 169 GiB oQ4e quantization, on oMLX's model code | MoE, indexer picks pools of tokens | native picking, 11 layers | identical at 32k, 128k and 400k with 64 GB and 1 GB budgets. `anykv run` and a two-turn `anykv chat` checked |
| Jundot/GLM-5.3-Flash-oQ4e-mtp, on oMLX's model code | same model, a second public quantization | native picking, 11 layers | identical at 32k and 128k with 64 GB and 1 GB budgets, and at 409,448 tokens with a 1 GB budget run step by step, where stock also disagrees with itself across processes. `anykv run` and a two-turn `anykv chat` checked |
| mlx-community/GLM-4.7-Flash-4bit | MoE, compressed (MLA) attention | full-K/V mode, 47/47 | identical at 32k and 196k |
| mlx-community/GLM-4.6V-Flash-4bit, through mlx-vlm 0.7.12 | vision-language model, text half, multimodal RoPE | 40/40 | identical at 7,698 tokens with 0.28 GiB read back from the SSD, and `anykv run` answers correctly |
| mlx-community/gemma-2-2b-it-4bit | own attention code | none | refused by an earlier version. Full-K/V mode covers it now (it passes the tiny-model sweep), but I have not rerun the real model |

To check another model, run `anykv verify -m <model>`. I use
`.venv/bin/python tests/integration_check.py <model> [--draft <model>]` for the
fuller check, which covers verify, multi-turn reuse, cache bookkeeping and
speculative decoding.

## Runbook

* **Run.** `anykv run|chat|verify|bench` as above. It is an ordinary command,
  not a background service. Nothing runs after it exits and nothing starts at
  boot.
* **Stop.** Ctrl-C, or close the terminal. In chat the first Ctrl-C stops the
  reply and a second one quits.
* **Restart.** Run the command again. Each run starts with a fresh cache.
* **Disk.** Before each reply anykv checks that `--kv-dir` has room for the K/V
  that will spill past the RAM budget plus a 10 GiB reserve, and refuses
  otherwise. For a model that picks its own keys with a budget below `--max-context`,
  that is all of its K/V. Spilled K/V needs the K/V per token (printed at start) times the
  context, for example 112 KiB × 1M tokens ≈ 107 GiB for Qwen3-1.7B. The files
  disappear when anykv exits, so there is nothing to clean up.
* **Memory.** `--kv-ram-gb` caps the K/V cache. Native picking needs room for at
  least one step's picks, and the startup line says when that is more than the
  budget. Model weights and per-layer working memory come on top.
* **Update.** `git pull`, then `./install.sh` again.
* **Uninstall.** `rm ~/.local/bin/anykv`, delete the folder, and
  `rm -rf ~/Library/Caches/anykv /tmp/anykv-install-tests.log`. Downloaded models
  stay in the Hugging Face cache (`hf cache scan` lists them).
* **Tests.** `.venv/bin/python -m pytest -q tests` runs the unit tests in about
  20 s. `.venv/bin/python tests/arch_sweep.py` checks every mlx-lm architecture
  in about 10 minutes on the CPU with no downloads (add `--sparse 2` to run them
  all with sparse decoding). `tests/arch_sweep_vlm.py`, run with mlx-vlm
  installed, does the same for the models only mlx-vlm has. Real-model checks are in
  `tests/integration_check.py`.

### Troubleshooting

| message | meaning and fix |
|---|---|
| `computes attention outside mlx_lm's shared ...` | this model cannot use anykv. Use stock `mlx_lm.generate` |
| `transforms K/V between the cache and attention` | the model failed both the normal mode and full-K/V mode. Use stock mlx-lm |
| `--sparse does not apply to this model` | a full-K/V model (MLA family and similar). It decodes exactly instead |
| `native picking for N attention layers` | not an error. The model picks its own keys and anykv reads only those |
| `... runs on oMLX's model code; continuing with oMLX's Python` | not an error. GLM-5.3-Flash runs on the oMLX app's own code |
| `Some architectures (GLM-5.3-Flash) are only in mlx-vlm` | install mlx-vlm as shown under Install, or install the oMLX app |
| `no standard K/V cache to move to the SSD` | not an error. The model (Mamba, RWKV, DeepSeek V4.1) runs as stock mlx-lm |
| `uses an architecture this mlx-lm version does not support` | mlx-lm 0.32 cannot load that model at all |
| `not enough free space in ...` | point `--kv-dir` at a bigger disk, or shorten the context |
| `--kv-dir ... is not a folder anykv can write to` | point `--kv-dir` at a folder you own, on a disk with room |
| `no such model folder` | a typo in a local model path. A Hugging Face id has the form `owner/name` |
| `needs a cache that can drop rejected guesses` | this model cannot use `--lookup` or `--draft`. The message names the reason. Run without that option |
| `was not found on Hugging Face` | a typo in the model id, or a private or gated repo |
| `no network connection and it is not in the local ... cache` | download the model once while online |
| decoding very slow on long inputs | the context spilled past `--kv-ram-gb`. Raise it, add `--draft`, or use `--sparse 16` |

## Credits

The SSD K/V idea and the token-identical bar come from
[merc](https://github.com/ayaangazali/merc) by Ayaan Gazali (MIT). anykv is my own
implementation for arbitrary mlx-lm models.

It builds on earlier work. K/V offloading to disk follows
[FlexGen](https://arxiv.org/abs/2303.06865) (Sheng et al., 2023). `--sparse` is
the page selection of [Quest](https://arxiv.org/abs/2406.10774) (Tang et al.,
2024), with per-block min and max key bounds and the top N blocks. The chunked
fallback uses the online-softmax merge from
[FlashAttention](https://arxiv.org/abs/2205.14135).

MIT licence.
