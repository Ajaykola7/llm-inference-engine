# llm-inference-engine

What happens between a trained language model and a served answer: a key-value cache, batched decoding of sequences
of different lengths, continuous batching, prompt-prefix reuse, and speculative decoding with a small draft model.
All written from scratch in PyTorch around a 15.7 million parameter GPT trained in this repository, each with a test
that it never changes the model's answers, and each measured on a laptop CPU.

On the laptop's CPU, the cache makes long generations 4.5 times faster, decoding 64 stories at once gives 13 times
the throughput of one, and continuous batching cuts the wait for a first token from 0.5 to 1.3 s to 0.01 to 0.12 s
at the same loads. Reusing a shared prompt prefix cuts the time to a first token from 11.1 to 4.3 ms. Speculative
decoding gains at most 1.16x here, well under the 1.4x to 1.55x its usual formula predicts: on this CPU, checking a
few drafted tokens costs the large model 1.6 to 1.9 ordinary steps rather than one.

## Results

![Speed with and without the cache, throughput against the number of stories decoded together, time to a first
token with a shared prefix, waits and slow requests under three ways of serving, and speculative decoding against the
large model alone](docs/overview.png)

Every number is from [`benchmark.py`](benchmark.py) on the laptop's CPU, with PyTorch's 5 threads.

**The key-value cache.** One story at a time, greedy:

| New tokens | With the cache | Reading everything again | Faster by |
|---|---|---|---|
| 32 | 358 tokens/s | 168 tokens/s | 2.1x |
| 64 | 335 tokens/s | 153 tokens/s | 2.2x |
| 128 | 374 tokens/s | 120 tokens/s | 3.1x |
| 248 | 393 tokens/s | 87 tokens/s | 4.5x |

With the cache the speed stays about the same however long the story gets; without it, each token costs more than
the one before.

**Batching.** 64 tokens for each of n stories decoded together: 434 tokens/s for one story (2.3 ms a step), 936 for
4, 2,698 for 16 and 5,811 for 64 (11.0 ms a step). A step for 64 stories takes 4.8 times as long as a step for one
and makes 64 tokens instead of one.

**Serving.** 150 requests for stories of up to 200 tokens arrive at random times, at a share of what 16 slots can
serve (15.5 requests a second; stories average 164 tokens). Times in seconds:

| Load | Serving | Wait for the first token | Time to finish | Slowest 5% to finish |
|---|---|---|---|---|
| 50% | One at a time | 21.9 | 22.3 | 41.6 |
| 50% | Static batches of up to 16 | 0.54 | 1.45 | 2.07 |
| 50% | Continuous batching, 16 slots | **0.01** | **1.01** | **1.41** |
| 80% | One at a time | 26.2 | 26.6 | 49.1 |
| 80% | Static batches of up to 16 | 0.70 | 1.67 | 2.47 |
| 80% | Continuous batching, 16 slots | **0.02** | **1.13** | **1.50** |
| 95% | One at a time | 28.2 | 28.6 | 53.0 |
| 95% | Static batches of up to 16 | 1.30 | 2.27 | 3.18 |
| 95% | Continuous batching, 16 slots | **0.12** | **1.15** | **1.47** |

One at a time cannot keep up even at half the load, so its queue grows for the whole run. Static batches make new
requests wait for the whole batch in front of them; continuous batching starts a request as soon as any slot frees.

**A shared prefix.** 32 requests share their first 96 tokens and differ by 8: reading the whole prompt each time
takes 11.1 ms to the first token (median), copying the saved prefix into the slot first takes 4.3 ms.

**Speculative decoding.** Speed against the large model alone, by the number of tokens drafted before each check:

| Drafted | Greedy | Temperature 0.8, top 40 | Temperature 1 | Temperature 0.8, smaller draft |
|---|---|---|---|---|
| 1 | 1.00x | 0.95x | 0.97x | 0.99x |
| 2 | 1.08x | 1.04x | 1.04x | 1.10x |
| 3 | 1.14x | 1.07x | 1.08x | **1.16x** |
| 4 | **1.15x** | 1.06x | 1.08x | **1.16x** |
| 6 | 1.08x | 0.97x | 0.97x | 1.06x |
| 8 | 0.98x | 0.89x | 0.87x | 0.96x |

- The large model keeps a drafted token 76% of the time when greedy, 74% to 75% at temperature 0.8, 71% to 72% at
  temperature 1, and 69% to 70% from the smaller draft model of 0.92 million parameters. A draft step costs 0.29 to
  0.31 of a large-model step, 0.21 for the smaller draft.
- The usual formula (Leviathan et al.) predicts 1.4x to 1.55x at the best draft length. It assumes that checking a
  few tokens costs the large model one ordinary step. Here it costs 1.6 to 1.9: a pass over 2 to 9 tokens takes 3.9
  to 4.5 ms against 2.4 ms for one. The method pays off when, as for large models whose time goes into reading their
  weights, a pass over a few tokens costs about the same as a pass over one; this model is too small for that.
- The text keeps the large model's distribution: its mean log-likelihood of its own greedy text is -0.529 with and
  without drafting, and at temperature 0.8 it is -1.024 alone and -0.98 to -1.03 with drafting, against -1.632 for
  the draft model's own text.

**Found along the way: the weight layout.** A pass of the large model over 2 to 9 tokens first took 5.5 to 6.2 ms,
more than twice a one-token pass. The cause was the layout of the weights: on this CPU, a matrix product with a
weight stored as `nn.Linear` stores it, (out, in), is quick for one row and slows down sharply from two rows on,
while the same product with the weight stored (in, out) does not. The engine now keeps a second copy of each weight
matrix laid out the other way round, 63 MB for the large model, and uses it whenever a pass has more than one row.
Passes over 2 to 9 tokens then take 3.9 to 4.5 ms, one-token passes keep using the stored weights, and the outputs
are the same, which a test checks. Without the copies, a check of drafted tokens would cost 2.3 to 2.6 ordinary steps
instead of 1.6 to 1.9, and speculative decoding would gain nothing. `python3 benchmark.py layout` measures both.

Training the three models took 52, 9 and 6 minutes on the laptop's GPU, and `benchmark.py all` takes 11 minutes on
its CPU.

## How it works

1. **Key-value cache** ([`engine/core.py`](engine/core.py)). Without a cache, producing token number t means running
   the model over all t tokens before it. The engine keeps every layer's attention keys and values for tokens
   already read, so a new token is one pass over one position.
2. **Slots.** The cache has a fixed number of slots, one sequence per slot, each with its own length. Sequences of
   different lengths are decoded together, a finished one can be replaced without disturbing the others, and a slot
   can be rewound, saved and restored.
3. **Serving** ([`engine/server.py`](engine/server.py)). *Static batching* fills a batch and runs it until every
   sequence in it has finished, so short requests wait for long ones and new arrivals wait for all of them.
   *Continuous batching*, as in Orca and vLLM, gives a finished sequence's slot to the next waiting request at once.
   Requests arrive at random times on a clock that adds up the measured time of each engine call, so one machine can
   play both the clients and the server and a run can be repeated.
4. **Prefix reuse.** When many requests begin with the same text, the cache for that text is computed once, saved,
   and copied into a slot for each request.
5. **Speculative decoding** ([`engine/speculative.py`](engine/speculative.py); Leviathan et al., 2023). A draft model
   of 1.3 million parameters guesses the next few tokens one at a time, and the large model checks all of them in
   one pass. A guess is kept with probability min(1, p / q), where p and q are the large and the draft model's
   probabilities for it; at the first rejection a replacement is drawn from what the draft under-weighted. The
   tokens that come out are distributed exactly as if the large model had produced them alone, and a test checks
   that on a small case by counting.
6. **Sampling** ([`engine/sampling.py`](engine/sampling.py)): temperature, top-k, top-p and a repetition penalty.
7. **Weight layout** ([`engine/core.py`](engine/core.py)): a second copy of every weight matrix, stored the other way
   round, for passes over more than one row (see the results above).

## Limits

- **A small model on a laptop CPU**, in plain PyTorch. The ratios between methods are the point; the tokens per
  second are not comparable with a tuned engine.
- **One thread of control**: the server is a loop, not a networked service, and time is added up from measured
  calls, not lived through.
- **The cache is a fixed block** of memory per slot, sized for the longest sequence. There is no paging as in vLLM.
- **Speed measurements were taken once**, on one machine.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train.py --model target              # then --model draft, and --model draft-small
python3 benchmark.py all                     # or one of: layout, cache, batch, serving, speculative, prefix
python3 scripts/plot.py
```

## Tests

20 tests. The cache: any way of feeding the tokens in pieces gives the full model's outputs; the weight copies
stored the other way round changing no output, and being made again after a weight changes; rows of different
lengths; rewinding; sharing a prefix, and a saved prefix surviving the reuse of its slot; a full cache being an
error; generation the same with and without the cache. Sampling: the filters, the repetition penalty, and draws
following the distribution. Speculative decoding: one checked guess distributed as the large model's; greedy output
identical to the large model's own, counting only the guesses that were checked; sampled output distributed as the
large model's; stopping at the end token and at the limit. Serving: batching never changing an answer; the clock;
arrivals and idle time; the end token and a full cache. And the tokenizer and the model's causal mask.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. Speculative decoding is from
Leviathan, Kalman and Matias (2023) and Chen et al. (2023); continuous batching from Yu et al. (Orca, 2022).
