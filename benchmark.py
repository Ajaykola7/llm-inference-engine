"""Every number in the README, measured on the CPU.

    python3 benchmark.py layout         one pass over a few tokens, with and without the weights stored the other way round
    python3 benchmark.py cache          tokens per second with and without the key-value cache
    python3 benchmark.py batch          throughput against the number of sequences decoded together
    python3 benchmark.py serving        static against continuous batching under load
    python3 benchmark.py speculative    speculative decoding with the draft model
    python3 benchmark.py prefix         time to first token with a shared prompt prefix
    python3 benchmark.py all
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from engine import data, speculative
from engine.core import Engine, generate
from engine.model import load
from engine.sampling import Sampler
from engine.server import Request, Server

ROOT = pathlib.Path(__file__).resolve().parent
GREEDY = Sampler(temperature=0)
USUAL = Sampler(temperature=0.8, top_k=40)


def prompts(valid, end, count, length=16):
    """The first `length` tokens of validation stories."""
    starts = np.flatnonzero(valid[:2_000_000] == end) + 1
    out = [valid[s:s + length].astype(int).tolist() for s in starts if end not in valid[s:s + length]]
    return out[:count]


def layout(target, draft, valid, end, prompt=32, repeats=60):
    """Milliseconds for one pass over k new tokens of one sequence, after a prompt of 32, with the weights only as
    nn.Linear stores them and with the engine's copies stored the other way round (engine.core.multiply)."""
    story = prompts(valid, end, 1, prompt)[0]
    out = {}
    for label, model in (("target", target), ("draft", draft)):
        out[label] = {}
        for name, flip in (("as stored", False), ("other way round for several rows", True)):
            engine, row = Engine(model, flip=flip), {}
            engine.forward([story])
            for k in (1, 2, 3, 5, 9):
                new = [story[:k]]
                for _ in range(5):
                    engine.forward(new)
                    engine.rewind(0, prompt)
                begin = time.perf_counter()
                for _ in range(repeats):
                    engine.forward(new)
                    engine.rewind(0, prompt)
                row[str(k)] = 1e3 * (time.perf_counter() - begin) / repeats
            out[label][name] = row
            print(f"{label}, weights {name}: " + ", ".join(f"{k} tokens {v:.2f} ms" for k, v in row.items()), flush=True)
    return out


def cache(target, draft, valid, end):
    out = {}
    prompt = prompts(valid, end, 1, 8)[0]
    for steps in (32, 64, 128, 248):
        row = {}
        for name, cached in (("cached", True), ("uncached", False)):
            begin = time.perf_counter()
            produced = generate(target, prompt, steps, lambda z: z.argmax(), cache=cached)
            row[name] = len(produced) / (time.perf_counter() - begin)
        out[str(steps)] = row
        print(f"{steps} new tokens: {row['cached']:.0f} tokens/s with the cache, {row['uncached']:.0f} without ({row['cached'] / row['uncached']:.1f}x)", flush=True)
    return out


def batch(target, draft, valid, end, steps=64):
    out = {}
    for size in (1, 2, 4, 8, 16, 32, 64):
        start = torch.tensor(prompts(valid, end, size))
        engine = Engine(target, size)
        begin = time.perf_counter()
        token = engine.forward(start)[:, -1].argmax(-1, keepdim=True)
        for _ in range(steps - 1):
            token = engine.forward(token)[:, -1].argmax(-1, keepdim=True)
        seconds = time.perf_counter() - begin
        out[str(size)] = {"tokens_per_second": size * steps / seconds, "milliseconds_per_step": 1e3 * seconds / steps}
        print(f"batch {size}: {out[str(size)]['tokens_per_second']:.0f} tokens/s, {out[str(size)]['milliseconds_per_step']:.1f} ms per step", flush=True)
    return out


def serving(target, draft, valid, end, count=150, slots=16):
    """Requests arrive at random (Poisson) at a share of what 16 slots can serve; stories end when the model ends them."""
    starts = prompts(valid, end, count)
    rng = np.random.default_rng(0)

    def run(policy, size, arrivals):
        torch.manual_seed(0)
        jobs = [Request(list(p), 200, a) for p, a in zip(starts, arrivals)]
        server = Server(Engine(target, size), USUAL, end=end, generator=torch.Generator().manual_seed(0))
        server.serve(jobs, policy)
        latency = np.array([r.finished - r.arrival for r in jobs])
        first = np.array([r.first_token - r.arrival for r in jobs])
        tokens = sum(len(r.output) for r in jobs)
        return {"mean_latency": float(latency.mean()), "p95_latency": float(np.percentile(latency, 95)), "mean_first_token": float(first.mean()),
                "p95_first_token": float(np.percentile(first, 95)), "tokens_per_second": tokens / (server.now - arrivals[0]), "mean_length": tokens / count,
                "seconds": server.now}

    everything = run("continuous", slots, np.zeros(count))                       # all at once: the most 16 slots can do
    capacity = everything["tokens_per_second"] / everything["mean_length"]
    out = {"capacity_requests_per_second": capacity, "mean_length": everything["mean_length"], "loads": {}}
    print(f"capacity with {slots} slots: {capacity:.2f} requests/s, {everything['tokens_per_second']:.0f} tokens/s, mean length {everything['mean_length']:.0f}", flush=True)
    for load in (0.5, 0.8, 0.95):
        arrivals = np.cumsum(rng.exponential(1 / (load * capacity), count))
        rows = {name: run(policy, size, arrivals) for name, policy, size in (("One at a time", "continuous", 1), ("Static batches of up to 16", "static", slots),
                                                                             ("Continuous batching, 16 slots", "continuous", slots))}
        out["loads"][str(load)] = rows
        for name, r in rows.items():
            print(f"load {load:.0%}, {name}: latency {r['mean_latency']:.2f} s (95th {r['p95_latency']:.2f}), first token {r['mean_first_token']:.2f} s", flush=True)
    return out


SAMPLERS = (("Greedy", GREEDY), ("Temperature 0.8, top 40", USUAL), ("Temperature 1", Sampler()))


def speculative_decoding(target, draft, valid, end, count=30, steps=120, samplers=SAMPLERS):
    starts = prompts(valid, end, count)
    out = {}

    def likelihood(prompt, produced):
        """Mean log-probability the target gives to the produced tokens."""
        with torch.no_grad():
            logp = target(torch.tensor([prompt + produced]))[0][0].log_softmax(-1)
        return float(np.mean([logp[len(prompt) - 1 + i, t].item() for i, t in enumerate(produced)]))

    for name, sampler in samplers:
        g = torch.Generator().manual_seed(0)
        rows = {}
        for label, model in (("target alone", target), ("draft alone", draft)):
            begin, tokens, score = time.perf_counter(), 0, []
            for p in starts:
                produced = generate(model, p, steps, lambda z: sampler(z, g))
                tokens += len(produced)
                score.append(likelihood(p, produced))
            rows[label] = {"tokens_per_second": tokens / (time.perf_counter() - begin), "target_log_likelihood": float(np.mean(score))}
        cost = rows["target alone"]["tokens_per_second"] / rows["draft alone"]["tokens_per_second"]       # draft step / target step
        for gamma in (1, 2, 3, 4, 6, 8):
            t, d = Engine(target), Engine(draft)
            begin, tokens, accepted, checked, calls, score = time.perf_counter(), 0, 0, 0, 0, []
            for p in starts:
                report = speculative.generate(t, d, p, steps, sampler, gamma, g)
                tokens, accepted, checked, calls = tokens + len(report.tokens), accepted + report.accepted, checked + report.checked, calls + report.target_calls
                score.append(likelihood(p, report.tokens))
            alpha = accepted / checked                                                  # the chance that a guess is kept
            rows[f"gamma {gamma}"] = {"tokens_per_second": tokens / (time.perf_counter() - begin), "acceptance": alpha, "tokens_per_target_call": tokens / calls,
                                      "target_log_likelihood": float(np.mean(score)),
                                      "predicted_speedup": (1 - alpha ** (gamma + 1)) / ((1 - alpha) * (gamma * cost + 1)) if alpha < 1 else (gamma + 1) / (gamma * cost + 1)}
        base = rows["target alone"]["tokens_per_second"]
        out[name] = {"cost_ratio": cost, "rows": rows}
        print(f"-- {name}: target {base:.0f} tokens/s, draft {rows['draft alone']['tokens_per_second']:.0f} (a draft step costs {cost:.2f} of a target step); "
              f"target's log-likelihood of its own text {rows['target alone']['target_log_likelihood']:.3f}, of the draft's {rows['draft alone']['target_log_likelihood']:.3f}")
        for gamma in (1, 2, 3, 4, 6, 8):
            r = rows[f"gamma {gamma}"]
            print(f"   gamma {gamma}: {r['tokens_per_second'] / base:.2f}x (predicted {r['predicted_speedup']:.2f}x), acceptance {r['acceptance']:.2f}, "
                  f"{r['tokens_per_target_call']:.2f} tokens per target call, log-likelihood {r['target_log_likelihood']:.3f}", flush=True)
    return out


def prefix(target, draft, valid, end, count=32, shared=96):
    """Many requests begin with the same 96 tokens and then differ by 8."""
    story = prompts(valid, end, 1, shared)[0]
    tails = [p[:8] for p in prompts(valid, end, count + 1)[1:]]
    out = {}
    for name in ("Read the whole prompt every time", "Reuse the shared prefix"):
        engine = Engine(target, 2)
        engine.forward([story], slots=[0])
        saved = engine.snapshot(0)
        times = []
        for tail in tails:
            begin = time.perf_counter()
            if name.startswith("Reuse"):
                engine.restore(1, saved)
                logits = engine.forward([tail], slots=[1])
            else:
                engine.release(1)
                logits = engine.forward([story + tail], slots=[1])
            logits[0, -1].argmax().item()
            times.append(time.perf_counter() - begin)
        out[name] = {"milliseconds_to_first_token": 1e3 * float(np.median(times))}
        print(f"{name}: {out[name]['milliseconds_to_first_token']:.1f} ms to the first token", flush=True)
    return out


def main():
    jobs = {"layout": layout, "cache": cache, "batch": batch, "serving": serving, "speculative": speculative_decoding, "prefix": prefix}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=[*jobs, "all"])
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    arguments = parser.parse_args()
    tokenizer, folder = data.prepare(arguments.data)
    valid = data.tokens(folder, "valid")
    target, draft = load(ROOT / "weights/target.pt")[0], load(ROOT / "weights/draft.pt")[0]
    (ROOT / "results").mkdir(exist_ok=True)
    for name in (jobs if arguments.what == "all" else [arguments.what]):
        result = jobs[name](target, draft, valid, tokenizer.end)
        if name == "speculative":                                                    # a second, smaller draft at the usual settings
            result = {"draft": result}
            if (ROOT / "weights/draft-small.pt").exists():
                print("== with the smaller draft model")
                result["draft-small"] = speculative_decoding(target, load(ROOT / "weights/draft-small.pt")[0], valid, tokenizer.end, samplers=SAMPLERS[1:2])
        (ROOT / f"results/{name}.json").write_text(json.dumps({"threads": torch.get_num_threads(), **result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
