"""The figure in the README, from the files benchmark.py writes in results/.

    python3 scripts/plot.py        (after benchmark.py all)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEDULERS = {"One at a time": "#5f6368", "Static batches of up to 16": "#f29900", "Continuous batching, 16 slots": "#1a73e8"}
SAMPLERS = {"Greedy": "#188038", "Temperature 0.8, top 40": "#1a73e8", "Temperature 1": "#d93025"}


def round_ticks(axis, ys):
    """Label a log y axis with round numbers (1, 2, 3 and 5 times a power of ten) in the range of the values."""
    low, high = min(ys), max(ys)
    marks = [m * 10.0 ** e for e in range(-2, 5) for m in (1, 2, 3, 5) if 0.8 * low <= m * 10.0 ** e <= 1.25 * high]
    axis.set_yticks(marks)
    axis.set_yticklabels([f"{m:,.0f}" if m >= 1 else f"{m:g}" for m in marks])
    axis.yaxis.set_minor_formatter(NullFormatter())


def plain_ticks(axis, xs, ys):
    """Log axes labelled with ordinary numbers: the x values given, and round numbers on y."""
    axis.set_xticks(xs)
    axis.set_xticklabels([str(x) for x in xs])
    axis.xaxis.set_minor_formatter(NullFormatter())
    round_ticks(axis, ys)


def speedups(block):
    """(draft lengths, measured speed-up, predicted speed-up) for one sampler's rows."""
    alone = block["rows"]["target alone"]["tokens_per_second"]
    rows = [(int(name.split()[1]), row) for name, row in block["rows"].items() if name.startswith("gamma")]
    return [g for g, _ in rows], [r["tokens_per_second"] / alone for _, r in rows], [r["predicted_speedup"] for _, r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    read = lambda name: json.loads((arguments.results / f"{name}.json").read_text())   # noqa: E731
    cache, batch, serving, speculative, shared = read("cache"), read("batch"), read("serving"), read("speculative"), read("prefix")
    figure, ((kv, sizes, reuse), (wait, late, drafts)) = plt.subplots(2, 3, figsize=(16.5, 9.4), constrained_layout=True)
    lengths = [k for k in cache if k != "threads"]
    for name, colour in (("cached", "#1a73e8"), ("uncached", "#5f6368")):
        kv.plot([int(k) for k in lengths], [cache[k][name] for k in lengths], "o-", color=colour, lw=2, label="with the key-value cache" if name == "cached" else "reading everything again each step")
    kv.set_xscale("log", base=2)
    kv.set_yscale("log")
    plain_ticks(kv, [int(k) for k in lengths], [cache[k][n] for k in lengths for n in ("cached", "uncached")])
    kv.set_xlabel("new tokens generated")
    kv.set_ylabel("tokens per second")
    kv.set_title("Key-value cache")
    kv.legend(frameon=False, fontsize=9)
    counts = [k for k in batch if k != "threads"]
    sizes.plot([int(k) for k in counts], [batch[k]["tokens_per_second"] for k in counts], "o-", color="#1a73e8", lw=2)
    sizes.set_xscale("log", base=2)
    sizes.set_yscale("log")
    plain_ticks(sizes, [int(k) for k in counts], [batch[k]["tokens_per_second"] for k in counts])
    sizes.set_xlabel("stories generated at once")
    sizes.set_ylabel("tokens per second, all stories together")
    sizes.set_title("Batching")
    ways = [k for k in shared if k != "threads"]
    reuse.bar(range(len(ways)), [shared[k]["milliseconds_to_first_token"] for k in ways], color=["#5f6368", "#1a73e8"][:len(ways)], width=0.6)
    for i, k in enumerate(ways):
        reuse.text(i, shared[k]["milliseconds_to_first_token"], f"{shared[k]['milliseconds_to_first_token']:.1f} ms", ha="center", va="bottom")
    reuse.set_xticks(range(len(ways)))
    reuse.set_xticklabels([k.lower() for k in ways])
    reuse.set_ylabel("milliseconds to the first token (median)")
    reuse.set_title("Requests that share their first 96 tokens")
    loads = sorted(serving["loads"], key=float)
    for axis, key, label, title in ((wait, "mean_first_token", "mean wait for the first token (s)", "Serving: wait before the first token"),
                                    (late, "p95_latency", "time to finish a story, slowest 5% (s)", "Serving: slow requests")):
        for name, colour in SCHEDULERS.items():
            axis.plot([100 * float(k) for k in loads], [serving["loads"][k][name][key] for k in loads], "o-", color=colour, lw=2, label=name)
        axis.set_yscale("log")
        if axis is late:
            round_ticks(late, [serving["loads"][k][name][key] for k in loads for name in SCHEDULERS])
        axis.set_xlabel("requests arriving, % of what 16 slots can serve")
        axis.set_ylabel(label)
        axis.set_title(title)
    wait.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    for name, colour in SAMPLERS.items():
        if name in speculative["draft"]:
            gammas, measured, predicted = speedups(speculative["draft"][name])
            drafts.plot(gammas, measured, "o-", color=colour, lw=2, label=name)
            drafts.plot(gammas, predicted, ":", color=colour, lw=1.3)
    for name, block in speculative.get("draft-small", {}).items():
        gammas, measured, _ = speedups(block)
        drafts.plot(gammas, measured, "s--", color=SAMPLERS[name], lw=1.5, mfc="white", label=f"{name}, smaller draft")
    drafts.axhline(1, color="#5f6368", lw=0.8)
    drafts.set_xlabel("tokens drafted before the large model checks them")
    drafts.set_ylabel("speed against the large model alone (dotted: predicted)")
    drafts.set_title("Speculative decoding")
    low, high = drafts.get_ylim()
    drafts.set_ylim(low, high + 0.17)                                               # room for the legend above the lines
    drafts.legend(frameon=False, fontsize=8.5, loc="upper right")
    for axis in (kv, sizes, reuse, wait, late, drafts):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=110, metadata={"Software": None})


if __name__ == "__main__":
    main()
