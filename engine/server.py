"""Serving many requests with one engine.

Static batching collects a batch, runs it until every sequence has finished, and only then takes the next batch, so
short requests wait for long ones and new arrivals wait for all of them. Continuous batching (as in Orca and vLLM) gives
a finished sequence's slot to the next waiting request at once.

Time here is the measured time of each engine call, added up on a clock of its own. Requests arrive on that clock,
which makes a run repeatable and lets one machine play both the clients and the server.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


@dataclass
class Request:
    prompt: list
    max_new: int
    arrival: float = 0.0
    output: list = field(default_factory=list)
    first_token: float | None = None        # clock times
    finished: float | None = None


class Server:
    def __init__(self, engine, sampler, end=None, generator=None, timer=time.perf_counter):
        self.engine, self.sampler, self.end, self.generator, self.timer = engine, sampler, end, generator, timer
        self.now = 0.0
        self.calls = []                      # (rows, tokens per row, seconds) of every engine call

    def _run(self, tokens, slots, counts=None):
        begin = self.timer()
        logits = self.engine.forward(tokens, slots, counts)
        seconds = self.timer() - begin
        self.now += seconds
        self.calls.append((len(slots), len(tokens[0]), seconds))
        return logits

    def _admit(self, requests, slots):
        """Read the prompts of newly admitted requests (padded to one length) and choose each one's first token."""
        longest = max(len(r.prompt) for r in requests)
        padded = torch.tensor([r.prompt + [0] * (longest - len(r.prompt)) for r in requests])
        counts = torch.tensor([len(r.prompt) for r in requests])
        logits = self._run(padded, slots, counts)
        return [self._choose(logits[i, counts[i] - 1], r) for i, r in enumerate(requests)]

    def _choose(self, logits, request):
        token = int(self.sampler(logits, self.generator, request.prompt + request.output))
        request.output.append(token)
        if request.first_token is None:
            request.first_token = self.now
        return token

    def _done(self, request):
        full = len(request.prompt) + len(request.output) >= self.engine.capacity
        return len(request.output) >= request.max_new or request.output[-1] == self.end or full

    def serve(self, requests, policy="continuous", batch=None):
        """Run every request to its end. policy: "continuous" or "static"; batch: slots used (default all)."""
        size = batch or len(self.engine.length)
        waiting = sorted(requests, key=lambda r: r.arrival)
        active = {}                                                             # slot -> request
        free = list(range(size))
        while waiting or active:
            if not active and waiting[0].arrival > self.now:
                self.now = waiting[0].arrival                                   # idle until the next request arrives
            may_admit = policy == "continuous" or not active
            arrived = [r for r in waiting if r.arrival <= self.now][:len(free)] if may_admit else []
            if arrived:
                waiting = [r for r in waiting if all(r is not a for a in arrived)]
                slots = [free.pop(0) for _ in arrived]
                for slot in slots:
                    self.engine.release(slot)
                self._admit(arrived, slots)
                active.update(zip(slots, arrived))
            else:
                slots = sorted(active)
                logits = self._run(torch.tensor([[active[s].output[-1]] for s in slots]), slots)
                for i, s in enumerate(slots):
                    self._choose(logits[i, 0], active[s])
            for slot in [s for s, r in active.items() if self._done(r)]:
                active.pop(slot).finished = self.now
                free.append(slot)
        return requests
