"""Speculative decoding (Leviathan, Kalman and Matias, 2023; Chen et al., 2023).

A small draft model guesses the next `gamma` tokens one at a time; the large target model then checks all of them in a
single pass. Guess x, drawn from the draft's distribution q, is kept with probability min(1, p(x) / q(x)), where p is
the target's distribution; at the first rejection a replacement is drawn from the leftover max(0, p - q), renormalised.
The tokens that come out are distributed exactly as if the target had produced them alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class Report:
    tokens: list = field(default_factory=list)
    proposed: int = 0
    accepted: int = 0
    checked: int = 0                                                            # guesses the target ruled on
    target_calls: int = 0
    draft_calls: int = 0

    @property
    def acceptance(self):
        """The share of checked guesses that were kept: the chance that the target keeps a guess, the alpha of
        Leviathan et al. Guesses after the first rejection in a pass are never checked, so they do not count."""
        return self.accepted / max(1, self.checked)


def check(p, q, x, generator=None):
    """Keep the draft's guess x (returns None) or replace it (returns the replacement). Whatever q is, the token that
    results, x or its replacement, is distributed as p."""
    if torch.rand((), generator=generator, dtype=torch.float64) < torch.clamp(p[x] / q[x], max=1.0):
        return None
    left = torch.clamp(p - q, min=0.0)
    return int(torch.multinomial(left / left.sum(), 1, generator=generator))


@torch.no_grad()
def generate(target, draft, prompt, steps, sampler, gamma=4, generator=None, end=None):
    """target and draft are Engines with one free slot 0. Returns a Report whose tokens are the new tokens."""
    tokens, report = list(prompt), Report()
    target.release(0)
    draft.release(0)
    limit = min(target.capacity, draft.capacity)
    while len(report.tokens) < steps and len(tokens) < limit:
        base = len(tokens)
        g = min(gamma, steps - len(report.tokens), limit - base)
        guesses, q = [], []
        for _ in range(g):                                                     # the draft reads what it has not read yet
            logits = draft.forward([(tokens + guesses)[int(draft.length[0]):]])[0, -1]
            report.draft_calls += 1
            q.append(sampler.distribution(logits, tokens + guesses))
            guesses.append(int(torch.multinomial(q[-1], 1, generator=generator)))
        fed = int(target.length[0])
        logits = target.forward([(tokens + guesses)[fed:]])[0]                 # one pass scores every guess, and one beyond
        report.target_calls += 1
        logits = logits[base - 1 - fed:]                                        # logits[i] predicts the token at position base + i
        kept, rejected = 0, False
        for i, x in enumerate(guesses):
            new = check(sampler.distribution(logits[i], tokens + guesses[:i]), q[i], x, generator)
            if new is not None:
                rejected = True
                break
            kept += 1
        else:
            if base + g < limit:
                p = sampler.distribution(logits[g], tokens + guesses)
                new = int(torch.multinomial(p, 1, generator=generator))
            else:
                new = None
        report.proposed += g
        report.accepted += kept
        report.checked += kept + rejected
        added = guesses[:kept] + ([] if new is None else [new])
        if end is not None and end in added:
            added = added[:added.index(end) + 1]
        added = added[:steps - len(report.tokens)]
        tokens += added
        report.tokens += added
        target.rewind(0, min(int(target.length[0]), base + kept))              # both forget the rejected guesses
        draft.rewind(0, min(int(draft.length[0]), base + kept))
        if end is not None and added and added[-1] == end:
            break
    return report
