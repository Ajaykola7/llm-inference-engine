"""From logits to a probability distribution over the next token, and a draw from it."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Sampler:
    temperature: float = 1.0        # 0: always the most likely token
    top_k: int = 0                  # keep only the k most likely tokens (0: all)
    top_p: float = 1.0              # keep the smallest set of most likely tokens whose probability reaches p
    repetition_penalty: float = 1.0  # > 1 makes tokens already present less likely (Keskar et al., 2019)

    def distribution(self, logits, history=None):
        """Probabilities (..., vocab) after every filter. history: tokens already in the sequence, for the penalty."""
        logits = logits.double().clone()
        if self.repetition_penalty != 1.0 and history is not None and len(history):
            seen = torch.as_tensor(sorted(set(int(t) for t in history)))
            old = logits[..., seen]
            logits[..., seen] = torch.where(old > 0, old / self.repetition_penalty, old * self.repetition_penalty)
        if self.temperature == 0:
            return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).double()
        logits = logits / self.temperature
        if self.top_k and self.top_k < logits.shape[-1]:
            logits[logits < logits.topk(self.top_k, -1).values[..., -1:]] = -float("inf")
        probs = logits.softmax(-1)
        if self.top_p < 1.0:
            ordered, index = probs.sort(-1, descending=True)
            before = ordered.cumsum(-1) - ordered                         # probability of everything more likely
            ordered[before >= self.top_p] = 0.0
            probs = torch.zeros_like(probs).scatter(-1, index, ordered)
            probs = probs / probs.sum(-1, keepdim=True)
        return probs

    def __call__(self, logits, generator=None, history=None):
        return torch.multinomial(self.distribution(logits, history), 1, generator=generator)[..., 0]
