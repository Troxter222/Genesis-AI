"""CPU decoding for short, reproducible text continuations."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0
    top_k: int = 0
    top_p: float = 1
    repetition_penalty: float = 1
    seed: int = 42

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative.")
        if self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Use top-k >= 0 and 0 < top-p <= 1.")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1:
            raise ValueError("Repetition penalty must be finite and at least 1.")

    def choose(self, logits, generated, rng):
        scores = logits.clone()
        # The tokenizer reserves 0 and 1 for padding and document start.
        scores[:2] = -torch.inf
        if generated and self.repetition_penalty > 1:
            recent = list(set(generated[-64:]))
            values = scores[recent]
            scores[recent] = torch.where(
                values < 0,
                values * self.repetition_penalty,
                values / self.repetition_penalty,
            )
        if self.temperature == 0:
            return scores.argmax().item()
        k = min(self.top_k or scores.numel(), scores.numel())
        values, indices = scores.topk(k)
        probs = ((values - values[0]) / self.temperature).softmax(-1)
        if self.top_p < 1:
            # Include the first token that reaches the requested probability mass.
            probs[probs.cumsum(0) - probs >= self.top_p] = 0
        return indices[torch.multinomial(probs, 1, generator=rng)].item()


@torch.inference_mode()
def continuation(model, tokenizer, prompt, max_tokens, sampling):
    if max_tokens < 0:
        raise ValueError("max_tokens must be nonnegative.")
    context = tokenizer.encode(prompt, bos=True)[-model.context :]
    generated = []
    rng = torch.Generator().manual_seed(sampling.seed)
    for _ in range(max_tokens):
        logits = model(torch.tensor([context]))[0, -1]
        token = sampling.choose(logits, generated, rng)
        if token == tokenizer.eos_id:
            break
        generated.append(token)
        context = (context + [token])[-model.context :]
    return generated
