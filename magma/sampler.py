"""
Magma — Full Sampling Pipeline

Supports greedy argmax (stays 100% on GPU, 4B D2H), temperature, top-k, top-p,
min-p, repeat/presence/frequency penalties, logit_bias, and deterministic seeds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: Optional[int] = None
    logit_bias: dict[int, float] = field(default_factory=dict)

    def is_greedy_gpu_safe(self) -> bool:
        """True when pure GPU argmax produces the exact same token."""
        return (
            self.temperature <= 0.0
            and self.repeat_penalty == 1.0
            and self.presence_penalty == 0.0
            and self.frequency_penalty == 0.0
            and not self.logit_bias
        )


def sample_logits(
    logits,
    params: SamplingParams,
    recent_tokens: list[int],
    rng: random.Random,
) -> int:
    """Apply penalties, logit_bias, top-k, top-p, min-p, and temperature sampling."""
    n = len(logits)
    # Apply logit bias
    if params.logit_bias:
        for tid, bias in params.logit_bias.items():
            if 0 <= tid < n:
                logits[tid] += bias

    # Apply repeat / presence / frequency penalties over recent window
    if (
        params.repeat_penalty != 1.0
        or params.presence_penalty != 0.0
        or params.frequency_penalty != 0.0
    ) and recent_tokens:
        window = recent_tokens[-params.repeat_last_n :] if params.repeat_last_n > 0 else recent_tokens
        counts: dict[int, int] = {}
        for tid in window:
            if 0 <= tid < n:
                counts[tid] = counts.get(tid, 0) + 1
        rp = params.repeat_penalty
        pp = params.presence_penalty
        fp = params.frequency_penalty
        for tid, cnt in counts.items():
            v = logits[tid]
            if rp != 1.0:
                v = (v / rp) if v > 0.0 else (v * rp)
            if pp != 0.0:
                v -= pp
            if fp != 0.0:
                v -= fp * cnt
            logits[tid] = v

    # Greedy fast exit
    if params.temperature <= 0.0:
        best_i = 0
        best_v = logits[0]
        for i in range(1, n):
            v = logits[i]
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    # Filter candidate indices using fast thresholded top-k (heap/partial sort via sorted tuples)
    inv_t = 1.0 / max(1e-6, params.temperature)
    k = params.top_k if params.top_k and 0 < params.top_k < n else 0
    if k > 0:
        # Take top-k efficiently
        import heapq
        top = heapq.nlargest(k, range(n), key=logits.__getitem__)
        cand = [(i, logits[i] * inv_t) for i in top]
    else:
        # Fast pre-filter: anything > max - 18.0 (exp(-18) < 2e-8)
        mx = max(logits)
        cutoff = mx - 18.0 * max(0.05, params.temperature)
        cand = [(i, logits[i] * inv_t) for i in range(n) if logits[i] >= cutoff]
        if not cand:
            return int(logits.index(mx))
        cand.sort(key=lambda p: p[1], reverse=True)

    mx_s = cand[0][1]
    probs = [math.exp(v - mx_s) for _, v in cand]
    total = sum(probs)
    if total <= 0.0:
        return cand[0][0]
    probs = [p / total for p in probs]

    # min_p filter relative to top token probability
    if params.min_p > 0.0:
        thresh = params.min_p * probs[0]
        keep_n = 1
        for i in range(1, len(probs)):
            if probs[i] >= thresh:
                keep_n += 1
            else:
                break
        cand = cand[:keep_n]
        probs = probs[:keep_n]

    # top_p (nucleus) filter
    if 0.0 < params.top_p < 1.0:
        cum = 0.0
        keep_n = 0
        for p in probs:
            cum += p
            keep_n += 1
            if cum >= params.top_p:
                break
        cand = cand[:keep_n]
        probs = probs[:keep_n]

    # Renormalize & sample
    total = sum(probs)
    r = rng.random() * total
    acc = 0.0
    for (tid, _), p in zip(cand, probs):
        acc += p
        if acc >= r:
            return tid
    return cand[-1][0]
