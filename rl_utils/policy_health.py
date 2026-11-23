"""Representation-collapse probes for SB3 PPO / RecurrentPPO policies: feature rank and dormant-neuron fraction.

FeatureProbe(model) puts forward hooks on the hidden-layer activations of the actor (mlp_extractor.policy_net) and
the critic (mlp_extractor.value_net). While `capturing`, every forward pass -- rollout collection and the PPO
minibatches inside model.learn() -- adds its activations to a bounded sample (last `max_rows` rows per layer), so it
works the same for the MLP and the LSTM policy (the hooks sit after the LSTM). summary() then reports:

  <net>_feature_rank      effective rank srank_0.01 of the LAST hidden layer (Kumar et al. 2021): smallest k with
                          sum of the top-k singular values >= 99 % of their sum. Falling rank = collapsing features.
  <net>_feature_rank_frac that rank / layer width
  <net>_dormant_frac      fraction of hidden units over ALL hidden layers whose score E|h_i| / mean_j E|h_j| <= tau
                          (Sokar et al. 2023, tau = 0.025): units that have effectively stopped responding.
  <net>_saturated_frac    tanh layers only: fraction of units with E[|h_i| > 0.99] >= 0.99 (stuck at +-1; dead for
                          gradients like a dormant ReLU, but invisible to the dormant score)

where <net> is "pi" (actor) or "vf" (critic). Signature of representation collapse: feature rank falls and
approx_kl spikes BEFORE the returns fall.
"""
from __future__ import annotations

import collections

import numpy as np

DORMANT_TAU = 0.025
RANK_DELTA = 0.01


def effective_rank(h: np.ndarray, delta: float = RANK_DELTA) -> int:
    if h.shape[0] < 2:
        return 0
    s = np.linalg.svd(h.astype(np.float64), compute_uv=False)
    if s.sum() <= 0:
        return 0
    c = np.cumsum(s) / s.sum()
    return int(np.searchsorted(c, 1.0 - delta) + 1)


def dormant_fraction(hs: list[np.ndarray], tau: float = DORMANT_TAU) -> float:
    dormant = total = 0
    for h in hs:
        m = np.abs(h).mean(axis=0)
        score = m / max(m.mean(), 1e-12)
        dormant += int((score <= tau).sum())
        total += m.size
    return dormant / total if total else float("nan")


class FeatureProbe:
    def __init__(self, model, max_rows: int = 4096):
        import torch.nn as nn
        self.max_rows = max_rows
        self.capturing = False
        self.acts: dict[str, collections.deque] = {}
        self.kind: dict[str, str] = {}
        self.order: dict[str, list[str]] = {"pi": [], "vf": []}
        self._handles = []
        ext = model.policy.mlp_extractor
        for net, seq in (("pi", ext.policy_net), ("vf", ext.value_net)):
            i = 0
            for mod in seq.modules():
                if isinstance(mod, (nn.Tanh, nn.ReLU, nn.ELU, nn.LeakyReLU, nn.GELU, nn.SiLU)):
                    i += 1
                    name = f"{net}_l{i}"
                    self.acts[name] = collections.deque()
                    self.kind[name] = type(mod).__name__
                    self.order[net].append(name)
                    self._handles.append(mod.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(_mod, _inp, out):
            if self.capturing:
                h = out.detach().reshape(-1, out.shape[-1]).cpu().numpy()
                dq = self.acts[name]
                dq.append(h)
                rows = sum(x.shape[0] for x in dq)
                while dq and rows - dq[0].shape[0] >= self.max_rows:
                    rows -= dq.popleft().shape[0]
        return fn

    def clear(self) -> None:
        for dq in self.acts.values():
            dq.clear()

    def summary(self) -> dict:
        out = {}
        for net, names in self.order.items():
            hs = [np.concatenate(list(self.acts[n]))[-self.max_rows:] for n in names if self.acts[n]]
            if not hs:
                continue
            last = hs[-1]
            r = effective_rank(last)
            out[f"{net}_feature_rank"] = r
            out[f"{net}_feature_rank_frac"] = r / last.shape[1]
            out[f"{net}_dormant_frac"] = dormant_fraction(hs)
            tanh = [h for h, n in zip(hs, names) if self.kind[n] == "Tanh"]
            if tanh:
                sat = sum(int(((np.abs(h) > 0.99).mean(axis=0) >= 0.99).sum()) for h in tanh)
                out[f"{net}_saturated_frac"] = sat / sum(h.shape[1] for h in tanh)
            out["feature_rows"] = int(last.shape[0])
        return out

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
