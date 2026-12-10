"""Placeholder for the diffusion-LM generator (not implemented yet).

Implement ``generate`` with the dLLM framework (Zhou et al. 2026), e.g. for
LLaDA-8B-Instruct or Dream-7B-Instruct. Once it satisfies the ``Generator``
protocol in ``generation/base.py`` it can be used:

* as a HyDE / query2doc generator (``SearchContext.generator``), and
* as a DGQE term proposer via ``generation.base.keyword_provider`` - its
  terms enter the same contrastive scorer and must be attested in P.

Suggested diffusion-specific variant: put the masked slots *before* the
passage ("query -> [MASK]*k -> passage") so the denoiser conditions on right
context, which an autoregressive model cannot do without reordering.
"""

from __future__ import annotations


class DiffusionGenerator:
    name = "diffusion"

    def __init__(self, model_name: str = "GSAI-ML/LLaDA-8B-Instruct", **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs

    def generate(self, prompts: list[str], max_new_tokens: int = 128) -> list[str]:
        raise NotImplementedError("Diffusion generation is not implemented yet (see this module's docstring).")
