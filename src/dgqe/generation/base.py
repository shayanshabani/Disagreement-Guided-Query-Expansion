"""Text-generator interface.

Any generator (autoregressive HF model, API model, or a diffusion LM built
with dLLM) only has to implement ``generate``.
The HyDE / query2doc baselines and DGQE's external candidate hook use it.
"""

from __future__ import annotations

from typing import Protocol

PROMPTS = {
    "en": {
        "passage": "Write a short passage that answers the question.\nQuestion: {q}\nPassage:",
        "keywords": ("List {n} search keywords (comma separated) related to the query, "
                     "using the passages as context.\nQuery: {q}\nPassages:\n{ctx}\nKeywords:"),
    },
    "tr": {
        "passage": "Soruyu yanıtlayan kısa bir paragraf yaz.\nSoru: {q}\nParagraf:",
        "keywords": ("Sorguyla ilgili {n} arama anahtar kelimesi listele (virgülle ayır). "
                     "Bağlam olarak pasajları kullan.\nSorgu: {q}\nPasajlar:\n{ctx}\n"
                     "Anahtar kelimeler:"),
    },
}


class Generator(Protocol):
    name: str

    def generate(self, prompts: list[str], max_new_tokens: int = 128) -> list[str]: ...


def keyword_provider(generator: Generator, language: str = "en", n: int = 10,
                     max_ctx_chars: int = 1500):
    """Wrap a generator as a DGQE CandidateProvider (query, passages) -> terms."""
    template = PROMPTS.get(language, PROMPTS["en"])["keywords"]

    def provide(query: str, passages: list[str]) -> list[str]:
        ctx = "\n".join(f"- {p[:300]}" for p in passages)[:max_ctx_chars]
        out = generator.generate([template.format(q=query, ctx=ctx, n=n)], max_new_tokens=64)[0]
        return [w.strip() for w in out.replace("\n", ",").split(",") if w.strip()]

    return provide
