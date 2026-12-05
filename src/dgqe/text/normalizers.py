"""Term normalisers and analyzers.

An *Analyzer* turns raw text into index terms:
    text -> tokenize (language-aware lowercasing) -> stopword filter -> normalizer

Normalisers implemented here are language independent:

* ``SurfaceNormalizer``   keeps the surface form (no conflation).
* ``PrefixNormalizer``    truncates to the first *n* characters. With n=5 this is
                          the "F5" stemmer that Can et al. (2008) found to be
                          nearly as effective as a lemmatiser for Turkish.
* ``CharNGramNormalizer`` emits overlapping character n-grams
                          (McNamee & Mayfield 2004).

``LemmaNormalizer`` wraps any ``token -> lemma`` callable. The Turkish
analysers (Zeyrek, Snowball) are in ``text/morphology.py`` and are selected
through ``build_analyzer``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from dgqe.text.stopwords import get_stopwords
from dgqe.text.tokenize import tokenize


class Normalizer(Protocol):
    name: str

    def __call__(self, token: str) -> list[str]: ...


@dataclass
class SurfaceNormalizer:
    name: str = "surface"

    def __call__(self, token: str) -> list[str]:
        return [token]


@dataclass
class PrefixNormalizer:
    n: int = 5

    @property
    def name(self) -> str:
        return f"prefix{self.n}"

    def __call__(self, token: str) -> list[str]:
        return [token[: self.n]]


@dataclass
class CharNGramNormalizer:
    n: int = 4

    @property
    def name(self) -> str:
        return f"char{self.n}"

    def __call__(self, token: str) -> list[str]:
        padded = f"_{token}_"
        if len(padded) <= self.n:
            return [padded]
        return [padded[i : i + self.n] for i in range(len(padded) - self.n + 1)]


@dataclass
class LemmaNormalizer:
    """Generic hook for any token -> lemma function.

    The built-in Turkish analysers (Zeyrek, Snowball) live in
    ``text/morphology.py``; use this class to try another one, e.g.::

        LemmaNormalizer(lambda tok: my_lemmatize(tok), name="my_lemma")
    """

    lemmatize: Callable[[str], str] | None = None
    name: str = "lemma"
    _cache: dict[str, str] = field(default_factory=dict, repr=False)

    def __call__(self, token: str) -> list[str]:
        if self.lemmatize is None:
            raise NotImplementedError(
                "LemmaNormalizer needs a lemmatize callable; for Turkish use "
                "kind 'zeyrek' or 'snowball' instead.")
        if token not in self._cache:
            self._cache[token] = self.lemmatize(token)
        return [self._cache[token]]


@dataclass
class Analyzer:
    normalizer: Normalizer
    language: str = "en"
    remove_stopwords: bool = True
    min_token_len: int = 1

    def __post_init__(self) -> None:
        self.stopwords = get_stopwords(self.language) if self.remove_stopwords else frozenset()

    @property
    def name(self) -> str:
        return f"{self.language}-{self.normalizer.name}"

    def analyze(self, text: str) -> list[str]:
        terms: list[str] = []
        for tok in tokenize(text, self.language):
            if tok in self.stopwords or len(tok) < self.min_token_len:
                continue
            terms.extend(self.normalizer(tok))
        return terms


def build_analyzer(kind: str, language: str = "en", **kwargs) -> Analyzer:
    """Factory used by configs.

    kind: surface | prefix (n) | charngram (n) | lemma (lemmatize callable)
          | zeyrek (mode: stem|root, cache_dir) | snowball (stemmer language)
    Remaining kwargs (remove_stopwords, min_token_len) go to the Analyzer.
    """
    if kind == "surface":
        norm: Normalizer = SurfaceNormalizer()
    elif kind == "prefix":
        norm = PrefixNormalizer(n=kwargs.pop("n", 5))
    elif kind == "charngram":
        norm = CharNGramNormalizer(n=kwargs.pop("n", 4))
    elif kind == "lemma":
        norm = LemmaNormalizer(lemmatize=kwargs.pop("lemmatize", None), name=kwargs.pop("name", "lemma"))
    elif kind == "zeyrek":
        from dgqe.text.morphology import ZeyrekNormalizer

        norm = ZeyrekNormalizer(mode=kwargs.pop("mode", "stem"), cache_dir=kwargs.pop("cache_dir", "cache"))
    elif kind == "snowball":
        from dgqe.text.morphology import SnowballNormalizer

        norm = SnowballNormalizer(language=kwargs.pop("stemmer", "turkish"))
    else:
        raise ValueError(f"unknown analyzer kind: {kind}")
    return Analyzer(normalizer=norm, language=language, **kwargs)
