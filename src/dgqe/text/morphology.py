"""Turkish morphological normalisers (lemma / stem conflation).

* ``ZeyrekNormalizer`` - dictionary-based morphological analysis with Zeyrek
  (a Python port of Zemberek; Akın & Akın 2007, Bulat 2022).
    mode="stem": strip inflectional suffixes only, keep derivational ones
                 ("gözlükçü" stays "gözlükçü", "kitaplarımızdan" -> "kitap").
    mode="root": dictionary root of the analysis ("gözlükçü" -> "gözlük"/"göz"),
                 with -mak/-mek cut from every lemma ("gelmek" -> "gel"). This also
                 cuts nouns that end in -mak/-mek ("yemekler" -> "ye", "ekmek" -> "ek").
                 Kept as it is because all reported Turkish results used it.
    mode="root_pos": the same, but -mak/-mek is cut only from verb lemmas
                 ("yemekler" -> "yemek", "geliyor" -> "gel"). Corrected version.
  Words are analysed without context, so ambiguity is resolved by rules:
  (1) if the word itself is a candidate it is uninflected -> keep it;
  (2) otherwise the candidate shared by most analyses; (3) ties -> the shorter.
  Unknown words (names, foreign terms) are kept unchanged.

* ``SnowballNormalizer`` - rule-based suffix stripping (Snowball Turkish
  stemmer); a fast, lexicon-free alternative.

Results are memoised per surface form and can be saved to / loaded from a
JSON cache, so a corpus vocabulary is analysed only once.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from dgqe.text.tokenize import lowercase

log = logging.getLogger("dgqe")


class _CachedNormalizer:
    name = "base"

    def __init__(self, cache_dir: str | Path | None = "cache"):
        self._cache: dict[str, str] = {}
        self._dirty = False
        self._path = Path(cache_dir) / f"morph_{self.name}.json" if cache_dir else None
        if self._path and self._path.exists():
            self._cache = json.loads(self._path.read_text(encoding="utf-8"))
            log.info("loaded %d cached analyses from %s", len(self._cache), self._path)

    def _normalize(self, token: str) -> str:
        raise NotImplementedError

    def __call__(self, token: str) -> list[str]:
        out = self._cache.get(token)
        if out is None:
            out = self._normalize(token) if token.isalpha() else token
            self._cache[token] = out
            self._dirty = True
        return [out]

    def save(self) -> None:
        if self._path and self._dirty:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
            self._dirty = False


class ZeyrekNormalizer(_CachedNormalizer):
    def __init__(self, mode: str = "stem", cache_dir: str | Path | None = "cache"):
        if mode not in ("stem", "root", "root_pos"):
            raise ValueError("mode must be 'stem', 'root' or 'root_pos'")
        self.mode = mode
        self.name = f"zeyrek_{mode}"
        import zeyrek  # imported lazily: loading the lexicon takes a few seconds

        self._an = zeyrek.MorphAnalyzer()
        super().__init__(cache_dir)

    def candidates(self, token: str) -> list[str]:
        if self.mode == "root":
            cands = [a.dict_item.lemma for a in self._an._parse(token)]
            cands = [c[:-3] if c.endswith(("mek", "mak")) and len(c) > 4 else c for c in cands]
        elif self.mode == "root_pos":
            cands = []
            for a in self._an._parse(token):
                c, verb = a.dict_item.lemma, str(a.dict_item.primary_pos).endswith("Verb")
                cands.append(c[:-3] if verb and c.endswith(("mek", "mak")) and len(c) > 4 else c)
        else:
            cands = [stems[-1] for stems in self._an.derived_lemmas(token) if stems]
        return [lowercase(c, "tr") for c in cands]

    def _normalize(self, token: str) -> str:
        cands = self.candidates(token)
        if not cands:
            return token
        if token in cands:
            return token
        counts = Counter(cands)
        return min(counts, key=lambda c: (-counts[c], len(c), c))


class SnowballNormalizer(_CachedNormalizer):
    def __init__(self, language: str = "turkish", cache_dir: str | Path | None = None):
        import snowballstemmer

        self.name = f"snowball_{language}"
        self._stemmer = snowballstemmer.stemmer(language)
        super().__init__(cache_dir)

    def _normalize(self, token: str) -> str:
        return self._stemmer.stemWord(token)
