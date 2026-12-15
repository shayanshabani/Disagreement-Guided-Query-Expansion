import math

import numpy as np
import pytest

from dgqe.retrieval.bm25 import BM25Index
from dgqe.text.normalizers import LemmaNormalizer, build_analyzer
from dgqe.text.tokenize import lowercase, tokenize


def test_turkish_lowercasing():
    assert lowercase("IŞIK İstanbul", "tr") == "ışık istanbul"
    assert lowercase("ISTANBUL", "en") == "istanbul"
    assert tokenize("Kitapları, okudum!", "tr") == ["kitapları", "okudum"]


def test_normalizers():
    assert build_analyzer("prefix", n=5).analyze("kitaplarımızdan") == ["kitap"]
    assert build_analyzer("charngram", n=3).analyze("ev") == ["_ev", "ev_"]
    with pytest.raises(NotImplementedError):
        LemmaNormalizer()("kitaplar")
    assert LemmaNormalizer(lambda t: t[:5])("kitaplar") == ["kitap"]


def test_bm25_matches_hand_computation():
    docs = ["apple banana apple", "banana cherry", "cherry date elderberry fig"]
    idx = BM25Index(build_analyzer("surface", remove_stopwords=False), k1=1.2, b=0.75)
    idx.build(["a", "b", "c"], docs)
    n, df, tf, dl = 3, 1, 2, 3
    avgdl = (3 + 2 + 4) / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert idx.score({"apple": 1.0})[0] == pytest.approx(expected, rel=1e-5)


def test_bm25_weighted_query_is_linear_and_ignores_oov():
    idx = BM25Index(build_analyzer("surface")).build(["a", "b"], ["red apple", "green apple pie"])
    s1, s2 = idx.score({"apple": 1.0}), idx.score({"pie": 1.0})
    np.testing.assert_allclose(idx.score({"apple": 2.0, "pie": 0.5, "zzz": 9.0}), 2 * s1 + 0.5 * s2,
                               rtol=1e-6)
    assert idx.search("nothing matches", 5) == {}


def test_turkish_apostrophe_suffix_dropped():
    assert tokenize("Kasım 1924'te İstanbul'daki", "tr") == ["kasım", "1924", "istanbul"]
    assert tokenize("patient's", "en") == ["patient", "s"]          # English unchanged


def test_turkish_morphology_normalizers():
    pytest.importorskip("zeyrek")
    zs = build_analyzer("zeyrek", language="tr", mode="stem", cache_dir=None)
    assert zs.analyze("kitaplarımızdan gözlükçüler yazı feodosia 1924") == \
        ["kitap", "gözlükçü", "yazı", "feodosia", "1924"]
    zr = build_analyzer("zeyrek", language="tr", mode="root", cache_dir=None)
    assert zr.analyze("gözlükçüler") == ["gözlük"] or zr.analyze("gözlükçüler") == ["göz"]
    assert zr.analyze("yemekler") == ["ye"]                         # known flaw of "root"
    zp = build_analyzer("zeyrek", language="tr", mode="root_pos", cache_dir=None)
    assert zp.analyze("yemekler ekmek geliyor") == ["yemek", "ekmek", "gel"]
    sb = build_analyzer("snowball", language="tr")
    assert sb.analyze("burslarımızdan") == ["burs"]
