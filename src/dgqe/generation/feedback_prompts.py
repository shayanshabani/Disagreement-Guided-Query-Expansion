"""Prompts of two LLM expansion methods that read retrieved documents.

CSQE  Lei et al., EACL 2024, "Corpus-Steered Query Expansion with Large Language Models".
      English text verbatim from the authors' code (github.com/Yibin-Lei/CSQE, csqe.py): KEQE
      prompt, CSQE system prompt, one-shot demonstration, sentence parser.
PRF   Jagerman et al. 2023, "Query Expansion by Prompting Large Language Models", Table 3:
      Q2D/PRF and CoT/PRF (the paper prints them on one line; line breaks are ours).
Turkish versions are our translations, made like the Turkish HyDE / query2doc prompt.
"""

from __future__ import annotations

import re

KEQE_SYSTEM = {"en": "You are a helpful assistant.", "tr": "Sen yardımsever bir asistansın."}
KEQE_USER = {"en": "Please write a passage to answer the question\nQuestion: {q}\nPassage:",
             "tr": "Lütfen soruyu yanıtlayan bir paragraf yaz\nSoru: {q}\nParagraf:"}

_INSTR = {
    "en": ("You will begin by examining the initially retrieved documents and identifying the ones that are "
           "relevant, even partially, to the query. Once the relevant documents are identified, you will "
           "extract the key sentences from each document that contribute to their relevance."),
    "tr": ("Önce ilk aşamada getirilen belgeleri inceleyecek ve sorguyla, kısmen de olsa, ilgili olanları "
           "belirleyeceksin. İlgili belgeleri belirledikten sonra, her belgeden ilgililiğine katkıda bulunan "
           "anahtar cümleleri çıkaracaksın."),
}
CSQE_SYSTEM = {
    "en": ("You are an efficient search assistant. I will provide you with a query and its initially "
           "retrieved documents. " + _INSTR["en"]),
    "tr": ("Sen verimli bir arama asistanısın. Sana bir sorgu ve bu sorgu için ilk aşamada getirilen "
           "belgeleri vereceğim. " + _INSTR["tr"]),
}
CSQE_USER = {
    "en": 'Query: "{q}"\nRetrieved documents:\n{docs}\n\n' + _INSTR["en"],
    "tr": 'Sorgu: "{q}"\nGetirilen belgeler:\n{docs}\n\n' + _INSTR["tr"],
}
_DEMO_QUERY = {"en": "how are some sharks warm blooded", "tr": "bazı köpekbalıkları nasıl sıcakkanlıdır"}
_DEMO_DOCS = {
    "en": [
        "Most sharks are cold-blooded. Some, like the Mako and the Great white shark, are partially warmblooded "
        "(they are endotherms). Cold blooded although if you've ever seen a Great White Shark hunt sea lions "
        "you'd be thinking they would have to be hotblooded. Actually the Salmon Shark is a warm blooded shark.",
        "Are sharks cold-blooded or warm-blooded? Sharks have a reputation as cold-blooded and despite how "
        "negative that term is, it is not entirely inaccurate. Sharks are by no means evil, vicious killers "
        "like that quote suggests. Nonetheless, sharks are, for the most part anyways, efficient ectothermic "
        "predators. Endo vs Ecto.",
        "Great white sharks are some of the only warm blooded sharks. This allows them to swim in colder waters "
        "in addition to warm, tropical waters. Great White sharks can be found asâ\x80¦ north as Alaska and as "
        "south as the southern tip of South America. They exist worldwide, everywhere in-between. 5 people "
        "found this useful.",
        "Sharks' blood gives them turbo speed. Several species of shark and tuna have something special going "
        "on inside their bodies. For a long time, scientists have known that some fish species appear "
        "warm-blooded. Salmon sharks can elevate their body temperatures by up to 20 degrees compared to the "
        "surrounding water, for example.",
    ],
    "tr": [
        "Köpekbalıklarının çoğu soğukkanlıdır. Mako ve büyük beyaz köpekbalığı gibi bazıları kısmen sıcakkanlıdır "
        "(endotermdirler). Soğukkanlıdırlar, ancak büyük beyaz köpekbalığının deniz aslanı avladığını görseydiniz "
        "sıcakkanlı olmaları gerektiğini düşünürdünüz. Aslında somon köpekbalığı sıcakkanlı bir köpekbalığıdır.",
        "Köpekbalıkları soğukkanlı mı yoksa sıcakkanlı mı? Köpekbalıkları soğukkanlı olarak bilinir ve bu terim ne "
        "kadar olumsuz olsa da tamamen yanlış değildir. Köpekbalıkları, o sözün ima ettiği gibi kötü ve acımasız "
        "katiller değildir. Yine de köpekbalıkları büyük ölçüde verimli ektotermik avcılardır. Endoterm ve ektoterm.",
        "Büyük beyaz köpekbalıkları sıcakkanlı olan az sayıdaki köpekbalığından biridir. Bu, sıcak tropikal "
        "suların yanı sıra daha soğuk sularda da yüzmelerini sağlar. Büyük beyaz köpekbalıkları kuzeyde Alaska'ya, "
        "güneyde Güney Amerika'nın güney ucuna kadar bulunabilir. Dünyanın her yerinde, aradaki her bölgede "
        "yaşarlar. 5 kişi bunu faydalı buldu.",
        "Köpekbalıklarının kanı onlara turbo hız kazandırır. Bazı köpekbalığı ve ton balığı türlerinin vücudunda "
        "özel bir şey olur. Bilim insanları uzun zamandır bazı balık türlerinin sıcakkanlı göründüğünü biliyor. "
        "Örneğin somon köpekbalıkları vücut sıcaklıklarını çevredeki suya göre 20 dereceye kadar yükseltebilir.",
    ],
}
_DEMO_ANSWER = {
    "en": ('Based on the query "how are some sharks warm blooded", I have examined the initially retrieved '
           "documents. Here are the relevant documents and the key sentences extracted from each: \n"
           'Document 1:\n"Most sharks are cold-blooded. Some, like the Mako and the Great white shark, are '
           'partially warm-blooded (they are endotherms)."\n"Actually, the Salmon Shark is a warm-blooded shark."\n\n'
           'Document 3:\n"Great white sharks are some of the only warm-blooded sharks."\n"This allows them to '
           'swim in colder waters in addition to warm, tropical waters."\n\nDocument 4:\n"Salmon sharks can '
           'elevate their body temperatures by up to 20 degrees compared to the surrounding water, for example."'),
    "tr": ('"bazı köpekbalıkları nasıl sıcakkanlıdır" sorgusuna göre ilk aşamada getirilen belgeleri inceledim. '
           "İlgili belgeler ve her birinden çıkarılan anahtar cümleler şunlardır: \n"
           'Belge 1:\n"Köpekbalıklarının çoğu soğukkanlıdır. Mako ve büyük beyaz köpekbalığı gibi bazıları kısmen '
           'sıcakkanlıdır (endotermdirler)."\n"Aslında somon köpekbalığı sıcakkanlı bir köpekbalığıdır."\n\n'
           'Belge 3:\n"Büyük beyaz köpekbalıkları sıcakkanlı olan az sayıdaki köpekbalığından biridir."\n"Bu, '
           'sıcak tropikal suların yanı sıra daha soğuk sularda da yüzmelerini sağlar."\n\nBelge 4:\n"Örneğin '
           'somon köpekbalıkları vücut sıcaklıklarını çevredeki suya göre 20 dereceye kadar yükseltebilir."'),
}
PRF_USER = {
    "q2d_prf": {"en": "Write a passage that answers the given query based on the context:\nContext: {docs}\nQuery: {q}\nPassage:",
                "tr": "Verilen sorguyu bağlama dayanarak yanıtlayan bir paragraf yaz:\nBağlam: {docs}\nSorgu: {q}\nParagraf:"},
    "cot_prf": {"en": "Answer the following query based on the context:\nContext: {docs}\nQuery: {q}\nGive the rationale before answering",
                "tr": "Aşağıdaki sorguyu bağlama dayanarak yanıtla:\nBağlam: {docs}\nSorgu: {q}\nYanıtlamadan önce gerekçeni açıkla"},
}


def truncate(text: str, words: int = 128) -> str:
    """CSQE cuts each document to 128 spaCy tokens; we cut to 128 words (no spaCy model for Turkish)."""
    return " ".join(text.split()[:words])


def keqe_messages(q: str, lang: str) -> list[dict]:
    return [{"role": "system", "content": KEQE_SYSTEM[lang]}, {"role": "user", "content": KEQE_USER[lang].format(q=q)}]


def csqe_messages(q: str, docs: list[str], lang: str) -> list[dict]:
    listing = lambda ds: "\n".join(f"{i + 1}. {d}" for i, d in enumerate(ds))  # noqa: E731
    return [{"role": "system", "content": CSQE_SYSTEM[lang]},
            {"role": "user", "content": CSQE_USER[lang].format(q=_DEMO_QUERY[lang], docs=listing(_DEMO_DOCS[lang]))},
            {"role": "assistant", "content": _DEMO_ANSWER[lang]},
            {"role": "user", "content": CSQE_USER[lang].format(q=q, docs=listing(docs))}]


def prf_messages(kind: str, q: str, docs: list[str], lang: str) -> list[dict]:
    return [{"role": "user", "content": PRF_USER[kind][lang].format(q=q, docs="\n".join(docs))}]


_QUOTED = re.compile(r'["“”„«»]([^"“”„«»]*)["“”„«»]')
_FINAL = re.compile(r"(so the final answer is:|the final answer:)", re.IGNORECASE)


def csqe_sentences(response: str) -> str:
    """The authors' parser (text between double quotes), also accepting typographic quotes."""
    return " ".join(_QUOTED.findall(response))


def cot_clean(response: str) -> str:
    """Jagerman et al. drop 'The final answer:' / 'So the final answer is:' from CoT outputs."""
    return _FINAL.sub(" ", response).strip()
