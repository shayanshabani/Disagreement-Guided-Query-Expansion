"""Small stopword lists. Extend or replace them with a corpus-derived list
(e.g. the most frequent terms) to stay language independent."""

ENGLISH = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves
also however may might must shall within without among using use used based
""".split())

# Short list in the spirit of the Milliyet-collection experiments (Can et al. 2008).
TURKISH = frozenset("""
acaba ama ancak artık aslında az bana bazı belki ben beni benim bile bir biri
birkaç birçok biz bize bizi bizim bu buna bunda bundan bunlar bunları bunu bunun
burada çok çünkü da daha de değil diye dolayı en fakat gibi göre hem hep hepsi
her hiç için ile ise işte kadar ki kim kimi mi mı mu mü nasıl ne neden nerede
nereye niçin o olan olarak oldu olduğu olsa olup on ona ondan onlar onları onu
onun öyle sanki şey siz şu şuna şunda şundan şunu tüm ve veya ya yani yine yoksa
zaten ayrıca sonra önce aynı başka böyle bunlardan
""".split())


def get_stopwords(language: str) -> frozenset[str]:
    return {"en": ENGLISH, "tr": TURKISH}.get(language, frozenset())
