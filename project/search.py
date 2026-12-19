"""Лемматизация pymorphy3 и собственный обратный индекс BM25."""

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from pymorphy3 import MorphAnalyzer


STOP = set(
    "и в во на с как к по что какой когда где куда чем у его из а для о кто после "
    "это быть мочь этот который свой он она они их тот или то от та такой информация "
    "рассказать пожалуйста про об вы мы я весь почему каким сколько".split()
)
MORPH = MorphAnalyzer()
WORD_RE = re.compile(r"[а-яa-z0-9_]+")

@lru_cache(maxsize=16384)
def lemma(word):
    if re.fullmatch(r"[а-я]+", word):
        return MORPH.parse(word)[0].normal_form.replace("ё", "е")
    return word


def tokens(text):
    """Одинаковая обработка текста и запроса; никаких дополнительных термов."""
    return [word for word in map(lemma, WORD_RE.findall(text.lower().replace("ё", "е")))
            if word not in STOP]


class BM25:
    """Ранжирование по BM25; собственные posting lists, IDF и нормировка."""

    def __init__(self, docs, tokenize=tokens, use_titles=True):
        self.docs = {doc["id"]: doc for doc in docs}
        self.index = defaultdict(dict)
        self.lengths = {}
        self.tokenize = tokenize
        self.use_titles = use_titles
        for doc in docs:
            content = f"{doc['title']} {doc['text']}" if use_titles else doc["text"]
            words = tokenize(content)
            self.lengths[doc["id"]] = len(words)
            for term, freq in Counter(words).items():
                self.index[term][doc["id"]] = freq
        self.avg = sum(self.lengths.values()) / max(len(docs), 1) or 1.0

    def search(self, question, k=3):
        terms = dict.fromkeys(self.tokenize(question))
        scores = defaultdict(float)
        for word in terms:
            postings = self.index.get(word, {})
            idf = math.log1p((len(self.docs) - len(postings) + .5) / (len(postings) + .5))
            for doc, tf in postings.items():
                norm = 1.2 * (.25 + .75 * self.lengths[doc] / self.avg)
                scores[doc] += idf * tf * 2.2 / (tf + norm)
        # Любое положительное совпадение допускается; нет порога,
        # отбрасывающего короткие запросы или редкие варианты написания.
        ranked = sorted((doc for doc in scores if scores[doc] > 0),
                        key=lambda doc: (-scores[doc], doc))
        return [dict(self.docs[doc], score=round(scores[doc], 5)) for doc in ranked[:k]]

    def retrieve(self, question, k=3, limit=9):
        """Сохраняет top-k и дополняет их материалами связанных миссий."""
        ranked = self.search(question, k=len(self.docs))
        if not ranked:
            return []
        hits = [dict(doc, retrieval="bm25") for doc in ranked[:min(k, limit)]]
        seen = {doc["id"] for doc in hits}
        missions = list(dict.fromkeys(doc["mission"] for doc in hits))
        # Сначала добавляем по одному документу каждой найденной миссии,
        # затем следующие. У связанных документов может быть нулевой BM25.
        by_id = {doc["id"]: doc for doc in ranked}
        related_groups = []
        for mission in missions:
            related = [doc for doc in self.docs.values()
                       if doc["mission"] == mission and doc["id"] not in seen]
            related.sort(key=lambda doc: (-by_id.get(doc["id"], {}).get("score", 0), doc["id"]))
            related_groups.append(iter(related))
        while len(hits) < limit and related_groups:
            remaining = []
            for group in related_groups:
                doc = next(group, None)
                if doc is None:
                    continue
                hits.append(dict(doc, score=by_id.get(doc["id"], {}).get("score", 0.0),
                                 retrieval="related"))
                remaining.append(group)
                if len(hits) >= limit:
                    break
            related_groups = remaining
        return hits
