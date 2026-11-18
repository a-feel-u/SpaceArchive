import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
REFUSAL = "В документах нет этой информации."
STOP = set("и в во на с как к по что какой какие когда где чем у его из а для о кто какую после".split())


def tokens(text):
    return [t for t in re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е")) if t not in STOP]


class BM25:
    def __init__(self, docs):
        self.docs = {d["id"]: d for d in docs}
        self.index = defaultdict(dict)
        self.lengths = {}
        for d in docs:
            words = tokens(d["text"])
            self.lengths[d["id"]] = len(words)
            for term, freq in Counter(words).items():
                self.index[term][d["id"]] = freq
        self.avg = sum(self.lengths.values()) / len(docs)

    def search(self, question, k=3):
        scores = defaultdict(float)
        for word in dict.fromkeys(tokens(question)):
            postings = self.index.get(word, {})
            idf = math.log1p((len(self.docs) - len(postings) + .5) / (len(postings) + .5))
            for doc, tf in postings.items():
                norm = 1.2 * (.25 + .75 * self.lengths[doc] / self.avg)
                scores[doc] += idf * tf * 2.2 / (tf + norm)
        ranked = sorted(scores, key=lambda doc: (-scores[doc], doc))
        return [dict(self.docs[d], score=round(scores[d], 5)) for d in ranked[:k]]


INDEX = BM25(json.loads((ROOT / "data/corpus.json").read_text()))


def render(hits, ids):
    docs = {d["id"]: d for d in hits}
    if not isinstance(ids, list) or any(not isinstance(i, str) or i not in docs for i in ids):
        raise ValueError("Invalid source selection")
    answer = " ".join(f"{docs[i]['text']} [{i}]" for i in dict.fromkeys(ids))
    return dict(status="answered" if ids else "insufficient_evidence", answer=answer or REFUSAL, sources=hits)


def ask(question):
    hits = INDEX.search(question)
    if not hits:
        return render(hits, [])
    context = {d["id"]: d["text"] for d in hits}
    prompt = ("Выбери минимальный набор записей, которые вместе полностью отвечают на вопрос. "
              "Совпадения темы мало. Если хотя бы одной детали нет, верни пустой список. "
              'Формат JSON: {"ids":["D01"]} или {"ids":[]}.')
    body = dict(model=MODEL, stream=False, format="json", options={"temperature": 0},
                messages=[dict(role="system", content=prompt),
                          dict(role="user", content=json.dumps(dict(question=question, documents=context), ensure_ascii=False))])
    req = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type":"application/json"})
    try:
        with urlopen(req, timeout=120) as response:
            ids = json.loads(json.load(response)["message"]["content"])["ids"]
        return render(hits, ids)
    except (OSError, ValueError, KeyError, TypeError):
        return dict(status="generation_unavailable", answer="Не удалось получить ответ модели. Проверьте Ollama и имя модели. Найденные материалы приведены ниже.", sources=hits)
