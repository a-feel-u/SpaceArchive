"""Сравнение поиска без LLM и полноценная проверка текущей модели Ollama."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone

from rag import INDEX, MODEL, ROOT, ask
from search import BM25

OLD_STOP = set("и в во на с как к по что какой какие когда где чем у его из а для о кто какую после".split())


def old_tokens(text):
    return [t for t in re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
            if t not in OLD_STOP]


def load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def ids(docs):
    return [doc["id"] for doc in docs]


def metrics(gold, ranked):
    ranks = [i for i, doc_id in enumerate(ranked, 1) if doc_id in gold]
    return len(ranks) / len(gold), 1 / min(ranks) if ranks else 0


def mean(values):
    return sum(values) / len(values)


def evaluate_search():
    old = BM25(load("baseline/corpus-kt2.json"), tokenize=old_tokens, use_titles=False)
    rows = []
    for q in load("questions.json"):
        gold = set(q["relevant"])
        if not gold:
            continue
        baseline = ids(old.search(q["question"]))
        ranked = ids(INDEX.search(q["question"]))
        context = ids(INDEX.retrieve(q["question"]))
        before_recall, before_rr = metrics(gold, baseline)
        after_recall, after_rr = metrics(gold, ranked)
        coverage, _ = metrics(gold, context)
        rows.append(dict(id=q["id"], question=q["question"], relevant=q["relevant"],
                         baseline=baseline, bm25=ranked, context=context,
                         baseline_recall=before_recall, baseline_rr=before_rr,
                         recall=after_recall, rr=after_rr, context_recall=coverage))
    regression = []
    for q in load("regression-questions.json"):
        baseline = ids(old.search(q["question"]))
        context = ids(INDEX.retrieve(q["question"]))
        regression.append(dict(**q, baseline=baseline, context=context,
                               required_found=(set(q["required"]) <= set(context) if q["required"] else None)))
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        comparison={
            "baseline": "КТ2 до всех доработок: 30 справок, исходная токенизация",
            "updated": "67 справок, pymorphy3, заголовки + текст, без словарей расширения",
            "questions": "10 неизменённых вопросов КТ2 с 30 эталонными ID",
            "k": 3,
            "k1": 1.2,
            "b": 0.75,
            "context_limit": 9,
            "note": "Сравнение версий, не изолированное влияние лемматизации. Генерация не оценивается.",
        },
        baseline_corpus_sha256=hashlib.sha256((ROOT/"data/baseline/corpus-kt2.json").read_bytes()).hexdigest(),
        corpus_sha256=hashlib.sha256((ROOT/"data/corpus.json").read_bytes()).hexdigest(),
        metrics={
            "baseline": {"Recall@3": mean([r["baseline_recall"] for r in rows]),
                         "MRR@3": mean([r["baseline_rr"] for r in rows])},
            "updated": {"Recall@3": mean([r["recall"] for r in rows]),
                        "MRR@3": mean([r["rr"] for r in rows]),
                        "Context Recall": mean([r["context_recall"] for r in rows])}},
        rows=rows, regression=regression)



def evaluate_historical_replay():
    """Воспроизводит исходную проверку КТ2 с исходными документами и выбором ID."""
    old = BM25(load("baseline/corpus-kt2.json"), tokenize=old_tokens, use_titles=False)
    selections = load("session-selections.json")
    normal, traps = [], []
    for q in load("questions.json"):
        gold = set(q["relevant"])
        ranked = ids(old.search(q["question"]))
        selected = set(selections[q["id"]])
        if not selected <= set(ranked):
            raise ValueError(f"Historical selection outside top-3: {q['id']}")
        if gold:
            recall, rr = metrics(gold, ranked)
            normal.append((recall, rr, selected == gold))
        else:
            traps.append(not selected)
    return {
        "Recall@3": mean([r[0] for r in normal]),
        "MRR@3": mean([r[1] for r in normal]),
        "Accuracy": mean([r[2] for r in normal]),
        "Correct Rejection Rate": mean(traps),
    }

def evaluate_live():
    rows = []
    for q in load("questions.json"):
        result = ask(q["question"])
        cited = set(re.findall(r"\[(D\d+)\]", result["answer"]))
        gold = set(q["relevant"])
        # This is an automatic source-coverage proxy. Fact completeness requires
        # reading the selected sentences against the reference.
        correct = (result["status"] == "answered" and gold <= cited
                   if gold else result["status"] == "insufficient_evidence")
        rows.append(dict(**q, **result, correct_by_ids=correct, manual_correct=None))
        print(q["id"], result["status"], flush=True)
    regression = []
    for q in load("regression-questions.json"):
        result = ask(q["question"])
        regression.append(dict(**q, **result, status_matches=result["status"] == q["expected_status"]))
        print(q["id"], result["status"], flush=True)
    normal = [r for r in rows if r["relevant"]]
    traps = [r for r in rows if not r["relevant"]]
    report = evaluate_search()
    report.update(model=MODEL, rows_live=rows, regression_live=regression)
    report["metrics"]["generation"] = {
        "Accuracy (ID coverage proxy)": mean([r["correct_by_ids"] for r in normal]),
        "Correct Rejection Rate": mean([r["correct_by_ids"] for r in traps]),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true", help="Сравнить поиск без модели")
    parser.add_argument("--replay", action="store_true", help="Повторить историческую проверку КТ2")
    args = parser.parse_args()
    if args.replay:
        print("Исторический результат КТ2:", evaluate_historical_replay())
    else:
        report = evaluate_search() if args.search_only else evaluate_live()
        output = ROOT / ("results-search.json" if args.search_only else "results-ollama.json")
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(report["metrics"], output)
        if not args.search_only:
            failures = sum(row["status"] == "generation_unavailable"
                           for row in report["rows_live"] + report["regression_live"])
            if failures:
                raise SystemExit(f"Ошибок генерации: {failures}. Проверьте Ollama и повторите запуск.")
