import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from rag import INDEX, MODEL, ROOT, ask, render


def evaluate(selections=None):
    rows = []
    for q in json.loads((ROOT / "data/questions.json").read_text()):
        hits = INDEX.search(q["question"])
        result = ask(q["question"]) if selections is None else render(hits, selections[q["id"]])
        gold = set(q["relevant"])
        ranks = [i for i, d in enumerate(hits, 1) if d["id"] in gold]
        cited = set(re.findall(r"\[(D\d+)\]", result["answer"]))
        correct = (result["status"] == "answered" and cited == gold) if gold else result["status"] == "insufficient_evidence"
        rows.append(dict(**q, **result, correct=correct, recall=len(ranks)/len(gold) if gold else None,
                         rr=1/min(ranks) if ranks else (0 if gold else None)))
    normal = [r for r in rows if r["relevant"]]
    traps = [r for r in rows if not r["relevant"]]
    def mean(group, key):
        return sum(r[key] for r in group)/len(group)
    return dict(model=MODEL if selections is None else "Codex, интерактивный выбор ID по top-3",
                utc=datetime.now(timezone.utc).isoformat(), k=3,
                corpus_sha256=hashlib.sha256((ROOT/"data/corpus.json").read_bytes()).hexdigest(),
                metrics={"Recall@3":mean(normal,"recall"), "MRR@3":mean(normal,"rr"),
                         "Accuracy":mean(normal,"correct"), "Correct Rejection Rate":mean(traps,"correct")}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Пересчитать результаты по сохранённому выбору фрагментов")
    args = parser.parse_args()
    saved = json.loads((ROOT/"data/session-selections.json").read_text()) if args.replay else None
    report = evaluate(saved)
    out = ROOT / ("results-session.json" if args.replay else "results-ollama.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(report["metrics"], out)
    failures = sum(row["status"] == "generation_unavailable" for row in report["rows"])
    if failures:
        raise SystemExit(f"Ошибок генерации: {failures}. Проверьте Ollama и повторите запуск.")
