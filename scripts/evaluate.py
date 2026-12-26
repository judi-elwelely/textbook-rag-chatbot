"""Ask every question in evaluation/questions.json and score the answers.

    python scripts/evaluate.py              uses the model set in .env
    python scripts/evaluate.py --no-llm     quotes from the chapter only
    python scripts/evaluate.py --rescore    score the saved answers again, without asking the model
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config
from rag.index import build_index, get_embeddings
from rag.llm import EXTRACTIVE, get_provider
from rag.pipeline import ask

FOLDER = config.ROOT / "evaluation"


def score(row: dict, item: dict):
    """Set row["correct"]: all expected facts for a chapter question, a refusal for an unrelated one."""
    if item["type"] == "out":
        row["correct"] = row["status"] == "refused"
        return
    matched = [any(re.search(f, row["answer"], re.I) for f in fact) for fact in item["facts"]]
    row["facts"] = f"{sum(matched)}/{len(matched)}"
    row["correct"] = row["status"] == "answered" and all(matched)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    options = parser.parse_args()
    questions = json.loads((FOLDER / "questions.json").read_text(encoding="utf-8"))
    if options.rescore:
        items = {item["id"]: item for item in questions}
        for name in ("results", "results_no_llm"):
            file = FOLDER / f"{name}.json"
            if file.exists():
                saved = json.loads(file.read_text(encoding="utf-8"))
                for row in saved["rows"]:
                    score(row, items[row["id"]])
                save(saved["model"], saved["rows"], name)
        return
    provider = EXTRACTIVE if options.no_llm else get_provider()
    print(f"Model: {provider.label}")

    index = build_index(str(config.SAMPLE_PDF), config.SAMPLE_PDF.name)
    embeddings = get_embeddings()
    rows = []
    for item in questions:
        answer = ask(index, item["question"], provider=provider)
        row = {
            "id": item["id"], "type": item["type"], "question": item["question"],
            "answer": answer.text, "status": answer.status, "provider": answer.provider,
            "best_similarity": round(answer.best_score, 3), "support": answer.support and round(answer.support, 2),
            "seconds": round(answer.seconds, 2),
        }
        if item["type"] == "in":
            found = index.search(item["question"])
            ranks = [rank for rank, (doc, _) in enumerate(found, 1)
                     if any(doc.metadata["page"] <= p <= doc.metadata["page_end"] for p in item["pages"])]
            vectors = embeddings.embed_documents([item["question"], answer.text])
            row.update(
                rank=ranks[0] if ranks else None,
                relevance=round(sum(a * b for a, b in zip(*vectors)), 2) if answer.status == "answered" else 0.0,
                cited=any(source.cited for source in answer.sources),
            )
        score(row, item)
        rows.append(row)
        print(f"{'PASS' if row['correct'] else 'FAIL'}  Q{row['id']:<3}{item['question']}")
    save(provider.label, rows, "results" if provider.is_llm else "results_no_llm")


def save(model: str, rows: list[dict], name: str):
    inside = [row for row in rows if row["type"] == "in"]
    outside = [row for row in rows if row["type"] == "out"]
    summary = {
        "Right page found in the top 4": f"{sum(r['rank'] is not None for r in inside)}/{len(inside)}",
        "Right page ranked first": f"{sum(r['rank'] == 1 for r in inside)}/{len(inside)}",
        "Correct answers (all expected facts present)": f"{sum(r['correct'] for r in inside)}/{len(inside)}",
        "Answers with a page reference": f"{sum(r['cited'] for r in inside)}/{len(inside)}",
        "Average relevance (question–answer similarity)": f"{sum(r['relevance'] for r in inside) / len(inside):.2f}",
        "Unrelated questions refused": f"{sum(r['correct'] for r in outside)}/{len(outside)}",
        "Average time per question": f"{sum(r['seconds'] for r in rows) / len(rows):.1f} s",
    }
    result = {"model": model, "summary": summary, "rows": rows}
    (FOLDER / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# Evaluation results\n\nModel: {model}\n", "| Measure | Result |", "| --- | --- |"]
    lines += [f"| {key} | {value} |" for key, value in summary.items()]
    lines += ["", "| # | Question | Result | Similarity | Answer |", "| --- | --- | --- | --- | --- |"]
    for row in rows:
        text = re.sub(r"\s+", " ", row["answer"]).replace("|", "\\|")
        lines.append(f"| {row['id']} | {row['question']} | {'Pass' if row['correct'] else 'Fail'} "
                     f"| {row['best_similarity']} | {text} |")
    (FOLDER / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{model}")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nSaved evaluation/{name}.json and evaluation/{name}.md")


if __name__ == "__main__":
    main()
