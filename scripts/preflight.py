"""Check everything before the demo. Exit code 1 means something must be fixed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
failed = False


def report(status, name, detail=""):
    global failed
    failed |= status == "FAIL"
    print(f"[{status}] {name}" + (f": {detail}" if detail else ""), flush=True)


def main():
    if sys.version_info < (3, 11):
        report("FAIL", "Python", f"{sys.version.split()[0]} found, 3.11 or newer is needed")
        return
    report("PASS", "Python", sys.version.split()[0])
    try:
        import streamlit  # noqa: F401
        from rag import config
        from rag.index import build_index
        from rag.llm import EXTRACTIVE, get_provider
        from rag.pipeline import ask
        report("PASS", "Packages")
    except Exception as error:
        report("FAIL", "Packages", str(error))
        return
    try:
        index = build_index(str(config.SAMPLE_PDF), config.SAMPLE_PDF.name)
        report("PASS", "PDF, chunks, embeddings and FAISS",
               f"{index.pages} pages, {index.vectors} vectors of size {index.dimensions}")
    except Exception as error:
        report("FAIL", "PDF, chunks, embeddings and FAISS", str(error))
        return
    answer = ask(index, "What is backpropagation?", provider=EXTRACTIVE)
    good = answer.status == "answered" and any("page 12" in source.pages for source in answer.sources)
    report("PASS" if good else "FAIL", "Search finds the right page")
    refused = ask(index, "Who won the 2022 FIFA World Cup?", provider=EXTRACTIVE).status == "refused"
    report("PASS" if refused else "FAIL", "Unrelated question is refused")

    provider = get_provider()
    if not provider.is_llm:
        report("WARN", "Language model (LLM)", "no key in .env, answers will be quoted from the chapter")
    else:
        answer = ask(index, "What is backpropagation?", provider=provider)
        if answer.note or answer.status != "answered":
            report("WARN", "Language model (LLM)",
                   f"{provider.label}: {answer.note or 'it refused a normal question'} "
                   "Check the key, the model name and the internet")
        else:
            report("PASS", "Language model (LLM)", f"{provider.label}, {answer.seconds:.1f} s")


if __name__ == "__main__":
    main()
    print("\nFIX THE LINES MARKED FAIL" if failed else "\nREADY FOR THE DEMO")
    sys.exit(1 if failed else 0)
