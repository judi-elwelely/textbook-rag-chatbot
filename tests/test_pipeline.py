"""Fast checks without a real LLM. Run with: python -m unittest discover tests"""
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag import config
from rag.index import build_index
from rag.llm import EXTRACTIVE, Provider
from rag.loader import PdfError, read_pages
from rag.pipeline import Source, ask, clean_citations


def fake(*replies):
    return Provider("fake", FakeListChatModel(responses=list(replies)))


class BrokenModel(FakeListChatModel):
    def invoke(self, *args, **kwargs):
        raise ConnectionError("offline")


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index(str(config.SAMPLE_PDF), "sample")

    def test_chunks_overlap_and_know_their_page(self):
        chunks = self.index.chunks
        self.assertEqual(self.index.vectors, len(chunks))
        self.assertTrue(all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks))
        overlaps = sum(b.metadata["start"] < a.metadata["start"] + len(a.page_content)
                       for a, b in zip(chunks, chunks[1:]))
        self.assertGreater(overlaps / len(chunks), 0.8)
        self.assertEqual(chunks[-1].metadata["page_end"], self.index.pages)

    def test_answer_has_reference(self):
        answer = ask(self.index, "What is backpropagation?")
        self.assertEqual(answer.status, "answered")
        self.assertTrue(any(s.cited and "12" in s.pages for s in answer.sources))

    def test_unrelated_question_never_reaches_the_llm(self):
        answer = ask(self.index, "Who won the 2022 FIFA World Cup?", provider=Provider("x", BrokenModel(responses=[""])))
        self.assertEqual((answer.status, answer.note), ("refused", ""))

    def test_llm_can_refuse(self):
        self.assertEqual(ask(self.index, "What is backpropagation?", provider=fake("NOT_IN_CHAPTER")).status, "refused")

    def test_unsupported_llm_answer_is_blocked(self):
        reply = "Bananas grow in tropical countries and contain potassium, sugar and vitamins [1]."
        self.assertEqual(ask(self.index, "What is backpropagation?", provider=fake(reply)).status, "refused")

    def test_llm_failure_falls_back_to_quotes(self):
        answer = ask(self.index, "What is backpropagation?", provider=Provider("x", BrokenModel(responses=[""])))
        self.assertEqual(answer.status, "answered")
        self.assertIn("did not respond", answer.note)

    def test_follow_up_is_rewritten(self):
        history = [("What is an LSTM network?", "It is a type of RNN.")]
        provider = fake("When was the LSTM network introduced?", "LSTMs were introduced in 1997 [1].")
        answer = ask(self.index, "When was it introduced?", history, provider)
        self.assertEqual(answer.search_question, "When was the LSTM network introduced?")
        self.assertEqual(answer.status, "answered")
        self.assertIn("1997", ask(self.index, "When was it introduced?", history, EXTRACTIVE).sources[0].text)

    def test_citations(self):
        sources = [Source(n, "text", "page 1", "", 1.0) for n in (1, 2)]
        self.assertEqual(clean_citations("A【1†L2】 b [1, 2] c [7].", sources), "A [1] b [1][2] c.")
        self.assertIn("[0, 1, 0, 2]", clean_citations("Data [0, 1, 0, 2] [1]", sources))
        self.assertTrue(clean_citations("No citation", sources).endswith("[1]"))

    def test_next_chunk_is_added(self):
        reply = "LSTM uses memory cells to keep long\u2011term dependencies [1]."
        answer = ask(self.index, "What are the vanishing and exploding gradient problems?", provider=fake(reply))
        self.assertTrue(any("called the vanishing gradient problem" in s.text.replace("\n", " ") for s in answer.sources))
        self.assertIn("long-term", answer.text)

    def test_bad_files(self):
        with self.assertRaises(PdfError):
            read_pages(io.BytesIO(b"this is not a pdf"))
        from pypdf import PdfWriter
        writer, blank = PdfWriter(), io.BytesIO()
        writer.add_blank_page(300, 300)
        writer.write(blank)
        with self.assertRaises(PdfError):
            read_pages(io.BytesIO(blank.getvalue()))


if __name__ == "__main__":
    unittest.main()
