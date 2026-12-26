# Textbook Chatbot: project report

The chatbot answers questions about one textbook chapter and shows the pages behind each answer. In a test with 20 questions using openai/gpt-oss-120b, all 12 chapter questions were answered correctly and all 8 unrelated questions were refused.

## Chapter

The chapter is "Deep Learning and AI Basics", chapter 7 of [Principles of Data Science](https://openstax.org/details/books/principles-data-science) (OpenStax, CC BY-NC-SA 4.0). The PDF has 39 pages. It was typeset from the publisher's open source files, so page numbers differ from the official edition.

## RAG pipeline

1. **Load.** pypdf extracts the text of each page. Repeated headers and footers are removed.
2. **Chunk.** LangChain's recursive splitter makes 169 chunks of at most 900 characters, split at sentence ends. The overlap is up to 250 characters.
3. **Embed.** The Sentence Transformers model all-MiniLM-L6-v2 turns each chunk into a vector of 384 numbers.
4. **Index.** FAISS stores the vectors. They have length 1, so the inner product equals the cosine similarity.
5. **Retrieve.** The question is embedded in the same way, and the 4 closest chunks are returned. The chunk after the best match is added, because an explanation often continues there.
6. **Generate.** The language model receives the question and these passages. It must use only these passages and cite them.

A follow-up such as "When was it introduced?" is first rewritten as a full question, using the conversation history.

## Preventing unsupported answers

Three checks run on every question that uses a language model:

| Check | When | Rule |
| --- | --- | --- |
| Similarity | Before the model | Refuse below 0.25. From 0.25 to 0.40, 75% of the question's important words must be in the passages |
| Instruction | In the prompt | The model must reply NOT_IN_CHAPTER if the passages have no answer |
| Support | After the model | Refuse if fewer than half of the answer's longer words are in the passages |

## Implementation

The interface is built with Streamlit. It has PDF upload, a chat with history, references with page numbers and passages, a view of the chunks and vectors, and the evaluation results. The language model is openai/gpt-oss-120b through the Groq API, or a local model through Ollama. If the model fails, the app quotes the closest sentences from the chapter.

## Evaluation

The test has 12 questions from the chapter and 8 unrelated ones. An answer counts as correct when it contains all the expected facts. Relevance is the cosine similarity between question and answer.

| Measure | gpt-oss-120b (Groq) | No LLM (quotes) |
| --- | --- | --- |
| Right page in the top 4 | 12/12 | 12/12 |
| Right page ranked first | 12/12 | 12/12 |
| Correct answers | 12/12 | 10/12 |
| Answers with a page reference | 12/12 | 12/12 |
| Average relevance | 0.74 | 0.67 |
| Unrelated questions refused | 8/8 | 6/8 |
| Average time per question | 2.6 s | 0.3 s |

The automatic check first gave gpt-oss-120b 10/12. It rejected two correct answers because of their wording: "max(0, x)" for ReLU, and "memory-cell structures that preserve information over long time spans" for LSTM. The accepted wordings were extended, and the same saved answers were scored again.

An earlier run refused the question about vanishing and exploding gradients, because the book explains the two problems in two neighbouring chunks and only one was retrieved. Adding the chunk after the best match fixed this.

Without an LLM, the app missed part of the answer to two questions and quoted unrelated sentences for batch normalization and generative adversarial networks. These two topics are close to the chapter but not in it, so this shows why the language model is needed.

All questions and answers are in the `evaluation` folder.

## Limitations

- Questions close to the chapter's topic are the hardest to refuse, because their similarity is high.
- The settings and the test were adjusted using these same 20 questions, so new questions may give lower results.
- The model's wording changes between runs, so the score can change slightly.
- The support check compares words, not meaning. It cannot detect every wrong statement.
- Formulas lose part of their layout when the text is extracted, and figures are not read.
- Scanned PDFs need OCR first. The embedding model works best in English.
