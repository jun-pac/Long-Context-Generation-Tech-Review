from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import time

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

from datasets import load_dataset

from .qa_prompts import build_full_context_qa_prompt


@dataclass
class HotpotExample:
    """Container for a single HotpotQA distractor example."""

    example_id: str
    question: str
    documents: List[str]
    answer: str
    retrieval_scores: Optional[List[float]] = None
    num_supporting_facts: Optional[int] = None

    @property
    def context_text(self) -> str:
        return "\n\n".join(self.documents)

    def prompt(self, include_docs: bool = True, *, include_instruction: bool = True) -> str:
        """Return the text prompt used for generation."""
        if include_docs:
            return build_full_context_qa_prompt(self.question, self.documents)
        if include_instruction:
            return build_full_context_qa_prompt(self.question, [])
        return f"Context:\n\nQuestion: {self.question}\n"


@dataclass
class QasperExample:
    """Container for a single QASPER example."""

    example_id: str
    question: str
    documents: List[str]
    answer: str
    answers: Optional[List[str]] = None
    retrieval_scores: Optional[List[float]] = None

    @property
    def context_text(self) -> str:
        return "\n\n".join(self.documents)

    def prompt(self, include_docs: bool = True, *, include_instruction: bool = True) -> str:
        if include_docs:
            return build_full_context_qa_prompt(self.question, self.documents)
        if include_instruction:
            return build_full_context_qa_prompt(self.question, [])
        return f"Context:\n\nQuestion: {self.question}\n"


def _simple_tokenize(text: str) -> List[str]:
    """Whitespace + lowercase tokenizer used for BM25."""
    return text.lower().split()


class BM25Retriever:
    """Lightweight BM25 wrapper with exclusion support."""

    def __init__(self, corpus: Sequence[str]):
        self.corpus = list(corpus)
        tokenized = [_simple_tokenize(doc) for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, k: int, *, exclude: Optional[Sequence[str]] = None) -> List[str]:
        exclude_set = set(exclude or [])
        tokens = _simple_tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked_idx = np.argsort(scores)[::-1]
        results: List[str] = []
        for idx in ranked_idx:
            doc = self.corpus[int(idx)]
            if doc in exclude_set:
                continue
            results.append(doc)
            if len(results) >= k:
                break
        return results


def _bm25_top_k(docs: Sequence[str], query: str, k: int) -> List[str]:
    """Select top-k docs from a local list using BM25 to the query."""
    bm25 = BM25Okapi([_simple_tokenize(d) for d in docs])
    scores = bm25.get_scores(_simple_tokenize(query))
    ranked = np.argsort(scores)[::-1]
    return [docs[i] for i in ranked[:k]]


def _bm25_scores(docs: Sequence[str], query: str) -> List[float]:
    if not docs:
        return []
    bm25 = BM25Okapi([_simple_tokenize(d) for d in docs])
    scores = bm25.get_scores(_simple_tokenize(query))
    return scores.tolist()


def _load_bge_m3(cache_dir: Optional[str] = None):
    model_name = "BAAI/bge-m3"
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
    model.eval()
    return model, tokenizer


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


def _encode_bge(
    texts: Sequence[str],
    *,
    model,
    tokenizer,
    batch_size: int = 16,
) -> torch.Tensor:
    embeddings: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
            emb = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
            emb = emb / emb.norm(dim=1, keepdim=True)
        embeddings.append(emb.cpu())
    if not embeddings:
        return torch.empty((0, 0))
    return torch.cat(embeddings, dim=0)


def _cosine_scores(
    question: str,
    docs: Sequence[str],
    *,
    cache_dir: Optional[str] = None,
    model=None,
    tokenizer=None,
) -> List[float]:
    """Compute dense retrieval scores using BGE-M3 (dense mode); cosine similarity in [-1,1]."""
    if not docs:
        return []
    if model is None or tokenizer is None:
        model, tokenizer = _load_bge_m3(cache_dir)
    d_emb = _encode_bge(list(docs), model=model, tokenizer=tokenizer)
    with torch.no_grad():
        q_inputs = tokenizer(question, return_tensors="pt", truncation=True)
        q_emb = _mean_pool(model(**q_inputs).last_hidden_state, q_inputs["attention_mask"])
        q_emb = q_emb / q_emb.norm(dim=1, keepdim=True)
        scores = torch.matmul(d_emb, q_emb.T).squeeze(1)
    return scores.cpu().tolist()


def _format_documents(raw_context: Iterable) -> List[str]:
    """Flatten HotpotQA context into readable paragraphs."""
    documents: List[str] = []

    if isinstance(raw_context, dict):
        titles = raw_context.get("title") or raw_context.get("titles") or []
        sentences_list = raw_context.get("sentences") or []
        pairs = zip(titles, sentences_list)
    else:
        pairs = []
        for entry in raw_context:
            if isinstance(entry, dict):
                pairs.append((entry.get("title", ""), entry.get("sentences", [])))
            else:
                # Assume list/tuple with [title, sentences, ...].
                pairs.append((entry[0], entry[1]))

    for title, sentences in pairs:
        text = " ".join(sentences)
        if title:
            documents.append(f"{title}: {text}")
        else:
            documents.append(text)
    return documents


def _count_supporting_facts(row: Dict[str, Any]) -> int:
    """
    Count supporting facts in a HotpotQA row.
    The field is typically a dict with parallel lists: {"title": [...], "sent_id": [...]}.
    """
    sf = row.get("supporting_facts")
    if isinstance(sf, dict):
        titles = sf.get("title")
        sent_ids = sf.get("sent_id")
        if isinstance(titles, list):
            return len(titles)
        if isinstance(sent_ids, list):
            return len(sent_ids)
    if isinstance(sf, list):
        return len(sf)
    return 0


def _build_hotpot_corpus(
    split: str,
    *,
    cache_dir: Optional[str],
    max_examples: Optional[int] = None,
) -> List[str]:
    """Collect a deduplicated corpus of documents from the HotpotQA split for dense retrieval expansion."""
    dataset = load_dataset("hotpot_qa", "distractor", split=split, cache_dir=cache_dir)
    corpus: List[str] = []
    seen = set()
    for idx, row in enumerate(dataset):
        docs = _format_documents(row["context"])
        for doc in docs:
            if doc not in seen:
                seen.add(doc)
                corpus.append(doc)
        if max_examples and idx + 1 >= max_examples:
            break
    return corpus


def _normalize_qasper_doc(entry: Any) -> List[str]:
    """Turn a QASPER doc entry into paragraph-level text blocks."""
    if isinstance(entry, str):
        return [entry]
    if not isinstance(entry, dict):
        return []
    pieces: List[str] = []
    title = entry.get("title") or ""
    if title:
        pieces.append(title)
    abstract = entry.get("abstract") or entry.get("abstract_text") or []
    if isinstance(abstract, str):
        abstract = [abstract]
    pieces.extend([p for p in abstract if isinstance(p, str)])
    if "paragraphs" in entry and isinstance(entry["paragraphs"], list):
        pieces.extend([p for p in entry["paragraphs"] if isinstance(p, str)])
    if "sections" in entry and isinstance(entry["sections"], list):
        for sec in entry["sections"]:
            if isinstance(sec, dict) and isinstance(sec.get("paragraphs"), list):
                pieces.extend([p for p in sec["paragraphs"] if isinstance(p, str)])
    return [p.strip() for p in pieces if isinstance(p, str) and p.strip()]


def _format_qasper_documents(example: Dict[str, Any]) -> List[str]:
    """Flatten QASPER paper structure into paragraph-level documents."""
    docs: List[str] = []
    full_text = example.get("full_text") or {}
    if isinstance(full_text, dict):
        section_names = full_text.get("section_name") or []
        paragraph_groups = full_text.get("paragraphs") or []
        for idx, paragraphs in enumerate(paragraph_groups):
            section_name = section_names[idx] if idx < len(section_names) else ""
            if not isinstance(paragraphs, list):
                continue
            for paragraph in paragraphs:
                if not isinstance(paragraph, str):
                    continue
                paragraph = paragraph.strip()
                if not paragraph:
                    continue
                docs.append(f"{section_name}: {paragraph}" if section_name else paragraph)
    if docs:
        return docs

    contexts = example.get("contexts") or example.get("context") or []
    if contexts:
        for ctx in contexts:
            docs.extend(_normalize_qasper_doc(ctx))

    if not docs:
        # Fallback to abstract/sections format
        abstract = example.get("abstract") or []
        if isinstance(abstract, str):
            abstract = [abstract]
        sections = example.get("sections") or []
        section_paras: List[str] = []
        for sec in sections:
            if isinstance(sec, dict) and isinstance(sec.get("paragraphs"), list):
                section_paras.extend([p for p in sec["paragraphs"] if isinstance(p, str)])
        docs.extend([p for p in abstract if isinstance(p, str)])
        docs.extend([p.strip() for p in section_paras if isinstance(p, str) and p.strip()])
    return docs


def _extract_qasper_questions(example: Dict[str, Any]) -> List[Tuple[str, str, str, List[str]]]:
    """
    Return list of (example_id, question, answer, answers) tuples.
    `answer` keeps the first valid answer string for compatibility.
    `answers` keeps all valid answer annotations for evaluation.
    """
    qas = example.get("qas") or example.get("questions") or []
    results: List[Tuple[str, str, str, List[str]]] = []
    if qas:
        if isinstance(qas, dict):
            # Some cached arrow rows store lists as columns inside a dict-like QA bundle.
            if isinstance(qas.get("question"), list) and isinstance(qas.get("question_id"), list):
                questions = qas.get("question") or []
                qids = qas.get("question_id") or []
                answers_list = qas.get("answers") or qas.get("answer") or []
                n = min(len(questions), len(qids), len(answers_list))
                for idx in range(n):
                    q_text = questions[idx] if isinstance(questions[idx], str) else ""
                    qid = qids[idx] if isinstance(qids[idx], str) else ""
                    all_answers = _extract_all_answer_texts(answers_list[idx])
                    ans_text = all_answers[0] if all_answers else ""
                    results.append((qid or example.get("id", ""), q_text, ans_text, all_answers))
                return results
            qas = [qas]
        for qa in qas:
            if isinstance(qa, dict):
                q_text = qa.get("question") or qa.get("question_text") or qa.get("query") or ""
                if isinstance(q_text, list):
                    q_text = q_text[0] if q_text else ""
                qid = qa.get("question_id") or qa.get("id") or qa.get("questionId") or ""
                answers = qa.get("answers") or qa.get("answer") or []
                all_answers = _extract_all_answer_texts(answers)
                ans_text = all_answers[0] if all_answers else ""
                results.append((qid or example.get("id", ""), q_text, ans_text, all_answers))
            elif isinstance(qa, str):
                results.append((example.get("id", ""), qa, "", []))
    else:
        # Single-question fallback
        q_text = example.get("question") or ""
        ans = example.get("answer") or ""
        ex_id = example.get("id", "")
        if q_text:
            all_answers = [ans] if isinstance(ans, str) and ans else []
            results.append((ex_id, q_text, ans if isinstance(ans, str) else "", all_answers))
    return results


def _extract_qasper_answer_text(answer_obj: Dict[str, Any]) -> str:
    if answer_obj.get("unanswerable") is True:
        return "Unanswerable"
    if answer_obj.get("yes_no") is not None:
        return "Yes" if answer_obj.get("yes_no") else "No"
    spans = answer_obj.get("extractive_spans") or []
    if isinstance(spans, list) and spans:
        span_texts = [s.strip() for s in spans if isinstance(s, str) and s.strip()]
        if span_texts:
            return ", ".join(span_texts)
    free_form = answer_obj.get("free_form_answer")
    if isinstance(free_form, str) and free_form.strip():
        return free_form.strip()
    return ""


def _iter_qasper_answer_objs(answers: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(answers, dict):
        if isinstance(answers.get("answer"), list):
            for item in answers["answer"]:
                if isinstance(item, dict):
                    yield item
            return
        if isinstance(answers.get("answer"), dict):
            yield answers["answer"]
            return
        yield answers
        return
    if isinstance(answers, list):
        for item in answers:
            if isinstance(item, dict):
                if isinstance(item.get("answer"), list):
                    for sub in item["answer"]:
                        if isinstance(sub, dict):
                            yield sub
                    continue
                if isinstance(item.get("answer"), dict):
                    yield item["answer"]
                else:
                    yield item


def _extract_answer_any_format(answers: Any) -> str:
    if isinstance(answers, str):
        return answers.strip()
    if isinstance(answers, list):
        for item in answers:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    return s
    for ans_obj in _iter_qasper_answer_objs(answers):
        s = _extract_qasper_answer_text(ans_obj)
        if s:
            return s
    return ""


def _extract_all_answer_texts(answers: Any) -> List[str]:
    results: List[str] = []
    if isinstance(answers, str):
        text = answers.strip()
        return [text] if text else []
    if isinstance(answers, list):
        for item in answers:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    results.append(text)
    for ans_obj in _iter_qasper_answer_objs(answers):
        text = _extract_qasper_answer_text(ans_obj)
        if text:
            results.append(text)
    deduped: List[str] = []
    seen = set()
    for text in results:
        if text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def _get_qasper_paper_id(example: Dict[str, Any], *, fallback: str) -> str:
    return (
        example.get("id")
        or example.get("paper_id")
        or example.get("paperId")
        or example.get("doc_id")
        or fallback
    )


def _dense_search_indices(
    corpus: Sequence[str],
    corpus_embs: torch.Tensor,
    query: str,
    *,
    model,
    tokenizer,
    k: int,
    exclude_texts: Optional[Sequence[str]] = None,
    exclude_paper_id: Optional[str] = None,
    paper_ids: Optional[Sequence[str]] = None,
) -> List[int]:
    if not corpus:
        return []
    with torch.no_grad():
        q_inputs = tokenizer(query, return_tensors="pt", truncation=True)
        q_emb = _mean_pool(model(**q_inputs).last_hidden_state, q_inputs["attention_mask"])
        q_emb = q_emb / q_emb.norm(dim=1, keepdim=True)
        scores = torch.matmul(corpus_embs, q_emb.T).squeeze(1)
    ranked_idx = torch.argsort(scores, descending=True).tolist()
    results: List[int] = []
    exclude_set = set(exclude_texts or [])
    for idx in ranked_idx:
        if exclude_set and corpus[int(idx)] in exclude_set:
            continue
        if exclude_paper_id and paper_ids and paper_ids[int(idx)] == exclude_paper_id:
            continue
        results.append(int(idx))
        if len(results) >= k:
            break
    return results


def _order_by_scores(
    docs: Sequence[str],
    scores: Sequence[float],
    *,
    k: Optional[int] = None,
) -> Tuple[List[str], List[float]]:
    if not docs:
        return [], []
    ranked = np.argsort(scores)[::-1]
    # ranked = np.random.permutation(len(scores)) # random order
    if k is not None:
        ranked = ranked[:k]
    ordered_docs = [docs[i] for i in ranked]
    ordered_scores = [scores[i] for i in ranked]
    return ordered_docs, ordered_scores


def _load_qasper_dataset(split: str, *, cache_dir: Optional[str]):
    candidates = ["allenai/qasper", "qasper"]
    last_err: Optional[Exception] = None
    for name in candidates:
        try:
            return load_dataset(name, split=split, cache_dir=cache_dir)
        except Exception as err:  # noqa: BLE001 - surface the most actionable error below
            last_err = err
            if "Dataset scripts are no longer supported" in str(err):
                continue
    if last_err is not None:
        message = (
            "Failed to load QASPER dataset. Tried: "
            + ", ".join(candidates)
            + ". Last error: "
            + str(last_err)
        )
        if "Dataset scripts are no longer supported" in str(last_err):
            message += (
                " | QASPER still relies on a dataset script; please use datasets<3.0.0 "
                "(e.g., pip install 'datasets<3.0.0')."
            )
        raise RuntimeError(message) from last_err
    raise RuntimeError("Failed to load QASPER dataset (no candidates succeeded).")


def _build_qasper_corpus(
    split: str,
    *,
    cache_dir: Optional[str],
    max_examples: Optional[int] = None,
) -> List[str]:
    corpus, _ = _build_qasper_corpus_with_meta(split, cache_dir=cache_dir, max_examples=max_examples)
    return corpus


def _build_qasper_corpus_with_meta(
    split: str,
    *,
    cache_dir: Optional[str],
    max_examples: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    dataset = _load_qasper_dataset(split, cache_dir=cache_dir)
    corpus: List[str] = []
    paper_ids: List[str] = []
    for idx, row in enumerate(dataset):
        paper_id = _get_qasper_paper_id(row, fallback=str(idx))
        docs = _format_qasper_documents(row)
        for doc in docs:
            corpus.append(doc)
            paper_ids.append(paper_id)
        if max_examples and idx + 1 >= max_examples:
            break
    return corpus, paper_ids


def load_hotpotqa_split(
    split: str,
    cache_dir: Optional[str] = None,
    sample: Optional[int] = None,
    *,
    doc_number: int = 10,
    retrieval_split: str = "train",
    max_corpus_examples: Optional[int] = None,
    return_stats: bool = False,
    retriever: str = "BM25",
) -> List[HotpotExample]:
    """
    Load HotpotQA distractor split and optionally subsample.

    Args:
        split: "train" or "validation".
        cache_dir: Optional HF cache dir override.
        sample: If set, truncate to the first `sample` examples for quick debugging.
        doc_number: how many documents to include in the context (must be >=10).
        retrieval_split: split used to build retrieval corpus when doc_number>10.
        max_corpus_examples: optional limit when building the retrieval corpus for speed.
        return_stats: if True, return (examples, stats) where stats includes retrieval_time_s.
        retriever: "BM25" or "BGE".
    """
    if doc_number < 10:
        raise ValueError("HotpotQA requires at least 10 documents in context (doc_number >= 10).")

    dataset = load_dataset("hotpot_qa", "distractor", split=split, cache_dir=cache_dir)
    if sample:
        dataset = dataset.select(range(min(sample, len(dataset))))

    corpus: Optional[List[str]] = None
    corpus_embs: Optional[torch.Tensor] = None
    bm25_retriever: Optional[BM25Retriever] = None
    bm25_time_s = 0.0
    dense_model = dense_tokenizer = None
    if doc_number >= 10:
        retrieval_start = time.perf_counter()
        corpus = _build_hotpot_corpus(retrieval_split, cache_dir=cache_dir, max_examples=max_corpus_examples)
        if retriever == "BGE":
            dense_model, dense_tokenizer = _load_bge_m3(cache_dir)
            corpus_embs = _encode_bge(corpus, model=dense_model, tokenizer=dense_tokenizer)
        else:
            bm25_retriever = BM25Retriever(corpus)
        bm25_time_s = time.perf_counter() - retrieval_start
    elif retriever == "BGE":
        dense_model, dense_tokenizer = _load_bge_m3(cache_dir)

    examples: List[HotpotExample] = []
    for row in dataset:
        documents = _format_documents(row["context"])
        if doc_number > len(documents):
            if corpus is None:
                raise ValueError("Retriever corpus was not initialized for HotpotQA expansion.")
            needed = doc_number - len(documents)
            if retriever == "BGE":
                if corpus_embs is None or dense_model is None or dense_tokenizer is None:
                    raise ValueError("Dense retriever was not initialized for HotpotQA expansion.")
                extra_indices = _dense_search_indices(
                    corpus,
                    corpus_embs,
                    row["question"],
                    model=dense_model,
                    tokenizer=dense_tokenizer,
                    k=needed,
                    exclude_texts=documents,
                )
                extras = [corpus[i] for i in extra_indices]
            else:
                if bm25_retriever is None:
                    raise ValueError("BM25 retriever was not initialized for HotpotQA expansion.")
                extras = bm25_retriever.search(row["question"], k=needed, exclude=documents)
            documents = documents + extras
        else:
            documents = documents[:doc_number]
        if retriever == "BGE":
            retrieval_scores = _cosine_scores(
                row["question"], documents, cache_dir=cache_dir, model=dense_model, tokenizer=dense_tokenizer
            )
        else:
            retrieval_scores = _bm25_scores(documents, row["question"])
        documents, retrieval_scores = _order_by_scores(documents, retrieval_scores)
        examples.append(
            HotpotExample(
                example_id=row["id"],
                question=row["question"],
                documents=documents,
                answer=row["answer"],
                retrieval_scores=retrieval_scores,
                num_supporting_facts=_count_supporting_facts(row),
            )
        )
    if return_stats:
        return examples, {"bm25_time_s": bm25_time_s}
    return examples


def load_qasper_split(
    split: str,
    cache_dir: Optional[str] = None,
    sample: Optional[int] = None,
    *,
    doc_number: int = 1,
    retrieval_split: str = "train",
    max_corpus_examples: Optional[int] = None,
    return_stats: bool = False,
    retriever: str = "BM25",
) -> List[QasperExample]:
    """
    Load QASPER split and optionally expand context beyond the primary document.

    Args:
        split: dataset split ("train", "validation", or "test").
        cache_dir: Optional HF cache dir override.
        sample: If set, truncate to the first `sample` papers (pre-flattening).
        doc_number: desired number of documents in context (>=0). Use 0 for the full paper context.
        retrieval_split: split used to build retrieval corpus when doc_number>1.
        max_corpus_examples: optional limit when building retrieval corpus for speed.
        return_stats: if True, return (examples, stats) where stats includes retrieval_time_s.
        retriever: "BM25" or "BGE".
    """
    if doc_number < 0:
        raise ValueError("QASPER requires doc_number >= 0. Use doc_number=0 to keep the full paper context.")

    dataset = _load_qasper_dataset(split, cache_dir=cache_dir)
    if sample:
        dataset = dataset.select(range(min(sample, len(dataset))))

    corpus: Optional[List[str]] = None
    corpus_embs: Optional[torch.Tensor] = None
    corpus_paper_ids: List[str] = []
    bm25_retriever: Optional[BM25Retriever] = None
    bm25_time_s = 0.0
    dense_model = dense_tokenizer = None

    examples: List[QasperExample] = []
    for paper_idx, paper in enumerate(dataset):
        paper_id = _get_qasper_paper_id(paper, fallback=str(paper_idx))
        paper_docs = _format_qasper_documents(paper)
        questions = _extract_qasper_questions(paper)
        for qid, question, answer, answers in questions:
            effective_doc_number = len(paper_docs) if doc_number == 0 else doc_number
            if effective_doc_number <= len(paper_docs):
                if retriever == "BGE":
                    if dense_model is None:
                        dense_model, dense_tokenizer = _load_bge_m3(cache_dir)
                    scores = _cosine_scores(
                        question, paper_docs, cache_dir=cache_dir, model=dense_model, tokenizer=dense_tokenizer
                    )
                    docs, retrieval_scores = _order_by_scores(paper_docs, scores, k=effective_doc_number)
                else:
                    in_paper = BM25Retriever(paper_docs)
                    docs = in_paper.search(question, k=effective_doc_number)
                    retrieval_scores = _bm25_scores(docs, question)
            else:
                docs = list(paper_docs)
                if corpus is None:
                    retrieval_start = time.perf_counter()
                    corpus, corpus_paper_ids = _build_qasper_corpus_with_meta(
                        retrieval_split, cache_dir=cache_dir, max_examples=max_corpus_examples
                    )
                    if retriever == "BGE":
                        dense_model, dense_tokenizer = _load_bge_m3(cache_dir)
                        corpus_embs = _encode_bge(corpus, model=dense_model, tokenizer=dense_tokenizer)
                    else:
                        bm25_retriever = BM25Retriever(corpus)
                    bm25_time_s = time.perf_counter() - retrieval_start
                needed = effective_doc_number - len(docs)
                if retriever == "BGE":
                    if corpus_embs is None or dense_model is None or dense_tokenizer is None:
                        raise ValueError("Dense retriever was not initialized for QASPER expansion.")
                    extra_indices = _dense_search_indices(
                        corpus,
                        corpus_embs,
                        question,
                        model=dense_model,
                        tokenizer=dense_tokenizer,
                        k=needed,
                        exclude_texts=docs,
                        exclude_paper_id=paper_id,
                        paper_ids=corpus_paper_ids,
                    )
                    extras = [corpus[i] for i in extra_indices]
                else:
                    if bm25_retriever is None:
                        bm25_retriever = BM25Retriever(corpus)
                    extras = bm25_retriever.search(question, k=needed, exclude=docs)
                docs = docs + extras
                if retriever == "BGE":
                    scores = _cosine_scores(
                        question, docs, cache_dir=cache_dir, model=dense_model, tokenizer=dense_tokenizer
                    )
                    docs, retrieval_scores = _order_by_scores(docs, scores)
                else:
                    retrieval_scores = _bm25_scores(docs, question)
                    docs, retrieval_scores = _order_by_scores(docs, retrieval_scores)
            examples.append(
                QasperExample(
                    example_id=qid,
                    question=question,
                    documents=docs,
                    answer=answer,
                    answers=answers,
                    retrieval_scores=retrieval_scores if paper_docs else [],
                )
            )
    if return_stats:
        return examples, {"bm25_time_s": bm25_time_s}
    return examples
