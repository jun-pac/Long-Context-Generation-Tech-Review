from __future__ import annotations

import re
import string
from typing import Dict, Sequence, Tuple


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def _normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation/articles/extra whitespace."""
    text = text.lower()
    text = _ARTICLES.sub(" ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = " ".join(text.split())
    return text


_FINAL_ANSWER = re.compile(r"final answer:\s*(.*)", re.IGNORECASE)
_ANSWER_STOP_MARKERS = (
    "<|endoftext|>",
    "<|im_end|>",
    "</s>",
    "Human:",
    "Assistant:",
    "User:",
    "\nQuestion:",
    "\nContext:",
    "\nDocument:",
)


def extract_final_answer(text: str) -> str:
    """Extract the answer line following 'Final Answer:' when present."""
    match = _FINAL_ANSWER.search(text)
    pred = match.group(1).strip() if match else text.strip()
    pred = pred.split("\n")[0].strip()
    for marker in _ANSWER_STOP_MARKERS:
        if marker in pred:
            pred = pred.split(marker, 1)[0].strip()
    return pred


def compute_em_f1(pred: str, gold: str) -> Tuple[int, float]:
    """Return (EM, F1) for a single prediction."""
    norm_pred = _normalize_answer(pred)
    norm_gold = _normalize_answer(gold)
    em = int(norm_pred == norm_gold)

    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    if not pred_tokens and not gold_tokens:
        return em, 1.0
    if not pred_tokens or not gold_tokens:
        return em, 0.0

    # Count overlap
    common = {}
    for tok in pred_tokens:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in gold_tokens:
        if common.get(tok, 0) > 0:
            overlap += 1
            common[tok] -= 1
    precision = overlap / len(pred_tokens) if pred_tokens else 0.0
    recall = overlap / len(gold_tokens) if gold_tokens else 0.0
    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    return em, f1


def compute_best_em_f1(pred: str, golds: Sequence[str]) -> Tuple[int, float]:
    """Return best (EM, F1) over multiple gold references."""
    if not golds:
        return compute_em_f1(pred, "")
    best_em = 0
    best_f1 = 0.0
    for gold in golds:
        em, f1 = compute_em_f1(pred, gold)
        if f1 > best_f1 or (f1 == best_f1 and em > best_em):
            best_em = em
            best_f1 = f1
    return best_em, best_f1


def aggregate_metrics(counts: Dict[str, Dict[str, float]], total: int) -> Dict[str, float]:
    """Average metric dict given metric sums and total examples."""
    return {name: vals["sum"] / total for name, vals in counts.items()}
