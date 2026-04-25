import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    HotpotExample,
    QasperExample,
    load_hotpotqa_split,
    load_qasper_split,
)
from src.eval import compute_best_em_f1, compute_em_f1, extract_final_answer
from src.fusion import FixedLambdaFusionDecoder, generate_with_single_model, normalize_learned_gate_type, normalize_rule_fusion_mode
from src.attention_gate import AttentionLinearCalibrator, AttentionRatioMLPGate, AttentionStatsGateMLP
from src.gate_kl import TokenAgnosticGateMLP
from src.models import get_model_output_device, load_causal_lm, normalize_device_map
from src.pced import PCEDContrastiveDecoder, ParallelFusionDecoder, BiParallelFusionDecoder
from src.qa_prompts import (
    QA_FULL_CONTEXT_INSTRUCTION,
    QA_FULL_CONTEXT_INSTRUCTION_LEGACY,
    QA_OUTPUT_FORMAT,
    build_full_context_qa_prompt,
    build_query_preserving_full_context_qa_prompt,
    build_query_preserving_full_context_qa_prompt_with_token_segments,
)

_QA_INSTRUCTION = QA_FULL_CONTEXT_INSTRUCTION
_QA_OUTPUT_FORMAT = QA_OUTPUT_FORMAT

_FUSION_MODE_CHOICES = [
    "weighted_sum",
    "max",
    "entropy",
    "fixed_mu",
    "contrastive",
    "contrastive_prob",
    "rule_attn_ctx_ratio",
    "rule_attn_ctx_minus_shr",
    "rule_attn_top_head_ratio",
    # legacy aliases (kept for compatibility)
    "attn_ctx_ratio",
    "attn_ctx_minus_shr",
    "attn_top_head",
]
_ATTN_RULE_FUSION_MODES = {"rule_attn_ctx_ratio", "rule_attn_ctx_minus_shr", "rule_attn_top_head_ratio"}
_ATTN_LEARNED_GATE_TYPES = {
    "attn_ratio_and_logit_topk",
    "attn_linear_weighted",
    "attn_stats_mlp_unweighted",
    "attn_ratio_mlp_weighted",
}


def _ensure_eager_attention(model, *, reason: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
            print(f"[Info] Set SLM attn_implementation='eager' ({reason}).")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[Warn] Failed to set eager attention via set_attn_implementation: {exc}")
    try:
        if hasattr(model, "config"):
            setattr(model.config, "attn_implementation", "eager")
            setattr(model.config, "_attn_implementation", "eager")
            print(f"[Info] Forced SLM config attn_implementation='eager' ({reason}).")
    except Exception as exc:  # noqa: BLE001
        print(f"[Warn] Failed to force eager attention in config: {exc}")


def _ensure_sdpa_attention(model, *, reason: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("sdpa")
            print(f"[Info] Set model attn_implementation='sdpa' ({reason}).")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[Warn] Failed to set sdpa attention via set_attn_implementation: {exc}")
    try:
        if hasattr(model, "config"):
            setattr(model.config, "attn_implementation", "sdpa")
            setattr(model.config, "_attn_implementation", "sdpa")
            print(f"[Info] Forced model config attn_implementation='sdpa' ({reason}).")
    except Exception as exc:  # noqa: BLE001
        print(f"[Warn] Failed to force sdpa attention in config: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long-context experiments on HotpotQA and QASPER.")
    parser.add_argument("--dataset", choices=["hotpotqa", "qasper"], default="hotpotqa")
    parser.add_argument(
        "--doc-number",
        type=int,
        default=10,
        help="Number of documents to include in context. For QASPER, use 0 to keep the full paper context.",
    )
    parser.add_argument("--split", default="validation", help="Dataset split.")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample size for quick runs.")
    parser.add_argument("--cache-dir", default=None, help="HF cache directory.")
    parser.add_argument(
        "--retrieval-split", default="train", help="Split used to build retrieval corpus when expanding docs."
    )
    parser.add_argument(
        "--max-corpus-examples",
        type=int,
        default=None,
        help="Optional cap on examples used when building retrieval corpus (speed/debug).",
    )
    parser.add_argument(
        "--retriever",
        choices=["BM25", "BGE"],
        default="BM25",
        help="Retriever to use when expanding docs.",
    )
    parser.add_argument("--slm-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lm-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--teacher-model", default=None, help="Optional separate teacher model id. Defaults to lm-model.")
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument(
        "--fusion-mode",
        choices=_FUSION_MODE_CHOICES,
        default="weighted_sum",
        help=(
            "Fusion mode for SLM+LM. Rule-based canonical names are: "
            "rule_attn_ctx_ratio, rule_attn_ctx_minus_shr, rule_attn_top_head_ratio. "
            "Legacy names are accepted for compatibility."
        ),
    )
    parser.add_argument(
        "--fixed-mu-target",
        type=float,
        default=None,
        help="Target mu for fixed_mu fusion: E_q[s(v)] where s(v)=SLM logit.",
    )
    parser.add_argument("--fixed-mu-lambda-min", type=float, default=0.0)
    parser.add_argument("--fixed-mu-lambda-max", type=float, default=1000.0)
    parser.add_argument("--fixed-mu-steps", type=int, default=10)
    parser.add_argument(
        "--fixed-mu-score-type",
        choices=["slm_logit", "slm_prob", "prob_diff", "logit_diff", "rank_exp"],
        default="slm_logit",
        help="Definition of s(v) used in fixed_mu mode.",
    )
    parser.add_argument(
        "--fixed-mu-rank-k",
        type=float,
        default=10.0,
        help="k constant for rank_exp score: s(v)=exp(-rank(v)/k).",
    )
    parser.add_argument("--entropy-scale", type=float, default=1.0)
    parser.add_argument(
        "--entropy-mode",
        choices=["topk", "topk_norm", "threshold"],
        default="topk_norm",
        help="Entropy calculation mode for entropy fusion.",
    )
    parser.add_argument(
        "--top-k-entropy",
        type=int,
        default=10,
        help="Top-k used for entropy calculation when mode is topk/topk_norm.",
    )
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=0.9,
        help="Cumulative probability threshold for entropy fusion (used when fusion-mode=entropy).",
    )
    parser.add_argument("--attn-rule-scale", type=float, default=8.0, help="Scale for attention-rule lambda.")
    parser.add_argument("--attn-rule-bias", type=float, default=0.0, help="Bias for attention-rule lambda.")
    parser.add_argument(
        "--attn-rule-shared-scale",
        type=float,
        default=1.0,
        help="Shared-mass coefficient for rule_attn_ctx_minus_shr.",
    )
    parser.add_argument(
        "--attn-rule-top-head-frac",
        type=float,
        default=0.1,
        help="Top-head fraction for rule_attn_top_head_ratio.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=40000)
    parser.add_argument(
        "--single-model-decoding",
        choices=["generate", "manual"],
        default="generate",
        help="Decoding path for teacher/lm/slm-only modes.",
    )
    parser.add_argument("--slm-device-map", default="auto")
    parser.add_argument("--lm-device-map", default="auto")
    parser.add_argument("--teacher-device-map", default="auto")
    parser.add_argument(
        "--placement-strategy",
        choices=["auto_disjoint", "manual"],
        default="auto_disjoint",
        help="Auto-assign disjoint GPU subsets to loaded models, or trust manual device-map flags as-is.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Usable fraction of each visible GPU for auto_disjoint placement.",
    )
    parser.add_argument(
        "--gpu-memory-reserve-gib",
        type=float,
        default=8.0,
        help="Per-GPU safety reserve in GiB for caches/fragmentation under auto_disjoint placement.",
    )
    parser.add_argument(
        "--load-weight",
        default=None,
        help="Optional .pt gate checkpoint from run_train_gate_kl.py; used for slm_lm fusion lambda.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["teacher", "slm_lm", "slm_only", "lm_only"],
        choices=["teacher", "slm_lm", "slm_only", "lm_only", "blockattention", "pced", "parallel", "bi_parallel"],
        help="Which evaluation modes to run.",
    )
    parser.add_argument(
        "--pced-beta0",
        type=float,
        default=0.75,
        help="Beta_0 coefficient for PCED contrastive fusion (used when mode includes pced).",
    )
    parser.add_argument(
        "--pced-gamma",
        type=float,
        default=2.5,
        help="Gamma coefficient for PCED contrastive fusion (used when mode includes pced).",
    )
    parser.add_argument(
        "--parallel-fusion-mode",
        choices=["weighted_sum", "max", "entropy"],
        default="weighted_sum",
        help="Fusion strategy for parallel multi-expert decoding.",
    )
    parser.add_argument("--parallel-lambda-weight", type=float, default=0.5)
    parser.add_argument("--parallel-entropy-top-k", type=int, default=10)
    parser.add_argument("--parallel-entropy-temperature", type=float, default=1.0)
    parser.add_argument(
        "--bi-fusion-mode",
        choices=["weighted_sum", "max", "entropy"],
        default="weighted_sum",
        help="Fusion strategy for Bi-parallel decoding.",
    )
    parser.add_argument("--bi-lambda-weight", type=float, default=0.5)
    parser.add_argument("--bi-entropy-top-k", type=int, default=10)
    parser.add_argument("--bi-entropy-scale", type=float, default=1.0)
    parser.add_argument(
        "--bi-allocation",
        choices=["alternate", "headtail"],
        default="alternate",
        help="How to split retrieved docs between the two LMs.",
    )
    parser.add_argument(
        "--bi-head-docs",
        type=int,
        default=None,
        help="Number of top docs to assign to LM-A when allocation=headtail (rest go to LM-B).",
    )
    parser.add_argument("--bi-device-map-a", default="auto")
    parser.add_argument("--bi-device-map-b", default="auto")
    parser.add_argument("--output", default=None, help="Optional JSONL output path.")
    parser.add_argument("--debug", action="store_true", help="Print prompts and raw generations.")
    parser.add_argument(
        "--revert-previous-prompt",
        action="store_true",
        help="Restore the pre-refactor QA prompt behavior from commit ed8c665.",
    )
    parser.add_argument(
        "--teacher-prompt-audit",
        action="store_true",
        help="Print teacher prompt construction/truncation stats for direct comparison.",
    )
    return parser.parse_args()


def _parse_model_size_billions(model_name: str) -> Optional[float]:
    match = re.search(r"(\d+(?:\.\d+)?)B\b", model_name)
    if match is None:
        return None
    return float(match.group(1))


def _single_gpu_budget_gib(*, gpu_idx: int, utilization: float, reserve_gib: float) -> float:
    total_gib = torch.cuda.get_device_properties(gpu_idx).total_memory / (1024 ** 3)
    usable_gib = min(total_gib * utilization, total_gib - reserve_gib)
    return max(usable_gib, 1.0)


def _fixed_min_required_gpus(model_name: str) -> int:
    size_b = _parse_model_size_billions(model_name)
    if size_b in {1.5, 3.0, 7.0, 14.0, 32.0}:
        return 1
    raise ValueError(
        f"Unsupported model size in {model_name!r}. Expected one of 1.5B, 3B, 7B, 14B, 32B."
    )


def _fixed_target_gpu_count(model_name: str, *, is_last: bool, available_now: int) -> int:
    size_b = _parse_model_size_billions(model_name)
    if size_b in {1.5, 3.0, 7.0}:
        return 1
    if size_b == 14.0:
        return available_now if is_last else 2
    if size_b == 32.0:
        return available_now
    raise ValueError(
        f"Unsupported model size in {model_name!r}. Expected one of 1.5B, 3B, 7B, 14B, 32B."
    )


def _auto_assign_device_maps(args: argparse.Namespace, gpu_count: int) -> dict[str, Optional[dict]]:
    if gpu_count <= 0:
        return {}

    auto_like = {"auto", "balanced", "balanced_low_0", "sequential"}

    requests = []

    def add_request(field: str, model_name: str, enabled: bool) -> None:
        if not enabled:
            return
        requested_map = getattr(args, field)
        if requested_map not in auto_like:
            return
        requests.append(
            {
                "field": field,
                "model_name": model_name,
                "requested_map": requested_map,
                "assigned_gpus": 0,
                "min_required_gpus": _fixed_min_required_gpus(model_name),
            }
        )

    utilization = float(args.gpu_memory_utilization)
    reserve_gib = float(args.gpu_memory_reserve_gib)
    per_gpu_budget_gib = min(
        _single_gpu_budget_gib(gpu_idx=i, utilization=utilization, reserve_gib=reserve_gib)
        for i in range(gpu_count)
    )

    add_request("slm_device_map", args.slm_model, any(mode in args.modes for mode in ("slm_lm", "slm_only")))
    add_request(
        "lm_device_map",
        args.lm_model,
        any(mode in args.modes for mode in ("slm_lm", "lm_only", "pced", "parallel", "bi_parallel")),
    )
    add_request("teacher_device_map", args.teacher_model or args.lm_model, "teacher" in args.modes)

    if not requests:
        return {}

    required_total = sum(item["min_required_gpus"] for item in requests)
    if required_total > gpu_count:
        summary = ", ".join(
            f"{item['field']}:{item['model_name']} needs at least {item['min_required_gpus']} GPU(s)" for item in requests
        )
        raise RuntimeError(
            f"Auto placement cannot fit requested models on {gpu_count} visible GPU(s) with "
            f"~{per_gpu_budget_gib:.1f} GiB usable per GPU. {summary}"
        )

    assignments = {}
    cursor = 0
    for idx, item in enumerate(requests):
        reserve_for_later = sum(later["min_required_gpus"] for later in requests[idx + 1 :])
        available_now = gpu_count - cursor - reserve_for_later
        if available_now < item["min_required_gpus"]:
            raise RuntimeError(
                f"Auto placement failed for {item['field']}={item['model_name']}: "
                f"available_now={available_now} < min_required={item['min_required_gpus']}."
            )
        assigned_count = _fixed_target_gpu_count(
            item["model_name"],
            is_last=idx == len(requests) - 1,
            available_now=available_now,
        )
        item["assigned_gpus"] = assigned_count
        assigned = list(range(cursor, cursor + item["assigned_gpus"]))
        cursor += item["assigned_gpus"]
        if len(assigned) == 1:
            resolved_map = f"cuda:{assigned[0]}"
            max_memory = None
        else:
            resolved_map = "balanced"
            max_memory = {gpu_idx: f"{per_gpu_budget_gib:.0f}GiB" for gpu_idx in assigned}
        setattr(args, item["field"], resolved_map)
        assignments[item["field"]] = max_memory
        print(
            f"[Info] Auto placement {item['field']} model={item['model_name']} "
            f"requested={item['requested_map']} assigned_gpus={assigned} device_map={resolved_map} "
            f"per_gpu_budget_gib={per_gpu_budget_gib:.1f}"
        )
    return assignments


def _prepare_devices(args: argparse.Namespace) -> None:
    args._model_max_memory = {}
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        args.slm_device_map = normalize_device_map(args.slm_device_map, gpu_count)
        args.lm_device_map = normalize_device_map(args.lm_device_map, gpu_count)
        args.teacher_device_map = normalize_device_map(args.teacher_device_map, gpu_count)
        args.bi_device_map_a = normalize_device_map(args.bi_device_map_a, gpu_count)
        args.bi_device_map_b = normalize_device_map(args.bi_device_map_b, gpu_count)
        if args.placement_strategy == "auto_disjoint":
            args._model_max_memory = _auto_assign_device_maps(args, gpu_count)
    else:
        for field in ("slm_device_map", "lm_device_map", "teacher_device_map"):
            if getattr(args, field).startswith("cuda"):
                print(f"Warning: CUDA not available. Falling back {field} to CPU.")
                setattr(args, field, "cpu")
        for field in ("bi_device_map_a", "bi_device_map_b"):
            if getattr(args, field).startswith("cuda"):
                print(f"Warning: CUDA not available. Falling back {field} to CPU.")
                setattr(args, field, "cpu")


def _context_stats(example: Sequence[str], tokenizer) -> Dict[str, int]:
    text = "\n\n".join(example)
    tokens = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
    ).input_ids
    return {
        "doc_count": len(example),
        "context_tokens": len(tokens),
        "context_words": len(text.split()),
    }


def _prompt_token_count(prompt: str, tokenizer) -> int:
    tokens = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=False,
    ).input_ids
    return len(tokens)


def _count_prompt_doc_headers(prompt: str) -> int:
    return len(re.findall(r"(?m)^### Document \d+\s*$", prompt))


def _prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _mode_gate_weight_name(mode: str, args: argparse.Namespace) -> str:
    if mode == "slm_lm" and args.load_weight:
        return Path(args.load_weight).name
    return "none"


def _score_prediction(example, pred: str, dataset: str) -> tuple[int, float]:
    if dataset == "qasper":
        golds = getattr(example, "answers", None) or [example.answer]
        return compute_best_em_f1(pred, golds)
    return compute_em_f1(pred, example.answer)


def _timing_dict_from_result(result: object) -> Optional[Dict[str, float]]:
    if not isinstance(result, dict):
        return None
    timing = result.get("timing")
    if not isinstance(timing, dict):
        return None
    try:
        prefill = float(timing["prefill_s"])
        decode = float(timing["decode_s"])
        total = float(timing.get("total_s", prefill + decode))
    except (KeyError, TypeError, ValueError):
        return None
    return {"prefill_s": prefill, "decode_s": decode, "total_s": total}


def _warn_if_truncated(label: str, prompt: str, tokenizer, max_length: int, debug: bool) -> int:
    token_count = _prompt_token_count(prompt, tokenizer)
    if token_count > max_length and debug:
        print(
            f"[WARN] {label} prompt tokens={token_count} exceeds max_length={max_length}; inputs will be truncated."
        )
    return token_count


def _build_query_preserving_prompt(
    example,
    include_docs: bool,
    tokenizer,
    max_length: int,
    *,
    warn_label: Optional[str] = None,
    warn_on_truncation: bool = False,
) -> str:
    """
    Build prompt while preserving question/instruction and truncating only context docs when needed.
    Truncation is token-based.
    """
    revert_previous_prompt = bool(getattr(tokenizer, "_codex_revert_previous_prompt", False))
    if not include_docs:
        return build_full_context_qa_prompt(
            example.question,
            [],
            revert_previous_prompt=revert_previous_prompt,
        )
    full_prompt = build_query_preserving_full_context_qa_prompt(
        question=example.question,
        documents=example.documents,
        tokenizer=tokenizer,
        max_length=10**9,
        revert_previous_prompt=revert_previous_prompt,
    )
    full_len = _prompt_token_count(full_prompt, tokenizer)
    prompt = build_query_preserving_full_context_qa_prompt(
        question=example.question,
        documents=example.documents,
        tokenizer=tokenizer,
        max_length=max_length,
        revert_previous_prompt=revert_previous_prompt,
    )
    if warn_on_truncation:
        label = warn_label or "Prompt"
        trunc_len = _prompt_token_count(prompt, tokenizer)
        if trunc_len != full_len:
            print(
                f"[WARN] {label} prompt truncated (query-preserving): full_len={full_len} "
                f"max_length={max_length} trunc_len={trunc_len}"
            )
    return prompt


def _build_teacher_prompt_with_audit(example, *, tokenizer, max_length: int) -> tuple[str, Dict[str, object]]:
    full_prompt = build_query_preserving_full_context_qa_prompt(
        question=example.question,
        documents=example.documents,
        tokenizer=tokenizer,
        max_length=10**9,
        revert_previous_prompt=bool(getattr(tokenizer, "_codex_revert_previous_prompt", False)),
    )
    prompt = _build_query_preserving_prompt(
        example,
        include_docs=True,
        tokenizer=tokenizer,
        max_length=max_length,
        warn_label="Teacher",
        warn_on_truncation=True,
    )
    doc_headers = re.findall(r"(?m)^### Document (\d+)\s*$", prompt)
    audit = {
        "dataset": "qasper" if isinstance(example, QasperExample) else "hotpotqa",
        "full_prompt_tokens": _prompt_token_count(full_prompt, tokenizer),
        "final_prompt_tokens": _prompt_token_count(prompt, tokenizer),
        "max_length": max_length,
        "truncated": _prompt_token_count(full_prompt, tokenizer) > max_length,
        "doc_count_total": len(example.documents),
        "doc_headers_in_prompt": _count_prompt_doc_headers(prompt),
        "last_doc_index_in_prompt": int(doc_headers[-1]) if doc_headers else None,
        "question_present": f"Question: {example.question}" in prompt,
        "output_format_present": _QA_OUTPUT_FORMAT in prompt,
        "instruction_present": prompt.startswith(_QA_INSTRUCTION) or prompt.startswith(QA_FULL_CONTEXT_INSTRUCTION_LEGACY),
        "prompt_sha256": _prompt_sha256(prompt),
        "prompt_head": prompt[:500],
        "prompt_tail": prompt[-500:],
    }
    return prompt, audit


def _print_context_stats(
    idx: int, total: int, stats: Dict[str, int], num_supporting_facts: Optional[int] = None
) -> None:
    if num_supporting_facts is None:
        print(
            f"[{idx}/{total}] docs={stats['doc_count']} tokens={stats['context_tokens']} words={stats['context_words']}"
        )
        return
    hop = "onehop" if num_supporting_facts <= 1 else "multihop"
    print(
        f"[{idx}/{total}] docs={stats['doc_count']} tokens={stats['context_tokens']} "
        f"words={stats['context_words']} supporting_facts={num_supporting_facts} hop={hop}"
    )


def _print_debug_generation(mode: str, example, raw_text: str, extracted: Optional[str] = None) -> None:
    print(f"\n<<<{mode} question>>>\n{example.question}")
    print(f"<<<{mode} raw>>>\n{raw_text}")
    if extracted is not None:
        print(f"<<<{mode} extracted>>>\n{extracted}")


def _run_teacher(
    model,
    tokenizer,
    example,
    max_new_tokens: int,
    max_length: int,
    debug: bool,
    use_generate: bool,
    prompt_audit: bool = False,
):
    prompt, audit = _build_teacher_prompt_with_audit(
        example,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    gen, timing = generate_with_single_model(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        use_generate=use_generate,
        return_timing=True,
    )
    extracted = extract_final_answer(gen)
    if prompt_audit:
        print(f"\n<<<Teacher Prompt Audit>>>\n{json.dumps(audit, indent=2)}")
    if debug:
        _print_debug_generation("Teacher", example, gen, extracted)
    em, f1 = compute_em_f1(extracted, example.answer)
    return {
        "text": gen,
        "extracted": extracted,
        "em": em,
        "f1": f1,
        "prompt_audit": audit,
        "timing": {"prefill_s": timing.prefill_s, "decode_s": timing.decode_s, "total_s": timing.total_s},
    }


def _run_slm_only(
    model,
    tokenizer,
    example,
    max_new_tokens: int,
    max_length: int,
    debug: bool,
    use_generate: bool,
):
    prompt = _build_query_preserving_prompt(
        example,
        include_docs=True,
        tokenizer=tokenizer,
        max_length=max_length,
        warn_label="SLM",
        warn_on_truncation=True,
    )
    gen, timing = generate_with_single_model(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        use_generate=use_generate,
        return_timing=True,
    )
    extracted = extract_final_answer(gen)
    if debug:
        _print_debug_generation("SLM", example, gen, extracted)
    em, f1 = compute_em_f1(extracted, example.answer)
    return {
        "text": gen,
        "extracted": extracted,
        "em": em,
        "f1": f1,
        "timing": {"prefill_s": timing.prefill_s, "decode_s": timing.decode_s, "total_s": timing.total_s},
    }


def _build_block_attention_mask(segment_ids: Sequence[int], *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    seg = torch.tensor(segment_ids, device=device, dtype=torch.long)
    shared = seg == 0
    same_segment = seg.unsqueeze(0) == seg.unsqueeze(1)
    shared_connection = shared.unsqueeze(0) | shared.unsqueeze(1)
    allowed = same_segment | shared_connection
    allowed = torch.tril(allowed)
    blocked = torch.full((seg.numel(), seg.numel()), torch.finfo(dtype).min, device=device, dtype=dtype)
    blocked.masked_fill_(allowed, 0)
    return blocked.unsqueeze(0).unsqueeze(0)


def _build_block_attention_decode_mask(total_kv_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Generated tokens are treated as shared/query tokens, so they may attend to all prior KV positions.
    return torch.zeros((1, 1, 1, total_kv_len), device=device, dtype=dtype)


def _run_blockattention(
    model,
    tokenizer,
    example,
    max_new_tokens: int,
    max_length: int,
    debug: bool,
    use_generate: bool,
):
    prompt, segment_ids, prompt_token_ids = build_query_preserving_full_context_qa_prompt_with_token_segments(
        question=example.question,
        documents=example.documents,
        tokenizer=tokenizer,
        max_length=max_length,
        revert_previous_prompt=bool(getattr(tokenizer, "_codex_revert_previous_prompt", False)),
    )
    prompt_token_count = len(prompt_token_ids)
    if prompt_token_count != len(segment_ids):
        raise RuntimeError(f"BlockAttention tokenization mismatch: prompt_tokens={prompt_token_count} segment_ids={len(segment_ids)}")

    mask_dtype = next(model.parameters()).dtype
    block_mask = _build_block_attention_mask(segment_ids, device=torch.device("cpu"), dtype=mask_dtype)
    input_ids = torch.tensor([prompt_token_ids], dtype=torch.long)
    gen, timing = generate_with_single_model(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        use_generate=use_generate,
        attention_mask_override=block_mask,
        incremental_attention_mask_builder=_build_block_attention_decode_mask,
        input_ids_override=input_ids,
        return_timing=True,
    )
    extracted = extract_final_answer(gen)
    if debug:
        _print_debug_generation("BlockAttention", example, gen, extracted)
    em, f1 = compute_em_f1(extracted, example.answer)
    return {
        "text": gen,
        "extracted": extracted,
        "em": em,
        "f1": f1,
        "prompt_tokens": prompt_token_count,
        "visible_documents": max(segment_ids) if segment_ids else 0,
        "timing": {"prefill_s": timing.prefill_s, "decode_s": timing.decode_s, "total_s": timing.total_s},
    }


def _run_lm_only(
    model,
    tokenizer,
    example,
    max_new_tokens: int,
    max_length: int,
    debug: bool,
    use_generate: bool,
):
    prompt = _build_query_preserving_prompt(
        example,
        include_docs=False,
        tokenizer=tokenizer,
        max_length=max_length,
        warn_label="LM",
        warn_on_truncation=False,
    )
    gen, timing = generate_with_single_model(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        use_generate=use_generate,
        return_timing=True,
    )
    extracted = extract_final_answer(gen)
    if debug:
        _print_debug_generation("LM", example, gen, extracted)
    em, f1 = compute_em_f1(extracted, example.answer)
    return {
        "text": gen,
        "extracted": extracted,
        "em": em,
        "f1": f1,
        "timing": {"prefill_s": timing.prefill_s, "decode_s": timing.decode_s, "total_s": timing.total_s},
    }


def main() -> None:
    args = parse_args()
    raw_fusion_mode = str(args.fusion_mode)
    args.fusion_mode = normalize_rule_fusion_mode(raw_fusion_mode)
    if raw_fusion_mode != args.fusion_mode:
        print(f"[Info] fusion_mode alias '{raw_fusion_mode}' -> '{args.fusion_mode}'.")
    _prepare_devices(args)
    teacher_model_id = args.teacher_model or args.lm_model

    # Load models conditionally based on modes
    slm_model = slm_tok = None
    lm_model = lm_tok = None
    teacher_model = teacher_tok = None

    if any(mode in args.modes for mode in ("slm_lm", "slm_only")):
        slm_model, slm_tok = load_causal_lm(
            args.slm_model,
            cache_dir=args.cache_dir,
            device_map=args.slm_device_map,
            max_memory=args._model_max_memory.get("slm_device_map"),
        )
        setattr(slm_tok, "_codex_revert_previous_prompt", bool(args.revert_previous_prompt))
        if args.fusion_mode in _ATTN_RULE_FUSION_MODES:
            _ensure_eager_attention(slm_model, reason=f"fusion_mode={args.fusion_mode}")
    if any(mode in args.modes for mode in ("slm_lm", "lm_only", "blockattention", "pced", "parallel", "bi_parallel")):
        lm_model, lm_tok = load_causal_lm(
            args.lm_model,
            cache_dir=args.cache_dir,
            device_map=args.lm_device_map,
            max_memory=args._model_max_memory.get("lm_device_map"),
        )
        setattr(lm_tok, "_codex_revert_previous_prompt", bool(args.revert_previous_prompt))
        if "blockattention" in args.modes:
            _ensure_sdpa_attention(lm_model, reason="blockattention custom mask")
    if "teacher" in args.modes:
        teacher_model, teacher_tok = load_causal_lm(
            teacher_model_id,
            cache_dir=args.cache_dir,
            device_map=args.teacher_device_map,
            max_memory=args._model_max_memory.get("teacher_device_map"),
        )
        setattr(teacher_tok, "_codex_revert_previous_prompt", bool(args.revert_previous_prompt))

    def _prompt_builder(example, include_docs: bool, tokenizer):
        return _build_query_preserving_prompt(
            example,
            include_docs=include_docs,
            tokenizer=tokenizer,
            max_length=args.max_length,
            warn_label="Decoder-SLM" if include_docs else "Decoder-LM",
            warn_on_truncation=include_docs,
        )

    decoder = None
    if "slm_lm" in args.modes:
        if args.fusion_mode == "fixed_mu" and args.fixed_mu_target is None:
            raise ValueError("--fixed-mu-target is required when --fusion-mode fixed_mu.")
        learned_gate = None
        learned_gate_top_k = args.top_k_entropy
        learned_gate_type = "logit_topk"
        if args.load_weight:
            ckpt = torch.load(args.load_weight, map_location="cpu")
            if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
                raise ValueError(f"Invalid gate checkpoint format: {args.load_weight}")
            ckpt_cfg = ckpt.get("config", {})
            learned_gate_type = normalize_learned_gate_type(str(ckpt_cfg.get("gate_feature_type", "logit_topk")))
            hidden_dim = int(ckpt_cfg.get("hidden_dim", 64))
            gate_mlp_layers = int(ckpt_cfg.get("gate_mlp_layers", 1))
            ckpt_fusion_mode = str(ckpt_cfg.get("fusion_mode", "weighted_sum"))
            if ckpt_fusion_mode != args.fusion_mode:
                raise ValueError(
                    f"Gate checkpoint fusion_mode={ckpt_fusion_mode!r} is incompatible with current fusion_mode={args.fusion_mode!r}."
                )
            if args.fusion_mode in {"contrastive", "contrastive_prob"} and learned_gate_type != "logit_topk":
                raise ValueError("Contrastive fusion modes currently support only learned_gate_type='logit_topk'.")
            if learned_gate_type in _ATTN_LEARNED_GATE_TYPES and slm_model is not None:
                _ensure_eager_attention(slm_model, reason=f"learned_gate_type={learned_gate_type}")
            if learned_gate_type == "attn_linear_weighted":
                num_layers = int(ckpt_cfg["num_layers"])
                num_heads = int(ckpt_cfg["num_heads"])
                learned_gate = AttentionLinearCalibrator(num_layers=num_layers, num_heads=num_heads)
            elif learned_gate_type == "attn_ratio_and_logit_topk":
                learned_gate_top_k = int(ckpt_cfg.get("gate_top_k", learned_gate_top_k))
                learned_gate = TokenAgnosticGateMLP(
                    input_dim=2 * learned_gate_top_k + 1,
                    hidden_dim=hidden_dim,
                    mlp_layers=gate_mlp_layers,
                )
            elif learned_gate_type == "attn_ratio_mlp_weighted":
                num_layers = int(ckpt_cfg["num_layers"])
                num_heads = int(ckpt_cfg["num_heads"])
                learned_gate = AttentionRatioMLPGate(
                    num_layers=num_layers,
                    num_heads=num_heads,
                    hidden_dim=hidden_dim,
                    mlp_layers=gate_mlp_layers,
                )
            elif learned_gate_type == "attn_stats_mlp_unweighted":
                input_dim = int(ckpt_cfg.get("attn_feature_dim", 10))
                learned_gate = AttentionStatsGateMLP(
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    mlp_layers=gate_mlp_layers,
                )
            else:
                learned_gate_top_k = int(ckpt_cfg.get("gate_top_k", learned_gate_top_k))
                learned_gate = TokenAgnosticGateMLP(
                    input_dim=2 * learned_gate_top_k,
                    hidden_dim=hidden_dim,
                    mlp_layers=gate_mlp_layers,
                )
            learned_gate.load_state_dict(ckpt["state_dict"])
            gate_device = (
                get_model_output_device(lm_model)
                if lm_model is not None
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            learned_gate = learned_gate.to(gate_device)
            learned_gate.eval()
            print(
                f"Loaded gate checkpoint: {args.load_weight} "
                f"(gate_type={learned_gate_type}, gate_top_k={learned_gate_top_k}, "
                f"hidden_dim={hidden_dim}, mlp_layers={gate_mlp_layers}, device={gate_device})"
            )
        decoder = FixedLambdaFusionDecoder(
            slm_model,
            slm_tok,
            lm_model,
            lm_tok,
            slm_base_model=slm_model,
            slm_base_tokenizer=slm_tok,
            lambda_weight=args.lambda_weight,
            fusion_mode=args.fusion_mode,
            entropy_scale=args.entropy_scale,
            entropy_mode=args.entropy_mode,
            top_k_entropy=args.top_k_entropy,
            entropy_threshold=args.entropy_threshold,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            prompt_builder=_prompt_builder,
            learned_gate=learned_gate,
            learned_gate_top_k=learned_gate_top_k,
            learned_gate_type=learned_gate_type,
            fixed_mu_target=args.fixed_mu_target,
            fixed_mu_lambda_min=args.fixed_mu_lambda_min,
            fixed_mu_lambda_max=args.fixed_mu_lambda_max,
            fixed_mu_steps=args.fixed_mu_steps,
            fixed_mu_score_type=args.fixed_mu_score_type,
            fixed_mu_rank_k=args.fixed_mu_rank_k,
            attn_rule_scale=args.attn_rule_scale,
            attn_rule_bias=args.attn_rule_bias,
            attn_rule_shared_scale=args.attn_rule_shared_scale,
            attn_rule_top_head_frac=args.attn_rule_top_head_frac,
        )
    pced_decoder = None
    if "pced" in args.modes:
        pced_decoder = PCEDContrastiveDecoder(
            lm_model,
            lm_tok,
            beta0=args.pced_beta0,
            gamma=args.pced_gamma,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            prompt_builder=_prompt_builder,
        )
    bi_decoder = None
    lm_a = lm_b = None
    if "bi_parallel" in args.modes:
        lm_a, tok_a = load_causal_lm(
            args.lm_model, cache_dir=args.cache_dir, device_map=args.bi_device_map_a
        )
        lm_b, tok_b = load_causal_lm(
            args.lm_model, cache_dir=args.cache_dir, device_map=args.bi_device_map_b
        )
        bi_decoder = BiParallelFusionDecoder(
            lm_a,
            lm_b,
            tok_a,  # tokenizers identical
            fusion_mode=args.bi_fusion_mode,
            lambda_weight=args.bi_lambda_weight,
            entropy_top_k=args.bi_entropy_top_k,
            entropy_scale=args.bi_entropy_scale,
            allocation=args.bi_allocation,
            head_docs_for_a=args.bi_head_docs,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            prompt_builder=_prompt_builder,
        )
    parallel_decoder = None
    if "parallel" in args.modes:
        parallel_decoder = ParallelFusionDecoder(
            lm_model,
            lm_tok,
            fusion_mode=args.parallel_fusion_mode,
            lambda_weight=args.parallel_lambda_weight,
            entropy_top_k=args.parallel_entropy_top_k,
            entropy_temperature=args.parallel_entropy_temperature,
            use_generate=args.single_model_decoding == "generate",
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            prompt_builder=_prompt_builder,
        )

    # Load dataset + optional BM25 preprocessing
    preprocess_start = time.perf_counter()
    if args.dataset == "hotpotqa":
        examples, preprocess_stats = load_hotpotqa_split(
            args.split,
            cache_dir=args.cache_dir,
            sample=args.sample,
            doc_number=args.doc_number,
            retrieval_split=args.retrieval_split,
            max_corpus_examples=args.max_corpus_examples,
            return_stats=True,
            retriever=args.retriever,
        )
    else:
        examples, preprocess_stats = load_qasper_split(
            args.split,
            cache_dir=args.cache_dir,
            sample=args.sample,
            doc_number=args.doc_number,
            retrieval_split=args.retrieval_split,
            max_corpus_examples=args.max_corpus_examples,
            return_stats=True,
            retriever=args.retriever,
        )
        if args.doc_number == 0:
            print("[Info] QASPER doc_number=0: using full paper context (no document cap).")
        print("[Info] QASPER evaluation uses best-over-reference answer EM/F1; evidence F1 is not computed here.")
    preprocess_time_s = time.perf_counter() - preprocess_start
    bm25_time_s = preprocess_stats.get("bm25_time_s", 0.0)
    print(f"Preprocessing time: {preprocess_time_s:.2f}s | Retrieval build: {bm25_time_s:.2f}s")

    totals = {mode: {"em": 0.0, "f1": 0.0} for mode in args.modes}
    timing_totals = {mode: {"prefill_s": 0.0, "decode_s": 0.0, "total_s": 0.0, "count": 0} for mode in args.modes}
    sf_breakdown: Dict[str, Dict[str, object]] = {
        mode: {
            "onehop_sum": 0.0,
            "onehop_count": 0,
            "multihop_sum": 0.0,
            "multihop_count": 0,
            "by_count": {},
        }
        for mode in args.modes
    }
    records = []
    n = len(examples)
    tokenizer_for_stats = slm_tok or lm_tok or teacher_tok
    if tokenizer_for_stats is None:
        raise RuntimeError(
            f"No tokenizer loaded for modes={args.modes}. Check mode/model loading conditions."
        )
    run_start = time.perf_counter()
    use_generate = args.single_model_decoding == "generate"

    for idx, ex in enumerate(examples, start=1):
        example_start = time.perf_counter()
        stats = _context_stats(ex.documents, tokenizer_for_stats)
        num_supporting_facts = getattr(ex, "num_supporting_facts", None)
        _print_context_stats(idx, n, stats, num_supporting_facts)

        record = {
            "example_id": ex.example_id,
            "question": ex.question,
            "answer": ex.answer,
            "doc_count": stats["doc_count"],
            "context_tokens": stats["context_tokens"],
            "context_words": stats["context_words"],
            "num_supporting_facts": num_supporting_facts,
        }

        if "teacher" in args.modes:
            teacher_out = _run_teacher(
                teacher_model,
                teacher_tok,
                ex,
                args.max_new_tokens,
                args.max_length,
                args.debug,
                use_generate,
                prompt_audit=args.teacher_prompt_audit,
            )
            teacher_out["em"], teacher_out["f1"] = _score_prediction(ex, teacher_out["extracted"], args.dataset)
            totals["teacher"]["em"] += teacher_out["em"]
            totals["teacher"]["f1"] += teacher_out["f1"]
            teacher_timing = _timing_dict_from_result(teacher_out)
            if teacher_timing is not None:
                timing_totals["teacher"]["prefill_s"] += teacher_timing["prefill_s"]
                timing_totals["teacher"]["decode_s"] += teacher_timing["decode_s"]
                timing_totals["teacher"]["total_s"] += teacher_timing["total_s"]
                timing_totals["teacher"]["count"] += 1
            record["teacher"] = teacher_out

        if "slm_only" in args.modes:
            slm_out = _run_slm_only(
                slm_model,
                slm_tok,
                ex,
                args.max_new_tokens,
                args.max_length,
                args.debug,
                use_generate,
            )
            slm_out["em"], slm_out["f1"] = _score_prediction(ex, slm_out["extracted"], args.dataset)
            totals["slm_only"]["em"] += slm_out["em"]
            totals["slm_only"]["f1"] += slm_out["f1"]
            slm_timing = _timing_dict_from_result(slm_out)
            if slm_timing is not None:
                timing_totals["slm_only"]["prefill_s"] += slm_timing["prefill_s"]
                timing_totals["slm_only"]["decode_s"] += slm_timing["decode_s"]
                timing_totals["slm_only"]["total_s"] += slm_timing["total_s"]
                timing_totals["slm_only"]["count"] += 1
            record["slm_only"] = slm_out

        if "blockattention" in args.modes:
            block_out = _run_blockattention(
                lm_model,
                lm_tok,
                ex,
                args.max_new_tokens,
                args.max_length,
                args.debug,
                use_generate,
            )
            block_out["em"], block_out["f1"] = _score_prediction(ex, block_out["extracted"], args.dataset)
            totals["blockattention"]["em"] += block_out["em"]
            totals["blockattention"]["f1"] += block_out["f1"]
            block_timing = _timing_dict_from_result(block_out)
            if block_timing is not None:
                timing_totals["blockattention"]["prefill_s"] += block_timing["prefill_s"]
                timing_totals["blockattention"]["decode_s"] += block_timing["decode_s"]
                timing_totals["blockattention"]["total_s"] += block_timing["total_s"]
                timing_totals["blockattention"]["count"] += 1
            record["blockattention"] = block_out

        if "lm_only" in args.modes:
            lm_out = _run_lm_only(
                lm_model,
                lm_tok,
                ex,
                args.max_new_tokens,
                args.max_length,
                args.debug,
                use_generate,
            )
            lm_out["em"], lm_out["f1"] = _score_prediction(ex, lm_out["extracted"], args.dataset)
            totals["lm_only"]["em"] += lm_out["em"]
            totals["lm_only"]["f1"] += lm_out["f1"]
            lm_timing = _timing_dict_from_result(lm_out)
            if lm_timing is not None:
                timing_totals["lm_only"]["prefill_s"] += lm_timing["prefill_s"]
                timing_totals["lm_only"]["decode_s"] += lm_timing["decode_s"]
                timing_totals["lm_only"]["total_s"] += lm_timing["total_s"]
                timing_totals["lm_only"]["count"] += 1
            record["lm_only"] = lm_out

        if "slm_lm" in args.modes and decoder is not None:
            fused = decoder.decode(ex)
            fused_extracted = extract_final_answer(fused.text)
            if args.debug:
                _print_debug_generation("SLM+LM", ex, fused.text, fused_extracted)
            em, f1 = _score_prediction(ex, fused_extracted, args.dataset)
            totals["slm_lm"]["em"] += em
            totals["slm_lm"]["f1"] += f1
            lambda_stats = fused.lambda_stats if args.fusion_mode == "fixed_mu" else None
            if fused.timing is not None:
                timing_totals["slm_lm"]["prefill_s"] += float(fused.timing.prefill_s)
                timing_totals["slm_lm"]["decode_s"] += float(fused.timing.decode_s)
                timing_totals["slm_lm"]["total_s"] += float(fused.timing.total_s)
                timing_totals["slm_lm"]["count"] += 1
            record["slm_lm"] = {
                "text": fused.text,
                "extracted": fused_extracted,
                "em": em,
                "f1": f1,
                "terminated": fused.terminated_early,
                "lambda_stats": lambda_stats,
                "timing": (
                    {
                        "prefill_s": float(fused.timing.prefill_s),
                        "decode_s": float(fused.timing.decode_s),
                        "total_s": float(fused.timing.total_s),
                    }
                    if fused.timing is not None
                    else None
                ),
            }
            if args.fusion_mode == "fixed_mu" and lambda_stats is not None:
                print(
                    f"[fixed_mu][{idx}/{n}] mode=slm_lm gate_weight={_mode_gate_weight_name('slm_lm', args)} "
                    f"lambda_avg={lambda_stats['avg']:.6f} "
                    f"lambda_min={lambda_stats['min']:.6f} lambda_max={lambda_stats['max']:.6f} "
                    f"steps={int(lambda_stats['steps'])}"
                )

        if "pced" in args.modes and pced_decoder is not None:
            pced_out = pced_decoder.decode(ex, retrieval_scores=getattr(ex, "retrieval_scores", None))
            pced_out["em"], pced_out["f1"] = _score_prediction(ex, pced_out["extracted"], args.dataset)
            totals["pced"]["em"] += pced_out["em"]
            totals["pced"]["f1"] += pced_out["f1"]
            pced_timing = _timing_dict_from_result(pced_out)
            if pced_timing is not None:
                timing_totals["pced"]["prefill_s"] += pced_timing["prefill_s"]
                timing_totals["pced"]["decode_s"] += pced_timing["decode_s"]
                timing_totals["pced"]["total_s"] += pced_timing["total_s"]
                timing_totals["pced"]["count"] += 1
            record["pced"] = pced_out
            if args.debug:
                _print_debug_generation("PCED", ex, pced_out["text"], pced_out["extracted"])

        if "bi_parallel" in args.modes and bi_decoder is not None:
            bi_out = bi_decoder.decode(ex)
            bi_out["em"], bi_out["f1"] = _score_prediction(ex, bi_out["extracted"], args.dataset)
            totals["bi_parallel"]["em"] += bi_out["em"]
            totals["bi_parallel"]["f1"] += bi_out["f1"]
            bi_timing = _timing_dict_from_result(bi_out)
            if bi_timing is not None:
                timing_totals["bi_parallel"]["prefill_s"] += bi_timing["prefill_s"]
                timing_totals["bi_parallel"]["decode_s"] += bi_timing["decode_s"]
                timing_totals["bi_parallel"]["total_s"] += bi_timing["total_s"]
                timing_totals["bi_parallel"]["count"] += 1
            record["bi_parallel"] = bi_out
            if args.debug:
                _print_debug_generation("Bi-parallel", ex, bi_out["text"], bi_out["extracted"])

        if "parallel" in args.modes and parallel_decoder is not None:
            parallel_out = parallel_decoder.decode(ex)
            parallel_out["em"], parallel_out["f1"] = _score_prediction(ex, parallel_out["extracted"], args.dataset)
            totals["parallel"]["em"] += parallel_out["em"]
            totals["parallel"]["f1"] += parallel_out["f1"]
            parallel_timing = _timing_dict_from_result(parallel_out)
            if parallel_timing is not None:
                timing_totals["parallel"]["prefill_s"] += parallel_timing["prefill_s"]
                timing_totals["parallel"]["decode_s"] += parallel_timing["decode_s"]
                timing_totals["parallel"]["total_s"] += parallel_timing["total_s"]
                timing_totals["parallel"]["count"] += 1
            record["parallel"] = parallel_out
            if args.debug:
                _print_debug_generation("Parallel", ex, parallel_out["text"], parallel_out["extracted"])

        example_time_s = time.perf_counter() - example_start
        record["example_time_s"] = example_time_s
        record["elapsed_time_s"] = time.perf_counter() - run_start
        records.append(record)

        if args.debug:
            print("<<<Gold answer>>>", ex.answer)

        progress = []
        for mode in args.modes:
            mode_result = record.get(mode, {})
            if isinstance(mode_result, dict) and "f1" in mode_result and num_supporting_facts is not None:
                f1_cur = float(mode_result.get("f1", 0.0))
                mode_sf = sf_breakdown[mode]
                by_count = mode_sf["by_count"]
                if num_supporting_facts <= 1:
                    mode_sf["onehop_sum"] += f1_cur
                    mode_sf["onehop_count"] += 1
                else:
                    mode_sf["multihop_sum"] += f1_cur
                    mode_sf["multihop_count"] += 1
                bucket = by_count.setdefault(num_supporting_facts, {"sum": 0.0, "count": 0})
                bucket["sum"] += f1_cur
                bucket["count"] += 1
            mode_result = record.get(mode, {})
            em_cur = mode_result.get("em", 0.0)
            f1_cur = mode_result.get("f1", 0.0)
            em_avg = totals[mode]["em"] / idx
            f1_avg = totals[mode]["f1"] / idx
            progress.append(
                f"mode={mode} gate_weight={_mode_gate_weight_name(mode, args)} "
                f"em={em_cur:.4f} f1={f1_cur:.4f} | avg_em={em_avg:.4f} avg_f1={f1_avg:.4f}"
            )
        progress.append(f"elapsed={record['elapsed_time_s']:.1f}s")
        print(" | ".join(progress))

    # Summary
    summary = {}
    for mode in args.modes:
        mode_summary = {"em": totals[mode]["em"] / n, "f1": totals[mode]["f1"] / n}
        timing_count = int(timing_totals[mode]["count"])
        if timing_count > 0:
            mode_summary["avg_timing_s"] = {
                "prefill_s": timing_totals[mode]["prefill_s"] / timing_count,
                "decode_s": timing_totals[mode]["decode_s"] / timing_count,
                "total_s": timing_totals[mode]["total_s"] / timing_count,
                "count": timing_count,
            }
        summary[mode] = mode_summary
    sf_summary: Dict[str, Dict[str, object]] = {}
    for mode in args.modes:
        mode_sf = sf_breakdown[mode]
        onehop_count = int(mode_sf["onehop_count"])
        multihop_count = int(mode_sf["multihop_count"])
        by_count = mode_sf["by_count"]
        sf_summary[mode] = {
            "onehop_f1": (mode_sf["onehop_sum"] / onehop_count) if onehop_count > 0 else None,
            "onehop_count": onehop_count,
            "multihop_f1": (mode_sf["multihop_sum"] / multihop_count) if multihop_count > 0 else None,
            "multihop_count": multihop_count,
            "f1_by_supporting_facts": {
                str(k): {
                    "f1": (v["sum"] / v["count"]) if v["count"] > 0 else None,
                    "count": v["count"],
                }
                for k, v in sorted(by_count.items(), key=lambda item: item[0])
            },
        }
    summary["supporting_facts"] = sf_summary

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
            f.write(json.dumps({"summary": summary}) + "\n")
        print("Summary written to", out_path)
    else:
        print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
