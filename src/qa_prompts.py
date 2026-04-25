from __future__ import annotations

from typing import Optional


QA_FULL_CONTEXT_INSTRUCTION = (
    "You are given context passages and a question.\n"
    "Answer using ONLY the context.\n\n"
    "Output format (STRICT):\n"
    "Final Answer: <answer>\n\n"
    "Rules:\n"
    "- Keep the answer short.\n"
    "- Output ONLY one line.\n"
    "- Start the line with `Final Answer:`.\n"
    "- Do NOT include explanations.\n"
    "- Do NOT include any other text.\n\n"
)

QA_FULL_CONTEXT_INSTRUCTION_LEGACY = (
    "You are given context passages and a question.\n"
    "Answer using ONLY the context.\n\n"
    "Output format (STRICT):\n"
    "Final Answer: <answer>\n\n"
    "Rules:\n"
    "- Output ONLY one line.\n"
    "- Do NOT include explanations.\n"
    "- Do NOT include any other text.\n\n"
)

QA_SKETCH_CONDITIONED_INSTRUCTION = (
    "You are given a question and a compact evidence sketch extracted from the retrieved context.\n"
    "The evidence sketch is only part of the context and may be incomplete.\n"
    "Use the evidence sketch as guidance for answering the question.\n"
    "You may rely on your general language knowledge, but do not claim specific retrieved facts that are not supported by the sketch.\n\n"
    "Output format (STRICT):\n"
    "Final Answer: <answer>\n\n"
    "Rules:\n"
    "- Keep the answer short.\n"
    "- Output ONLY one line.\n"
    "- Start the line with `Final Answer:`.\n"
    "- Do NOT include explanations.\n"
    "- Do NOT include any other text.\n\n"
)

QA_SKETCH_CONDITIONED_INSTRUCTION_LEGACY = (
    "You are given a question and a compact evidence sketch extracted from the retrieved context.\n"
    "The evidence sketch is only part of the context and may be incomplete.\n"
    "Use the evidence sketch as guidance for answering the question.\n"
    "You may rely on your general language knowledge, but do not claim specific retrieved facts that are not supported by the sketch.\n\n"
    "Output format (STRICT):\n"
    "Final Answer: <answer>\n\n"
    "Rules:\n"
    "- Output ONLY one line.\n"
    "- Do NOT include explanations.\n"
    "- Do NOT include any other text.\n\n"
)

QA_OUTPUT_FORMAT = "Output format (STRICT):\nFinal Answer: <answer>\n"

QA_SKETCH_HEADER = (
    "Use the following evidence sketch as context for answering the question.\n\n"
    "Evidence Sketch:\n"
)

QA_SKETCH_CONDITIONED_CITATION_SYSTEM = (
    "You are given a question and a compact evidence sketch extracted from retrieved context passages.\n"
    "The evidence sketch is only part of the context and may be incomplete.\n"
    "Use the evidence sketch as guidance for writing the answer.\n"
    "You may rely on general language knowledge for composition, but do not claim specific retrieved facts that are not supported by the sketch.\n"
    "Use bracketed document numbers like [1] or [2][3] immediately after the sentence they support.\n"
    "Rules:\n"
    "- Base factual claims on the provided evidence sketch.\n"
    "- Include citations for every sentence that contains factual claims.\n"
    "- If the answer is not supported, say: \"Answer not supported by provided documents.\" and stop.\n"
    "- Do not invent document numbers.\n"
    "- Do not write citations in prose; only append bracketed citations at sentence end.\n"
    "- Do not add role markers like \"Human:\" or \"Assistant:\".\n"
)


def build_full_context_qa_prompt(
    question: str,
    documents: list[str],
    *,
    revert_previous_prompt: bool = False,
) -> str:
    instruction = QA_FULL_CONTEXT_INSTRUCTION_LEGACY if revert_previous_prompt else QA_FULL_CONTEXT_INSTRUCTION
    doc_blocks = "\n\n".join(f"### Document {idx}\n{doc}" for idx, doc in enumerate(documents, start=1))
    suffix = f"\n\n{QA_OUTPUT_FORMAT}" if revert_previous_prompt else "\n"
    return f"{instruction}Context:\n{doc_blocks}\n\nQuestion: {question}{suffix}"


def build_sketch_conditioned_qa_prompt(
    question: str,
    evidence_sketch: Optional[str],
    *,
    revert_previous_prompt: bool = False,
) -> str:
    instruction = (
        QA_SKETCH_CONDITIONED_INSTRUCTION_LEGACY
        if revert_previous_prompt
        else QA_SKETCH_CONDITIONED_INSTRUCTION
    )
    sketch_block = f"{QA_SKETCH_HEADER}{evidence_sketch.strip()}\n\n" if evidence_sketch and evidence_sketch.strip() else ""
    suffix = f"\n\n{QA_OUTPUT_FORMAT}" if revert_previous_prompt else "\n"
    return f"{instruction}{sketch_block}Question: {question}{suffix}"


def build_query_preserving_full_context_qa_prompt(
    *,
    question: str,
    documents: list[str],
    tokenizer,
    max_length: int,
    revert_previous_prompt: bool = False,
) -> str:
    instruction = QA_FULL_CONTEXT_INSTRUCTION_LEGACY if revert_previous_prompt else QA_FULL_CONTEXT_INSTRUCTION
    full_prompt = build_full_context_qa_prompt(
        question,
        documents,
        revert_previous_prompt=revert_previous_prompt,
    )
    full_len = len(tokenizer(full_prompt, add_special_tokens=False, truncation=False).input_ids)
    if full_len <= max_length:
        return full_prompt

    prefix = f"{instruction}Context:\n"
    suffix = f"\n\nQuestion: {question}\n"
    if revert_previous_prompt:
        suffix += f"\n{QA_OUTPUT_FORMAT}"
    fixed_len = len(tokenizer(prefix + suffix, add_special_tokens=False, truncation=False).input_ids)

    if fixed_len >= max_length:
        fixed_ids = tokenizer(prefix + suffix, add_special_tokens=False, truncation=False).input_ids
        return tokenizer.decode(fixed_ids[-max_length:], skip_special_tokens=True)

    context_budget = max_length - fixed_len
    context_parts: list[str] = []
    used = 0
    for idx, doc in enumerate(documents, start=1):
        chunk = ("" if idx == 1 else "\n\n") + f"### Document {idx}\n{doc}"
        chunk_ids = tokenizer(chunk, add_special_tokens=False, truncation=False).input_ids
        chunk_len = len(chunk_ids)
        if used + chunk_len <= context_budget:
            context_parts.append(chunk)
            used += chunk_len
            continue
        remain = context_budget - used
        if remain > 0:
            context_parts.append(tokenizer.decode(chunk_ids[:remain], skip_special_tokens=True))
        break

    return prefix + "".join(context_parts) + suffix
