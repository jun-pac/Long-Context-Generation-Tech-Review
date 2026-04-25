from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Iterable, List

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import HotpotExample
from .eval import compute_em_f1, extract_final_answer
from .models import prepare_inputs


class TeacherLogger:
    """
    Collect top-k next-token logprobs from a teacher LM on free generation (no gold forcing).

    This prototype assumes the model is loaded on a single device (e.g., device_map="auto" -> 1 GPU).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        top_k: int = 50,
        max_length: int = 150000,
        max_new_tokens: int = 128,
        use_generate: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.use_generate = use_generate

    def _topk_from_scores(self, scores: torch.Tensor) -> List[dict]:
        logprobs = torch.log_softmax(scores, dim=-1)
        values, indices = torch.topk(logprobs, k=self.top_k, dim=-1)
        return [
            {
                "token_id": int(idx),
                "token": self.tokenizer.convert_ids_to_tokens(int(idx)),
                "logprob": float(val),
            }
            for idx, val in zip(indices.tolist(), values.tolist())
        ]

    def _topk_for_step(self, logits: torch.Tensor) -> List[dict]:
        logprobs = torch.log_softmax(logits, dim=-1)
        values, indices = torch.topk(logprobs, k=self.top_k, dim=-1)
        return [
            {
                "token_id": int(idx),
                "token": self.tokenizer.convert_ids_to_tokens(int(idx)),
                "logprob": float(val),
            }
            for idx, val in zip(indices.tolist(), values.tolist())
        ]

    def log_dataset(self, examples: Iterable[HotpotExample], output_path: str, *, debug: bool = False) -> None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        device = self.model.device  # assumes single-device load
        eos_id = self.tokenizer.eos_token_id

        metrics_sum = {"em": 0.0, "f1": 0.0}
        if not hasattr(examples, "__len__"):
            examples = list(examples)
        total = len(examples)
        seen = 0

        with output_file.open("w", encoding="utf-8") as f:
            for _, example in enumerate(examples, start=1):
                prompt = example.prompt(include_docs=True)
                enc = prepare_inputs(self.tokenizer, prompt, max_length=self.max_length, return_tensors="pt")
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                prompt_tokens = input_ids.shape[1]

                gen_ids: List[int] = []
                steps = []
                prefill_time = 0.0
                decode_time = 0.0

                if self.use_generate:
                    t_decode_start = perf_counter()
                    with torch.no_grad():
                        outputs = self.model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            pad_token_id=self.tokenizer.eos_token_id,
                            return_dict_in_generate=True,
                            output_scores=True,
                        )
                    decode_time = perf_counter() - t_decode_start
                    seq = outputs.sequences
                    gen_ids = seq[0, input_ids.shape[1] :].tolist()
                    for pos, (token_id, score) in enumerate(zip(gen_ids, outputs.scores)):
                        steps.append(
                            {
                                "position": pos,
                                "token_id": int(token_id),
                                "token": self.tokenizer.convert_ids_to_tokens(int(token_id)),
                                "top_k": self._topk_from_scores(score[0]),
                            }
                        )
                else:
                    # Prefill (prompt) timing
                    with torch.no_grad():
                        t_prefill_start = perf_counter()
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        prefill_time = perf_counter() - t_prefill_start

                    past = outputs.past_key_values
                    logits = outputs.logits[:, -1, :]

                    for idx in range(self.max_new_tokens):
                        t_step_start = perf_counter()
                        logprobs = torch.log_softmax(logits, dim=-1)
                        values, indices = torch.topk(logprobs, k=self.top_k, dim=-1)
                        next_token = torch.argmax(logprobs, dim=-1)
                        token_id = int(next_token[0].item())
                        gen_ids.append(token_id)

                        steps.append(
                            {
                                "position": idx,
                                "token_id": token_id,
                                "token": self.tokenizer.convert_ids_to_tokens(token_id),
                                "top_k": [
                                    {
                                        "token_id": int(idx_),
                                        "token": self.tokenizer.convert_ids_to_tokens(int(idx_)),
                                        "logprob": float(val_),
                                    }
                                    for idx_, val_ in zip(indices[0].tolist(), values[0].tolist())
                                ],
                            }
                        )

                        if token_id == eos_id:
                            decode_time += perf_counter() - t_step_start
                            break

                        next_ids = next_token.unsqueeze(0)  # shape [1, 1]
                        attention_mask = torch.cat(
                            [
                                attention_mask,
                                torch.ones((1, 1), device=attention_mask.device, dtype=attention_mask.dtype),
                            ],
                            dim=1,
                        )

                        with torch.no_grad():
                            outputs = self.model(
                                input_ids=next_ids,
                                attention_mask=attention_mask,
                                use_cache=True,
                                past_key_values=past,
                                logits_to_keep=1,
                            )
                        past = outputs.past_key_values
                        logits = outputs.logits[:, -1, :]
                        decode_time += perf_counter() - t_step_start

                generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                extracted = extract_final_answer(generated_text)
                em, f1 = compute_em_f1(extracted, example.answer)
                if debug:
                    print("\n--- DEBUG PROMPT ---")
                    print(prompt)
                    print("--- DEBUG GENERATED ---")
                    print(generated_text)
                    print("--- DEBUG EXTRACTED ---")
                    print(extracted)

                record = {
                    "example_id": example.example_id,
                    "question": example.question,
                    "documents": example.documents,
                    "generated_answer": generated_text,
                    "extracted_answer": extracted,
                    "answer": example.answer,
                    "steps": steps,
                    "prompt": prompt,
                    "timing": {
                        "prefill_time_s": prefill_time,
                        "decode_time_s": decode_time,
                        "total_time_s": prefill_time + decode_time,
                        "generated_tokens": len(gen_ids),
                    },
                    "metrics": {
                        "em": em,
                        "f1": f1,
                    },
                }
                f.write(json.dumps(record) + "\n")
                metrics_sum["em"] += em
                metrics_sum["f1"] += f1
                seen += 1

                em_avg = metrics_sum["em"] / seen
                f1_avg = metrics_sum["f1"] / seen
                print(f"[{seen}/{total}] prompt_tokens={prompt_tokens} | EM={em_avg:.4f} F1={f1_avg:.4f}")

        if seen > 0:
            summary = {k: v / seen for k, v in metrics_sum.items()}
            print(f"Completed {total} examples. EM={summary['em']:.4f}, F1={summary['f1']:.4f}")
