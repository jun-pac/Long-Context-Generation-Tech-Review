from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .models import prepare_inputs


def _topk_probs(logits: torch.Tensor, k: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    logprobs = torch.log_softmax(logits, dim=-1)
    values, indices = torch.topk(logprobs, k=k, dim=-1)
    probs = torch.exp(values)
    return probs.squeeze(0), indices.squeeze(0)


def _entropy_from_topk(probs: torch.Tensor) -> float:
    # probs shape: [k]
    entropy = -(probs * (probs + 1e-12).log()).sum()
    return float(entropy)


def _gap_top1_top2(probs: torch.Tensor) -> float:
    if probs.numel() < 2:
        return 0.0
    return float(probs[0] - probs[1])


def extract_features_from_logits(logits: torch.Tensor, k: int = 10) -> List[float]:
    probs, _ = _topk_probs(logits, k=k)
    entropy = _entropy_from_topk(probs)
    top1 = float(probs[0]) if probs.numel() > 0 else 0.0
    gap = _gap_top1_top2(probs)
    return [entropy, top1, gap]


class GateNet(nn.Module):
    """Tiny linear gate: lambda = sigmoid(Wx + b)."""

    def __init__(self, input_dim: int = 6) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(x))


@dataclass
class GateFusionResult:
    text: str
    generated_token_ids: List[int]
    terminated_early: bool


class GateFusionDecoder:
    """Fusion decoder that uses a learned gate network to compute lambda per step."""

    def __init__(
        self,
        slm_model: PreTrainedModel,
        slm_tokenizer: PreTrainedTokenizerBase,
        lm_model: PreTrainedModel,
        lm_tokenizer: PreTrainedTokenizerBase,
        gate_net: GateNet,
        *,
        max_new_tokens: int = 128,
        max_length: int = 4096,
        top_k_feats: int = 10,
    ) -> None:
        self.slm_model = slm_model
        self.slm_tokenizer = slm_tokenizer
        self.lm_model = lm_model
        self.lm_tokenizer = lm_tokenizer
        self.gate_net = gate_net
        self.max_new_tokens = max_new_tokens
        self.max_length = max_length
        self.top_k_feats = top_k_feats

    def decode(self, prompt_with_docs: str, prompt_query_only: str) -> GateFusionResult:
        slm_inputs = prepare_inputs(self.slm_tokenizer, prompt_with_docs, max_length=self.max_length, return_tensors="pt")
        lm_inputs = prepare_inputs(self.lm_tokenizer, prompt_query_only, max_length=self.max_length, return_tensors="pt")

        slm_ids = slm_inputs["input_ids"].to(self.slm_model.device)
        slm_mask = slm_inputs["attention_mask"].to(self.slm_model.device)
        lm_ids = lm_inputs["input_ids"].to(self.lm_model.device)
        lm_mask = lm_inputs["attention_mask"].to(self.lm_model.device)

        generated_ids: List[int] = []
        eos_id = self.lm_tokenizer.eos_token_id
        terminated = False

        for _ in range(self.max_new_tokens):
            with torch.no_grad():
                slm_out = self.slm_model(input_ids=slm_ids, attention_mask=slm_mask)
                lm_out = self.lm_model(input_ids=lm_ids, attention_mask=lm_mask)

            slm_logits = slm_out.logits[:, -1, :]
            lm_logits = lm_out.logits[:, -1, :]

            slm_feats = extract_features_from_logits(slm_logits, k=self.top_k_feats)
            lm_feats = extract_features_from_logits(lm_logits, k=self.top_k_feats)
            feats = torch.tensor([slm_feats + lm_feats], device=self.lm_model.device, dtype=torch.float)
            lambda_w = float(self.gate_net(feats).item())

            fused_logits = lambda_w * slm_logits + (1.0 - lambda_w) * lm_logits
            next_token = torch.argmax(fused_logits, dim=-1)
            token_id = int(next_token[0].item())
            generated_ids.append(token_id)

            next_token_tensor = next_token.unsqueeze(0)
            slm_ids = torch.cat([slm_ids, next_token_tensor.to(slm_ids.device)], dim=1)
            slm_mask = torch.cat(
                [slm_mask, torch.ones_like(next_token_tensor, device=slm_mask.device, dtype=slm_mask.dtype)], dim=1
            )
            lm_ids = torch.cat([lm_ids, next_token_tensor.to(lm_ids.device)], dim=1)
            lm_mask = torch.cat(
                [lm_mask, torch.ones_like(next_token_tensor, device=lm_mask.device, dtype=lm_mask.dtype)], dim=1
            )

            if token_id == eos_id:
                terminated = True
                break

        text = self.lm_tokenizer.decode(generated_ids, skip_special_tokens=True)
        return GateFusionResult(text=text, generated_token_ids=generated_ids, terminated_early=terminated)


def build_training_examples_from_teacher_log(
    log_records: List[dict],
    slm_model: PreTrainedModel,
    slm_tokenizer: PreTrainedTokenizerBase,
    lm_model: PreTrainedModel,
    lm_tokenizer: PreTrainedTokenizerBase,
    *,
    top_k_feats: int = 10,
    max_length: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For each token position in teacher-generated answers, compute features from SLM/LM logits
    under teacher forcing, and label which model assigns higher probability to the teacher token.
    """
    X: List[List[float]] = []
    y: List[float] = []

    for rec in log_records:
        prompt = rec["prompt"]
        gen_text = rec["generated_answer"]

        slm_inputs = prepare_inputs(slm_tokenizer, f"{prompt} {gen_text}", max_length=max_length, return_tensors="pt")
        lm_inputs = prepare_inputs(lm_tokenizer, f"{prompt} {gen_text}", max_length=max_length, return_tensors="pt")

        slm_ids = slm_inputs["input_ids"].to(slm_model.device)
        slm_mask = slm_inputs["attention_mask"].to(slm_model.device)
        lm_ids = lm_inputs["input_ids"].to(lm_model.device)
        lm_mask = lm_inputs["attention_mask"].to(lm_model.device)

        slm_prompt_len = prepare_inputs(slm_tokenizer, prompt, max_length=max_length, return_tensors="pt")[
            "input_ids"
        ].shape[1]
        lm_prompt_len = prepare_inputs(lm_tokenizer, prompt, max_length=max_length, return_tensors="pt")[
            "input_ids"
        ].shape[1]

        with torch.no_grad():
            slm_out = slm_model(input_ids=slm_ids, attention_mask=slm_mask)
            lm_out = lm_model(input_ids=lm_ids, attention_mask=lm_mask)

        slm_logits_all = slm_out.logits[0]
        lm_logits_all = lm_out.logits[0]

        gen_len = slm_ids.shape[1] - slm_prompt_len
        for idx in range(gen_len):
            slm_logit = slm_logits_all[slm_prompt_len + idx - 1]
            lm_logit = lm_logits_all[lm_prompt_len + idx - 1]

            slm_feats = extract_features_from_logits(slm_logit.unsqueeze(0), k=top_k_feats)
            lm_feats = extract_features_from_logits(lm_logit.unsqueeze(0), k=top_k_feats)
            feats = slm_feats + lm_feats

            slm_logprobs = torch.log_softmax(slm_logit, dim=-1)
            lm_logprobs = torch.log_softmax(lm_logit, dim=-1)
            slm_target = int(slm_ids[0, slm_prompt_len + idx].item())
            lm_target = int(lm_ids[0, lm_prompt_len + idx].item())
            slm_nll = -float(slm_logprobs[slm_target])
            lm_nll = -float(lm_logprobs[lm_target])

            label = 1.0 if slm_nll < lm_nll else 0.0
            X.append(feats)
            y.append(label)

    X_tensor = torch.tensor(X, dtype=torch.float)
    y_tensor = torch.tensor(y, dtype=torch.float).unsqueeze(1)
    return X_tensor, y_tensor


def train_gate_model(X: torch.Tensor, y: torch.Tensor, *, epochs: int = 3, lr: float = 1e-3, batch_size: int = 256) -> GateNet:
    model = GateNet(input_dim=X.shape[1]).to(X.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()
    n = X.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        X = X[perm]
        y = y[perm]
        for i in range(0, n, batch_size):
            xb = X[i : i + batch_size]
            yb = y[i : i + batch_size]
            opt.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            opt.step()
    return model
