from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


_SUPPORTED_DEVICE_MAPS = {"auto", "balanced", "balanced_low_0", "sequential", "cpu"}


def normalize_device_map(device_map: Optional[str], gpu_count: int) -> str:
    if device_map is None:
        return "auto"
    name = str(device_map).strip()
    if name in _SUPPORTED_DEVICE_MAPS:
        return name
    if name.startswith("cuda:"):
        try:
            idx = int(name.split(":", 1)[1])
        except ValueError:
            return name
        if idx >= gpu_count:
            print(f"Requested {name} but only {gpu_count} GPU(s); falling back to cuda:0.")
            return "cuda:0"
    return name


def _iter_module_devices(module) -> Iterable[torch.device]:
    if module is None:
        return ()
    try:
        params = list(module.parameters())
    except Exception:  # noqa: BLE001
        return ()
    return [param.device for param in params]


def _device_from_map_value(value) -> Optional[torch.device]:
    if isinstance(value, torch.device):
        return value
    if isinstance(value, int):
        return torch.device(f"cuda:{value}")
    if isinstance(value, str):
        if value == "disk":
            return None
        return torch.device(value)
    return None


def get_model_cuda_devices(model: PreTrainedModel) -> list[torch.device]:
    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        devices = []
        seen = set()
        for value in hf_device_map.values():
            device = _device_from_map_value(value)
            if device is None or device.type != "cuda" or device in seen:
                continue
            devices.append(device)
            seen.add(device)
        if devices:
            return devices

    devices = []
    seen = set()
    modules = [model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None]
    if hasattr(model, "get_output_embeddings"):
        modules.append(model.get_output_embeddings())
    modules.append(model)
    for module in modules:
        for device in _iter_module_devices(module):
            if device.type != "cuda" or device in seen:
                continue
            devices.append(device)
            seen.add(device)
    return devices


def get_model_input_device(model: PreTrainedModel) -> torch.device:
    if hasattr(model, "get_input_embeddings"):
        devices = list(_iter_module_devices(model.get_input_embeddings()))
        if devices:
            return devices[0]
    cuda_devices = get_model_cuda_devices(model)
    if cuda_devices:
        return cuda_devices[0]
    model_device = getattr(model, "device", None)
    if isinstance(model_device, torch.device):
        return model_device
    return next(model.parameters()).device


def get_model_output_device(model: PreTrainedModel) -> torch.device:
    if hasattr(model, "get_output_embeddings"):
        devices = list(_iter_module_devices(model.get_output_embeddings()))
        if devices:
            return devices[0]
    cuda_devices = get_model_cuda_devices(model)
    if cuda_devices:
        return cuda_devices[-1]
    model_device = getattr(model, "device", None)
    if isinstance(model_device, torch.device):
        return model_device
    return next(model.parameters()).device


def synchronize_model(model: PreTrainedModel) -> None:
    if not torch.cuda.is_available():
        return
    devices = get_model_cuda_devices(model)
    if not devices:
        device = getattr(model, "device", None)
        if isinstance(device, torch.device) and device.type == "cuda":
            devices = [device]
    for device in devices:
        torch.cuda.synchronize(device)


def describe_device_map(model: PreTrainedModel) -> str:
    hf_device_map = getattr(model, "hf_device_map", None)
    if not isinstance(hf_device_map, dict):
        return str(get_model_input_device(model))
    counts = {}
    for value in hf_device_map.values():
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{device} ({count})" for device, count in sorted(counts.items()))


def load_causal_lm(
    model_name: str,
    *,
    device_map="auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    cache_dir: Optional[str] = None,
    max_memory: Optional[dict] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM with tokenizer configured for generation."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        dtype=torch_dtype,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        max_memory=max_memory,
    )
    model.eval()
    if max_memory:
        print(f"[Info] Loading {model_name} with device_map={device_map} max_memory={max_memory}")
    print(f"[Info] Loaded {model_name} with device_map={device_map} -> {describe_device_map(model)}")
    return model, tokenizer


def prepare_inputs(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    *,
    max_length: int = 150000,
    return_tensors: str = "pt",
) -> dict:
    """Tokenize text for generation with consistent truncation/padding rules."""
    return tokenizer(
        text,
        return_tensors=return_tensors,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
