"""Runtime-only controls, separate from model and scientific sampler configuration."""

from functools import partial


def configure_runtime(model, mode="optimized"):
    """Enable bounded mask reuse and skip unused diffusion prefill projections.

    Does not change parameters, precision, dropout, attention kernels or samplers.
    Reference mode restores the previous workloads for in-process comparisons.
    """
    if mode not in ("reference", "optimized"):
        raise ValueError(f"unknown runtime: {mode}")
    enabled = mode == "optimized"
    decoders = 0
    for module in model.modules():
        if hasattr(module, "configure_mask_cache"):
            module.configure_mask_cache(32 if enabled else 0)
            decoders += 1
    model._skip_unused_prefill_logits = enabled
    return {"mode": mode, "mask_cache_entries": 32 if enabled else 0,
            "cached_decoders": decoders, "skip_unused_prefill_logits": enabled,
            "deferred_log_chunk": 64 if enabled else 1}


def configure_collators(trainer, mode="optimized"):
    """Keep BIT's datasets, samplers, loader RNG and worker settings unchanged."""
    if mode not in ("reference", "optimized"):
        raise ValueError(f"unknown runtime: {mode}")
    if mode == "optimized":
        from bit_experiments.exact_data import exact_pad_collate_fn as collate
    else:
        from utils.datasets import pad_collate_fn as collate
    for loader in (trainer.train_dataloader, trainer.val_dataloader):
        loader.collate_fn = partial(collate, model_inputs=trainer.model_inputs,
                                   **trainer.config.method.dataloader_kwargs)


def enable_gradient_checkpointing(model) -> dict:
    """Enable activation checkpointing (use_reentrant=False) on the LLM decoder layers.

    Supports both Fast-dLLM v2 (plain and packed fast_step) via `_bit_gradient_checkpointing` and
    standard HuggingFace causal LMs (Qwen2 / Aero AR) via `gradient_checkpointing_enable`.
    Does not change model weights, forward math, or random streams.
    """
    from bit_experiments.fast_dllm_v2.modeling import Fast_dLLM_QwenModel

    fast_dllm_decoders = 0
    for module in model.modules():
        if isinstance(module, Fast_dLLM_QwenModel):
            module._bit_gradient_checkpointing = True
            fast_dllm_decoders += 1
    if fast_dllm_decoders:
        return {"enabled": True, "kind": "fast_dllm", "decoders": fast_dllm_decoders, "use_reentrant": False}

    llm = getattr(model, "llm", model)
    base = llm.get_base_model() if hasattr(llm, "get_base_model") else llm
    target = getattr(base, "language_model", base)
    if not hasattr(target, "gradient_checkpointing_enable"):
        raise TypeError(f"cannot enable gradient checkpointing on {type(target).__name__}")
    target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(target, "config") and hasattr(target.config, "use_cache"):
        target.config.use_cache = False
    return {"enabled": True, "kind": "hf_causal_lm", "target": type(target).__name__, "use_reentrant": False}


