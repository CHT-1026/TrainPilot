"""Materialize PEFT's selected embedding rows once per request without merging LoRA matrices."""
from contextlib import contextmanager


@contextmanager
def materialized_token_rows(model, adapter_name):
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    layers=[m for m in model.modules() if isinstance(m,TrainableTokensLayer)
            and adapter_name in m.token_indices]
    merged=[]
    try:
        for layer in layers:
            if layer.merged:
                raise RuntimeError("token_rows_already_merged")
            layer.merge(adapter_names=[adapter_name]);merged.append(layer)
        yield
    finally:
        for layer in reversed(merged):
            layer.unmerge()

