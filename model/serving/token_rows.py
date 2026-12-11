"""Inference-only selected-row patching without allocating full vocabulary matrices."""
from contextlib import contextmanager


@contextmanager
def materialized_token_rows(model, adapter_name):
    import torch
    from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    layers=[m for m in model.modules() if isinstance(m,TrainableTokensLayer)
            and adapter_name in m.token_indices]
    groups={};patched=[];marked=[]
    try:
        for layer in layers:
            if layer.merged:
                raise RuntimeError("token_rows_already_merged")
            weight=layer.get_base_layer().weight
            key=(str(weight.device),weight.data_ptr())
            indices=torch.tensor(layer.token_indices[adapter_name],device=weight.device,dtype=torch.long)
            values=layer.trainable_tokens_delta[adapter_name].detach().to(weight)
            if key in groups:
                first=groups[key]
                if not torch.equal(indices,first[1]) or not torch.equal(values,first[2]):
                    raise RuntimeError("inconsistent_tied_token_rows")
                first[3].append(layer)
            else:
                groups[key]=[weight,indices,values,[layer]]
        # PEFT merge() uses out-of-place index_copy on the entire vocabulary.
        # Patch just the selected rows, preserving the shared Parameter/storage
        # and exact pre-request values even for tied embedding/lm_head layers.
        with torch.no_grad():
            for weight,indices,values,members in groups.values():
                previous=weight.index_select(0,indices)
                patched.append((weight,indices,previous))
                weight.index_copy_(0,indices,values)
                for layer in members:
                    layer.merged_adapters.append(adapter_name);marked.append(layer)
        yield
    finally:
        with torch.no_grad():
            for weight,indices,previous in reversed(patched):weight.index_copy_(0,indices,previous)
        for layer in reversed(marked):layer.merged_adapters.remove(adapter_name)

