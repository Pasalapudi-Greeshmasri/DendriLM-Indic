"""Optional CUDA quantization helpers. bitsandbytes is imported only when requested."""
import torch

def size_gb(model):
    total = sum(param.numel() * param.element_size() for param in model.parameters())
    total += sum(buf.numel() * buf.element_size() for buf in model.buffers())
    return total / 1e9

def apply_quant(model, scheme="hybrid"):
    if scheme == "none":
        return model
    if not torch.cuda.is_available():
        raise RuntimeError("bitsandbytes quantization requires a supported CUDA environment.")
    try:
        import bitsandbytes as bnb
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("Install optional requirements-quant.txt in a supported CUDA environment.") from exc

    ffn_names = ("fc1", "fc2")
    attn_names = ("q_proj", "k_proj", "v_proj", "out_proj")
    model = model.half()
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or child_name == "lm_head":
                continue
            use_nf4 = scheme == "nf4" or (scheme == "hybrid" and child_name in ffn_names)
            use_int8 = scheme == "int8" or (scheme == "hybrid" and child_name in attn_names)
            if use_nf4:
                layer = bnb.nn.Linear4bit(child.in_features, child.out_features,
                    bias=child.bias is not None, compute_dtype=torch.float16, quant_type="nf4")
                layer.weight = bnb.nn.Params4bit(child.weight.data.to(torch.float16),
                    requires_grad=False, quant_type="nf4")
            elif use_int8:
                layer = bnb.nn.Linear8bitLt(child.in_features, child.out_features,
                    bias=child.bias is not None, has_fp16_weights=False, threshold=6.0)
                layer.weight = bnb.nn.Int8Params(child.weight.data.to(torch.float16),
                    requires_grad=False, has_fp16_weights=False)
            else:
                continue
            if child.bias is not None:
                layer.bias = nn.Parameter(child.bias.data.to(torch.float16))
            setattr(parent, child_name, layer)
    return model.cuda()
