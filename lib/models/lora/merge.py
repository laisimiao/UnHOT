import math
from typing import Mapping, Any, Optional
from collections import OrderedDict
import torch
import torch.nn as nn


def lora_merge_state_dict(module: nn.Module, state_dict: Mapping[str, Any]) -> OrderedDict:
    state_dict = OrderedDict(**state_dict)
    lora_alpha = 64
    use_rslora = False
    if 'lora_alpha' in state_dict:
        lora_alpha = state_dict['lora_alpha'].item()
        use_rslora = state_dict['use_rslora'].item()
        del state_dict['lora_alpha']
        del state_dict['use_rslora']
    # 'attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.proj', 'mlp.w1', 'mlp.w2', 'mlp.w3'
    for name in list(state_dict.keys()):
        if 'lora.A' in name:
            device = state_dict[name].device
            prefix = name[:-len('.lora.A')]
            state_dict_has_linear_weight = prefix + '.linear.weight' in state_dict
            state_dict_has_linear_bias = prefix + '.linear.bias' in state_dict
            if state_dict_has_linear_weight:
                linear_weight = state_dict[prefix + '.linear.weight']
            else:
                linear_weight = module.get_submodule(prefix).weight.data.to(device)
            A = state_dict[prefix + '.lora.A']
            B = state_dict[prefix + '.lora.B']
            merged_weight = _lora_merge(linear_weight, A, B, lora_alpha, use_rslora)
            state_dict[prefix + '.weight'] = merged_weight
            if state_dict_has_linear_bias:
                state_dict[prefix + '.bias'] = state_dict[prefix + '.linear.bias']
            if state_dict_has_linear_weight:
                del state_dict[prefix + '.linear.weight']
            if state_dict_has_linear_bias:
                del state_dict[prefix + '.linear.bias']
            del state_dict[prefix + '.lora.A']
            del state_dict[prefix + '.lora.B']
    return state_dict


def _lora_delta(lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: Optional[float], use_rslora: bool) -> torch.Tensor:
    r = lora_A.size(0)
    if alpha is not None:
        if use_rslora:
            scaling = alpha / math.sqrt(r)
        else:
            scaling = alpha / r
    else:
        scaling = 1.
    return (lora_B @ lora_A) * scaling


def _lora_merge(weight: torch.Tensor, lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: Optional[float], use_rslora: bool) -> torch.Tensor:
    original_dtype = weight.dtype

    delta = _lora_delta(lora_A.to(torch.float32), lora_B.to(torch.float32), alpha, use_rslora)

    return (weight.to(torch.float32) + delta).to(original_dtype)


def _lora_unmerge(weight: torch.Tensor, lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: Optional[float], use_rslora: bool) -> torch.Tensor:
    original_dtype = weight.dtype

    delta = _lora_delta(lora_A.to(torch.float32), lora_B.to(torch.float32), alpha, use_rslora)

    return (weight.to(torch.float32) - delta).to(original_dtype)
