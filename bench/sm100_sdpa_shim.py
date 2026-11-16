import sys
try:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel, SDPBackend
    _orig_sdpa = F.scaled_dot_product_attention
    _backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def scaled_dot_product_attention(*args, **kwargs):
        with sdpa_kernel(_backends):
            return _orig_sdpa(*args, **kwargs)
    F.scaled_dot_product_attention = scaled_dot_product_attention
    torch.backends.cuda.enable_cudnn_sdp(False)
    print('[sm100_sdpa_shim] cuDNN SDPA disabled; flash / memory-efficient / math backends only', file=sys.stderr, flush=True)
except Exception as exc:
    print('[sm100_sdpa_shim] not applied:', exc, file=sys.stderr, flush=True)
