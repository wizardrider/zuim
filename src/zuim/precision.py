"""Hardware-aware training precision policy. No GPU or model allocation."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PrecisionDecision:
    mode: str
    reason: str
    experimental: bool = False

def select_precision(*, cuda: bool, capability: tuple[int, int],
                     native_bf16: bool, requested: str = "auto",
                     allow_experimental_fp16: bool = False) -> PrecisionDecision:
    if not cuda:
        raise ValueError("CUDA GPU required for this training policy")
    if (len(capability) != 2 or any(type(x) is not int or x < 0 for x in capability)
            or requested not in {"auto", "fp32", "bf16", "fp16"}):
        raise ValueError("Invalid precision policy input")
    bf16 = capability[0] >= 8 and native_bf16 is True
    if requested == "auto":
        return PrecisionDecision("bf16" if bf16 else "fp32",
                                 "native BF16 candidate" if bf16 else "conservative FP32")
    if requested == "bf16" and not bf16:
        raise ValueError("Native BF16 required; no silent FP16 fallback")
    if requested == "fp16":
        if allow_experimental_fp16 is not True:
            raise ValueError("FP16 requires explicit experimental opt-in")
        if capability < (5, 3):
            raise ValueError("GPU capability does not support this FP16 experiment")
        return PrecisionDecision("fp16", "explicit calibration only; initial scale 16", True)
    return PrecisionDecision(requested, "explicit selection")

def detect_precision(requested: str = "auto", *, allow_experimental_fp16: bool = False):
    import torch
    cuda = torch.cuda.is_available()
    if not cuda:
        raise ValueError("CUDA GPU required")
    capability = torch.cuda.get_device_capability()
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native = False  # Older API cannot establish native support.
    return select_precision(cuda=cuda, capability=capability, native_bf16=native,
                            requested=requested, allow_experimental_fp16=allow_experimental_fp16)
