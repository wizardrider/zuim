"""Local-only candidate adapter. Qwen3.5 compatibility must be qualified on real weights."""
from pathlib import Path
import torch
from torch import nn


class LocalFoundation(nn.Module):
    def __init__(self, directory: str | Path):
        super().__init__()
        path = Path(directory).resolve(strict=True)
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError("Expected local, verified model directory")
        # No implicit network, remote Python, or unverified pickle load.
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        self.model.eval()

    def forward_features(self, ids, mask):
        # Reference probe: hidden-state access may allocate more memory than native runtime.
        result = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                            use_cache=False, return_dict=True)
        return result.hidden_states[-1]

    def generate(self, ids, mask, *, max_new_tokens):
        return self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                   do_sample=False)
