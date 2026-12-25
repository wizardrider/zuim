"""Synthetic example only; no trained AI or quality claim."""
import torch
from torch import nn
from zuim.model import HeadConfig, UnifiedModel

class DemoBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(32, 8)
    def forward_features(self, ids, mask):
        return self.emb(ids)

if __name__ == "__main__":
    torch.manual_seed(7)
    model = UnifiedModel(DemoBackbone(), HeadConfig(hidden_size=8, embedding_dimension=4)).eval()
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    print("Synthetic fixture only — not trained ZUIM.")
    with torch.no_grad():
        for mode in ("semantic", "automation", "analytical"):
            result = model(ids, mask, mode)
            print(mode, list(result.shape))
