"""Provider-neutral embedding contract; no inference or qualification is implied."""
from dataclasses import dataclass
from typing import Protocol, Sequence
import math
from .policy import embedding_space_id

@dataclass(frozen=True)
class EmbeddingSpec:
    artifact_sha256: str
    tokenizer_sha256: str
    pooling: str
    purpose: str
    dimension: int
    normalization: str = "l2"

    @property
    def space_id(self) -> str:
        return embedding_space_id(**vars(self))

@dataclass(frozen=True)
class EmbeddingResult:
    vectors: Sequence[Sequence[float]]
    space_id: str

class EmbeddingProvider(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...
    def embed(self, texts: Sequence[str]) -> EmbeddingResult: ...

class UniversalEmbeddingAdapter:
    """Fail closed on incompatible space or malformed output.

    A caller must separately qualify the provider and authorize its data access.
    This class does not mark any provider as production approved.
    """
    def __init__(self, provider: EmbeddingProvider, *, expected_space_id: str,
                 max_batch: int = 1, max_chars: int = 8192):
        if max_batch <= 0 or max_chars <= 0 or provider.spec.space_id != expected_space_id:
            raise ValueError("Incompatible embedding provider or limits")
        self.provider = provider
        self.expected_space_id = expected_space_id
        self.max_batch = max_batch
        self.max_chars = max_chars

    def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        if isinstance(texts, (str, bytes)) or not 1 <= len(texts) <= self.max_batch:
            raise ValueError("Invalid embedding batch")
        if any(not isinstance(t, str) or not t.strip() or len(t) > self.max_chars for t in texts):
            raise ValueError("Invalid input text")
        spec = self.provider.spec
        if spec.space_id != self.expected_space_id:
            raise ValueError("Embedding provider changed")
        result = self.provider.embed(texts)
        if result.space_id != self.expected_space_id or len(result.vectors) != len(texts):
            raise ValueError("Invalid embedding space or batch")
        for vec in result.vectors:
            if len(vec) != spec.dimension or not all(math.isfinite(x) for x in vec):
                raise ValueError("Invalid vector")
            if spec.normalization == "l2" and not math.isclose(math.sqrt(sum(x*x for x in vec)), 1., rel_tol=1e-3):
                raise ValueError("Invalid vector normalization")
        return result
