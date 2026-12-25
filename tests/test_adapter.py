import pytest
from zuim.adapter import EmbeddingSpec, EmbeddingResult, UniversalEmbeddingAdapter

class FixtureProvider:
    spec = EmbeddingSpec('a'*64,'b'*64,'last','search',2)
    def embed(self,texts):
        return EmbeddingResult([(1.,0.) for _ in texts],self.spec.space_id)

def test_compatible_embedding_provider():
    p=FixtureProvider()
    a=UniversalEmbeddingAdapter(p,expected_space_id=p.spec.space_id)
    assert a.embed(['test']).vectors == [(1.,0.)]
    with pytest.raises(ValueError): a.embed(['a','b'])
    with pytest.raises(ValueError): a.embed('test')

def test_reject_mixed_spaces():
    p=FixtureProvider()
    with pytest.raises(ValueError): UniversalEmbeddingAdapter(p,expected_space_id='x')
    a=UniversalEmbeddingAdapter(p,expected_space_id=p.spec.space_id)
    p.spec=EmbeddingSpec('c'*64,'b'*64,'last','search',2)
    with pytest.raises(ValueError): a.embed(['test'])

def test_reject_invalid_vectors():
    p=FixtureProvider()
    a=UniversalEmbeddingAdapter(p,expected_space_id=p.spec.space_id)
    p.embed=lambda texts: EmbeddingResult([(2.,0.)],p.spec.space_id)
    with pytest.raises(ValueError): a.embed(['test'])
