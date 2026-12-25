from dataclasses import replace
import pytest
from zuim.optimization import CandidateEvidence, estimate_tied_vocab_savings, research_candidate_passes

def test_tied_vocab_estimate():
    assert estimate_tied_vocab_savings(248320, 80000, 1024) == 172359680
    assert estimate_tied_vocab_savings(248320, 248320, 1024) == 0

@pytest.mark.parametrize("args", [(10, 11, 1), (0, 1, 1), (10, 0, 1), (10, 1, True), (10, 1, -1)])
def test_invalid_dimensions(args):
    with pytest.raises(ValueError):
        estimate_tied_vocab_savings(*args)

def test_research_gate_fails_closed():
    base = CandidateEvidence(800_000_000, 2**30)
    assert not research_candidate_passes(base)
    qualified = CandidateEvidence(1_500_000_000, 2**31, True, True, True, True, True, True)
    assert research_candidate_passes(qualified)
    assert not research_candidate_passes(replace(qualified, total_parameters=1_500_000_001))
    assert not research_candidate_passes(replace(qualified, peak_total_ram_bytes=2**31+1))
    assert not research_candidate_passes(replace(qualified, peak_total_ram_bytes=0))
    assert not research_candidate_passes(replace(qualified, tokenizer_integrity_pass=False))
    assert not research_candidate_passes(replace(qualified, rights_verified=1))
