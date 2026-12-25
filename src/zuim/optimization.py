"""Research-only estimates and fail-closed candidate admission; no tensor mutation."""
from dataclasses import dataclass

MAX_PARAMETERS = 1_500_000_000
MAX_RAM_BYTES = 2 * 1024**3
PREFERRED_RAM_BYTES = 1024**3

def estimate_tied_vocab_savings(old_vocab: int, new_vocab: int, hidden_size: int) -> int:
    """Count unique rows removed from a *verified tied* embedding/output matrix."""
    if any(type(v) is not int or v <= 0 for v in (old_vocab, new_vocab, hidden_size)):
        raise ValueError("positive integer dimensions required")
    if new_vocab > old_vocab:
        raise ValueError("new vocabulary exceeds original")
    return (old_vocab - new_vocab) * hidden_size

@dataclass(frozen=True)
class CandidateEvidence:
    total_parameters: int
    peak_total_ram_bytes: int
    identity_verified: bool = False
    rights_verified: bool = False
    independent_quality_pass: bool = False
    cold_warm_memory_pass: bool = False
    tokenizer_integrity_pass: bool = False
    export_parity_pass: bool = False

def research_candidate_passes(e: CandidateEvidence) -> bool:
    """Research eligibility only, not publication or deployment authorization."""
    return (
        type(e.total_parameters) is int
        and 0 < e.total_parameters <= MAX_PARAMETERS
        and type(e.peak_total_ram_bytes) is int
        and 0 < e.peak_total_ram_bytes <= MAX_RAM_BYTES
        and all(x is True for x in (
            e.identity_verified, e.rights_verified, e.independent_quality_pass,
            e.cold_warm_memory_pass, e.tokenizer_integrity_pass, e.export_parity_pass
        ))
    )
