"""Shared deterministic fixtures for Thymora pytest suites."""

from __future__ import annotations

import pytest

from thymora.calibration import (
    DEFAULT_PATIENT_ALLELES,
    generate_pre_post_repertoires,
    generate_synthetic_mutations,
)
from thymora.mhc_binding import MHCBindingPredictor
from thymora.types import SomaticMutation, TCRRecord


@pytest.fixture(scope="session")
def test_alleles() -> list[str]:
    return list(DEFAULT_PATIENT_ALLELES[:4])


@pytest.fixture(scope="session")
def shared_mhc_predictor(test_alleles: list[str]) -> MHCBindingPredictor:
    return MHCBindingPredictor(
        alleles=test_alleles,
        seed=42,
        train_samples_per_allele=120,
        neural_epochs=14,
    )


@pytest.fixture(scope="session")
def sample_mutations(test_alleles: list[str]) -> list[SomaticMutation]:
    return generate_synthetic_mutations(12, patient_alleles=test_alleles, seed=42)


@pytest.fixture(scope="session")
def sample_repertoires() -> tuple[list[TCRRecord], list[TCRRecord]]:
    return generate_pre_post_repertoires(n_clonotypes=30, seed=42)
