from pathlib import Path

import pytest
from ase.build import bulk

from sciowl_agent.science import Registry, calculator, predict_frame


def test_native_sevennet_copper():
    pytest.importorskip("sevenn")
    registry = Registry(Path(__file__).resolve().parents[1] / "registry" / "registry_sevennet.json")
    atoms = bulk("Cu", cubic=True)
    cfg = registry.checked(atoms, "sevennet_0")
    atoms.calc = calculator(dict(cfg, device="cpu"))
    prediction = predict_frame(atoms, "required")
    assert len(prediction["forces_eV_per_A"]) == len(atoms)
    assert prediction["stress_available"]
