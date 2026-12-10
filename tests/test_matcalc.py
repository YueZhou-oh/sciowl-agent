"""Routing tests and optional upstream model smoke tests."""
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from sciowl_agent.gateway import Gateway
from sciowl_agent.science import Registry, atoms_to_id, calculator, predict_frame
from sciowl_agent.store import Store
from sciowl_agent.worker import run_one


REGISTRY = Path(__file__).resolve().parents[1] / "registry" / "registry_matcalc.json"
ENTRIES = json.loads(REGISTRY.read_text())


@pytest.mark.parametrize("pid", ENTRIES)
def test_dispatch_and_worker(tmp_path, monkeypatch, pid):
    names = []
    module = ModuleType("matcalc")
    utils = ModuleType("matcalc.utils")
    utils.MODEL_REGISTRY = {ENTRIES[pid]["model"]: {}}

    def load(name, **kwargs):
        names.append((name, kwargs))
        return EMT()

    module.load_fp = load
    monkeypatch.setitem(sys.modules, "matcalc", module)
    monkeypatch.setitem(sys.modules, "matcalc.utils", utils)
    store = Store(tmp_path)
    gateway = Gateway(store, Registry(REGISTRY))
    sid = atoms_to_id(store, bulk("Cu", cubic=True))
    jid = gateway.call("evaluate_structures", {"structure_ids": [sid, sid],
                       "potential_id": pid, "stress_policy": "required"})["job_id"]
    assert run_one(store)
    result = gateway.call("get_result", {"job_id": jid})["result"]
    assert result["frames"] == 2
    assert names == [(ENTRIES[pid]["model"], {})]


def test_upstream_catalog():
    pytest.importorskip("matcalc")
    from matcalc.utils import MODEL_REGISTRY
    assert {cfg["model"] for cfg in ENTRIES.values()} <= MODEL_REGISTRY.keys()


@pytest.mark.skipif(not os.environ.get("SCIOWL_TEST_MATCALC_ID"),
                    reason="requires the selected provider and pretrained weights")
def test_pretrained_copper():
    cfg = ENTRIES[os.environ["SCIOWL_TEST_MATCALC_ID"]]
    atoms = bulk("Cu", cubic=True)
    atoms.calc = calculator(cfg)
    result = predict_frame(atoms, "required")
    assert np.asarray(result["forces_eV_per_A"]).shape == (4, 3)
    assert len(result["stress_eV_per_A3"]) == 6
