"""Routing tests and optional upstream model smoke tests."""
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read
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


@pytest.mark.skipif(not os.environ.get("SCIOWL_TEST_QET_PATH"),
                    reason="requires a local QET checkpoint")
def test_local_qet_inference(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = dict(ENTRIES["matcalc_qet"], model_path=os.environ["SCIOWL_TEST_QET_PATH"],
               device=os.environ.get("SCIOWL_TEST_QET_DEVICE", "cpu"))
    atoms = read(REGISTRY.parents[1] / "scripts" / "Cu4_fcc_emt_demo.cif")
    atoms.calc = calculator(cfg)
    assert np.isfinite(atoms.get_potential_energy())
    forces = atoms.get_forces()
    assert forces.shape == (len(atoms), 3)
    assert np.isfinite(forces).all()


@pytest.mark.parametrize("family", ["CHGNet", "M3GNet", "QET", "TensorNet"])
def test_local_checkpoint_job(family, tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    for name in ("model.json", "model.pt", "state.pt"):
        (checkpoint / name).touch()
    module = ModuleType("matcalc")
    utils = ModuleType("matcalc.utils")
    utils.MODEL_REGISTRY = {}
    module.load_fp = lambda *a, **kw: pytest.fail("unexpected named lookup")
    calls = []

    class TestLoader:
        @staticmethod
        def load_matgl(path, **kwargs):
            calls.append((path, kwargs))
            return EMT()

    utils.PESCalculator = TestLoader
    monkeypatch.setitem(sys.modules, "matcalc", module)
    monkeypatch.setitem(sys.modules, "matcalc.utils", utils)
    monkeypatch.chdir(tmp_path)
    pid = "matcalc_" + family.lower()
    registry = Registry(REGISTRY)
    registry.entries[pid].update(model=family + "-local", model_path="weights", device="cpu")
    store = Store(tmp_path / "workspace")
    gateway = Gateway(store, registry)
    args = {"structure_id": atoms_to_id(store, bulk("Cu", cubic=True)), "potential_id": pid}
    jid = gateway.call("evaluate_energy_forces", args)["job_id"]
    assert store.job(jid)["spec"]["potential"]["model_path"] == str(checkpoint)
    monkeypatch.chdir(store.root)
    assert run_one(store)
    assert gateway.call("get_result", {"job_id": jid})["ready"]
    assert calls == [(str(checkpoint), {"device": "cpu"})]
    (checkpoint / "state.pt").unlink()
    registry.entries[pid]["model_path"] = str(checkpoint)
    error = gateway.call("evaluate_energy_forces", args)
    assert not error["ok"] and "missing state.pt" in error["error"]["message"]


def test_local_uma_loader(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from sciowl_agent.matcalc_backend import load_calculator

    weights = tmp_path / "checkpoints/uma-s-1p1.pt"
    refs = tmp_path / "references/iso_atom_elem_refs.yaml"
    weights.parent.mkdir()
    weights.touch()
    cfg = dict(ENTRIES["matcalc_uma"], model_path=str(tmp_path), device="cuda")
    with pytest.raises(ValueError, match="iso_atom_elem_refs"):
        load_calculator(cfg)
    refs.parent.mkdir()
    refs.write_text("omat: {}")
    modules = {name: MagicMock() for name in (
        "matcalc", "matcalc.utils", "fairchem.core", "fairchem.core.units.mlip_unit", "omegaconf"
    )}
    monkeypatch.setattr(sys, "modules", {**sys.modules, **modules})
    calc = load_calculator(cfg)
    yaml = modules["omegaconf"].OmegaConf.load
    loader = modules["fairchem.core.units.mlip_unit"].load_predict_unit
    constructor = modules["fairchem.core"].FAIRChemCalculator
    yaml.assert_called_once_with(refs)
    loader.assert_called_once_with(weights, device="cuda", atom_refs=yaml.return_value)
    constructor.assert_called_once_with(loader.return_value, task_name="omat")
    assert calc is constructor.return_value
