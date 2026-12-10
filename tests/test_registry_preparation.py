import json
import pytest
from scripts.prepare_registry import prepare_registry


def test_merge_registry_locations_and_reject_conflicts(tmp_path):
    (tmp_path / 'registry').mkdir()
    mace = tmp_path / 'registry_mace.json'
    mace.write_text(json.dumps({'mace': {'backend': 'mace'}}))
    nep = tmp_path / 'registry/registry_nep.json'
    nep.write_text(json.dumps({'nep89': {'backend': 'nep'}}))
    out = tmp_path / 'combined.json'
    assert prepare_registry(tmp_path, out) == out
    assert set(json.loads(out.read_text())) == {'mace', 'nep89'}
    nep.write_text(json.dumps({'mace': {'backend': 'nep'}}))
    with pytest.raises(ValueError, match='Conflicting potential'):
        prepare_registry(tmp_path, out)
    assert prepare_registry(tmp_path, out, str(mace)) == mace


def test_missing_registry(tmp_path):
    with pytest.raises(ValueError, match='No local potential registry'):
        prepare_registry(tmp_path, tmp_path / 'out.json')


@pytest.mark.parametrize('backend', ['grace', 'matcalc', 'sevennet'])
@pytest.mark.parametrize('location', ['.', 'registry'])
def test_registry_discovered(tmp_path, backend, location):
    directory = tmp_path / location
    directory.mkdir(exist_ok=True)
    entries = {'example': {'backend': backend}}
    (directory / f'registry_{backend}.json').write_text(json.dumps(entries))
    out = prepare_registry(tmp_path, tmp_path / 'combined.json')
    assert json.loads(out.read_text()) == entries


def test_shared_registry_allowlist_survives_merge(tmp_path):
    from pathlib import Path

    from ase import Atoms

    from sciowl_agent.science import Registry

    root = Path(__file__).resolve().parents[1]
    registry = Registry(prepare_registry(root, tmp_path / 'merged.json'))
    atoms = Atoms('LiFePO4')
    expected = registry.checked(atoms, 'mace_omat', verify_assets=False)['elements']
    assert len(set(expected)) == 89
    for pid in ('matcalc_chgnet', 'matcalc_m3gnet', 'matcalc_qet', 'matcalc_tensornet'):
        assert registry.checked(atoms, pid)['elements'] == expected
        with pytest.raises(ValueError, match='does not cover'):
            registry.checked(Atoms('Po'), pid)
    registry.entries['matcalc_qet']['element_set'] = 'unknown'
    with pytest.raises(ValueError, match='Unknown element_set'):
        registry.checked(atoms, 'matcalc_qet')
