import gzip
import json
import pytest
from sciowl_agent.gateway import Gateway
from sciowl_agent.store import Store
from sciowl_agent.swissprot import build, NAME


@pytest.mark.parametrize('compressed', [False, True])
def test_offline(tmp_path, monkeypatch, compressed):
    xml = b'''<uniprot xmlns="http://uniprot.org/uniprot"><entry dataset="Swiss-Prot">
    <accession>P05067</accession><accession>OLD</accession><comment type="function">
    <text evidence="1">Example function.</text></comment><evidence key="1" type="ECO:example">
    <source><dbReference type="PubMed" id="123"/></source></evidence></entry></uniprot>'''
    source = tmp_path / ('sp.xml.gz' if compressed else 'sp.xml')
    source.write_bytes(gzip.compress(xml) if compressed else xml)
    db = tmp_path / 'index.sqlite'
    assert build(source, db, 'fixture') == 1
    monkeypatch.setenv('SCIOWL_SWISSPROT_DB', str(db))
    monkeypatch.delenv('SCIOWL_TOOLUNIVERSE_CONFIG', raising=False)
    gateway = Gateway(Store(tmp_path / 'run'))
    assert NAME in [s['function']['name'] for s in gateway.selected_schemas([{'role':'user','content':'local UniProt protein function'}])]
    hit = gateway.call(NAME, {'accession':'old'})
    assert hit['ok'] and hit['provider'] == 'local_swissprot'
    data = json.loads(hit['preview'])
    assert data['primary_accession'] == 'P05067' and data['release'] == 'fixture'
    assert data['functions'][0]['evidence'][0]['sources'][0]['id'] == '123'
    assert gateway.call('read_external_evidence', {'evidence_id':hit['result_id']}) == hit
    assert not gateway.call(NAME, {'accession':'missing'})['ok']


@pytest.mark.parametrize('xml, diagnostic', [
    ('<uniref xmlns="http://uniprot.org/uniref"/>', 'Expected a UniProtKB XML root'),
    ('<uniprot xmlns="http://uniprot.org/uniprot"><entry dataset="TrEMBL"/></uniprot>', 'TrEMBL'),
    ('<uniprot xmlns="http://uniprot.org/uniprot"><entry/></uniprot>', '<missing>'),
])
def test_wrong_export_does_not_replace_index(tmp_path, xml, diagnostic):
    source = tmp_path / 'source.xml'
    source.write_text(xml)
    db = tmp_path / 'index.sqlite'
    db.write_bytes(b'existing index')
    with pytest.raises(ValueError, match=diagnostic):
        build(source, db, 'fixture')
    assert db.read_bytes() == b'existing index'


def test_https_namespace_and_progress(tmp_path):
    source = tmp_path / 'source.xml'
    source.write_text('<uniprot xmlns="https://uniprot.org/uniprot">'
                      '<entry dataset="Swiss-Prot"><accession>P05067</accession></entry></uniprot>')
    messages = []
    assert build(source, tmp_path / 'index.sqlite', 'fixture', progress=messages.append) == 1
    assert messages == ['Reading source.xml as UniProtKB XML.']


def test_shared_accessions(tmp_path, monkeypatch):
    source = tmp_path / 'shared.xml'
    source.write_text(
        '<uniprot xmlns="http://uniprot.org/uniprot">'
        '<entry dataset="Swiss-Prot"><accession>P05067</accession>'
        '<accession>SHARED</accession><accession>SHARED</accession>'
        '<accession>UNIQUE</accession><accession>P12345</accession></entry>'
        '<entry dataset="Swiss-Prot"><accession>P12345</accession>'
        '<accession>SHARED</accession></entry></uniprot>'
    )
    db = tmp_path / 'index.sqlite'
    assert build(source, db, 'fixture') == 2
    monkeypatch.setenv('SCIOWL_SWISSPROT_DB', str(db))
    monkeypatch.delenv('SCIOWL_TOOLUNIVERSE_CONFIG', raising=False)
    gateway = Gateway(Store(tmp_path / 'run'))
    for accession, expected in [('P12345', 'P12345'), ('UNIQUE', 'P05067')]:
        result = gateway.call(NAME, {'accession': accession})
        assert json.loads(result['preview'])['primary_accession'] == expected
    result = gateway.call(NAME, {'accession': 'SHARED'})
    assert not result['ok']
    assert 'matches multiple records' in result['error']['message']
