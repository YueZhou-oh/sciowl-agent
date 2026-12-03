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
