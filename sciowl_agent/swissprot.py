"""Index a local reviewed UniProt XML snapshot and retrieve annotated functions."""
import argparse
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import xml.etree.ElementTree as ET

from .contracts import Args
from .tooluniverse_backend import evidence_page

NS = '{http://uniprot.org/uniprot}'
NAME = 'local_uniprot_function'


class Lookup(Args):
    accession: str


SCHEMA = {'type': 'function', 'function': {
    'name': NAME, 'description': 'Look up protein function by UniProt accession in the local Swiss-Prot snapshot.',
    'parameters': Lookup.model_json_schema()}}


def build(source, database, release):
    source, database = Path(source), Path(database)
    if source.resolve() == database.resolve():
        raise ValueError('Choose a separate database path')
    database.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=database.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    count = 0
    try:
        opener = gzip.open if source.suffix == '.gz' else open
        with closing(sqlite3.connect(staging)) as db, opener(source, 'rb') as stream:
            db.executescript('CREATE TABLE records(id TEXT PRIMARY KEY, data TEXT);'
                             'CREATE TABLE accessions(accession TEXT PRIMARY KEY, id TEXT);'
                             'CREATE TABLE snapshot(release TEXT);')
            db.execute('INSERT INTO snapshot VALUES (?)', (release,))
            events = ET.iterparse(stream, events=('start', 'end'))
            _, root = next(events)
            for event, entry in events:
                if event != 'end' or entry.tag != NS + 'entry':
                    continue
                if entry.get('dataset') == 'Swiss-Prot':
                    ids = [node.text for node in entry.findall(NS + 'accession')]
                    primary = ids[0]
                    evidence = {e.get('key'): e for e in entry.findall(NS + 'evidence')}
                    functions = []
                    for comment in entry.findall(f"{NS}comment[@type='function']"):
                        for text in comment.findall(NS + 'text'):
                            refs = []
                            for key in (text.get('evidence') or '').split():
                                e = evidence[key]
                                refs.append({'code': e.get('type'), 'sources': [
                                    dict(ref.attrib) for ref in e.iter(NS + 'dbReference')]})
                            functions.append({'text': ''.join(text.itertext()), 'evidence': refs})
                    db.execute('INSERT INTO records VALUES (?,?)', (primary, json.dumps(functions)))
                    db.executemany('INSERT INTO accessions VALUES (?,?)', ((i, primary) for i in ids))
                    count += 1
                root.clear()
            if not count:
                raise ValueError('No reviewed Swiss-Prot entries found')
            db.commit()
        os.replace(staging, database)
    finally:
        staging.unlink(missing_ok=True)
    return count


def lookup(store, database, arguments):
    accession = Lookup.model_validate(arguments).accession.strip().upper()
    uri = Path(database).resolve().as_uri() + '?mode=ro'
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute('SELECT records.id,data,release FROM accessions JOIN records USING(id) '
                             'CROSS JOIN snapshot WHERE accession=?', (accession,)).fetchone()
    except sqlite3.Error as exc:
        raise ValueError('Cannot read Swiss-Prot index. Check SCIOWL_SWISSPROT_DB and build the index first.') from exc
    if row is None:
        raise ValueError('Accession absent from local Swiss-Prot snapshot')
    record = {'provider': 'local_swissprot', 'tool': NAME, 'arguments': {'accession': accession},
              'response': {'primary_accession': row[0], 'release': row[2], 'functions': json.loads(row[1])},
              'notice': 'Annotations from the local reviewed UniProt snapshot.'}
    return evidence_page(store, store.put_json(record, 'external_evidence'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xml', required=True)
    parser.add_argument('--db', required=True)
    parser.add_argument('--release', required=True, help='Release or identifying label of the downloaded snapshot')
    args = parser.parse_args()
    print(f'Indexed {build(args.xml, args.db, args.release)} reviewed entries.')
