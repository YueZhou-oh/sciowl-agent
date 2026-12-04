"""Index a local reviewed UniProt XML snapshot and retrieve annotated functions."""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import sys
import xml.etree.ElementTree as ET

from .contracts import Args
from .tooluniverse_backend import evidence_page

UNIPROT_ROOTS = {
    '{http://uniprot.org/uniprot}uniprot',
    '{https://uniprot.org/uniprot}uniprot',
}
NAME = 'local_uniprot_function'


class Lookup(Args):
    accession: str


SCHEMA = {'type': 'function', 'function': {
    'name': NAME, 'description': 'Look up protein function by UniProt accession in the local Swiss-Prot snapshot.',
    'parameters': Lookup.model_json_schema()}}


def build(source, database, release, *, progress=None):
    source, database = Path(source), Path(database)
    if source.resolve() == database.resolve():
        raise ValueError('Choose a separate database path')
    database.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=database.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    count = 0
    datasets = Counter()
    try:
        opener = gzip.open if source.suffix == '.gz' else open
        with closing(sqlite3.connect(staging)) as db, opener(source, 'rb') as stream:
            db.executescript('CREATE TABLE records(id TEXT PRIMARY KEY, data TEXT);'
                             'CREATE TABLE accessions(accession TEXT NOT NULL, id TEXT NOT NULL, '
                             'PRIMARY KEY(accession, id));'
                             'CREATE TABLE snapshot(release TEXT);')
            db.execute('INSERT INTO snapshot VALUES (?)', (release,))
            events = ET.iterparse(stream, events=('start', 'end'))
            _, root = next(events)
            if root.tag not in UNIPROT_ROOTS:
                raise ValueError(
                    f'Expected a UniProtKB XML root, found {root.tag!r}. '
                    'Use the reviewed UniProtKB Swiss-Prot XML export.'
                )
            namespace = root.tag.removesuffix('uniprot')
            if progress:
                progress(f'Reading {source.name} as UniProtKB XML.')
            for event, entry in events:
                if event != 'end' or entry.tag != namespace + 'entry':
                    continue
                dataset = entry.get('dataset')
                datasets[dataset or '<missing>'] += 1
                if dataset == 'Swiss-Prot':
                    ids = [node.text for node in entry.findall(namespace + 'accession')]
                    primary = ids[0]
                    evidence = {e.get('key'): e for e in entry.findall(namespace + 'evidence')}
                    functions = []
                    for comment in entry.findall(f"{namespace}comment[@type='function']"):
                        for text in comment.findall(namespace + 'text'):
                            refs = []
                            for key in (text.get('evidence') or '').split():
                                e = evidence[key]
                                refs.append({'code': e.get('type'), 'sources': [
                                    dict(ref.attrib) for ref in e.iter(namespace + 'dbReference')]})
                            functions.append({'text': ''.join(text.itertext()), 'evidence': refs})
                    db.execute('INSERT INTO records VALUES (?,?)', (primary, json.dumps(functions)))
                    db.executemany('INSERT INTO accessions VALUES (?,?) ON CONFLICT(accession, id) DO NOTHING',
                                   ((i, primary) for i in ids))
                    count += 1
                    if progress and count % 25_000 == 0:
                        progress(f'Indexed {count:,} reviewed entries so far.')
                root.clear()
            if not count:
                observed = ', '.join(f'{label!r}: {n:,}' for label, n in datasets.most_common(5))
                raise ValueError(
                    'No reviewed Swiss-Prot entries found. Expected dataset="Swiss-Prot". '
                    f'Observed datasets: {observed or "no entry elements"}. '
                    'Use the reviewed UniProtKB Swiss-Prot XML export.'
                )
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
            rows = db.execute(
                'SELECT records.id,data,release FROM accessions JOIN records USING(id) '
                'CROSS JOIN snapshot WHERE accession=? '
                'ORDER BY (records.id = accessions.accession) DESC, records.id LIMIT 2',
                (accession,),
            ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError('Cannot read Swiss-Prot index. Check SCIOWL_SWISSPROT_DB and build the index first.') from exc
    if not rows:
        raise ValueError('Accession absent from local Swiss-Prot snapshot')
    row = rows[0]
    if row[0] != accession and len(rows) > 1:
        raise ValueError(
            f'Secondary accession {accession} matches multiple records '
            f'(including {row[0]} and {rows[1][0]}). Use a primary accession.'
        )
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
    try:
        count = build(args.xml, args.db, args.release,
                      progress=lambda message: print(message, file=sys.stderr, flush=True))
    except (ValueError, ET.ParseError, OSError, EOFError, sqlite3.Error) as exc:
        parser.exit(1, f'Swiss-Prot import failed: {exc}\n')
    print(f'Indexed {count} reviewed entries.')
