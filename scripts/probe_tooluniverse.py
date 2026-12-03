"""Live Gateway -> ToolUniverse -> scientific service connectivity probe.

No LLM endpoint is contacted. Exit nonzero unless every configured probe succeeds.
"""
import argparse
import json
import os
from pathlib import Path

from sciowl_agent.gateway import Gateway
from sciowl_agent.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/tooluniverse.json')
    parser.add_argument('--workspace', default='runs/tooluniverse-probe')
    parser.add_argument('--output', default='runs/tooluniverse-probe.json')
    args = parser.parse_args()
    os.environ['SCIOWL_TOOLUNIVERSE_CONFIG'] = str(Path(args.config).resolve())
    checks = []
    try:
        store = Store(args.workspace)
        gateway = Gateway(store)
        for name, arguments in [
            ('tu_uniprot_function', {'accession': 'P05067'}),
            ('tu_literature_search', {'query': 'CRISPR cancer therapy', 'limit': 2}),
        ]:
            result = gateway.call(name, arguments, 'connectivity')
            data = store.get_json(result['result_id'], 'external_evidence')['response'] if result.get('result_id') else None
            # UniProt returns a nonempty annotation list. PubTator returns records.
            meaningful = (isinstance(data, list) and bool(data)) if name == 'tu_uniprot_function' else (
                isinstance(data, dict) and bool(data.get('results')))
            checks.append({'tool': name, 'passed': bool(result.get('ok') and meaningful), 'observation': result})
        report = {'tooluniverse_version': gateway.external.version, 'checks': checks,
                  'passed': all(x['passed'] for x in checks), 'llm_tested': False}
    except Exception as exc:
        report = {'passed': False, 'checks': checks, 'error_class': type(exc).__name__, 'llm_tested': False}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
