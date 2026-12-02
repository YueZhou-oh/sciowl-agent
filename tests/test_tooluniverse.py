import json
import subprocess

import httpx
import pytest

from sciowl_agent.gateway import Gateway
from sciowl_agent.harness import Harness
from sciowl_agent.model import EndpointModel
from sciowl_agent.store import Store
from sciowl_agent.tooluniverse_backend import ToolUniverseBackend, BackendError


CONFIG = {'tools': {'tu_protein': {'name': 'UniProt_test', 'read_only': True}}}


class Runner:
    def __init__(self, result=None):
        self.calls = []
        self.result = result if result is not None else [{'function': 'x' * 5000}]

    def __call__(self, request):
        self.calls.append(request)
        if request['operation'] == 'specs':
            return {'version': 'test', 'specs': {'UniProt_test': {
                'name': 'UniProt_test', 'description': 'Find UniProt protein function by accession',
                'parameters': {'type': 'object', 'properties': {'accession': {'type': 'string'}}, 'required': ['accession']}}}}
        return {'version': 'test', 'result': self.result}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv('SCIOWL_TOOLUNIVERSE_CONFIG', raising=False)
    runner = Runner()
    backend = ToolUniverseBackend(CONFIG, runner=runner)
    store = Store(tmp_path)
    return store, Gateway(store, external=backend), runner


def test_disabled_no_external_tools(tmp_path, monkeypatch):
    monkeypatch.delenv('SCIOWL_TOOLUNIVERSE_CONFIG', raising=False)
    gateway = Gateway(Store(tmp_path))
    assert not gateway.call('tu_protein', {'accession': 'P05067'})['ok']
    assert not gateway.call('read_external_evidence', {'evidence_id': 'bad'})['ok']
    assert not any(s['function']['name'].startswith('tu_') for s in gateway.selected_schemas([]))


@pytest.mark.parametrize('arguments', [{}, {'accession': 5}, {'accession': 'P05067', 'extra': 'bad'}, {'accession': 'a' * 17000}])
def test_invalid_arguments_rejected_before_execution(setup, arguments):
    store, gateway, runner = setup
    assert not gateway.call('tu_protein', arguments)['ok']
    assert len(runner.calls) == 1


def test_discovery_schema_pagination_and_integrity(setup):
    store, gateway, runner = setup
    discovery = gateway.call('search_tools', {'query': 'UniProt protein'})
    assert discovery['tools'][0]['name'] == 'tu_protein'
    messages = [{'role': 'user', 'content': 'Do science'}, {'role': 'tool', 'content': json.dumps(discovery)}]
    schemas = gateway.selected_schemas(messages)
    schema = next(t for t in schemas if t['function']['name'] == 'tu_protein')
    assert schema['function']['parameters']['required'] == ['accession']
    assert len(schemas) <= 11
    result = gateway.call('tu_protein', {'accession': 'P05067'})
    assert result['ok'] and result['truncated'] and len(result['preview']) == 2000
    eid = result['result_id']
    evidence = store.get_json(eid, 'external_evidence')
    assert evidence['version'] == 'test' and evidence['arguments'] == {'accession': 'P05067'}
    page = gateway.call('read_external_evidence', {'evidence_id': eid, 'offset': result['next_offset']})
    assert page['ok'] and page['offset'] == 2000
    store.artifact(eid).write_text('corrupt')
    assert not gateway.call('read_external_evidence', {'evidence_id': eid})['ok']


@pytest.mark.parametrize('result', [{'error': 'secret'}, {'success': False}, {'status': 'failed'}])
def test_upstream_failure_is_not_successful_evidence(setup, result):
    store, gateway, runner = setup
    runner.result = result
    out = gateway.call('tu_protein', {'accession': 'P05067'})
    assert not out['ok'] and out['error']['code'] == 'EXTERNAL_TOOL_ERROR'
    assert 'secret' not in json.dumps(out) and 'result_id' not in out


def test_real_process_timeout_and_launch_error(setup, monkeypatch):
    _, gateway, _ = setup
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired('sdk', 1)
    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(BackendError, match='timed out'):
        gateway.external._process({'operation': 'specs', 'names': []})
    def missing(*args, **kwargs):
        raise FileNotFoundError('python')
    monkeypatch.setattr(subprocess, 'run', missing)
    with pytest.raises(BackendError, match='interpreter'):
        gateway.external._process({})


@pytest.mark.parametrize('protocol', ['native', 'json', 'schema'])
def test_endpoint_to_gateway_to_evidence_report(setup, protocol):
    store, gateway, runner = setup
    count = 0
    def handle(request):
        nonlocal count
        payload = json.loads(request.content)
        count += 1
        if count == 1:
            action = {'tool': 'search_tools', 'arguments': {'query': 'UniProt protein'}}
        elif count == 2:
            assert 'tu_protein' in request.content.decode()
            action = {'tool': 'tu_protein', 'arguments': {'accession': 'P05067'}}
        else:
            # Evidence comes from a real Gateway observation, not an invented ID.
            state = store.load_session('integration')
            action = {'summary': 'External protein observation retrieved.', 'evidence_ids': state['evidence']}
        if protocol == 'native' and 'tool' in action:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'a', 'type': 'function', 'function': {
                'name': action['tool'], 'arguments': json.dumps(action['arguments'])}}]}
        else:
            message = {'role': 'assistant', 'content': json.dumps(action)}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': message}]})
    model = EndpointModel('http://test/v1', 'test', protocol, client=httpx.Client(transport=httpx.MockTransport(handle)))
    state = Harness(store, gateway, model).run('integration', 'Look up UniProt protein function')
    assert state['status'] == 'completed' and not state['jobs']
    report = store.get_json(state['report_id'])
    assert report['evidence'][0]['data']['provider'] == 'tooluniverse'
    assert not report['commentary_verified']


def test_config_fails_closed():
    with pytest.raises(ValueError, match='read_only'):
        ToolUniverseBackend({'tools': {'tu_bad': {'name': 'anything'}}}, runner=Runner())
    with pytest.raises(ValueError, match='timeout'):
        ToolUniverseBackend(dict(CONFIG, timeout_seconds=float('nan')), runner=Runner())


def test_subprocess_bridge_contract(setup, monkeypatch):
    from pathlib import Path
    _, gateway, _ = setup
    def run(command, **kwargs):
        assert kwargs['timeout'] == 90 and kwargs['stdout'] == subprocess.DEVNULL
        assert json.loads(kwargs['input']) == {'operation': 'specs', 'names': []}
        Path(command[-1]).write_text(json.dumps({'ok': True, 'data': {'version': 'fixture'}}))
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(subprocess, 'run', run)
    assert gateway.external._process({'operation': 'specs', 'names': []}) == {'version': 'fixture'}


def test_version_drift_and_unstructured_response_rejected(setup):
    _, gateway, runner = setup
    runner.result = 'Error: service unavailable'
    assert not gateway.call('tu_protein', {'accession': 'P05067'})['ok']
    runner.result = []
    gateway.external.version = 'changed'
    assert not gateway.call('tu_protein', {'accession': 'P05067'})['ok']


def test_external_discovery_pagination_does_not_grow_context(setup):
    _, gateway, _ = setup
    messages = [{'role': 'user', 'content': 'protein function'}]
    seen = set()
    offset = 0
    while offset is not None:
        out = gateway.call('search_tools', {'query': 'operation', 'offset': offset})
        seen.update(t['name'] for t in out['tools'])
        messages.append({'role': 'tool', 'content': json.dumps(out)})
        schemas = gateway.selected_schemas(messages)
        assert len(schemas) <= 11
        offset = out['next_offset']
    assert 'tu_protein' in seen
