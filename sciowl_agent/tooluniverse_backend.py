"""Opt-in, allowlisted ToolUniverse lookups with bounded process execution.

Configuration is administrator-owned. Model arguments never select a Python
executable, package, URL, or tool outside this catalog.
"""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from .store import canonical


class BackendError(ValueError):
    pass


class ToolUniverseBackend:
    def __init__(self, config, runner=None):
        from jsonschema import Draft202012Validator
        self.config = config
        self.python = config.get('python_executable', sys.executable)
        self.timeout = config.get('timeout_seconds', 90)
        if not isinstance(self.timeout, (int, float)) or not math.isfinite(self.timeout) or not 1 <= self.timeout <= 300:
            raise ValueError('ToolUniverse timeout_seconds must be between 1 and 300')
        self.names = config.get('tools', {})
        if not isinstance(self.names, dict) or not 1 <= len(self.names) <= 100:
            raise ValueError('Configure 1 to 100 approved read-only ToolUniverse tools')
        for alias, entry in self.names.items():
            if not re.fullmatch(r'tu_[a-zA-Z0-9_]{1,60}', alias):
                raise ValueError('ToolUniverse aliases must start with tu_ and fit 64 characters')
            if not isinstance(entry, dict) or entry.get('read_only') is not True or not isinstance(entry.get('name'), str):
                raise ValueError('Each tool requires a backend name and explicit read_only: true declaration')
        self.runner = runner or self._process
        metadata = self.runner({'operation': 'specs', 'names': [v['name'] for v in self.names.values()]})
        self.version = metadata['version']
        self.schemas = {}
        self.validators = {}
        for alias, entry in self.names.items():
            spec = metadata['specs'][entry['name']]
            if not isinstance(spec, dict):
                raise ValueError('Configured ToolUniverse tool is unavailable; check name and required credentials')
            function = spec.get('function', spec)
            parameters = function['parameters']
            # The selected schemas are embedded inside an action union; reject
            # unresolved references instead of producing broken endpoint schemas.
            def has_ref(value):
                if isinstance(value, dict):
                    return '$ref' in value or any(has_ref(v) for v in value.values())
                return isinstance(value, list) and any(has_ref(v) for v in value)
            if has_ref(parameters):
                raise ValueError('ToolUniverse schemas containing $ref are not supported')
            if parameters.get('type') != 'object':
                raise ValueError('ToolUniverse arguments must have an object schema')
            parameters = dict(parameters, additionalProperties=False)
            Draft202012Validator.check_schema(parameters)
            self.validators[alias] = Draft202012Validator(parameters)
            self.schemas[alias] = {'type': 'function', 'function': {
                'name': alias, 'description': '[External read-only lookup] ' + function.get('description', '')[:900],
                'parameters': parameters}}

    @classmethod
    def from_environment(cls):
        path = os.environ.get('SCIOWL_TOOLUNIVERSE_CONFIG')
        return cls(json.loads(Path(path).read_text())) if path else None

    def _process(self, request):
        bridge = Path(__file__).with_name('tooluniverse_runner.py')
        with tempfile.TemporaryDirectory(prefix='sciowl-tu-') as directory:
            output = Path(directory) / 'response.json'
            try:
                completed = subprocess.run(
                    [self.python, str(bridge), str(output)], input=canonical(request),
                    text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                raise BackendError('ToolUniverse call timed out; no successful evidence was recorded') from exc
            except OSError as exc:
                raise BackendError('Cannot start configured ToolUniverse Python interpreter') from exc
            if completed.returncode or not output.exists():
                raise BackendError('ToolUniverse process failed; check its environment and service availability')
            if output.stat().st_size > 8_000_000:
                raise BackendError('ToolUniverse response exceeds 8 MB storage limit')
            response = json.loads(output.read_text())
            if not response.get('ok'):
                raise BackendError('ToolUniverse reported an execution failure')
            return response['data']

    def call(self, store, alias, arguments):
        if alias not in self.schemas:
            raise ValueError('ToolUniverse tool is not allowlisted')
        if len(canonical(arguments).encode()) > 16000:
            raise ValueError('ToolUniverse arguments exceed 16000 bytes')
        errors = list(self.validators[alias].iter_errors(arguments))
        if errors:
            # No raw values or provider messages in diagnostics.
            raise ValueError('ToolUniverse arguments do not match the selected tool schema: ' + str(errors[0].validator))
        result = self.runner({'operation': 'run', 'name': self.names[alias]['name'], 'arguments': arguments})
        if result['version'] != self.version:
            raise BackendError('ToolUniverse version changed since schema loading; restart the agent')
        data = result['result']
        if not isinstance(data, (dict, list)):
            raise BackendError('ToolUniverse returned an unsupported response; expected a JSON object or array')
        if isinstance(data, dict) and (data.get('error') or data.get('status') in ('error', 'failed') or data.get('success') is False):
            raise BackendError('ToolUniverse upstream lookup failed; no successful evidence was recorded')
        evidence = {'provider': 'tooluniverse', 'tool': self.names[alias]['name'],
                    'alias': alias, 'arguments': arguments, 'version': result['version'],
                    'retrieved_at': datetime.now(timezone.utc).isoformat(), 'response': data,
                    'notice': 'External source observation, not independently verified scientific truth.'}
        encoded = canonical(evidence)
        if len(encoded.encode()) > 8_000_000:
            raise BackendError('ToolUniverse response exceeds 8 MB storage limit')
        eid = store.put_json(evidence, 'external_evidence')
        return evidence_page(store, eid)


def evidence_page(store, evidence_id, offset=0, limit=2000):
    """Bound excerpts by characters (at most 4 UTF-8 bytes per character)."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 2000:
        raise ValueError('Invalid external evidence page')
    data = store.get_json(evidence_id, 'external_evidence')
    text = canonical(data['response'])
    end = min(offset + limit, len(text))
    return {'ok': True, 'result_id': evidence_id, 'provider': data['provider'],
            'tool': data['tool'], 'preview': text[offset:end], 'offset': offset,
            'next_offset': end if end < len(text) else None, 'total_chars': len(text),
            'truncated': end < len(text), 'notice': data['notice']}
