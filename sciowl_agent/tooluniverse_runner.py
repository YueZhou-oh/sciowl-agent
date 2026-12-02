"""Isolated SDK bridge. JSON on stdin, response file on argv; logs never enter prompts."""
import json
from importlib.metadata import version
from pathlib import Path
import sys


def main():
    request = json.load(sys.stdin)
    from tooluniverse import ToolUniverse
    tu = ToolUniverse()
    names = request['names'] if request['operation'] == 'specs' else [request['name']]
    tu.load_tools(include_tools=names)
    if request['operation'] == 'specs':
        data = {'version': version('tooluniverse'), 'specs': {
            name: tu.tool_specification(name, format='openai') for name in names}}
    elif request['operation'] == 'run':
        data = {'version': version('tooluniverse'), 'result': tu.run({
            'name': request['name'], 'arguments': request['arguments']})}
    else:
        raise ValueError('Unknown bridge operation')
    Path(sys.argv[1]).write_text(json.dumps({'ok': True, 'data': data}, allow_nan=False))


if __name__ == '__main__':
    main()
