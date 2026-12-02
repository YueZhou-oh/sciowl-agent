# ToolUniverse integration

This branch combines PR #11 (bounded discovery), PR #12 (execution contracts,
recovery and evidence assessments), and an opt-in ToolUniverse Python adapter.
Existing MACE/NEP/GRACE execution remains local. External lookups are separately
routed before the simulation branch; they do not require a structure or potential.

## Install and verify

From the repository root, in the SciOWL controller environment:

```bash
python -m pip install -e '.[test,tooluniverse]'
python -m scripts.probe_tooluniverse --config config/tooluniverse.json
```

The optional extra pins the SDK version tested here (1.5.12). The probe checks
Gateway -> SDK subprocess -> live UniProt/PubTator -> evidence storage and fails
with a nonzero exit code unless both services return nonempty expected records.
It writes `runs/tooluniverse-probe.json`. It does not contact an LLM.

The supplied allowlist contains:

| SciOWL alias | ToolUniverse tool |
| --- | --- |
| `tu_uniprot_function` | `UniProt_get_function_by_accession` |
| `tu_literature_search` | `PubTator3_LiteratureSearch` |

## Use with SciOWL

```bash
export SCIOWL_TOOLUNIVERSE_CONFIG="$PWD/config/tooluniverse.json"

# Direct tool connectivity; no model involved.
python -m sciowl_agent.cli --workspace runs/tu-direct \
  tool tu_uniprot_function '{"accession":"P05067"}'

# Agent loop; configure your reachable endpoint as usual.
python -m sciowl_agent.cli --workspace runs/tu-agent agent \
  --base-url "$SCIOWL_BASE_URL" --model "$SCIOWL_MODEL" \
  --protocol schema --session protein-001 --max-steps 12 --follow \
  --request 'Find the UniProt function of P05067. Search for the appropriate tool if needed. Read the relevant evidence pages, summarize the annotations, and cite the returned result_id.'
```

Unset `SCIOWL_TOOLUNIVERSE_CONFIG` to disable integration. Initialization and
schema loading are bounded by the configured timeout. Missing SDK/interpreter,
missing credentials or unavailable schemas fail startup rather than exposing
nonfunctional tools. Per-call failures return `EXTERNAL_TOOL_ERROR` without
invented successful evidence. Run the direct probe first when diagnosing setup.

An optional `python_executable` in the JSON config selects a separate environment
containing ToolUniverse 1.5.12. The controller still needs `jsonschema>=4,<5`.
Only the administrator config controls the interpreter and approved backend
names. A `read_only: true` declaration is an administrator assertion: approve
only tools whose behavior you have checked. The adapter does not sandbox the
SDK or independently prove a tool is read-only. Credentials belong in the
execution environment, never in model arguments or committed configuration.

## Context and evidence behavior

- `search_tools` ranks the union of local operations and allowlisted external
  descriptions. Only up to three optional operation schemas are exposed per
  turn, alongside seven local core tools and one evidence-page reader.
- Exact external argument schemas are loaded from the installed SDK, validated
  with JSON Schema, and passed to native/JSON/schema protocols. Extra top-level
  argument keys are rejected. `$ref` schemas are rejected in this initial
  implementation because they cannot safely be embedded unchanged in the
  constrained action union.
- Full external responses are saved as integrity-checked `external_evidence`
  artifacts. The model sees up to 2,000 characters per page and can call
  `read_external_evidence` with `evidence_id` and `next_offset` as `offset`.
  Previews may cut across JSON tokens: they are text excerpts, not standalone JSON.
- Evidence includes actual backend name, arguments, retrieval time and SDK
  version. Source identifiers and citations remain in the full provider response.
  The returned `result_id` is recognized by the existing report evidence tracker.
- The existing 24 KB schema and request/history guards remain active; this does
  not promise unlimited conversation length. Oversized schemas fail closed.
- External calls run in a fresh SDK process with a 90-second default timeout
  (configurable 1–300 seconds). Output over 8 MB is rejected before ingestion;
  this is not an OS memory/disk quota. No provider logs are inserted into prompts.
- This first adapter supports synchronous read-only JSON object/array lookups,
  not remote long-running jobs, arbitrary code tools, uploads, or MCP transport.
  There is no external-result cache; replay after a controller crash may repeat
  a read-only lookup. The simulation queue and its idempotency remain unchanged.
- Final citations identify external observations, not numerical convergence or
  independently established scientific accuracy. Model prose remains unverified.

External-tool sessions currently cannot be exported using the fixed local-tool
SFT exporter (`export`/tokenization). Its validation rejects unknown external
calls. Train external-tool trajectories only after extending export to preserve
per-decision external schemas; do not silently discard those calls. Existing
local-only trajectory export remains supported.

## Verification

`python -m pytest -q` covers disabled mode, argument rejection, dynamic discovery,
pagination, artifact corruption, upstream errors, process timeout/launch errors,
SDK version drift, and end-to-end mocked endpoint calls in all three protocols.
These endpoint tests exercise the real harness/gateway/store with a fixture SDK
runner. They are not an evaluation of SciOWL model accuracy.

Live connectivity on 2026-12-02 with SDK 1.5.12 succeeded for both example tools.
See `docs/validation/tooluniverse-connectivity.json` for a compact audit of actual
response hashes/counts. No SciOWL endpoint or GPU simulation backend was tested.

References: https://zitniklab.hms.harvard.edu/ToolUniverse/guide/python_guide.html
