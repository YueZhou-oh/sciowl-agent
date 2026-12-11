# SciOWL Agent — executable reference implementation

This package implements the roadmap's constrained scientific-agent core. It includes a real LangGraph tool loop, SQLite session/job persistence, typed tools, content-addressed artifacts, ASE calculation workers, a potential registry, trajectory export, tokenizer-based loss masks, and validation scripts.

**Validation distinction:** local demonstrations use real ASE EMT calculations and a scripted expert policy. EMT is a classical potential, not an MLIP. Those results do not establish SciOWL capability or Ascend performance. SciOWL/NPU, optional MACE, Quantum ESPRESSO, Slurm, and MindSpeed must be validated in your environment. See `docs/STATUS.md`.

## 1. Install and run locally

Python 3.10+ on Linux. Use a separate environment from your NPU model server.

```bash
cd sciowl-agent
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[test,tokenizer]'
python3 -m sciowl_agent.cli --workspace runs/demo demo
bash scripts/run_local_validation.sh
```

The demo relaxes a perturbed periodic Cu cell, records tool observations, and writes `runs/demo/report.json` and `runs/demo/trajectory.jsonl`. Numerical results come from calculation, not hard-coded responses. The demo policy is explicitly scripted; it tests the harness and tools without an LLM.

Validation writes `validation/local/pytest.txt`, `pytest.xml`, `report.json`, and a replay workspace. All scientific examples are bounded demonstrations, not published benchmark scores.

## 2. Connect your SciOWL server

To calculate directly from a local file and a natural-language request, see
[the one-command workflow](docs/ONE_COMMAND.md). It combines import, preflight,
agent decisions, local job execution and result retrieval:

```bash
python3 -m sciowl_agent.cli --registry registry_mace.json run \
  --structure scripts/Cu4_fcc_emt_demo.cif --potential mace_omat \
  "Calculate energy, atomic forces and stress without relaxation."
```

Export SciOWL to a supported Hugging Face format and validate export equivalence independently. In your matched vLLM-Ascend container:

```bash
export SCIOWL_MODEL_PATH=/path/to/exported/SciOWL-Instruct
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export TP_SIZE=4
export MAX_MODEL_LEN=8192
export SCIOWL_API_KEY=YOUR_INTERNAL_SERVICE_KEY
bash scripts/serve_ascend.sh
```

The script is a configurable starting command for Qwen3-style checkpoints; verify parser and flags against the exact installed serving version. It does not install CANN/vLLM or validate your checkpoint. Select TP/device allocation for your actual model and memory. Use private networking/authentication when another host connects.

On the controller host:

```bash
export SCIOWL_BASE_URL=http://YOUR_NPU_SERVER:8000/v1
export SCIOWL_API_KEY=YOUR_INTERNAL_SERVICE_KEY
python3 -m scripts.probe_endpoint --base-url "$SCIOWL_BASE_URL" --output endpoint_probe.json
```

No tool is executed by this probe. It tests a few basic decisions and arguments. If native function calling is not yet learned or parser-compatible, launch serving with `NATIVE_TOOL_CALLING=0` and use `--protocol json` on probe/agent commands. This adapter requests explicit JSON actions using ordinary chat roles.

The model client sends `chat_template_kwargs.enable_thinking=false` by default. Set `SCIOWL_ENABLE_THINKING=1` only after validating your thinking-mode serialization, reasoning parser, and output budget.

For the hosted DeepSeek API, set `SCIOWL_BASE_URL=https://api.deepseek.com`, `SCIOWL_MODEL=deepseek-flash`, and provide your key through `SCIOWL_API_KEY`. Use `--protocol native` for the agent and probe, or select `--protocol json` on both. Requests to `api.deepseek.com` use DeepSeek's non-thinking mode in either protocol.

## 3. Import a structure and run the real agent

```bash
python3 -m sciowl_agent.cli import ./scripts/Cu4_fcc_emt_demo.cif
```

Copy the returned `structure_id` (replace `ARTIFACT_ID` below). Start a worker in a second terminal:

```bash
python3 -m sciowl_agent.cli worker --loop
```

Run the controller:

```bash
python3 -m sciowl_agent.cli agent \
  --session study-003 \
  --protocol json \
  --request 'Inspect structure a_d5e844e8e090c58b4611d1795637ea44f31f0b989d151a69e763f8119247bca7, check the EMT demonstration potential, then relax the atoms at fixed cell to a force tolerance of 0.03 eV/Angstrom. Report actual convergence.'
```

Only use EMT-covered example elements; Fe-containing systems are intentionally rejected. The agent may return `waiting` after submission. After the worker finishes, rerun the same command without `--request` to resume. Repeated invocations of a completed session return its saved result.

Add `--follow --wall-seconds 600` to follow worker completion automatically without calling the model repeatedly while jobs are still running. Internal endpoint requests ignore system proxies by default; set `SCIOWL_TRUST_ENV=1` if your deployment intentionally needs proxy settings (install httpx SOCKS support if relevant).

```bash
python3 -m sciowl_agent.cli --workspace runs/live agent \
  --session study-001 --base-url "$SCIOWL_BASE_URL" --model SciOWL-Instruct
```

Statuses include `thinking`, `waiting`, `completed`, `budget_exhausted`, and `context_limit`. A malformed model response persists a repair instruction; resume manually, bounded by the same step budget. HTTP errors remain visible; rerun after restoring service.

The harness rejects unobserved evidence IDs and pending-job completion claims. Numeric statements in the final qualitative summary are disallowed; evidence tables are populated from tool artifacts. Qualitative commentary is marked unverified. This does not constitute a general semantic proof of scientific correctness.

## 4. Use tools directly

Global `--workspace` and `--registry` flags must appear before the subcommand.

```bash
python3 -m sciowl_agent.cli --workspace runs/live tool list_potentials '{}'
python3 -m sciowl_agent.cli --workspace runs/live tool inspect_structure '{"structure_id":"ARTIFACT_ID"}'
python3 -m sciowl_agent.cli --workspace runs/live tool submit_eos '{"structure_id":"ARTIFACT_ID","potential_id":"emt_demo"}'
python3 -m sciowl_agent.cli --workspace runs/live worker
python3 -m sciowl_agent.cli --workspace runs/live tool get_result '{"job_id":"JOB_ID"}'
```

`worker` processes one queued job; `worker --loop` processes continuously. Calls are normalized and idempotent within a session: identical calculation requests reuse the job. To request an independent replica change the MD seed. To explicitly retry a failed identical calculation after fixing infrastructure, use a new session; review the previous worker first.

Add `--progress` to the worker command for live output on stderr. Each line includes the job ID, operation, and elapsed time. Relaxations report optimizer steps, energy, and maximum force. EOS scans report each volume and energy. MD reports equilibration progress and sampled production frames. Single points report energy and maximum force.

```bash
python3 -m sciowl_agent.cli --workspace runs/live worker --loop --progress
```

Implemented tools: inspection, potential listing/checking, single point, fixed-cell relaxation, fixed-fractional-coordinate EOS, fixed-cell NVE/NVT MD, job status/result/cancellation, and provisional species-resolved MSD analysis.

MD separates Langevin equilibration and production. It saves unwrapped Cartesian coordinates without wrapping, energy, temperature, symbols, and masses. Analysis checks fixed cell and even sampling; it never marks a diffusion fit scientifically converged. No NPT, variable-cell relaxation, phonons, NEB, or uncertainty-calibrated diffusion is claimed.

## 5. Register a real MLIP or DFT backend

### MACE

Install `.[mlip]` in a compatible worker environment; prepare trusted local weights. Copy `configs/registry_mace.example.json`, set actual elements, path, SHA256, device, and domain. The example is deliberately unvalidated and its hash must be replaced.

```bash
sha256sum /path/to/model.model
python3 -m sciowl_agent.cli --workspace runs/mlip --registry my_registry.json \
  tool check_potential '{"structure_id":"ARTIFACT_ID","potential_id":"my_mace"}'
```

The administrator registry is snapshotted into each job, so the worker uses the submitted configuration even if the registry later changes. Weight hashes are rechecked at execution. Upstream MACE NPU devices are intentionally rejected because this package has no validated MACE Ascend implementation. CPU/CUDA adapters are included but require actual-weight validation.

The MACE registry now accepts `default_dtype` (`float32` or `float64`).
`evaluate_energy_forces` supports an explicit stress policy and JSONL export;
`evaluate_structures` evaluates all imported frames with one calculator instance.
Use `import INPUT --all` for XYZ/extXYZ/CIF batches and `export-predictions` to
save results. See [MACE prediction setup and complete commands](docs/MACE_PREDICTIONS.md).

### Quantum ESPRESSO

`configs/registry_qe.example.json` configures ASE Espresso with an administrator-selected `pw.x` command, pseudopotentials, checksums, k-grid, and SCF settings. All examples require real local pseudopotentials and convergence studies. Use the same single-point/relaxation tools with that registry entry. QE runs in an isolated job directory; the model cannot supply executable commands. This adapter is not hardware-tested in the delivered validation.

### Active-learning acquisition

`scripts/select_active_learning.py` evaluates a trusted ensemble on registered candidates and ranks maximum per-atom force disagreement. It preserves member outputs. Supply at least two distinct members; disagreement is not calibrated uncertainty. DFT labeling uses the regular tools. Automatic model retraining/promotion is intentionally not implemented without a scientific training recipe and independent promotion suite.

## 6. Persistence and operational limits

- Atomic SQLite queue claiming and unique request keys prevent duplicate local submissions.
- Sessions are serialized using Linux file locks. Jobs persist independently of graph invocations.
- Stale workers are marked `interrupted`, never automatically resubmitted. Old owners cannot commit results afterward.
- `recover-stale --seconds 3600` is an operator action after checking the worker. It is not automatic job restart.
- Cancellation and the default 600-second limit are cooperative between calculation steps. A hung calculator/kernel requires process/scheduler termination; no hard preemption is claimed.
- SQLite/WAL and session locks are intended for one controller host with local storage. Do not place this DB on a multi-host NFS deployment. Use a service/transactional DB before distributed controllers.
- `scripts/run_in_slurm.sh` runs controller and worker on one allocated host. Configure partition/resources in `sbatch`, provide node-local workspace, and copy artifacts before allocation ends. It is an integration template, not a validated Slurm installation.
- The MVP limits systems to 256 atoms and bounds step counts. Administrators must validate before increasing limits.
- No arbitrary code tool or sandbox is enabled. This is a single-user trusted-workspace implementation, not a hardened multi-tenant web service.

## 7. Generate and export SFT data

```bash
python3 -m scripts.generate_dataset --output generated_dataset --structures 5
python3 -m sciowl_agent.cli --workspace runs/demo export \
  --session demo-relax --output demo_canonical.jsonl
```

The generator executes single-point, relaxation, and MD/MSD seed workflows and records real observations. It marks every record unreviewed. It groups the related Cu family together to prevent leakage; this small corpus cannot provide independent train/test evidence. Expand with different material families, tools, missing-information cases, and verified recovery scenarios.

After review, preserve canonical `tools`, `messages`, and metadata. Set `metadata.reviewed=true` only when review actually happened, or export with `--reviewed`. Failed assistant actions are marked `train=false`; observations remain context. Dataset validation rejects orphan observations and incomplete call chains.

```bash
python3 -m sciowl_agent.cli tokenize --input reviewed.jsonl --output tokenized.jsonl \
  --tokenizer /path/to/local/Qwen3-tokenizer --max-length 8192
```

The converter uses your tokenizer's actual chat template and fast-tokenizer offsets. It creates **one sample per supervised assistant decision**, retaining preceding observations as context. This handles Qwen3's different serialization of the last versus intermediate assistant turn. Only the target assistant span is labeled; preceding assistant turns and system/user/tool spans receive `-100`. Oversized decisions and prefix-unstable templates fail rather than silently corrupting training. The audit field contains rendered text, character spans, target message index, and supervised-token counts; inspect these before training. This reference uses empty thinking spans and does not synthesize chain-of-thought.

Optional ShareGPT export:

```bash
python3 -m sciowl_agent.cli --workspace runs/demo export --session demo-relax \
  --format sharegpt --output sharegpt.jsonl
```

This format requires checking role/tag mappings against your exact MindSpeed handler. Per-message loss-mask recovery records are rejected by this adapter because standard ShareGPT conversion cannot preserve those masks reliably.

## 8. MindSpeed indexed bins

Inside your existing MindSpeed environment with its actual Megatron and torch:

```bash
python3 scripts/build_mindspeed_bins.py --repo /path/to/MindSpeed-LLM \
  --input tokenized.jsonl --output-prefix /path/to/bins/sciowl_tools_train
```

This creates three indexed streams: `*_packed_input_ids_document`, `*_packed_attention_mask_document`, and `*_packed_labels_document`, and performs indexed readback. Signed int32 preserves `-100` labels. The builder refuses to overwrite files. Its integration cannot be executed here without your Megatron/NPU environment.

Use a copy of your validated full-SFT/LoRA launch recipe and point its SFT loader to the new data prefix according to that checkout. First run a tiny overfit/decoded-label audit. No fabricated universally compatible MindSpeed training launch command is supplied. Actual checkpoint conversion, training, and retention evaluation require your code revision and model assets.

## 9. Offline deployment

Run `scripts/build_offline_wheelhouse.sh` on an online machine matching the target's Python/OS/architecture. Transfer wheelhouse, source, tokenizer, and scientific assets. Install without index. The included `validation/environment.txt` records the local validation environment, not an aarch64/CANN compatibility lock. A controller wheelhouse and a matched NPU serving container are separate deliverables.

## 10. Validation and release scope

See `validation/local/report.json` for actual measurements and `docs/STATUS.md` for what is and is not validated. Rerun tests after dependency upgrades or backend changes. Demo success does not imply the roadmap's proposed 85% task success or 98% valid-call targets were achieved by SciOWL.

Evaluate the same small local suite with either policy:

```bash
python3 -m scripts.evaluate_agent --output validation/scripted_evaluation
python3 -m scripts.evaluate_agent --base-url "$SCIOWL_BASE_URL" --model SciOWL-Instruct --output validation/sciowl_evaluation
python3 -m scripts.audit_tokenizer --tokenizer /path/to/local/Qwen3-tokenizer --input runs/demo/trajectory.jsonl --output validation/tokenizer_audit.json
```

The related Cu cases are smoke tests, not an independent scientific benchmark. To enable the real-tokenizer pytest cases, set `SCIOWL_TEST_TOKENIZER=/path/to/local/Qwen3-tokenizer` when running validation. Without that variable those two tests are skipped explicitly.

Primary interfaces: [ASE](https://docs.ase-lib.org/), [LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api), [Qwen function calling](https://qwen.readthedocs.io/en/stable/framework/function_call.html), [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend).


For endpoint, parser, and MACE workflow diagnostics, see [Debug SciOWL tool calls](docs/ENDPOINT_DEBUGGING.md).

Native NEP support: see [NEP predictions](docs/NEP_PREDICTIONS.md).


### Run with automatic potential registry preparation

Configure `SCIOWL_BASE_URL`, `SCIOWL_MODEL`, and your endpoint's API key in the
environment, then run from the repository root:

```bash
bash docs/run_at_once.sh scripts/Cu4_fcc_emt_demo.cif \
  "Use mace to relax below 0.3 eV/Angstrom, up to 5 steps. Retrieve results and report actual convergence."
```

The runner can also be invoked by absolute path from another directory; the CIF
path is resolved relative to your current directory. It imports the structure,
lets the agent check compatibility and select the requested registered potential,
and retrieves results. Five optimization steps are a limit, not a convergence guarantee.

`scripts/prepare_registry.py` merges `registry_mace.json`, `registry_nep.json`, `registry_grace.json`,
`registry_matcalc.json`, and `registry_sevennet.json`
from the repository root and `registry/`. The worker uses the merged registry for
compatibility checks and calculator selection.
Conflicting entries fail explicitly. `SCIOWL_REGISTRY` optionally selects a single
existing registry instead. Checkpoint, executable, and runtime-library paths in
`registry/registry_nep.json` describe the configured local installation; adjust
these paths and verify hashes for other machines. The checkpoint and executable
are not included in this repository.

Each invocation writes a separate directory under `runs/calculation-*` containing
the prepared registry (unless overridden), workspace, progress log, and captured
stdout. `SCIOWL_PYTHON`, `SCIOWL_PROTOCOL`, `SCIOWL_MAX_TOKENS`, and
`SCIOWL_HTTP_TIMEOUT` optionally override runner defaults.

Final summaries may contain digits, including model names, formulas, and numerical
results supported by cited evidence. Commentary remains explicitly unverified;
tool-generated evidence is authoritative. Evidence IDs must still have been
observed in the session, and pending jobs prevent finalization.

### GRACE with a separate Python environment

GRACE is supported through the existing prediction and relaxation tools. Register
it once with `python3 scripts/register_grace.py --elements Cu`, then run
`bash docs/run_grace_api.sh` or name `grace` in your natural-language request.
Inference uses `/dpc-zhouy/zhouy/miniconda3/envs/GRACE/bin/python`, independently
of the agent's Python. See [GRACE setup and examples](docs/GRACE_PREDICTIONS.md)
for verified element coverage, model registration, batch predictions, and limits.

### Bounded tool context

The harness exposes a stable core and up to three relevant operations per turn.
`search_tools` loads other operations on demand; `list_potentials` returns compact,
paginated summaries. Complete registry configuration stays in the backend.
See [context management](docs/CONTEXT_MANAGEMENT.md) for limits, compatibility
changes, verification, and endpoint probe comparisons.

### Scientific reliability

Explicit potential/operation constraints are enforced before submission. Endpoint
failures preserve resumable checkpoints, and reports assess every job separately
from unverified model commentary. See [scientific reliability](docs/SCIENTIFIC_RELIABILITY.md)
for CLI examples, recovery, outcome meanings, and evaluation limits.

### ToolUniverse scientific lookups

An optional ToolUniverse adapter adds allowlisted protein and literature lookups
through bounded discovery, exact argument schemas and paginated evidence. It
coexists with local scientific calculators. See [installation, live probe and
agent usage](docs/TOOLUNIVERSE.md).

### Offline Swiss-Prot function lookup

Build an index once from your reviewed UniProt XML or XML.gz. Supply the release
identifier of your download. Rebuilding replaces the index after a successful import.

```bash
export SCIOWL_SWISSPROT_DB=/data/swissprot.sqlite
python -m sciowl_agent.swissprot --xml /data/uniprot_sprot.xml.gz --db "$SCIOWL_SWISSPROT_DB" --release YOUR_RELEASE
unset SCIOWL_TOOLUNIVERSE_CONFIG
python -m sciowl_agent.cli --workspace runs/offline tool local_uniprot_function '{"accession":"P05067"}'
```

The agent discovers this tool when the DB variable is set. Primary and secondary
accessions resolve to the reviewed record. Results include function annotations,
linked evidence, the snapshot label, and a citable artifact ID. An absent accession
returns a local miss. No ToolUniverse installation is needed for this backend.

### MatCalc foundation potentials

Use the [MatCalc registry](registry/registry_matcalc.json) with the existing single-point,
batch, fixed-cell relaxation, EOS, and MD tools. Each ID selects one canonical checkpoint.
The MACE OMat24, CHGNet, M3GNet, QET, and TensorNet entries share the
`omat24_matpes_89` element set. It covers H through Pu excluding Po, At, Rn, Fr,
and Ra. Other sample entries use a Cu allowlist. To set a custom allowlist,
replace `element_set` with an inline `elements` array for the selected checkpoint.
SciOWL resolves the allowlist locally and records the resolved list in the job.
The one-command prompt includes a potential count or the requested potential's
compatibility summary. Use `list_potentials` to retrieve catalog details as needed.

| SciOWL potential ID | MatCalc provider extra |
| --- | --- |
| `matcalc_m3gnet`, `matcalc_chgnet`, `matcalc_tensornet`, `matcalc_qet` | `matgl` |
| `matcalc_sevennet` | `sevennet` |
| `matcalc_orb` | `orb` |
| `matcalc_pet` | `upet` |
| `matcalc_uma` | `fairchem` |

From the repository root, select a Python 3.12 environment for MatCalc 0.8.0.
Install the extra for the checkpoint you want. For example, to run SevenNet:

```bash
export SCIOWL_PYTHON="$(command -v python3.12)"
"$SCIOWL_PYTHON" -m pip install '.[matcalc]' 'matcalc[sevennet]==0.8.0'
export SCIOWL_REGISTRY="$PWD/registry/registry_matcalc.json"
bash docs/run_at_once.sh scripts/Cu4_fcc_emt_demo.cif \
  'Use matcalc_sevennet to relax Cu to 0.3 eV/Angstrom in at most 5 steps and report actual convergence.'
```

Set the usual endpoint variables for the agent. To smoke-test the calculator directly,
install pytest in that environment and run
`SCIOWL_TEST_MATCALC_ID=matcalc_sevennet "$SCIOWL_PYTHON" -m pytest -q tests/test_matcalc.py -k pretrained_copper`.
The smoke test requests energy, forces, and periodic stress. Provider packages can have
different dependency requirements, so select the corresponding worker environment per run.
Providers manage their own checkpoint downloads and authentication. For offline work,
stage the provider's weights/cache first. The sample entries use upstream device defaults.
Supply a registry `device` only for loaders that accept it. Job provenance captures the
canonical model name and installed package versions. The native local MACE and isolated
GRACE integrations remain available through their existing registries.

#### PET on Torch 2.6.0 and V100

If PET fails on its first force evaluation with `scatter(): Expected dtype int64 for index`
in metatrain 2026.4.1, use a dedicated PET worker environment with the existing
Torch 2.6.0+cu124 installation. From the activated environment:

```bash
export SCIOWL_PYTHON="$CONDA_PREFIX/bin/python"
# From the SciOWL repository root, using Python 3.12 with torch 2.6.0+cu124 installed:
"$SCIOWL_PYTHON" -m pip install -e '.[pet-v100]'
```

For the V100 setup where the installed Warp build requires a newer CUDA driver,
the following command also removes the incompatible optional acceleration packages.
The PET version pins address the scatter error. Removing Warp is a separate environment change.

```bash
"$SCIOWL_PYTHON" -m pip uninstall -y nvalchemi-toolkit-ops warp-lang
"$SCIOWL_PYTHON" -m pip check
"$SCIOWL_PYTHON" -c 'from upet.calculator import UPETCalculator; print("PET import OK")'
```

Set `matcalc_pet.model_path` in the registry to the local
`pet-omat-s-v1.0.0.ckpt` file. SciOWL's local loader supports the UPET 0.2.6
import path. Installing the MatCalc 0.8.0 `upet` extra again requests UPET
0.3.0 or newer. Verify force evaluation on the target worker before relying on
the relaxation results.

#### Local UMA Small 1.1 checkpoint

In the existing `matcalc_uma` registry entry, keep `"model": "UMA-S-1.1"`
and set `model_path` to the local UMA directory. The worker reads
`checkpoints/uma-s-1p1.pt` and `references/iso_atom_elem_refs.yaml` under
that directory and uses the FairChem `omat` task. Select `"device": "cuda"`
for a GPU worker. This path uses the local loader from fairchem-core 2.6.0.

#### Local MatGL checkpoints

For CHGNet, M3GNet, QET, and TensorNet, set `model_path` in the corresponding
MatCalc registry entry to a directory containing `model.json`, `model.pt`, and
`state.pt`. The worker loads that directory directly. A missing file fails
preflight. Omit `model_path` to use the existing named-model lookup.
Use an absolute path shared by the CLI and worker. Relative paths resolve from
the submitting process's working directory. Keep `model`, `revision`, and
`domain` consistent with the weights actually staged.

For example, copy the registry, update QET, and select the copy:

```bash
export SCIOWL_REGISTRY="$PWD/registry.local.json"
python - <<'PYTHON'
import json
import os
from pathlib import Path

cfg = json.loads(Path("registry/registry_matcalc.json").read_text())
weights = Path("/dpc-zhouy/zhouy/sciowl-agent-ckpts/QET-PES-MatPES-PBE-2025.3")
cfg["matcalc_qet"].update(model=weights.name, revision=weights.name,
                          domain=f"{weights.name}; Cu example registry",
                          model_path=str(weights))
Path(os.environ["SCIOWL_REGISTRY"]).write_text(json.dumps(cfg, indent=2) + "\n")
PYTHON
```

#### Checking QET on a V100 worker

From the repository root, use the same Python interpreter and checkpoint as the
worker. This opt-in test evaluates energy and atomic forces on the Cu CIF.
It runs offline and needs no LLM endpoint.

```bash
export SCIOWL_PYTHON="$CONDA_PREFIX/bin/python"
export SCIOWL_TEST_QET_PATH="/dpc-zhouy/zhouy/sciowl-agent-ckpts/QET-PES-MatPES-PBE-2025.3"
SCIOWL_TEST_QET_DEVICE=cuda "$SCIOWL_PYTHON" -m pytest -q tests/test_matcalc.py::test_local_qet_inference
```

On the reported Torch 2.6.0+cu124 setup, two failures occurred at different stages.

- During checkpoint loading, MatGL wrapped a Torch custom-op registration error
  in `Bad serialized model or bad model name`. Look for `infer_schema` and
  `list[Tensor]` in the original exception before replacing checkpoint files.
- During the first energy evaluation, the neighbor-list provider requested
  `cuda:0` from Warp. Warp 1.20.0 reported only a CPU device and required
  a newer driver than the installed CUDA 12.4 driver. A successful calculator
  constructor does not exercise this path.

To isolate the device issue, repeat the test with `SCIOWL_TEST_QET_DEVICE=cpu`.
For dependency experiments, clone the worker environment first, check its
installed requirements with `python -m pip check`, and rerun the CUDA test
before submitting a relaxation. A CPU pass verifies only the CPU path.

**After uninstalling `nvalchemi-toolkit-ops` and `warp-lang`**

Removing these packages can leave an installed provider with an unsatisfied
dependency. A clean dependency check alone cannot establish CUDA compatibility.

- [ ] Activate the worker environment and confirm its interpreter with
  `python -c 'import sys; print(sys.executable)'`. Set
  `export SCIOWL_PYTHON="$(command -v python)"` for the subsequent run.
- [ ] Run `python -m pip show nvalchemi-toolkit-ops warp-lang`. After removal,
  expect pip to report both packages as missing.
- [ ] Run `python -m pip check`. If it reports a missing requirement, record
  the provider and version it names. Resolve the conflict in a cloned worker
  environment before submitting jobs. A later provider install or upgrade can
  pull the packages back in.
- [ ] Run the offline QET smoke test above with `SCIOWL_TEST_QET_DEVICE=cuda`
  in a fresh process. Confirm pytest reports **1 passed** before running a
  relaxation. A skipped test means inference was never exercised.

### SevenNet with the existing Python 3.10 worker

The native `sevennet_0` entry uses SevenNet's ASE calculator and the same `7net-0`
checkpoint as MatCalc's `SevenNet-MPtrj-0`. In the active SciOWL environment,
the following pins the Torch distribution version recorded for pip during dependency resolution:

```bash
export SCIOWL_PYTHON="$(python -c 'import sys; print(sys.executable)')"
pin="$(mktemp)"
"$SCIOWL_PYTHON" -c 'from importlib.metadata import version; print("torch==" + version("torch"))' > "$pin"
"$SCIOWL_PYTHON" -m pip install --dry-run -c "$pin" '.[sevennet]'
# Proceed only if the plan keeps the installed torch distribution.
"$SCIOWL_PYTHON" -m pip install -c "$pin" '.[sevennet]'
export SCIOWL_REGISTRY="$PWD/registry/registry_sevennet.json"
bash docs/run_at_once.sh scripts/Cu4_fcc_emt_demo.cif \
  'Use sevennet_0 to relax below 0.3 eV/Angstrom in at most 5 steps and report actual convergence.'
```

The example admits Cu and uses SevenNet's automatic device selection. Set the registry
entry's `device` to `cuda` to require a GPU. Each other provider has its own dependencies.
