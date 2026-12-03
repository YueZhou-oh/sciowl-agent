"""Single source for tool schemas; no filesystem paths or executable code in model arguments."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Structure(Args):
    structure_id: str


class Potential(Structure):
    potential_id: str = "emt_demo"


class SinglePoint(Potential):
    stress_policy: Literal["auto", "required", "skip"] = "auto"


class BatchSinglePoint(Args):
    structure_ids: list[str] = Field(min_length=1, max_length=1000)
    potential_id: str
    stress_policy: Literal["auto", "required", "skip"] = "auto"


class Relax(Potential):
    fmax_eV_per_A: float = Field(default=0.03, gt=0, le=1)
    max_steps: int = Field(default=200, ge=1, le=2000)
    optimizer: Literal["FIRE", "BFGS"] = "FIRE"


class EOS(Potential):
    volume_factors: list[float] = Field(default_factory=lambda: [0.94,0.96,0.98,1.0,1.02,1.04,1.06], min_length=7, max_length=21)


class MD(Potential):
    ensemble: Literal["NVE", "NVT"] = "NVE"
    temperature_K: float = Field(default=100., gt=0, le=2000)
    timestep_fs: float = Field(default=0.5, gt=0, le=2)
    equilibration_steps: int = Field(default=20, ge=0, le=5000)
    production_steps: int = Field(default=100, ge=2, le=10000)
    sample_interval: int = Field(default=5, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**32-1)


class Job(Args):
    job_id: str


class Analysis(Args):
    trajectory_id: str
    element: str
    remove_com_drift: bool = False


class ToolSearch(Args):
    offset: int = Field(default=0, ge=0)
    query: str = Field(min_length=1, max_length=256)


class PotentialList(Args):
    query: str = Field(default="", max_length=256)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=20)


class ExternalEvidence(Args):
    evidence_id: str
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=2000, ge=1, le=2000)


class Empty(Args):
    pass


TOOLS = {
    "inspect_structure": (Structure, "Inspect a registered structure; returns composition, PBC, and geometry diagnostics."),
    "list_potentials": (PotentialList, "Search compact registered potential summaries by ID or backend; paginate with offset. Use check_potential for exact compatibility."),
    "search_tools": (ToolSearch, "Find operations by name or description; use offset to page through matches. Loads up to three matching tool schemas on the next decision, replacing the previous optional tools. Search again if needed."),
    "check_potential": (Potential, "Check element coverage and registry restrictions. Compatibility is not an accuracy guarantee."),
    "evaluate_energy_forces": (SinglePoint, "Queue total energy, forces, and stress for one registered structure. stress_policy: auto returns null when undefined/unavailable; required fails; skip omits calculation."),
    "evaluate_structures": (BatchSinglePoint, "Queue energy, forces and stress for an ordered list of registered structures (up to 1000), reusing one calculator. Returns a predictions JSONL artifact; one record per frame. stress_policy is auto, required, or skip."),
    "submit_relaxation": (Relax, "Queue fixed-cell atomic relaxation; convergence requires final maximum force below requested tolerance."),
    "submit_eos": (EOS, "Queue fixed-fractional-coordinate volume scan and Birch-Murnaghan EOS fit. No internal relaxation per volume."),
    "submit_md": (MD, "Queue fixed-cell ASE MD. Equilibration uses Langevin, production is NVE or Langevin NVT. Output positions remain unwrapped."),
    "get_job_status": (Job, "Read job state; queued/running is not completed or converged."),
    "get_result": (Job, "Get completed calculation result and immutable evidence ID."),
    "cancel_job": (Job, "Request cancellation, checked cooperatively between calculation steps."),
    "analyze_trajectory": (Analysis, "Analyze species-resolved time-origin-averaged MSD. Returns provisional fits, never certifies converged diffusion."),
}


def tool_schemas(names=None):
    return [{"type":"function", "function":{"name":name,"description":description,
             "parameters":model.model_json_schema()}} for name,(model,description) in TOOLS.items() if names is None or name in names]



def external_evidence_schema():
    return {"type": "function", "function": {"name": "read_external_evidence",
            "description": "Read a bounded character page of a stored external lookup response; cite its result_id. Use next_offset for more.",
            "parameters": ExternalEvidence.model_json_schema()}}
