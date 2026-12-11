"""Named MatCalc foundation potentials used by the existing ASE worker."""
import sys
from contextlib import redirect_stdout
from pathlib import Path


def validate_config(cfg):
    if not isinstance(cfg.get("model"), str) or not cfg["model"].strip():
        raise ValueError("MatCalc requires a model name in the registry")
    if "model_path" not in cfg:
        return cfg
    value = cfg["model_path"]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("MatCalc model_path must name a local checkpoint")
    path = Path(value).expanduser().resolve()
    if cfg["model"] == "PET-OMat24-1.0.0-S":
        if not path.is_file() or path.suffix != ".ckpt":
            raise ValueError(f"PET model_path must name an existing .ckpt file: {path}")
        return {**cfg, "model_path": str(path)}
    if cfg["model"] == "UMA-S-1.1":
        required = ("checkpoints/uma-s-1p1.pt", "references/iso_atom_elem_refs.yaml")
    elif cfg["model"].split("-", 1)[0].lower() in {"chgnet", "m3gnet", "qet", "tensornet"}:
        required = ("model.json", "model.pt", "state.pt")
    else:
        raise ValueError(f"Unsupported local MatCalc model: {cfg['model']}")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete local checkpoint at {path}: missing {', '.join(missing)}")
    return {**cfg, "model_path": str(path)}


def load_calculator(cfg):
    cfg = validate_config(cfg)
    try:
        from matcalc import load_fp
        from matcalc.utils import MODEL_REGISTRY
    except ImportError as exc:
        raise ImportError(
            f"Cannot import MatCalc in the worker environment ({exc}). "
            "Install sciowl-agent[matcalc] and the selected MatCalc provider."
        ) from exc
    name = cfg["model"]
    if "model_path" not in cfg and name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown canonical MatCalc model: {name}")
    # Device keywords vary across providers. Use the upstream default unless configured.
    options = {"device": cfg["device"]} if "device" in cfg else {}
    # Some providers print initialization messages. Keep CLI stdout valid JSON.
    with redirect_stdout(sys.stderr):
        if "model_path" in cfg:
            if name == "PET-OMat24-1.0.0-S":
                try:
                    from upet.ase import UPETCalculator
                except ModuleNotFoundError as exc:
                    if exc.name != "upet.ase":
                        raise
                    from upet.calculator import UPETCalculator
                return UPETCalculator(checkpoint_path=cfg["model_path"], **options)
            if name == "UMA-S-1.1":
                from fairchem.core import FAIRChemCalculator
                from fairchem.core.units.mlip_unit import load_predict_unit
                from omegaconf import OmegaConf

                root = Path(cfg["model_path"])
                predictor = load_predict_unit(
                    root / "checkpoints/uma-s-1p1.pt",
                    device=cfg.get("device", "cpu"),
                    atom_refs=OmegaConf.load(root / "references/iso_atom_elem_refs.yaml"),
                )
                return FAIRChemCalculator(predictor, task_name="omat")
            from matcalc.utils import PESCalculator
            return PESCalculator.load_matgl(cfg["model_path"], **options)
        return load_fp(name, **options)
