"""Named MatCalc foundation potentials used by the existing ASE worker."""
import sys
from contextlib import redirect_stdout


def validate_config(cfg):
    if not isinstance(cfg.get("model"), str) or not cfg["model"].strip():
        raise ValueError("MatCalc requires a canonical model name in the registry")


def load_calculator(cfg):
    validate_config(cfg)
    try:
        from matcalc import load_fp
        from matcalc.utils import MODEL_REGISTRY
    except ImportError as exc:
        raise ImportError(
            f"Cannot import MatCalc in the worker environment ({exc}). "
            "Install sciowl-agent[matcalc] and the selected MatCalc provider."
        ) from exc
    name = cfg["model"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown canonical MatCalc model: {name}")
    # Device keywords vary across providers. Use the upstream default unless configured.
    options = {"device": cfg["device"]} if "device" in cfg else {}
    # Some providers print initialization messages. Keep CLI stdout valid JSON.
    with redirect_stdout(sys.stderr):
        return load_fp(name, **options)
