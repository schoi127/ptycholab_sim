"""Single source of truth for where a recon_gpu job actually writes each dataset.

The engine renames the OUTPUT directory (h5_half_A -> even, h5_half_B -> odd) while
the dataset name stays h5_* because it keys seeds and half-independence.  A job spec
whose `outputs` uses the dataset names therefore points at paths that never exist,
and the run is marked FAILED after finishing correctly (2026-09-10, the whole
v7_match trio).  Import the engine's own alias table so the two cannot drift.

The engine is found under the simulation project root, $PTYCHOLAB_SIM_ROOT (default: the
folder that contains campaigns/ and core/, located relative to this file).
"""
import importlib.util, os, sys
from pathlib import Path

os.environ.setdefault("PTYCHOLAB_SIM_ROOT", str(Path(__file__).resolve().parents[3]))
_ENGINE = str(Path(os.environ["PTYCHOLAB_SIM_ROOT"]) / "core/gpu/rpie_gpu.py")


def _engine():
    if "rg_alias" not in sys.modules:
        spec = importlib.util.spec_from_file_location("rg_alias", _ENGINE)
        m = importlib.util.module_from_spec(spec)
        sys.modules["rg_alias"] = m
        spec.loader.exec_module(m)
    return sys.modules["rg_alias"]


def alias(cfg: dict, dataset_name: str) -> str:
    return _engine().output_alias(cfg, dataset_name)


def recon_outputs(out_root, cfg: dict, datasets) -> list[str]:
    """The reconstruction.h5 paths this job will really produce."""
    return [str(Path(out_root) / alias(cfg, ds) / "reconstruction.h5") for ds in datasets]
