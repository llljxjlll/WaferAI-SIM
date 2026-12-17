"""Load the existing Exp1 implementation without ambiguous runner imports."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


old_path = sys.path[:]
old_runner = sys.modules.pop("run_experiment", None)
sys.path.insert(0, str(ROOT / "exps/new_exp1/operator_overlap"))
try:
    exp1 = load("exp3_shared_exp1", ROOT / "exps/new_exp1/operator_overlap/run_experiment.py")
finally:
    sys.path[:] = old_path
    sys.path.insert(0, str(ROOT / "Mesh-Overlap-Scheduler/python"))
    sys.modules.pop("run_experiment", None)
    if old_runner is not None:
        sys.modules["run_experiment"] = old_runner

