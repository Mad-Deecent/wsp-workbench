import importlib.util
import math


def _objective(x: float, y: float) -> float:
    return math.sin(x) * math.cos(y) + math.sin(x * y) + (x * x + y * y) / 20.0


def evaluate(program_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        x, y = mod.search_minimum(_objective, bounds=(-5.0, 5.0), steps=200)
        x = max(-5.0, min(5.0, float(x)))
        y = max(-5.0, min(5.0, float(y)))
        val = _objective(x, y)
        return {"combined_score": -val, "objective_value": val}
    except Exception as exc:
        return {"combined_score": -100.0, "error": str(exc)}
