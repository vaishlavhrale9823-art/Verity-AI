"""Run the real Step 8 evaluation and persist per-case observability telemetry."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    TELEMETRY_SCHEMA_VERSION,
    evaluate_manifest,
    write_evaluation_outputs,
)
from src.ollama_client import OllamaClientError


def main() -> int:
    try:
        evaluation = evaluate_manifest()
        paths = write_evaluation_outputs(evaluation)
    except OllamaClientError as error:
        print(f"Real evaluation was not run: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"Evaluation could not be completed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(evaluation["metrics"], indent=2))
    print("\nWrote measured artifacts:")
    for path in paths.values():
        print(f"- {path}")
    print(
        "Per-case telemetry is embedded in evaluation_results.json "
        f"(schema version {TELEMETRY_SCHEMA_VERSION})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
