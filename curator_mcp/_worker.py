"""A single API call in the server's own Python environment."""
import json
import sys

from curator import api
from curator.commands.tool_io import run_cli


def _execute():
    name, = sys.argv[1:]
    if name not in {"resolve_config", "inspect_dataset", "list_models", "inspect_model",
                    "predict", "evaluate", "select"}:
        raise ValueError(f"Unknown tool {name}")
    options = json.load(sys.stdin)
    inline = name == "predict" and options.get("out") is None
    limit = options.get("limit")
    if inline and (limit is None or limit > 8):
        options["limit"] = 9
    result = getattr(api, name)(**options)
    if inline and result["num_structures"] > 8:
        raise ValueError("Provide out for JSONL predictions or limit the input to at most eight frames")
    if inline:
        result["limit"] = limit
    return result


if __name__ == "__main__":
    raise SystemExit(run_cli(_execute))
