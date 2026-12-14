"""Optional stdio service for individual Curator operations."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Literal


async def _call(operation: str, **kwargs) -> dict[str, Any]:
    """Isolate Hydra state, native logs and optional runtimes from stdio."""
    import anyio

    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    env["PYTHONSAFEPATH"] = "1"
    request = json.dumps(kwargs, allow_nan=False).encode()
    try:
        with anyio.fail_after(600):
            proc = await anyio.run_process(
                [sys.executable, "-m", "curator_mcp._worker", operation],
                input=request, stderr=None, env=env, check=False,
            )
    except TimeoutError as exc:
        raise TimeoutError(f"{operation} exceeded 600 s. Run large jobs through the CLI.") from exc
    try:
        result = json.loads(proc.stdout)
    except ValueError as exc:
        raise RuntimeError(f"{operation} worker exited {proc.returncode} without a valid result") from exc
    if proc.returncode or not result.get("ok"):
        error = result.get("error") or result.get("error_info") or {}
        raise RuntimeError(f"{error.get('type', operation)}: {error.get('message', 'worker failed')}")
    return result


async def resolve_config(
    command: Literal["train", "tmptrain", "simulate", "evaluate", "select", "label"] = "train",
    cfg: str | dict | None = None, overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Preview a trusted YAML path or config mapping plus key=value overrides. Reports missing inputs without running a job."""
    return await _call("resolve_config", command=command, cfg=cfg, overrides=overrides)


async def inspect_dataset(data: str, limit: int | None = 100) -> dict[str, Any]:
    """Inspect stored labels, elements, atoms and PBC in an ASE file. Use @start:stop or limit, null for all frames."""
    return await _call("inspect_dataset", data=data, limit=limit)


async def list_models(
    elements: list[str] | None = None, backend: str | None = None,
    require: dict[str, bool] | None = None, offset: int = 0, limit: int = 10,
) -> dict[str, Any]:
    """Page through the offline foundation catalog. Unknown element support is unverified. Does not download weights."""
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("offset must be non-negative and limit must be between 1 and 100")
    result = await _call("list_models", elements=elements, backend=backend, require=require)
    result.pop("rejected", None)
    result["candidates"] = result["candidates"][offset:offset + limit]
    result["next_offset"] = offset + limit if offset + limit < result["num_candidates"] else None
    return result


async def inspect_model(model: str, load: bool = False) -> dict[str, Any]:
    """Read metadata of an ID, training run or checkpoint. Opt in to loading only trusted local weights."""
    return await _call("inspect_model", model=model, load=load)


async def predict(
    model: str, data: str, device: str = "cpu", properties: list[str] | None = None,
    cutoff: float | None = None, out: str | None = None, limit: int | None = None,
) -> dict[str, Any]:
    """Predict unlabeled ASE structures with a trusted Torch model. Specify an output directory for more than eight frames."""
    return await _call("predict", model=model, data=data, device=device, properties=properties,
                       cutoff=cutoff, out=out, limit=limit)


async def evaluate(
    model: str, data: str, device: str = "cpu", out: str | None = None, batch_size: int = 8,
    training_backend: Literal["torch", "jax"] = "torch", domain: str | None = None,
    properties: list[str] | None = None, save_data: bool = False,
) -> dict[str, Any]:
    """Compare a trusted model with reference labels. Returns metrics and counts. Use predict for unlabeled structures."""
    return await _call("evaluate", model=model, data=data, device=device, out=out,
                       batch_size=batch_size, training_backend=training_backend, domain=domain,
                       properties=properties, save_data=save_data)


async def select(
    model: str, data: str, budget: int, out: str, method: str | None = None,
    device: str = "cpu", train_set: str | None = None,
) -> dict[str, Any]:
    """Choose structures from a candidate pool using a trusted checkpoint. Provide a fresh output directory and positive budget."""
    cfg = {"train_set": train_set} if train_set is not None else None
    return await _call("select", model=model, data=data, budget=budget, method=method,
                       device=device, out=out, cfg=cfg)


def register_tools(server):
    for operation in (resolve_config, inspect_dataset, list_models, inspect_model, predict, evaluate, select):
        server.tool()(operation)


def build_server():
    try:
        try:
            from mcp.server.mcpserver import MCPServer
        except ModuleNotFoundError as exc:
            if exc.name != "mcp.server.mcpserver":
                raise
            from mcp.server.fastmcp import FastMCP as MCPServer
    except ImportError as exc:
        raise RuntimeError("Install curator-torch[mcp] in this interpreter to start curator-mcp-direct") from exc

    server = MCPServer("curator")
    register_tools(server)
    return server


def main():
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
