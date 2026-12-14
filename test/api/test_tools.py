"""Consumer-level tests for CLI output, diagnostics and the stdio protocol."""
import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

from curator import api
from curator.commands import tools
from curator.commands.tool_io import run_cli


def test_import_and_diagnostics(monkeypatch):
    monkeypatch.setenv("PATH", "")
    result = api.doctor()
    assert Path(result["python"]) == Path(sys.executable)
    assert result["commands"]["curator-mcp"] is None
    assert result["warnings"]
    assert "torch" in result["available"]


def test_stdout_is_one_document(capsys):
    def noisy():
        print("loading")
        return {"ok": True, "value": 3}

    assert run_cli(noisy) == 0
    output = capsys.readouterr()
    assert output.err == "loading\n"
    assert json.loads(output.out)["value"] == 3
    assert run_cli(lambda: {"ok": True, "value": float("nan")}) != 0
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "ValueError"


def test_cli_json_errors(capsys):
    with pytest.raises(SystemExit) as err:
        tools.predict_main(["--model", "missing", "--json"])
    assert err.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "ArgumentError"
    assert tools.inspect_main(["dataset", "no-such-frame.traj", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "FileNotFoundError"


@pytest.mark.parametrize("name", ["train", "tmptrain", "simulate", "select", "label", "evaluate"])
def test_configured_cli_preview_has_no_side_effects(name, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["run_path=untouched", "--json", "--dry-run"]
    assert tools._configured(name, args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output == api.resolve_config(name, overrides=args[:1])
    assert not list(tmp_path.iterdir())


def test_training_preview_hydra_options_and_file(tmp_path, capsys):
    path = tmp_path / "with spaces.yaml"
    path.write_text("trainer:\n  max_steps: 9\n", encoding="utf8")
    args = [f"cfg={path}", "trainer.max_steps=3", "--json", "--dry-run"]
    assert tools._configured("train", args) == 0
    assert json.loads(capsys.readouterr().out)["config"]["trainer"]["max_steps"] == 3
    assert tools._configured("train", args + ["cfg=other.yaml"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_stdio_from_another_directory(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    data = tmp_path / "sample.xyz"
    data.write_text("2\n\nH 0 0 0\nH 0 0 0.7\n", encoding="utf8")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
               PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    server = mcp.StdioServerParameters(
        command=sys.executable, args=["-m", "curator_mcp.direct"], cwd=tmp_path, env=env,
    )

    async def exercise():
        async with stdio_client(server) as (reader, writer):
            async with mcp.ClientSession(reader, writer) as client:
                await client.initialize()
                response = await client.list_tools()
                assert {t.name for t in response.tools} == {
                    "inspect_dataset", "list_models", "inspect_model", "predict",
                    "select", "evaluate", "resolve_config",
                }
                preview = await client.call_tool("resolve_config", {"overrides": ["trainer.max_steps=3"]})
                assert not preview.model_dump(by_alias=True)["isError"]
                assert preview.model_dump(by_alias=True)["structuredContent"]["config"]["trainer"]["max_steps"] == 3
                failed = await client.call_tool("inspect_dataset", {"data": "absent.xyz"})
                assert failed.model_dump(by_alias=True)["isError"]
                result = await client.call_tool("inspect_dataset", {"data": data.name})
                assert result.model_dump(by_alias=True)["structuredContent"] == api.inspect_dataset(data)

    asyncio.run(exercise())


def test_predict_dry_run_uses_the_same_validation(tmp_path, capsys):
    args = ["--model", "future.ckpt", "--data", "future.traj", "--out", str(tmp_path),
            "--dry-run", "--json"]
    assert tools.predict_main(args) == 0
    assert json.loads(capsys.readouterr().out)["config"]["properties"] == ["energy", "forces"]
    assert tools.predict_main(args + ["--limit", "0"]) != 0
    assert "limit" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not list(tmp_path.iterdir())
