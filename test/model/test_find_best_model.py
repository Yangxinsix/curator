import json
import os

import pytest

from curator.utils import find_best_model


@pytest.fixture
def models(tmp_path):
    path = tmp_path / "run" / "model_path"
    path.mkdir(parents=True)
    (path / "best_model_val_total_loss=0.14.ckpt").touch()
    (path / "best_model_val_total_loss=0.02.ckpt").touch()
    (path / "last.ckpt").touch()
    return path


def record(models, path, *, best=0.123456, backend="torch", schema=1):
    training = {
        "schema": schema,
        "artifacts": {"best_checkpoint": str(path)},
        "monitor": {"name": "val_forces_rmse_global", "best": best},
    }
    (models.parent / "manifest.json").write_text(json.dumps(dict(backend=backend, training=training)))


@pytest.mark.parametrize("absolute", [True, False])
def test_manifest_overrides_filename_and_last(models, absolute):
    best = models / "best_model_val_total_loss=0.14.ckpt"
    record(models, best if absolute else best.relative_to(models.parent))
    for directory in (models, models.parent):
        assert find_best_model(str(directory)) == (best, 0.123456)
    assert find_best_model(models / "last.ckpt") == (models / "last.ckpt", None)


@pytest.mark.parametrize("score", [None, "broken", True, float("nan")])
def test_unknown_score_never_guessed_from_filename(models, score):
    best = models / "best_model_val_total_loss=0.14.ckpt"
    record(models, best, best=score)
    assert find_best_model(models) == (best, None)


@pytest.mark.parametrize("contents", ["", "[", '["bad"]', '{"training":{"schema":1,"artifacts":[]}}'])
def test_bad_manifest_keeps_legacy_selection(models, contents):
    (models.parent / "manifest.json").write_text(contents)
    assert find_best_model(models.parent) == (models / "best_model_val_total_loss=0.02.ckpt", 0.02)


def test_unknown_schema_backend_or_missing_file_ignored(models):
    legacy = (models / "best_model_val_total_loss=0.02.ckpt", 0.02)
    for options in ({"backend": "jax"}, {"schema": 2}, {"schema": True}):
        record(models, models / "last.ckpt", **options)
        assert find_best_model(models) == legacy
    record(models, "model_path/missing.ckpt")
    assert find_best_model(models) == legacy


def test_respects_explicit_directory_even_with_valid_parent_manifest(models):
    sibling = models.parent / "other.ckpt"
    sibling.touch()
    record(models, sibling)
    assert find_best_model(models.parent) == (sibling, 0.123456)
    assert find_best_model(models) == (models / "best_model_val_total_loss=0.02.ckpt", 0.02)


def test_moved_or_escaped_paths_never_load_another_run(models):
    run = models.parent
    external = run.parent / "old.ckpt"
    external.touch()
    link = models / "best_model_val_total_loss=0.01.ckpt"
    link.symlink_to(external)
    for source in (external, "../old.ckpt", link):
        record(models, source)
        for directory in (models, run):
            assert find_best_model(directory) == (models / "best_model_val_total_loss=0.02.ckpt", 0.02)


def test_legacy_fallback_scans_supplied_directory_first(models):
    first = models.parent / "custom.ckpt"
    second = models.parent / "last.ckpt"
    first.touch()
    second.touch()
    os.utime(first, (1, 1))
    assert find_best_model(models.parent) == (second, None)
    assert find_best_model(models / "missing") is None


def test_resume_after_interruption_before_manifest_is_written(models):
    latest = models / "last-v1.ckpt"
    latest.touch()
    os.utime(models / "last.ckpt", (1, 1))
    (models / "last-unrelated.ckpt").touch()
    for source in (models, models.parent):
        assert find_best_model(source, resume=True) == (latest, None)
        assert find_best_model(source) == (models / "best_model_val_total_loss=0.02.ckpt", 0.02)


def test_no_eligible_validation_does_not_select_an_old_best(models):
    artifacts = dict(best_checkpoint=None, last_checkpoint="model_path/last.ckpt")
    training = dict(schema=1, status="completed", artifacts=artifacts)
    path = models.parent / "manifest.json"
    path.write_text(json.dumps(dict(backend="torch", training=training)))
    assert find_best_model(models.parent) == (models / "last.ckpt", None)
    training["status"] = "running"
    path.write_text(json.dumps(dict(backend="torch", training=training)))
    assert find_best_model(models) is None


def test_loader_and_training_result_agree_on_manifest(models):
    import torch
    from curator.utils import load_models
    from curator_mcp.runners.train import collect_train_result

    best = models / "custom.ckpt"
    expected = torch.nn.Linear(1, 1)
    torch.save({"model": expected}, best)
    record(models, best.relative_to(models.parent))
    for actual in load_models([models.parent, models], device="cpu"):
        torch.testing.assert_close(actual.weight, expected.weight)
    result = collect_train_result(str(models.parent))
    assert result["best_checkpoint"] == str(best)
    assert result["best_metric"] == 0.123456
