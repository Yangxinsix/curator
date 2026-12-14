from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from curator.data import properties
from curator.layer import FeatureProjection, ProjectedElementEmbedding
from curator.model import Painn
from curator.train.distill import prepare_teacher_model_for_offline_distillation


def test_feature_projection_writes_requested_output():
    module = FeatureProjection(4, 7)
    data = {properties.node_final_feature: torch.randn(3, 4)}

    assert module(data)[properties.node_feature_distill].shape == (3, 7)
    assert module.model_outputs == [properties.node_feature_distill]


def test_projected_element_embedding_loads_frozen_table(tmp_path):
    path = tmp_path / "teacher_embeddings.npy"
    np.save(path, np.arange(30, dtype=np.float32).reshape(10, 3))
    module = ProjectedElementEmbedding(path, out_features=5, index_offset=1)

    output = module(torch.tensor([0, 5]))
    output.sum().backward()

    assert output.shape == (2, 5)
    assert "embeddings" not in dict(module.named_parameters())
    assert module.projection.weight.grad is not None


def test_painn_export_preserves_injected_embedding():
    embedding = ProjectedElementEmbedding(torch.randn(10, 6), 8, index_offset=1)
    source = Painn(
        num_interactions=1,
        num_features=8,
        cutoff=5.0,
        num_elements=9,
        atomic_number_offset=1,
        atom_embedding=embedding,
    )

    rebuilt = Painn(**source.export_init_kwargs())

    assert isinstance(rebuilt.atom_embedding, ProjectedElementEmbedding)
    assert rebuilt.atom_embedding.index_offset == 1
    assert torch.equal(rebuilt.atom_embedding.embeddings, embedding.embeddings)


def test_node_features_round_trip_through_sqlite(tmp_path):
    apsw = pytest.importorskip("apsw")
    from curator.data.sql_database import QMDatabase, STANDARD_COLUMN_SPECS

    path = tmp_path / "features.sqlite"
    extra_columns = {
        properties.teacher_node_features: dict(
            STANDARD_COLUMN_SPECS[properties.node_final_feature]
        )
    }
    db = QMDatabase(
        str(path),
        flags=apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE,
        extra_columns=extra_columns,
    )
    features = np.arange(15, dtype=np.float32).reshape(3, 5)
    db.add_data(
        {
            properties.atomic_numbers: np.array([1, 6, 8], dtype=np.int32),
            properties.positions: np.zeros((3, 3), dtype=np.float32),
            properties.pbc: False,
            properties.teacher_node_features: features,
        }
    )

    loaded = db[0]

    assert loaded[properties.teacher_node_features].shape == (3, 5)
    np.testing.assert_array_equal(
        loaded[properties.teacher_node_features], features
    )


def test_offline_feature_distillation_exposes_teacher_feature():
    class Teacher:
        model_outputs = [properties.energy]

    teacher = Teacher()
    prepare_teacher_model_for_offline_distillation(
        teacher,
        {properties.node_final_feature: properties.teacher_node_features},
    )

    assert properties.node_final_feature in teacher.model_outputs


def test_node_feature_distillation_config_composes():
    config_dir = str(
        (Path(__file__).parents[2] / "curator" / "configs").resolve()
    )
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        config = compose(
            config_name="train",
            overrides=["task/outputs=energy_force_node_feature_distill"],
        )
        atom_config = compose(
            config_name="train",
            overrides=[
                "+model/atom_embedding@model.representation.atom_embedding=projected_teacher",
                "model.representation.atom_embedding.embeddings=/tmp/teacher.npy",
            ],
        )

    assert (
        config.model.output_modules.node_feature_projection._target_
        == "curator.layer.FeatureProjection"
    )
    assert (
        config.task.outputs.node_feature_distill.teacher_output_property
        == properties.node_final_feature
    )
    assert (
        atom_config.model.representation.atom_embedding._target_
        == "curator.layer.ProjectedElementEmbedding"
    )


def test_head_only_updates_feature_projection_and_freezes_backbone():
    from hydra.utils import instantiate
    from curator.config_utils import read_user_config

    cfg = read_user_config(overrides=[
        "finetune=head_only", "task/outputs=energy_force_node_feature_distill",
        "task.teacher_node_features=3", "model.representation.num_features=8",
        "model.representation.num_interactions=1",
    ])
    model = instantiate(cfg.model)
    task = instantiate(cfg.task, model=model)
    task.save_configuration(cfg)
    projection = next(m for m in model.output_modules if isinstance(m, FeatureProjection))
    groups = task._build_optimizer_param_groups()
    optimizer = torch.optim.SGD(groups, lr=cfg.task.optimizer.lr)
    embedding = model.representation.atom_embedding.weight
    before = embedding.detach().clone()
    projected = projection.linear.weight.detach().clone()
    (embedding.sum() + projection.linear.weight.sum()).backward()
    optimizer.step()
    torch.testing.assert_close(embedding, before, atol=0, rtol=0)
    torch.testing.assert_close(projection.linear.weight, projected - cfg.task.optimizer_groups.readout.lr)


def test_feature_loss_ignores_missing_and_padded_nodes():
    from curator.data.collate_atoms_data import collate_atoms_data
    from curator.data.padding import micro_pad
    from curator.train.model_output import DistillOutput

    samples = []
    for n_atoms in [2, 1]:
        samples.append({
            properties.n_atoms: torch.tensor([n_atoms]),
            properties.positions: torch.zeros(n_atoms, 3),
            properties.Z: torch.ones(n_atoms, dtype=torch.long),
            properties.n_pairs: torch.tensor([0]),
            properties.edge_idx: torch.empty(0, 2, dtype=torch.long),
        })
    samples[0][properties.teacher_node_features] = torch.ones(2, 5)
    batch = micro_pad(collate_atoms_data(samples), atom_multiple=4)
    output = DistillOutput(
        "node_feature_distill", None,
        properties.node_feature_distill, properties.teacher_node_features,
    )
    student = torch.full((4, 5), 2., requires_grad=True)
    loss, count = output.calculate_loss({properties.node_feature_distill: student}, batch)
    assert count == 10
    torch.testing.assert_close(loss, torch.tensor(1.))
    loss.backward()
    assert torch.count_nonzero(student.grad[:2]) == 10
    assert torch.count_nonzero(student.grad[2:]) == 0


def test_projected_embedding_never_wraps_negative_indices():
    embedding = ProjectedElementEmbedding(torch.ones(10, 3), 4, index_offset=-1)
    with pytest.raises(IndexError):
        embedding(torch.tensor([0]))


def test_feature_config_online_exposes_teacher_without_gradients(monkeypatch):
    from hydra.utils import instantiate
    from curator.config_utils import read_user_config
    from curator.model import NeuralNetworkPotential
    from curator.train.distill import iter_distill_outputs, prepare_distillation

    class TeacherRepresentation(torch.nn.Module):
        def forward(self, data):
            data[properties.node_final_feature] = data[properties.positions].square()
            return data

    teacher = NeuralNetworkPotential(TeacherRepresentation())
    monkeypatch.setattr("curator.utils.load_model", lambda *a, **kw: teacher)
    cfg = read_user_config(overrides=[
        "device=cpu", "task/distill=online", "task/outputs=energy_force_node_feature_distill",
        "task.distill.teacher_model_path=teacher.ckpt", "task.teacher_node_features=3",
    ])
    prepare_distillation(cfg)
    output = instantiate(next(iter_distill_outputs(cfg.task.outputs)))
    x = torch.ones(2, 3, requires_grad=True)
    target = {properties.positions: x, properties.n_atoms: torch.tensor([2])}
    student = torch.zeros(2, 3, requires_grad=True)
    loss, count = output.calculate_loss({properties.node_feature_distill: student}, target)
    assert count == 6
    loss.backward()
    assert x.grad is None
    assert student.grad.abs().sum() > 0
    assert properties.node_final_feature in teacher.model_outputs
    # A live teacher held only by a loss must not inflate or constrain a
    # student's checkpoints. This local class cannot be pickled.
    import io
    buffer = io.BytesIO()
    torch.save(output, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False)
    assert not restored._teacher_state
    assert output._teacher_state["model"] is teacher


def test_offline_painn_features_match_online_teacher_across_frame_sizes(tmp_path):
    pytest.importorskip("apsw")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from hydra.utils import instantiate
    from curator.config_utils import read_user_config
    from curator.data.collate_atoms_data import collate_atoms_data
    from curator.data.sql_database import Sqlite3Dataset
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model import NeuralNetworkPotential
    from curator.train.distill import iter_distill_outputs, prepare_distillation

    frames = []
    for n in (2, 3):
        atoms = Atoms("H" * n, positions=[[i * 0.7, 0, 0] for i in range(n)])
        atoms.calc = SinglePointCalculator(atoms, energy=1., forces=np.zeros((n, 3)))
        frames.append(atoms)
    source = tmp_path / "bonds.traj"
    write(source, frames)
    teacher = NeuralNetworkPotential(
        Painn(num_interactions=1, num_features=8, cutoff=5.),
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
    )
    checkpoint = tmp_path / "teacher.ckpt"
    torch.save({"model": teacher}, checkpoint)
    cfg = read_user_config(overrides=[
        "device=cpu", f"run_path={tmp_path}", f"data.datapath={source}", "data.pin_memory=false",
        "task/distill=offline", "task/outputs=energy_force_node_feature_distill",
        f"task.distill.teacher_model_path={checkpoint}", "task.teacher_node_features=8",
        "model.representation.num_features=4", "model.representation.num_interactions=1",
    ])
    prepare_distillation(cfg)
    dataset = Sqlite3Dataset(cfg.data.datapath, cutoff=5., compute_neighbor_list=True)
    batch = collate_atoms_data(dataset.__getitems__([0, 1]))
    expected = batch[properties.teacher_node_features]
    assert expected.shape == (5, 8)
    assert properties.node_final_feature not in batch
    teacher.eval()
    teacher.model_outputs.append(properties.node_final_feature)
    torch.testing.assert_close(teacher(batch)[properties.node_final_feature], expected)
    output = instantiate(next(iter_distill_outputs(cfg.task.outputs)))
    student = instantiate(cfg.model)
    loss, count = output.calculate_loss(student(batch), batch)
    assert count == 40
    loss.backward()
    projection = next(m for m in student.output_modules if isinstance(m, FeatureProjection))
    assert projection.linear.weight.grad.abs().sum() > 0
    assert properties.node_feature_distill not in student.eval()(batch)
    with pytest.raises(ValueError, match="task.teacher_node_features"):
        output.calculate_loss({properties.node_feature_distill: expected.T}, batch)
