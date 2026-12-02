import numpy as np
import pytest
import torch

from cs5446_project.dynamics import data as dd
from cs5446_project.dynamics import evaluate as ev
from cs5446_project.dynamics import model as dm
from cs5446_project.dynamics.train import train


@pytest.fixture(scope="module")
def small_data():
    return dd.collect(1500, seed=7)


def test_collect_shapes_and_contact(small_data):
    d = small_data
    n = len(d["state"])
    assert d["next_state"].shape == d["state"].shape == (n, 10)
    assert d["action"].shape == (n, 2) and d["contact"].shape == (n,)
    assert (d["contact"] > 0).any() and (d["contact"] == 0).any()


def test_collect_is_reproducible():
    a, b = dd.collect(300, seed=3), dd.collect(300, seed=3)
    np.testing.assert_allclose(a["next_state"], b["next_state"], atol=1e-2)


@pytest.mark.parametrize("geometry", [False, True])
def test_target_transform_roundtrip(small_data, geometry):
    s = torch.as_tensor(small_data["state"])
    n = torch.as_tensor(small_data["next_state"])
    back = dm.apply_targets(s, dm.targets_from(s, n))
    np.testing.assert_allclose(back[:, [0, 1, 4, 5]], n[:, [0, 1, 4, 5]], atol=1e-3)
    dtheta = (back[:, 6] - n[:, 6] + np.pi) % (2 * np.pi) - np.pi
    assert dtheta.abs().max() < 1e-4
    feats = dm.featurize(s, torch.as_tensor(small_data["action"]), geometry)
    assert feats.shape[-1] == dm.FEATURE_DIM + (dm.GEOMETRY_FEATURES if geometry else 0)


def test_t_sdf_signs():
    inside = dm.t_sdf(torch.tensor([0.0]), torch.tensor([75.0]))  # middle of the stem
    outside = dm.t_sdf(torch.tensor([0.0]), torch.tensor([-40.0]))  # above the crossbar
    assert inside.item() < 0 and outside.item() == pytest.approx(40.0)


def test_train_save_load_and_evaluate(small_data, tmp_path):
    model = train(
        small_data,
        small_data,
        tmp_path / "m.pt",
        members=2,
        hidden=32,
        epochs=2,
        log=lambda *_: None,
    )
    loaded = dm.load(tmp_path / "m.pt")
    s = torch.as_tensor(small_data["state"][:8])
    a = torch.as_tensor(small_data["action"][:8])
    torch.testing.assert_close(model.step(s, a), loaded.step(s, a))
    res = ev.evaluate(loaded, small_data, horizons=(1, 3), max_windows=50)
    assert set(res) == {1, 3}
    assert sum(res[3][c]["n"] for c in ev.CLASSES) > 0
    assert "model" in next(e for e in res[3].values() if e["n"])


def test_jump_sde_train_save_load_and_downstream(small_data, tmp_path):
    from cs5446_project.dynamics import sde

    model = sde.train(
        small_data, small_data, tmp_path / "s.pt", hidden=32, layers=2, substeps=3, epochs=3,
        batch_size=128, log=lambda *_: None,
    )  # fmt: skip
    loaded = dm.load(tmp_path / "s.pt")  # dispatches on the checkpoint's kind
    assert isinstance(loaded, sde.NeuralJumpSDE) and loaded.members == 1
    s = torch.as_tensor(small_data["state"][:8])
    a = torch.as_tensor(small_data["action"][:8])
    torch.testing.assert_close(model.step(s, a), loaded.step(s, a))
    assert loaded.step(s, a, mode="ts").shape == (8, 7)  # stochastic simulation path
    pred, std = loaded.predict_targets(s, a)
    assert pred.shape == std.shape == (1, 8, dm.TARGET_DIM) and (std > 0).all()
    rate = loaded.contact_rate(s, a)
    assert rate.shape == (8,) and (rate >= 0).all() and (rate <= loaded.max_rate).all()
    dis = ev.one_step_disagreement(loaded, small_data, n=500)  # single-member path
    assert np.isfinite(dis["contact"]) and np.isfinite(dis["no_contact"])


def test_jump_sde_learns_a_simple_map():
    from cs5446_project.dynamics import sde

    torch.manual_seed(0)
    model = sde.NeuralJumpSDE(hidden=32, layers=1, substeps=2)
    x = torch.randn(512, model.feature_dim)
    y = torch.stack([x[:, 0]] + [torch.zeros(512)] * 6, dim=-1)  # target 0 follows feature 0
    model.set_normalisation(x, y)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = model.loss(x, y).item()
    for _ in range(200):
        loss = model.loss(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
    assert sde.validate(model, x, y)["mse"] < 0.2
