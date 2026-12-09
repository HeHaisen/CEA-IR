import pytest
import torch

from cea_ir.checkpoints import load_weights, save_snapshot


@pytest.mark.parametrize("snapshot", [True, False], ids=["training-snapshot", "state-dict"])
def test_weights_round_trip(tmp_path, snapshot):
    source = torch.nn.Linear(2, 3)
    restored = torch.nn.Linear(2, 3)
    path = tmp_path / "model.pt"
    weights = source.state_dict()
    save_snapshot({"model": weights, "epoch": 1} if snapshot else weights, path)

    load_weights(restored, path)

    torch.testing.assert_close(restored.state_dict(), weights, rtol=0, atol=0)


def test_partial_snapshot_fails(tmp_path):
    path = tmp_path / "partial.pt"
    save_snapshot({"model": {"weight": torch.ones(2, 2)}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_weights(torch.nn.Linear(2, 2), path)
