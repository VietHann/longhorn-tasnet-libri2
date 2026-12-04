import torch

from utils.training_checkpoint import (
    atomic_torch_save, load_checkpoint, rng_state, restore_rng_state,
    resume_epoch_counter,
)


def test_atomic_full_state_roundtrip(tmp_path):
    torch.manual_seed(31)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    scheduler.step()
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    payload = {
        "format_version": 1,
        "model": {"model": model.state_dict()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "grad_scaler": {},
        "epoch": 3,
        "epoch_complete": False,
        "global_step": 7,
        "rng": rng_state(),
    }
    path = tmp_path / "latest_checkpoint.pt"
    atomic_torch_save(payload, path)
    restored = load_checkpoint(path)

    copy = torch.nn.Linear(4, 2)
    copy_optimizer = torch.optim.Adam(copy.parameters(), lr=1e-3)
    copy_scheduler = torch.optim.lr_scheduler.StepLR(copy_optimizer, step_size=2)
    copy.load_state_dict(restored["model"]["model"])
    copy_optimizer.load_state_dict(restored["optimizer"])
    copy_scheduler.load_state_dict(restored["scheduler"])
    restore_rng_state(restored["rng"])

    for name, value in copy.state_dict().items():
        torch.testing.assert_close(value, expected[name])
    assert restored["epoch"] == 3
    assert restored["global_step"] == 7
    assert not list(tmp_path.glob("*.tmp"))
    assert resume_epoch_counter(3, epoch_complete=False) == 2
    assert resume_epoch_counter(3, epoch_complete=True) == 3
