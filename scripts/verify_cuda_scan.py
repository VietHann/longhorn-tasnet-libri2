"""Compare the compiled Longhorn CUDA selective scan with PyTorch reference.

This is a short smoke check, not a comprehensive performance benchmark.
Run on a CUDA GPU after installing a compatible online_selective_scan_cuda.
"""

import torch

from modules.mamba.longhorn_scan_interface import (
    online_selective_scan_cuda,
    selective_scan_online7_fn,
    selective_scan_online7_ref,
)


def verify_reference(length):
    # Use float32 because the training path forces FP32 for the scan.
    params = [
        torch.randn(*shape, device="cuda", dtype=torch.float32, requires_grad=True)
        for shape in ((2, 32, length), (2, 16, length), (2, 16, length),
                      (2, 32, length), (32,), (32,))
    ]

    def run(fn):
        output = fn(*params[:4], D=params[4], t_bias=params[5])
        grads = torch.autograd.grad(output.square().mean(), params)
        return output.detach(), [g.detach() for g in grads]

    expected, expected_grads = run(selective_scan_online7_ref)
    actual, actual_grads = run(selective_scan_online7_fn)
    torch.testing.assert_close(actual, expected, rtol=5e-3, atol=1e-3)
    for name, value, reference in zip(
        ("u", "Q", "K", "T", "D", "t_bias"), actual_grads, expected_grads
    ):
        try:
            torch.testing.assert_close(value, reference, rtol=1e-2, atol=5e-3)
        except AssertionError as exc:
            raise AssertionError(f"CUDA/reference backward mismatch in {name} at length {length}") from exc


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    if online_selective_scan_cuda is None:
        raise RuntimeError("online_selective_scan_cuda extension is not installed")
    torch.manual_seed(2048)
    for length in (17, 97, 2051):
        verify_reference(length)
    print("PASS: Longhorn CUDA and reference forward/backward agree within tolerance")


if __name__ == "__main__":
    main()
