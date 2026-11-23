"""Reference regression checks: equivalent recurrent and materialized gates."""
import unittest

import torch
import torch.nn.functional as F

from modules.mamba.longhorn_scan_interface import selective_scan_online7_ref


def materialized_reference(u, q, k, dt, D=None, t_bias=None, z=None):
    dtype = u.dtype
    u, q, k, dt = u.float(), q.float(), k.float(), dt.float()
    if t_bias is not None:
        dt = dt + t_bias.float()[..., None]
    dt = torch.sigmoid(dt)
    dt = dt / (1 + dt * k.square().sum(dim=1, keepdim=True))
    forget = 1 - dt.unsqueeze(-1) * k.transpose(1, 2).unsqueeze(1).square()
    inject = torch.einsum("bdl,bnl->bdln", dt * u, k)
    b, d = u.shape[:2]
    x = u.new_zeros((b, d, q.shape[1]))
    outputs = []
    for t in range(u.size(-1)):
        x = forget[:, :, t] * x + inject[:, :, t]
        outputs.append(torch.einsum("bdn,bn->bd", x, q[:, :, t]))
    output = torch.stack(outputs, dim=-1)
    if D is not None:
        output = output + u * D.float().view(-1, 1)
    if z is not None:
        output = output * F.silu(z.float())
    return output.to(dtype)


class ScanParityTests(unittest.TestCase):
    def test_output_and_gradient_equivalent(self):
        for use_gate in (False, True):
            torch.manual_seed(4)
            shapes = [(2, 3, 14), (2, 5, 14), (2, 5, 14),
                      (2, 3, 14), (3,), (3,), (2, 3, 14)]
            params = [torch.randn(*shape, requires_grad=True) for shape in shapes]
            if not use_gate:
                params[-1] = None
            tensors = [p for p in params if p is not None]

            def run(fn):
                return fn(params[0], params[1], params[2], params[3],
                          D=params[4], t_bias=params[5], z=params[6])

            expected = run(materialized_reference)
            expected_grads = torch.autograd.grad(expected.square().mean(), tensors)
            actual = run(selective_scan_online7_ref)
            actual_grads = torch.autograd.grad(actual.square().mean(), tensors)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            for a, b in zip(actual_grads, expected_grads):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
