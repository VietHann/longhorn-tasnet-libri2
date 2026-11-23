"""CPU multiprocess DDP smoke: all ranks skip invalid minibatch identically."""
import socket
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel


def run_rank(rank, port):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        torch.manual_seed(7)
        model = DistributedDataParallel(torch.nn.Linear(8, 2))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for iteration in range(3):
            output = model(torch.ones(4, 8))
            # Rank 0 reports an invalid loss in the first batch. Both ranks
            # must still run the same backward/optimizer-step decision.
            valid = torch.tensor(int(not (iteration == 0 and rank == 0)), dtype=torch.int32)
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if valid.item():
                loss = output.square().mean()
            else:
                loss = sum((p.float() * 0).sum() for p in model.parameters())
            loss.backward()
            if valid.item():
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        param = torch.cat([p.detach().flatten() for p in model.parameters()])
        synced = [torch.zeros_like(param) for _ in range(2)]
        dist.all_gather(synced, param)
        torch.testing.assert_close(synced[0], synced[1])
    finally:
        dist.destroy_process_group()


class DDPSkipTests(unittest.TestCase):
    def test_invalid_batch_does_not_desync_weights(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(run_rank, args=(port,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
