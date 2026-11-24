"""Group similarly sized utterances within each distributed training step."""

from torch import Generator, randint, randperm
from torch.utils.data.distributed import DistributedSampler


class DurationGroupedDistributedSampler(DistributedSampler):
    """Shuffle duration groups while assigning one sample per rank per step."""

    def __init__(self, dataset, *, seed, drop_last, group_pool_steps=128):
        super().__init__(dataset, seed=seed, drop_last=drop_last)
        self.durations = tuple(
            float(dataset.data[key]["duration"]) for key in dataset.data_ids
        )
        self.pool_size = group_pool_steps * self.num_replicas

    def __iter__(self):
        generator = Generator().manual_seed(self.seed + self.epoch)
        indices = randperm(len(self.dataset), generator=generator).tolist()
        if not indices or not self.total_size:
            return iter(())
        if self.total_size > len(indices):
            missing = self.total_size - len(indices)
            repeats = (missing + len(indices) - 1) // len(indices)
            indices.extend((indices * repeats)[:missing])
        indices = indices[:self.total_size]

        groups = []
        for start in range(0, len(indices), self.pool_size):
            pool = sorted(indices[start:start + self.pool_size], key=self.durations.__getitem__)
            groups.extend(
                pool[i:i + self.num_replicas]
                for i in range(0, len(pool), self.num_replicas)
            )

        order = randperm(len(groups), generator=generator).tolist()
        # Rotate rank assignments so one rank doesn't consistently get longer audio.
        offsets = randint(self.num_replicas, (len(groups),), generator=generator).tolist()
        return iter(
            groups[group][(self.rank + offset) % self.num_replicas]
            for group, offset in zip(order, offsets)
        )
