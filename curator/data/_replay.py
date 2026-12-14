"""Resume stock Torch sampling without advancing the next CPU random draw."""

from itertools import islice

import torch


class _ReplaySampler(torch.utils.data.Sampler):
    """Keep the stock iterator and its RNG consumption on uninterrupted runs."""

    def __init__(self, sampler):
        self.source = sampler
        self.start = None
        self.skip = 0

    def __len__(self):
        return len(self.source)

    def __iter__(self):
        if self.skip:
            # RandomSampler draws its seed lazily. Replay only indices, never
            # frames, and leave the checkpoint's next random draw untouched.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.start.cpu())
                indices = iter(self.source)
                next(islice(indices, self.skip - 1, self.skip), None)
            self.skip = 0
            yield from indices
        else:
            self.start = torch.get_rng_state()
            yield from self.source


class WorkerSeedLoader(torch.utils.data.DataLoader):
    """Keep worker seed draws separate when recreating a running iterator."""

    worker_start = None

    def restore_worker_seed(self, state):
        if state is not None:
            self.worker_start = state.cpu()
            self.generator = torch.Generator().set_state(self.worker_start)

    def __iter__(self):
        # DataLoader draws a base seed even for num_workers=0. An interrupted
        # iterator has already paid for that draw, as have persistent workers.
        if self.generator is None and (self.worker_start is None or not self.persistent_workers):
            self.worker_start = torch.get_rng_state()
        try:
            return super().__iter__()
        finally:
            self.generator = None


class ReplayLoader(WorkerSeedLoader):
    """Use Lightning's processed batch count, independent of worker prefetch."""

    def __init__(self, dataset, *, shuffle, progress, **options):
        source = torch.utils.data.RandomSampler if shuffle else torch.utils.data.SequentialSampler
        super().__init__(dataset, sampler=_ReplaySampler(source(dataset)), **options)
        self.progress = progress

    finish_validation = False

    def __iter__(self):
        if self.finish_validation:
            # A checkpoint from the final validation precedes the epoch-end
            # hook. Lightning opens an iterator to finish that epoch, then a
            # second one to train. Ignore seed draws and prefetch in the first.
            self.finish_validation = False
            with torch.random.fork_rng(devices=[]):
                return super().__iter__()
        return super().__iter__()

    def state_dict(self):
        # Lightning can construct the next iterator before incrementing its
        # epoch counter, particularly on full-epoch checkpoints.
        count = 0 if self.progress.is_last_batch else self.progress.current.processed
        return dict(consumed=count, start=self.sampler.start, worker_start=self.worker_start)

    def load_state_dict(self, state):
        if state["consumed"]:
            # The shorter domains of max_size_cycle can be several passes
            # ahead. Preserve an exhausted pass until the next fetch cycles it.
            batches = (state["consumed"] - 1) % len(self) + 1
            self.sampler.start = state["start"]
            self.sampler.skip = min(batches * self.batch_size, len(self.sampler))
        if self.sampler.skip or self.persistent_workers:
            self.restore_worker_seed(state["worker_start"])
