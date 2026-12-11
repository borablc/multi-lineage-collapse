import torch

REAL = -1


class Pool:
    def __init__(self, x_real: torch.Tensor):
        """Creates a pool with the given tensor. Source and the generation value for the real data set to -1.
        - The given tensor must be of shape (R,H,W).
        - The given tensor's dtype must be torch.uint8."""
        assert x_real.dim() == 3, f"expected dim of 3, got {x_real.dim()}"
        assert x_real.dtype == torch.uint8, f"expected uint8, got {x_real.dtype}"

        self._x = x_real.clone()
        p = x_real.shape[0]

        self._source = torch.full((p,), REAL, dtype=torch.int64, device=self.device)
        self._gen = torch.full((p,), REAL, dtype=torch.int64, device=self.device)

        self._drawn: dict[tuple[int, int], torch.Tensor] = {}

    def __len__(self) -> int:
        """Returns the number of images in the pool."""
        return self._x.shape[0]

    @property
    def x(self) -> torch.Tensor:
        """Returns the image tensor. Shape: (P,H,W), uint8, on pool's device."""
        return self._x

    @property
    def source(self) -> torch.Tensor:
        """Returns the source tensor. Shape: (P, ), int64, on pool's device."""
        return self._source

    @property
    def gen(self) -> torch.Tensor:
        """Returns the generation tensor. Shape (P, ), int64, on pool's device."""
        return self._gen

    @property
    def device(self) -> torch.device:
        """Returns the device of the pool."""
        return self._x.device

    def add(self, x_new: torch.Tensor, source: int, gen: int) -> None:
        """Adds a new batch to the pool and marks them with given source and generation.
        Returns nothing, change happens in-place."""
        assert x_new.dim() == 3, f"expected dim of 3, got {x_new.dim()}"
        assert x_new.dtype == torch.uint8, f"expected uint8, got {x_new.dtype}"
        assert x_new.shape[1:] == self._x.shape[1:], \
            f"expected images of shape {self._x.shape[1:]}, got {x_new.shape[1:]}"
        assert x_new.device == self.device, f"expected device of images {self.device}, got {x_new.device}"
        assert source >= 0, f"expected source >= 0, got {source}"
        assert gen >= 0, f"expected gen >= 0, got {gen}"

        self._x = torch.cat([self._x, x_new], dim=0)

        n_new = x_new.shape[0]
        source_new = torch.full((n_new,), source, dtype=torch.int64, device=self.device)
        gen_new = torch.full((n_new,), gen, dtype=torch.int64, device=self.device)

        self._source = torch.cat([self._source, source_new], dim=0)
        self._gen = torch.cat([self._gen, gen_new], dim=0)

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """Returns (n,) int64 torch tensor of n items sampled from pool on pool's device. The pull is uniform and no repeated sample."""
        assert n > 0, f"n must be > 0, got {n}"
        assert len(self) >= n, f"n must be smaller than or equal to pool's size. got {n}, pool's size: {len(self)}"
        assert generator is not None, f"generator cannot be None"
        assert generator.device == self.device, f"expected device of generator {self.device}, got {generator.device}"

        return torch.randperm(len(self), generator=generator, device=self.device)[:n]

    def draw(self, gen: int, reader: int, n: int, generator: torch.Generator) -> torch.Tensor:
        """Returns (n,) int64 torch tensor of n items sampled from pool on pool's device. The pull is uniform and no repeated sample.
        Then logs the draw as a gen and reader pair."""
        assert gen >= 0, f"gen must be >= 0, got {gen}"
        assert reader >= 0, f"reader must be >= 0, got {reader}"
        assert (gen, reader) not in self._drawn, f"gen {gen}, reader {reader} already drew"

        idx = self.sample(n, generator)
        self._drawn[gen, reader] = idx.to("cpu", torch.int32)
        return idx

    def synthetic(self) -> torch.Tensor:
        """Returns indices of synthetic items (where source != REAL). (k,) int64, in ascending order, may be empty"""
        return torch.nonzero(self._source != REAL, as_tuple=True)[0]

    def new_synthetic(self, gen: int) -> torch.Tensor:
        """Returns indices of synthetic items (rows whose generation tag equals gen). (k,) int64, in ascending order, may be empty"""
        assert gen >= 0, f"gen must be >= 0, got {gen}"
        return torch.nonzero(self._gen == gen, as_tuple=True)[0]

    def drawn(self, gen: int, reader: int) -> torch.Tensor:
        """Returns the ((n,) int32, CPU) tensor, which is drawn by the given (gen, reader) pair."""
        assert gen >= 0, f"gen must be >= 0, got {gen}"
        assert reader >= 0, f"reader must be >= 0, got {reader}"

        return self._drawn[gen, reader].clone()

    def _as_index(self, idx: torch.Tensor) -> torch.Tensor:
        """(k,) integer tensor on any device -> (k,) int64 on the pool's device, range-checked."""
        assert isinstance(idx, torch.Tensor), f"idx must be a torch tensor, got {type(idx)}"
        assert idx.dim() == 1, f"idx must have 1 dimension, got {idx.dim()}"
        assert idx.dtype in (torch.int8, torch.int16, torch.int32,
                             torch.int64), f"idx.dtype must be in [torch.int8, torch.int16, torch.int32, torch.int64], got {idx.dtype}"

        if idx.numel() > 0:
            min_val = idx.min().item()
            max_val = idx.max().item()
            assert min_val >= 0, f"expected indices >= 0, got min={min_val}"
            assert max_val < len(self), f"expected indices < {len(self)}, got max={max_val}"

        return idx.to(self.device, torch.int64)

    def composition(self, idx: torch.Tensor) -> dict[tuple[int, int], int]:
        """Returns counts of (source, gen) pairs for the given indices as a dictionary."""
        idx = self._as_index(idx)

        counts: dict[tuple[int, int], int] = {}
        for s, g in zip(self._source[idx].tolist(), self._gen[idx].tolist()):
            pair = (s, g)
            counts[pair] = counts.get(pair, 0) + 1

        return counts

    def synthetic_fraction(self, idx: torch.Tensor) -> float:
        """Returns synthetic fraction of given indices."""
        idx = self._as_index(idx)
        assert idx.numel() != 0, f"idx must not be empty, got {idx.numel()}"
        return (self._source[idx] >= 0).float().mean().item()
