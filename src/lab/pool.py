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
        P = x_real.shape[0]

        self._source = torch.full((P,), REAL, dtype=torch.int64, device=self.device)
        self._gen = torch.full((P,), REAL, dtype=torch.int64, device=self.device)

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

    def synthetic(self) -> torch.Tensor:
        """Returns indices of synthetic items (where source != REAL). (k,) int64, in ascending order, may be empty"""
        return torch.nonzero(self._source != REAL, as_tuple=True)[0]

    def new_synthetic(self, gen: int) -> torch.Tensor:
        """Returns indices of synthetic items (rows whose generation tag equals gen). (k,) int64, in ascending order, may be empty"""
        assert gen >= 0, f"gen must be >= 0, got {gen}"
        return torch.nonzero(self._gen == gen, as_tuple=True)[0]
