import hashlib
import operator
from pathlib import Path

import torch

REAL = -1
VERSION = 1


class Pool:
    def __init__(self, x_real: torch.Tensor):
        """Creates a pool with the given tensor. Source and the generation value for the real data set to -1.
        - The given tensor must be of shape (R,H,W).
        - The given tensor's dtype must be torch.uint8."""
        assert x_real.dim() == 3, f"expected dim of 3, got {x_real.dim()}"
        assert x_real.dtype == torch.uint8, f"expected uint8, got {x_real.dtype}"

        self._x = x_real.clone()
        self._n_real = self._x.shape[0]
        self._real_sha256 = hashlib.sha256(x_real.cpu().numpy().tobytes()).hexdigest()

        self._source = torch.full((self._n_real,), REAL, dtype=torch.int64, device=self.device)
        self._gen = torch.full((self._n_real,), REAL, dtype=torch.int64, device=self.device)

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

    @property
    def n_real(self) -> int:
        """Returns the number of real images in the pool."""
        return self._n_real

    def add(self, x_new: torch.Tensor, source: int, gen: int) -> None:
        """Adds a new batch to the pool and marks them with given source and generation.
        Returns nothing, change happens in-place."""
        assert x_new.dim() == 3, f"expected dim of 3, got {x_new.dim()}"
        assert x_new.dtype == torch.uint8, f"expected uint8, got {x_new.dtype}"
        assert x_new.shape[1:] == self._x.shape[1:], \
            f"expected images of shape {self._x.shape[1:]}, got {x_new.shape[1:]}"
        assert _same_device(x_new.device, self.device), f"expected device of images {self.device}, got {x_new.device}"
        source, gen = operator.index(source), operator.index(gen)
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
        assert _same_device(generator.device, self.device), \
            f"expected device of generator {self.device}, got {generator.device}"

        return torch.randperm(len(self), generator=generator, device=self.device)[:n]

    def draw(self, gen: int, reader: int, n: int, generator: torch.Generator) -> torch.Tensor:
        """Returns (n,) int64 torch tensor of n items sampled from pool on pool's device. The pull is uniform and no repeated sample.
        Then logs the draw as a gen and reader pair."""
        gen, reader = operator.index(gen), operator.index(reader)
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
        gen = operator.index(gen)
        assert gen >= 0, f"gen must be >= 0, got {gen}"
        return torch.nonzero(self._gen == gen, as_tuple=True)[0]

    def drawn(self, gen: int, reader: int) -> torch.Tensor:
        """Returns the ((n,) int32, CPU) tensor, which is drawn by the given (gen, reader) pair."""
        gen, reader = operator.index(gen), operator.index(reader)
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

    def save(self, path: Path | str, images: bool = False) -> None:
        """Saves the pool state as a single torch.save dictionary on CPU.

        Writes metadata ("version", "real_sha256", "n_real", "image_shape"), full "source" and "gen" tensors (including real rows),
        and "drawn" logs. Real images are never saved; when images=True, only synthetic images are stored,
        otherwise None. All tensors are moved to CPU before saving."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f"{target_path.name}.tmp")

        payload = {
            "version": VERSION,
            "real_sha256": self._real_sha256,
            "n_real": self._n_real,
            "image_shape": tuple(self._x.shape[1:]),
            "source": self._source.cpu(),
            "gen": self._gen.cpu(),
            "drawn": self._drawn,
        }

        if images:
            payload["x_synthetic"] = self._x[self._n_real:].cpu().clone()
        else:
            payload["x_synthetic"] = None

        try:
            torch.save(payload, tmp_path)
            tmp_path.replace(target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path | str, x_real: torch.Tensor) -> "Pool":
        """Reconstructs a Pool on x_real's device from a file saved with images=True.

        The file is first checked for internal consistency (_validate_payload), then x_real is
        validated by __init__ (dim, dtype) and checked against the file (n_real, image shape, sha256).
        Restores source, gen, synthetic images and the draw log, so adds and draws can continue."""
        path = Path(path)
        assert path.is_file(), f"pool file {path} does not exist"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        _validate_payload(payload)
        assert payload["x_synthetic"] is not None, \
            "file was saved with images=False; use load_provenance for analysis"

        obj = cls(x_real)  # checks x_real's dim and dtype, hashes it once
        assert payload["n_real"] == obj.n_real, \
            f"x_real has {obj.n_real} images, file expects {payload['n_real']}"
        assert payload["image_shape"] == tuple(obj.x.shape[1:]), \
            f"x_real images are {tuple(obj.x.shape[1:])}, file expects {payload['image_shape']}"
        assert payload["real_sha256"] == obj._real_sha256, \
            "x_real has the right size but different content (sha256 mismatch); wrong dataset or split?"

        obj._x = torch.cat([obj._x, payload["x_synthetic"].to(obj.device)], dim=0)
        obj._source = payload["source"].to(obj.device)
        obj._gen = payload["gen"].to(obj.device)
        obj._drawn = payload["drawn"]
        return obj


def _validate_payload(payload: dict) -> None:
    """Checks a loaded pool file for internal consistency. Needs neither x_real nor images."""
    assert payload["version"] == VERSION, \
        f"unknown pool file version {payload['version']}, this code reads version {VERSION}"

    n_real = payload["n_real"]
    total = len(payload["source"])
    assert total >= n_real, f"file has {total} rows but n_real = {n_real}. File might be corrupted."

    for name in ("source", "gen"):
        tags = payload[name]
        assert tags.dtype == torch.int64, f"{name}.dtype must be int64, got {tags.dtype}"
        assert tags.shape == (total,), f"{name} must have shape ({total},), got {tuple(tags.shape)}"
        assert torch.all(tags[:n_real] == REAL), f"{name} of the first {n_real} (real) rows must be {REAL}"
        assert torch.all(tags[n_real:] >= 0), f"{name} of synthetic rows must be >= 0"

    x_syn = payload["x_synthetic"]
    if x_syn is not None:
        assert x_syn.dtype == torch.uint8, f"x_synthetic.dtype must be uint8, got {x_syn.dtype}"
        assert x_syn.dim() == 3, f"x_synthetic must have 3 dims, got {x_syn.dim()}"
        assert tuple(x_syn.shape[1:]) == payload["image_shape"], \
            f"x_synthetic images are {tuple(x_syn.shape[1:])}, file says {payload['image_shape']}"
        assert n_real + len(x_syn) == total, \
            f"n_real ({n_real}) + synthetic images ({len(x_syn)}) != rows in source ({total})"

    drawn = payload["drawn"]
    assert isinstance(drawn, dict), f"drawn must be a dict, got {type(drawn)}"
    for key, idx in drawn.items():
        assert isinstance(key, tuple) and len(key) == 2, f"drawn key must be (gen, reader), got {key!r}"
        assert all(isinstance(v, int) and v >= 0 for v in key), f"drawn key values must be ints >= 0, got {key!r}"
        assert isinstance(idx, torch.Tensor), f"drawn[{key}] must be a tensor, got {type(idx)}"
        assert idx.dtype == torch.int32, f"drawn[{key}].dtype must be int32, got {idx.dtype}"
        assert idx.dim() == 1, f"drawn[{key}] must have 1 dim, got {idx.dim()}"
        if idx.numel() > 0:
            assert idx.min().item() >= 0 and idx.max().item() < total, \
                f"drawn[{key}] has indices outside [0, {total})"


def load_provenance(path: Path | str) -> dict:
    """Loads provenance information from a saved file. Dict consist of ("version", "real_sha256", "n_real", "image_shape", "source", "gen",
    "drawn" and "x_synthetic"). "x_synthetic" can be None if images were false while saving."""
    path = Path(path)
    assert path.is_file(), f"provenance file {path} does not exist"

    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_payload(payload)

    return payload


def _same_device(a: torch.device, b: torch.device) -> bool:
    """True if a and b are the same device; a CUDA device without an index means the current GPU."""
    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return True
    current = torch.cuda.current_device()
    return (a.index if a.index is not None else current) == (b.index if b.index is not None else current)
