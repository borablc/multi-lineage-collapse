"""Unit tests for lab.pool on hand-computed toy cases."""
import pytest
import torch

from lab.pool import Pool, load_provenance

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture
def pool(device):
    x = torch.full((4, 4, 3), 0, dtype=torch.uint8, device=device)
    pool = Pool(x)
    pool.add(torch.full((2, 4, 3), 10, dtype=torch.uint8, device=device), source=0, gen=0)
    pool.add(torch.full((3, 4, 3), 20, dtype=torch.uint8, device=device), source=1, gen=0)
    pool.add(torch.full((2, 4, 3), 30, dtype=torch.uint8, device=device), source=0, gen=1)
    return pool


def test_pool_length_and_type(pool):
    assert pool.x.shape == (11, 4, 3)
    assert pool.x.dtype == torch.uint8
    assert len(pool) == 11


@pytest.mark.parametrize("n_start, n_end, expected", [
    (0, 4, torch.full((4, 4, 3), 0, dtype=torch.uint8)),
    (4, 6, torch.full((2, 4, 3), 10, dtype=torch.uint8)),
    (6, 9, torch.full((3, 4, 3), 20, dtype=torch.uint8)),
    (9, 11, torch.full((2, 4, 3), 30, dtype=torch.uint8))
], ids=["real", "add_1", "add_2", "add_3"])
def test_pool_order(pool, n_start, n_end, expected):
    assert torch.equal(pool.x[n_start:n_end].cpu(), expected)


def test_pool_x_real_independent(device):
    x_real = torch.full((4, 1, 1), 0, dtype=torch.uint8, device=device)
    p = Pool(x_real)

    x_real[0] = torch.full((1, 1), 1, dtype=torch.uint8, device=device)
    assert torch.equal(p.x[0], torch.full((1, 1), 0, dtype=torch.uint8, device=device))


def test_pool_source(pool):
    expected = torch.tensor([-1, -1, -1, -1, 0, 0, 1, 1, 1, 0, 0], dtype=torch.int64)
    actual = pool.source
    assert torch.equal(actual.cpu(), expected)


def test_pool_gen(pool):
    expected = torch.tensor([-1, -1, -1, -1, 0, 0, 0, 0, 0, 1, 1], dtype=torch.int64)
    actual = pool.gen
    assert torch.equal(actual.cpu(), expected)


def test_pool_synthetic(pool):
    expected = torch.tensor([4, 5, 6, 7, 8, 9, 10], dtype=torch.int64)
    actual = pool.synthetic()
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("gen, expected", [
    (0, torch.tensor([4, 5, 6, 7, 8], dtype=torch.int64)),
    (1, torch.tensor([9, 10], dtype=torch.int64)),
    (2, torch.tensor([], dtype=torch.int64)),
], ids=["gen0", "gen1", "gen2_empty"])
def test_pool_new_synthetic(pool, gen: int, expected: torch.Tensor):
    out = pool.new_synthetic(gen)
    assert torch.equal(out.cpu(), expected)


def test_pool_new_synthetic_raises_error_if_float(pool):
    with pytest.raises(TypeError):
        pool.new_synthetic(1.0)


def test_pool_add_raises_error_if_gen_float(pool):
    with pytest.raises(TypeError):
        pool.add(torch.full((2, 4, 3), 10, dtype=torch.uint8, device=pool.device), source=2, gen=1.0)


def test_pool_add_raises_error_if_source_float(pool):
    with pytest.raises(TypeError):
        pool.add(torch.full((2, 4, 3), 10, dtype=torch.uint8, device=pool.device), source=2.0, gen=1)


def test_pool_sample_subset(pool):
    actual = pool.sample(6, torch.Generator(device=pool.device).manual_seed(0))

    assert actual.shape == (6,)
    assert actual.dtype == torch.int64

    unique_vals = torch.unique(actual)
    assert unique_vals.numel() == actual.numel()

    assert torch.all(actual >= 0)
    assert torch.all(actual < 11)


def test_pool_sample_include_all_once(pool):
    actual = pool.sample(11, torch.Generator(device=pool.device).manual_seed(0)).cpu()
    sorted_actual, _ = torch.sort(actual)

    expected = torch.arange(0, 11, dtype=torch.int64)
    assert torch.equal(sorted_actual, expected)


def test_pool_sample_same_with_same_generators(pool):
    g = torch.Generator(device=pool.device).manual_seed(0)
    out_1 = pool.sample(11, g)

    g = torch.Generator(device=pool.device).manual_seed(0)
    out_2 = pool.sample(11, g)

    assert torch.equal(out_1, out_2)


def test_pool_raises_error_if_image_is_float_when_creating_pool(device):
    x_float = torch.randn(4, 4, 3, dtype=torch.float, device=device)

    with pytest.raises(AssertionError, match="uint8"):
        Pool(x_float)


def test_pool_raises_error_if_image_is_float_when_adding_pool(pool):
    x_float = torch.randn(4, 4, 3, dtype=torch.float)

    with pytest.raises(AssertionError, match="uint8"):
        pool.add(x_float, source=0, gen=0)


def test_pool_raises_error_if_image_is_different_size(pool):
    x_dif = torch.randint(0, 255, (1, 4, 5), dtype=torch.uint8)

    with pytest.raises(AssertionError, match="shape"):
        pool.add(x_dif, source=0, gen=0)


def test_pool_raises_error_if_source_negative(pool):
    x_neg = torch.randint(0, 255, (1, 4, 3), dtype=torch.uint8, device=pool.device)
    with pytest.raises(AssertionError, match="source"):
        pool.add(x_neg, source=-1, gen=0)


def test_pool_raises_error_if_gen_negative(pool):
    x_neg = torch.randint(0, 255, (1, 4, 3), dtype=torch.uint8, device=pool.device)
    with pytest.raises(AssertionError, match="gen"):
        pool.add(x_neg, source=0, gen=-1)


def test_pool_raises_error_if_sample_count_bigger_than_len(pool):
    with pytest.raises(AssertionError, match="pool's size"):
        pool.sample(12, generator=torch.Generator(device=pool.device).manual_seed(0))


def test_pool_raises_error_if_new_synt_with_negative_gen(pool):
    with pytest.raises(AssertionError, match="gen"):
        pool.new_synthetic(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="this test uses both CUDA and CPU")
def test_pool_different_device_raises_error_on_add(pool):
    if pool.device == torch.device("cpu"):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    with pytest.raises(AssertionError, match="device"):
        x_new = torch.full((2, 4, 3), 40, dtype=torch.uint8, device=device)
        pool.add(x_new, source=0, gen=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="this test uses both CUDA and CPU")
def test_pool_different_device_raises_error_on_sample(pool):
    if pool.device == torch.device("cpu"):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    with pytest.raises(AssertionError, match="device"):
        g = torch.Generator(device=device).manual_seed(0)
        pool.sample(6, generator=g)


@pytest.mark.parametrize("indices, expected", [
    ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 7 / 11),
    ([0, 4, 6, 9], 3 / 4),
    ([0, 1, 2], 0.0),
    ([4, 5, 6, 7, 8, 9, 10], 1.0),
], ids=["all", "mixed", "only_real", "only_synt"])
def test_pool_synthetic_fraction(pool, indices: list[int], expected: float):
    assert pytest.approx(pool.synthetic_fraction(torch.tensor(indices, dtype=torch.int64))) == expected


@pytest.mark.parametrize("indices, expected", [
    ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], {(-1, -1): 4, (0, 0): 2, (1, 0): 3, (0, 1): 2}),
    ([0, 4, 6, 9, 10], {(-1, -1): 1, (0, 0): 1, (1, 0): 1, (0, 1): 2}),
    ([0, 1, 2], {(-1, -1): 3}),
    ([4, 5, 6, 7, 8, 9, 10], {(0, 0): 2, (1, 0): 3, (0, 1): 2}),
    ([4, 4, 4], {(0, 0): 3}),
    ([], {})
], ids=["all", "mixed", "only_real", "only_synt", "repeated", "empty"])
def test_pool_composition(pool, indices: list[int], expected: dict[tuple[int, int], int]):
    assert pool.composition(torch.tensor(indices, dtype=torch.int64)) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="this test uses both CUDA and CPU")
def test_pool_different_devices_composition(pool):
    indices = [0, 1, 2, 3, 4, 5]

    out1 = pool.composition(torch.tensor(indices, dtype=torch.int64, device=pool.device))
    out2 = pool.composition(torch.tensor(indices, dtype=torch.int16, device=torch.device("cpu")))

    assert out1 == out2


def test_pool_composition_raises_error_if_out_of_index(pool):
    with pytest.raises(AssertionError, match="max"):
        pool.composition(torch.tensor([11], dtype=torch.int64))


def test_pool_composition_raises_error_if_indices_float(pool):
    with pytest.raises(AssertionError, match="idx.dtype"):
        pool.composition(torch.tensor([0.0], dtype=torch.float64))


def test_pool_composition_raises_error_if_indices_uint(pool):
    with pytest.raises(AssertionError, match="idx.dtype"):
        pool.composition(torch.tensor([0, 1], dtype=torch.uint8))


def test_pool_composition_raises_error_if_indices_boolean(pool):
    with pytest.raises(AssertionError, match="idx.dtype"):
        pool.composition(torch.tensor([True, False], dtype=torch.bool))


def test_pool_composition_raises_error_if_indices_negative(pool):
    with pytest.raises(AssertionError, match="indices >= 0"):
        pool.composition(torch.tensor([-1], dtype=torch.int64))


def test_pool_composition_raises_error_if_indices_list(pool):
    with pytest.raises(AssertionError, match="tensor"):
        pool.composition([1, 2, 3])


def test_pool_synthetic_fraction_raises_error_on_empty_indices(pool):
    with pytest.raises(AssertionError, match="empty"):
        pool.synthetic_fraction(torch.tensor([], dtype=torch.int64))


def test_pool_draw_and_sample_same(pool):
    g = torch.Generator(device=pool.device).manual_seed(0)
    out1 = pool.sample(6, generator=g)

    g = torch.Generator(device=pool.device).manual_seed(0)
    out2 = pool.draw(gen=1, reader=0, n=6, generator=g)

    assert torch.equal(out1, out2)


def test_pool_drawn_save(pool):
    g = torch.Generator(device=pool.device).manual_seed(0)
    draw = pool.draw(gen=1, reader=0, n=6, generator=g)

    drawn = pool.drawn(gen=1, reader=0)
    assert torch.equal(draw.cpu(), drawn)
    assert drawn.dtype == torch.int32
    assert drawn.device == torch.device("cpu")


def test_pool_drawn_is_protected(pool):
    g = torch.Generator(device=pool.device).manual_seed(0)
    _ = pool.draw(gen=1, reader=0, n=6, generator=g)

    drawn = pool.drawn(gen=1, reader=0)
    drawn[0] = 99

    assert not torch.equal(drawn, pool.drawn(gen=1, reader=0))


def test_pool_draw_raises_error_on_same_draw(pool):
    pool.draw(gen=1, reader=0, n=6, generator=torch.Generator(device=pool.device).manual_seed(0))
    with pytest.raises(AssertionError, match="already drew"):
        pool.draw(gen=1, reader=0, n=3,
                  generator=torch.Generator(device=pool.device).manual_seed(1))  # Not dependent on n or generator


def test_pool_draw_raises_error_if_gen_is_negative(pool):
    with pytest.raises(AssertionError, match="gen must be >= 0"):
        pool.draw(gen=-1, reader=0, n=6, generator=torch.Generator())


def test_pool_draw_raises_error_if_reader_is_negative(pool):
    with pytest.raises(AssertionError, match="reader must be >= 0"):
        pool.draw(gen=0, reader=-1, n=6, generator=torch.Generator())


def test_pool_drawn_raises_error_if_not_draw(pool):
    with pytest.raises(KeyError):
        pool.drawn(gen=2, reader=0)


def test_pool_sample_does_not_change_drawn_log(pool):
    g = torch.Generator(device=pool.device).manual_seed(0)
    _ = pool.sample(6, generator=g)

    assert pool._drawn == {}


R_TOY3 = 60_000
M_TOY3 = 30_000


def grown_pool(t: int, device) -> Pool:
    pool = Pool(torch.zeros((R_TOY3, 1, 1), dtype=torch.uint8, device=device))
    for gen in range(t):
        pool.add(torch.zeros((M_TOY3, 1, 1), dtype=torch.uint8, device=device), source=0, gen=gen)
    return pool


def expected_syn_frac(t: int) -> float:
    return t * M_TOY3 / (R_TOY3 + t * M_TOY3)


@pytest.mark.parametrize("t", [1, 2, 3, 4, 5])
def test_pool_draw_syn_frac_follows_formula(device, t):
    pool = grown_pool(t, device)
    g = torch.Generator(device=pool.device).manual_seed(1000 + t)
    idx = pool.draw(gen=t, reader=0, n=R_TOY3, generator=g)

    assert pool.synthetic_fraction(idx) == pytest.approx(expected_syn_frac(t), abs=0.01)


@pytest.mark.parametrize("t", [1, 2, 3, 4, 5])
def test_pool_full_draw_syn_frac_is_exact(device, t):
    pool = grown_pool(t, device)
    g = torch.Generator(device=pool.device).manual_seed(0)
    idx = pool.sample(len(pool), generator=g)

    assert pool.synthetic_fraction(idx) == pytest.approx(expected_syn_frac(t), rel=1e-6)


@pytest.fixture
def x_real(device):
    """The same real images the pool fixture starts from: 4 zero images of 4x3."""
    return torch.zeros((4, 4, 3), dtype=torch.uint8, device=device)


@pytest.fixture
def drawn_pool(pool):
    """The toy pool plus two logged draws, (gen 1, reader 0) and (gen 1, reader 1)."""
    pool.draw(gen=1, reader=0, n=6, generator=torch.Generator(device=pool.device).manual_seed(0))
    pool.draw(gen=1, reader=1, n=4, generator=torch.Generator(device=pool.device).manual_seed(1))
    return pool


@pytest.fixture
def pool_path(tmp_path):
    return tmp_path / "pool.pt"


def raw_payload(path, map_location=None) -> dict:
    """The saved dict exactly as torch.load returns it, without Pool's validation."""
    return torch.load(path, map_location=map_location, weights_only=True)


def test_save_load_round_trip(drawn_pool, x_real, pool_path):
    drawn_pool.save(pool_path, images=True)
    loaded = Pool.load(pool_path, x_real)

    assert len(loaded) == 11
    assert loaded.device == x_real.device
    assert torch.equal(loaded.x, drawn_pool.x)
    assert torch.equal(loaded.source, drawn_pool.source)
    assert torch.equal(loaded.gen, drawn_pool.gen)
    for key in [(1, 0), (1, 1)]:
        drawn = loaded.drawn(*key)
        assert torch.equal(drawn, drawn_pool.drawn(*key))
        assert drawn.dtype == torch.int32
        assert drawn.device == torch.device("cpu")


def test_saved_tensors_are_on_cpu(drawn_pool, pool_path):
    drawn_pool.save(pool_path, images=True)
    payload = raw_payload(pool_path)  # no map_location: tensors come back on the device they were saved from

    tensors = [payload["source"], payload["gen"], payload["x_synthetic"], *payload["drawn"].values()]
    assert all(t.device == torch.device("cpu") for t in tensors)


def test_saved_file_has_no_real_images(drawn_pool, pool_path):
    drawn_pool.save(pool_path, images=True)
    payload = raw_payload(pool_path, "cpu")

    assert payload["n_real"] == 4
    assert payload["x_synthetic"].shape == (7, 4, 3)
    assert torch.all(payload["x_synthetic"] != 0)  # real images are all 0, synthetic ones 10 / 20 / 30


def test_saved_synthetic_images_are_not_a_view(drawn_pool, pool_path):
    """torch.save writes a view's whole storage; without clone() the real rows would leak into the file."""
    drawn_pool.save(pool_path, images=True)
    x_syn = raw_payload(pool_path, "cpu")["x_synthetic"]

    assert x_syn.untyped_storage().nbytes() == x_syn.numel()  # uint8: one byte per value, 7 * 4 * 3 = 84


def test_loaded_pool_can_continue(drawn_pool, x_real, pool_path):
    drawn_pool.save(pool_path, images=True)
    loaded = Pool.load(pool_path, x_real)

    loaded.add(torch.full((2, 4, 3), 40, dtype=torch.uint8, device=loaded.device), source=0, gen=2)
    assert len(loaded) == 13

    idx = loaded.draw(gen=2, reader=0, n=5, generator=torch.Generator(device=loaded.device).manual_seed(2))
    assert idx.shape == (5,)

    with pytest.raises(AssertionError, match="already drew"):
        loaded.draw(gen=1, reader=0, n=5, generator=torch.Generator(device=loaded.device).manual_seed(3))


def test_provenance_only_file(drawn_pool, pool_path):
    drawn_pool.save(pool_path, images=False)
    payload = load_provenance(pool_path)

    assert payload["x_synthetic"] is None
    assert torch.equal(payload["source"], drawn_pool.source.cpu())
    assert torch.equal(payload["gen"], drawn_pool.gen.cpu())
    assert set(payload["drawn"]) == {(1, 0), (1, 1)}


def test_load_without_images_raises(drawn_pool, x_real, pool_path):
    drawn_pool.save(pool_path, images=False)

    with pytest.raises(AssertionError, match="images=False"):
        Pool.load(pool_path, x_real)


def _too_many_real(device):
    return torch.zeros((5, 4, 3), dtype=torch.uint8, device=device)


def _wrong_image_shape(device):
    return torch.zeros((4, 4, 4), dtype=torch.uint8, device=device)


def _one_pixel_changed(device):
    x = torch.zeros((4, 4, 3), dtype=torch.uint8, device=device)
    x[0, 0, 0] = 1
    return x


@pytest.mark.parametrize("make_x_real, match", [
    (_too_many_real, "x_real has"),
    (_wrong_image_shape, "images are"),
    (_one_pixel_changed, "sha256"),
], ids=["length", "image_shape", "content"])
def test_load_rejects_wrong_x_real(drawn_pool, pool_path, device, make_x_real, match):
    drawn_pool.save(pool_path, images=True)

    with pytest.raises(AssertionError, match=match):
        Pool.load(pool_path, make_x_real(device))


def test_load_missing_file_raises(x_real, tmp_path):
    with pytest.raises(AssertionError, match="does not exist"):
        Pool.load(tmp_path / "missing.pt", x_real)


def test_save_leaves_no_tmp_file_and_overwrites(drawn_pool, pool_path, tmp_path):
    drawn_pool.save(pool_path, images=True)
    drawn_pool.save(pool_path, images=True)  # replace() must be able to overwrite an existing file

    assert list(tmp_path.iterdir()) == [pool_path]


def _tag_real_row(payload):
    payload["source"][0] = 0


def _draw_out_of_range(payload):
    payload["drawn"][(1, 0)][0] = 11  # pool has 11 rows, so 11 is one past the end


def _unknown_version(payload):
    payload["version"] = 2


def _drop_one_image(payload):
    payload["x_synthetic"] = payload["x_synthetic"][:-1]


@pytest.mark.parametrize("corrupt, match", [
    (_tag_real_row, "real"),
    (_draw_out_of_range, "outside"),
    (_unknown_version, "version"),
    (_drop_one_image, "!= rows"),
], ids=["real_row_tagged", "draw_out_of_range", "unknown_version", "missing_image"])
def test_load_provenance_rejects_corrupted_file(drawn_pool, pool_path, corrupt, match):
    drawn_pool.save(pool_path, images=True)
    payload = raw_payload(pool_path, "cpu")
    corrupt(payload)
    torch.save(payload, pool_path)

    with pytest.raises(AssertionError, match=match):
        load_provenance(pool_path)


def test_tensor_gen_becomes_int_key(pool, pool_path):
    pool.draw(gen=torch.tensor(1), reader=0, n=6, generator=torch.Generator(device=pool.device).manual_seed(0))
    pool.save(pool_path)
    drawn = load_provenance(pool_path)["drawn"]

    assert (1, 0) in drawn
    assert all(type(v) is int for key in drawn for v in key)


def test_draw_rejects_float_gen(pool):
    """int(1.9) would silently become gen 1; operator.index refuses floats."""
    with pytest.raises(TypeError):
        pool.draw(gen=1.0, reader=0, n=6, generator=torch.Generator(device=pool.device).manual_seed(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pool_accepts_index_less_cuda_generator():
    """torch.Generator(device="cuda") reports "cuda", tensors report "cuda:0": same GPU."""
    pool = Pool(torch.zeros((4, 1, 1), dtype=torch.uint8, device="cuda"))
    assert pool.sample(4, torch.Generator(device="cuda").manual_seed(0)).shape == (4,)
    assert pool.draw(0, 0, 4, torch.Generator(device="cuda").manual_seed(0)).shape == (4,)
