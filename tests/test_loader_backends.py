import pytest

from leetgpu.backends import available_backends, backend_for_suffix, get_backend
from leetgpu.loader import discover_challenges, load_challenge


def test_discover_finds_all_challenges():
    infos = discover_challenges()
    names = {i.dir_name for i in infos}
    assert {
        "01_vector_addition",
        "02_relu",
        "03_saxpy",
        "04_matrix_transpose",
        "05_1d_convolution",
        "06_matrix_multiplication",
    } <= names


def test_load_by_number_dir_and_slug():
    a = load_challenge("01_vector_addition")
    b = load_challenge("1")
    c = load_challenge("vector_addition")
    assert a.dir_name == b.dir_name == c.dir_name == "01_vector_addition"


def test_load_unknown_raises():
    with pytest.raises(KeyError):
        load_challenge("does_not_exist")


def test_backend_registry():
    assert set(available_backends()) >= {"cpu", "cuda", "metal"}
    assert get_backend("cpu").name == "cpu"


def test_backend_for_suffix():
    assert backend_for_suffix(".cpp") == "cpu"
    assert backend_for_suffix(".cu") == "cuda"
    assert backend_for_suffix(".mm") == "metal"
    with pytest.raises(KeyError):
        backend_for_suffix(".rs")


def test_unknown_backend_raises():
    with pytest.raises(KeyError):
        get_backend("quantum")
