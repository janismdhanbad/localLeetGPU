"""End-to-end tests on the CPU backend: compile real C++ and run each challenge.

These exercise the full runner mechanism — signature -> ctypes binding, pointer
passing, execution, download, and comparison — without needing a GPU.
"""

import pytest

from leetgpu import Runner, get_backend, load_challenge

CHALLENGES = [
    "01_vector_addition",
    "02_relu",
    "03_saxpy",
    "04_matrix_transpose",
    "05_1d_convolution",
    "06_matrix_multiplication",
]


@pytest.fixture(scope="module")
def cpu():
    backend = get_backend("cpu")
    ok, reason = backend.is_available()
    if not ok:
        pytest.skip(f"CPU backend unavailable: {reason}")
    return backend


@pytest.mark.parametrize("name", CHALLENGES)
def test_reference_solution_passes(name, cpu):
    info = load_challenge(name)
    ref = info.path / "reference" / "reference.cpp"
    with Runner(info.challenge, cpu) as runner:
        report = runner.run_functional(str(ref))
    failures = [(r.label, r.detail) for r in report.results if not r.passed]
    assert report.passed, f"{name} reference failed: {failures}"
    assert len(report.results) >= 5  # example + functional cases


@pytest.mark.parametrize("name", CHALLENGES)
def test_incomplete_starter_is_caught(name, cpu):
    info = load_challenge(name)
    starter = info.path / "starter" / "starter.cpp"
    with Runner(info.challenge, cpu) as runner:
        report = runner.run_functional(str(starter))
    # The starter leaves outputs unwritten, so it cannot pass every case;
    # the harness must catch that.
    assert not report.passed, f"{name} starter unexpectedly passed all cases"


def test_benchmark_smoke(cpu):
    info = load_challenge("01_vector_addition")
    ref = info.path / "reference" / "reference.cpp"
    with Runner(info.challenge, cpu) as runner:
        result = runner.run_performance(str(ref), iters=3, warmup=1)
    assert result.iters == 3
    assert result.median_s > 0
    assert result.gbytes_per_s is not None and result.gbytes_per_s > 0


def test_compile_error_is_reported(cpu, tmp_path):
    info = load_challenge("01_vector_addition")
    bad = tmp_path / "bad.cpp"
    bad.write_text("this is not valid c++ !!!")
    with Runner(info.challenge, cpu) as runner:
        with pytest.raises(RuntimeError, match="compilation failed"):
            runner.run_functional(str(bad))
