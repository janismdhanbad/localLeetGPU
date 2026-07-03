"""Command-line interface: ``leetgpu list | run | bench | backends | new``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__


def _cmd_list(args) -> int:
    from .loader import discover_challenges

    infos = discover_challenges(args.root)
    if not infos:
        print("no challenges found")
        return 0
    width = max(len(i.dir_name) for i in infos)
    print(f"{'ID':>3}  {'DIRECTORY':<{width}}  {'DIFFICULTY':<10}  NAME")
    for i in infos:
        print(
            f"{i.number:>3}  {i.dir_name:<{width}}  {i.difficulty:<10}  "
            f"{i.challenge.name}"
        )
    return 0


def _cmd_backends(args) -> int:
    from .backends import available_backends, get_backend

    for name in available_backends():
        be = get_backend(name)
        ok, reason = be.is_available()
        status = "available" if ok else f"unavailable — {reason}"
        extra = f" [{be.device_desc}]" if ok and be.device_desc else ""
        flag = " (experimental)" if getattr(be, "experimental", False) else ""
        print(f"  {name:<7} {status}{extra}{flag}")
    return 0


def _select_backend(args):
    from .backends import backend_for_suffix, get_backend

    if args.backend:
        name = args.backend
    else:
        suffix = Path(args.solution).suffix
        name = backend_for_suffix(suffix)
    return get_backend(name)


def _cmd_run(args) -> int:
    from .loader import load_challenge
    from .runner import Runner

    info = load_challenge(args.challenge, args.root)
    backend = _select_backend(args)
    ok, reason = backend.is_available()
    if not ok:
        print(f"backend {backend.name!r} is not available: {reason}", file=sys.stderr)
        return 2

    print(f"challenge : {info.challenge.name}  ({info.dir_name})")
    print(f"backend   : {backend.name}"
          + (f"  [{backend.device_desc}]" if backend.device_desc else ""))
    print(f"solution  : {args.solution}")
    print("-" * 60)

    with Runner(info.challenge, backend) as runner:
        try:
            report = runner.run_functional(args.solution)
        except RuntimeError as exc:  # compile error, etc.
            print(str(exc), file=sys.stderr)
            return 2
        for r in report.results:
            mark = "ok  " if r.passed else "FAIL"
            line = f"  [{mark}] {r.label}"
            if not r.passed:
                line += f"\n         {r.detail}"
            print(line)
    print("-" * 60)
    total = len(report.results)
    print(f"{report.num_passed}/{total} cases passed")
    return 0 if report.passed else 1


def _cmd_bench(args) -> int:
    from .loader import load_challenge
    from .runner import Runner

    info = load_challenge(args.challenge, args.root)
    backend = _select_backend(args)
    ok, reason = backend.is_available()
    if not ok:
        print(f"backend {backend.name!r} is not available: {reason}", file=sys.stderr)
        return 2

    print(f"challenge : {info.challenge.name}  ({info.dir_name})")
    print(f"backend   : {backend.name}"
          + (f"  [{backend.device_desc}]" if backend.device_desc else ""))
    print("-" * 60)
    with Runner(info.challenge, backend) as runner:
        try:
            result = runner.run_performance(
                args.solution, iters=args.iters, warmup=args.warmup
            )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    print(result.format())
    return 0


def _cmd_new(args) -> int:
    from .scaffold import scaffold_challenge

    path = scaffold_challenge(args.name, args.difficulty, args.root)
    print(f"created {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="leetgpu",
        description="Run GPU-kernel challenges locally (NVIDIA CUDA, CPU, Metal).",
    )
    p.add_argument("--version", action="version", version=f"leetgpu {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("list", help="list available challenges")
    pl.add_argument("--root", help="challenges directory (default: auto-detect)")
    pl.set_defaults(func=_cmd_list)

    pb = sub.add_parser("backends", help="show backends and their availability")
    pb.set_defaults(func=_cmd_backends)

    pr = sub.add_parser("run", help="compile a solution and run functional tests")
    pr.add_argument("challenge", help="challenge id, dir name, or slug")
    pr.add_argument("--solution", "-s", required=True, help="path to solution source")
    pr.add_argument("--backend", "-b", help="cpu | cuda | metal (default: infer from suffix)")
    pr.add_argument("--root", help="challenges directory (default: auto-detect)")
    pr.set_defaults(func=_cmd_run)

    pbe = sub.add_parser("bench", help="benchmark a solution on the performance test")
    pbe.add_argument("challenge", help="challenge id, dir name, or slug")
    pbe.add_argument("--solution", "-s", required=True, help="path to solution source")
    pbe.add_argument("--backend", "-b", help="cpu | cuda | metal (default: infer from suffix)")
    pbe.add_argument("--iters", type=int, default=50, help="timed iterations")
    pbe.add_argument("--warmup", type=int, default=10, help="warmup iterations")
    pbe.add_argument("--root", help="challenges directory (default: auto-detect)")
    pbe.set_defaults(func=_cmd_bench)

    pn = sub.add_parser("new", help="scaffold a new challenge directory")
    pn.add_argument("name", help="challenge name, e.g. 'softmax'")
    pn.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    pn.add_argument("--root", help="challenges directory (default: auto-detect)")
    pn.set_defaults(func=_cmd_new)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
