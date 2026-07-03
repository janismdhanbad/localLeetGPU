"""Discover and import challenges from the ``challenges/`` tree.

A challenge lives in ``challenges/<difficulty>/<NN>_<name>/`` and defines a
single :class:`~leetgpu.core.challenge_base.ChallengeBase` subclass in
``challenge.py``. Challenges can be referenced by directory name
(``01_vector_addition``), numeric id (``1`` / ``01``), or name slug
(``vector_addition``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .core.challenge_base import ChallengeBase


def challenges_root(root: Optional[str] = None) -> Path:
    """Locate the challenges directory.

    Order: explicit ``root`` arg, then ``$LEETGPU_CHALLENGES``, then a
    ``challenges/`` next to the installed package, then ``./challenges``.
    """
    import os

    candidates = []
    if root:
        candidates.append(Path(root))
    if os.environ.get("LEETGPU_CHALLENGES"):
        candidates.append(Path(os.environ["LEETGPU_CHALLENGES"]))
    candidates.append(Path(__file__).resolve().parent.parent / "challenges")
    candidates.append(Path.cwd() / "challenges")
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError(
        "could not find a 'challenges' directory; set $LEETGPU_CHALLENGES or run "
        "from the repository root"
    )


@dataclass
class ChallengeInfo:
    dir_name: str
    difficulty: str
    path: Path  # the challenge directory
    challenge: ChallengeBase

    @property
    def starter_dir(self) -> Path:
        return self.path / "starter"

    @property
    def number(self) -> str:
        return self.dir_name.split("_", 1)[0]


def _ensure_importable() -> None:
    # Make `import leetgpu` resolvable for challenge modules regardless of cwd.
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _import_challenge_class(py_path: Path) -> type:
    _ensure_importable()
    mod_name = "leetgpu_challenge_" + hashlib.md5(
        str(py_path).encode()
    ).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot import challenge at {py_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    for obj in vars(module).values():
        if (
            isinstance(obj, type)
            and issubclass(obj, ChallengeBase)
            and obj is not ChallengeBase
        ):
            return obj
    raise ImportError(
        f"{py_path} does not define a ChallengeBase subclass"
    )


def discover_challenges(root: Optional[str] = None) -> List[ChallengeInfo]:
    """Import every challenge under the challenges root, sorted by directory."""
    base = challenges_root(root)
    infos: List[ChallengeInfo] = []
    for py_path in sorted(base.glob("*/*/challenge.py")):
        challenge_dir = py_path.parent
        difficulty = challenge_dir.parent.name
        cls = _import_challenge_class(py_path)
        infos.append(
            ChallengeInfo(
                dir_name=challenge_dir.name,
                difficulty=difficulty,
                path=challenge_dir,
                challenge=cls(),
            )
        )
    infos.sort(key=lambda i: _sort_key(i.dir_name))
    return infos


def _sort_key(dir_name: str):
    head = dir_name.split("_", 1)[0]
    return (int(head) if head.isdigit() else 1 << 30, dir_name)


def _matches(info: ChallengeInfo, identifier: str) -> bool:
    ident = identifier.strip().lower()
    number = info.number
    name_slug = info.dir_name.split("_", 1)[-1]
    return ident in {
        info.dir_name.lower(),
        number.lower(),
        number.lstrip("0").lower() or "0",
        name_slug.lower(),
        info.challenge.slug,
    }


def load_challenge(identifier: str, root: Optional[str] = None) -> ChallengeInfo:
    """Find one challenge by directory name, number, or name slug."""
    matches = [i for i in discover_challenges(root) if _matches(i, identifier)]
    if not matches:
        available = ", ".join(i.dir_name for i in discover_challenges(root))
        raise KeyError(
            f"no challenge matches {identifier!r}. Available: {available}"
        )
    if len(matches) > 1:
        names = ", ".join(m.dir_name for m in matches)
        raise KeyError(f"{identifier!r} is ambiguous; matches: {names}")
    return matches[0]
