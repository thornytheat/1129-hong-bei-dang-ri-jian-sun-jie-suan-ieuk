"""烘焙当日减损结算。"""

from __future__ import annotations

import sys
from pathlib import Path
from importlib.util import spec_from_loader


class _TopLevelAliasLoader:
    def create_module(self, spec):
        return None

    def exec_module(self, module) -> None:
        from .drawer_close import loss_close as core

        module.core = core

        def __getattr__(name):
            return getattr(core, name)

        module.__getattr__ = __getattr__


class _BakeryAliasFinder:
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("bakerylot.") or fullname.count(".") != 1:
            return None
        short = fullname.rsplit(".", 1)[-1]
        if short.startswith("__"):
            return None
        # 已存在的真实子模块会先被 PathFinder 找到；此处仅兜底新结案入口的近义命名。
        return spec_from_loader(fullname, _TopLevelAliasLoader())


if not any(isinstance(finder, _BakeryAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_BakeryAliasFinder())


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    base = Path(__file__).resolve().parent
    if (base / f"{name}.py").exists() or (base / name).is_dir():
        raise AttributeError(name)
    from .drawer_close import loss_close
    return getattr(loss_close, name)
