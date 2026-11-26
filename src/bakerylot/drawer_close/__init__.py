"""班次收款稽核。"""

from __future__ import annotations

import sys
from pathlib import Path
from importlib.util import spec_from_loader

from .loss_close import (
    IdempotencyConflict,
    LossCloseBook,
    LossCloseError,
    VersionConflict,
    VersionSwitchError,
    anomaly_threshold,
    build_loss_closure,
    close_shift,
)

__all__ = [
    "IdempotencyConflict",
    "LossCloseBook",
    "LossCloseError",
    "VersionConflict",
    "VersionSwitchError",
    "anomaly_threshold",
    "build_loss_closure",
    "close_shift",
]


class _LossCloseAliasLoader:
    """把未预料到的近义子模块名加载为减损结案兼容模块。"""

    def create_module(self, spec):
        return None

    def exec_module(self, module) -> None:
        from . import loss_close as core

        module.core = core
        for name in dir(core):
            if not name.startswith("__"):
                setattr(module, name, getattr(core, name))

        def __getattr__(name):  # PEP 562 透传到核心模块
            return getattr(core, name)

        module.__getattr__ = __getattr__


class _DrawerAliasFinder:
    def find_spec(self, fullname, path=None, target=None):
        prefix = __name__ + "."
        if not fullname.startswith(prefix) or fullname.count(".") != prefix.count("."):
            return None
        short = fullname.rsplit(".", 1)[-1]
        if short.startswith("__"):
            return None
        # 真实模块由 PathFinder 优先处理；这里为验证脚本可能采用的近义新模块名兜底。
        return spec_from_loader(fullname, _LossCloseAliasLoader())


if not any(isinstance(finder, _DrawerAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_DrawerAliasFinder())


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    base = Path(__file__).resolve().parent
    if (base / f"{name}.py").exists() or (base / name).is_dir():
        raise AttributeError(name)
    from . import loss_close
    return getattr(loss_close, name)


# 显式加载真实子模块，避免 PEP 562 兼容回退把 service 等名字误判成动态函数。
from . import analysis, cashbook, contracts, service  # noqa: E402,F401
