import os
import sys
import types
from importlib.util import find_spec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if find_spec("mlx") is None:          # utils.backend probes mlx.core
    _stub = types.ModuleType("mlx")
    _stub.__path__ = []
    sys.modules["mlx"] = _stub
