"""Register numbered project packages under import-compatible aliases."""

import importlib
import sys


_NUMBERED_MODULES = (
    ("config", "01_config"),
    ("utils", "02_utils"),
    ("forecasting", "03_forecasting"),
    ("inventory", "04_inventory"),
    ("evaluation", "05_evaluation"),
    ("reporting", "06_reporting"),
)

for _alias, _numbered_name in _NUMBERED_MODULES:
    sys.modules[_alias] = importlib.import_module(_numbered_name)
