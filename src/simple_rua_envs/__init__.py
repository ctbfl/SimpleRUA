"""Optional bundled environments. Third-party factories need no registration here."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / "data" if (PACKAGE / "data").is_dir() else PACKAGE.parents[1]
TASKS, ASSETS = DATA / "tasks", DATA / "assets"
BUNDLED = ("toy_pick_place", "oi_0777", "oi_0636")


def builtin(name, task):
    if name is None:
        name = "pick_place" if task in (None, "toy_pick_place") else "organize_it"
    if name == "pick_place":
        from .pick_place.env import make
    elif name == "organize_it":
        from .organize_it import make
    else:
        raise ValueError("Use pick_place, organize_it or an importable module:factory")
    return name, make
