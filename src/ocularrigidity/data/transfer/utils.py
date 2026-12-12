
import os
from typing import List


def _subdirs(path: str) -> List[str]:
    try:
        with os.scandir(path) as it:
            return [e.path for e in it if e.is_dir()]
    except OSError:
        return []


def _acquisitions_of_patient(patient: str, depth: int = 2) -> List[str]:
    """Folders exactly ``depth`` levels below ``patient``."""
    level = [patient]
    for _ in range(depth):
        level = [sub for d in level for sub in _subdirs(d)]
    return level
