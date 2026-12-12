from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
from typing import List, Optional, Tuple

import pandas as pd
from tqdm.auto import tqdm

from ocularrigidity.consts import ROOT_DATA_MNT
from ocularrigidity.data.transfer.utils import _acquisitions_of_patient, _subdirs

class AcquisitionType:
    """Acquisition type, based on the files in an eye folder."""

    ANGIO = "Angio"
    MULTIREP1BSCAN = "MultiRep1BScan"

def _acq_type(folder: str) -> Optional[str]:
    """Acquisition type from the files in an eye folder, or None if unknown."""
    try:
        with os.scandir(folder) as it:
            files = {e.name for e in it if e.is_file()}
    except OSError:
        return None
    if "phase.bin" in files:
        return AcquisitionType.ANGIO
    if "cube.bin" in files and files & {"timestamps.txt", "timestamp.txt"}:
        return AcquisitionType.MULTIREP1BSCAN
    # If "Rigidity" in the folder name and "ProcessedImages.tif" in files, its MultiRep1BScan
    if "Rigidity" in folder and "ProcessedImages.tif" in files:
        return AcquisitionType.MULTIREP1BSCAN
    return None


def _typed_acquisitions_of_patient(patient: str) -> List[Tuple[str, Optional[str]]]:
    return [(a, _acq_type(a)) for a in _acquisitions_of_patient(patient, 3)]


def list_acquisition_on_server(max_workers: int = 32) -> pd.DataFrame:
    """
    List all acquisitions on the server (patient/date/Experiment/eye).

    Args:
        max_workers (int, optional): Number of threads listing patients. Defaults to 32.

    Returns:
        pd.DataFrame: One row per eye folder, with columns ``acquisition_path``
        (relative to ``ROOT_DATA_MNT``), ``patient``, ``date`` (visit date),
        ``experiment``, ``laterality`` and ``acq_type`` ("Angio" if the folder
        has a phase.bin, "MultiRep1BScan" if it has cube.bin + timestamps,
        None otherwise).
    """
    patients = _subdirs(str(ROOT_DATA_MNT))
    rows: List[Tuple[Path, Optional[str]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_typed_acquisitions_of_patient, p) for p in patients]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Patients"):
            rows.extend(
                (Path(a).relative_to(ROOT_DATA_MNT), t) for a, t in fut.result()
            )
    rows.sort(key=lambda r: r[0])
    df = pd.DataFrame(rows, columns=["acquisition_path", "acq_type"])

    parts = df["acquisition_path"].apply(lambda p: p.parts)
    df["patient"] = parts.str[0]
    df["date"] = pd.to_datetime(parts.str[1], format="%d-%m-%Y", errors="coerce")
    # Where date is NaT, try to parse the folder name as yyyy-mm-dd instead.
    mask = df["date"].isna()
    df.loc[mask, "date"] = pd.to_datetime(
        parts.loc[mask].str[1], format="%Y-%m-%d", errors="coerce"
    )
    df["experiment"] = parts.str[2]
    df["laterality"] = parts.str[3]
    df = df[["acquisition_path", "patient", "date", "experiment", "laterality", "acq_type"]]
    return df
