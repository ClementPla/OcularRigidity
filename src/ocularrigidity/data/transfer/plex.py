from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from ocularrigidity.consts import ROOT_PLEX_MNT, ROOT_DATA_MNT
from typing import Iterable, List, Optional
from ocularrigidity.data.transfer.utils import _subdirs, _acquisitions_of_patient



def list_acquisition_on_plex(max_workers: int = 32) -> pd.DataFrame:
    """
    List all acquisitions on the Plex server (patient/date/acquisition).
    """
    patients = _subdirs(str(ROOT_PLEX_MNT))
    all_scans_folder: List[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_acquisitions_of_patient, p) for p in patients]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Patients"):
            all_scans_folder.extend(Path(a).relative_to(ROOT_PLEX_MNT) for a in fut.result())
    all_scans_folder.sort()
    df = pd.DataFrame({"acquisition_path": all_scans_folder})
    df['file_id'] = df['acquisition_path'].apply(lambda p: p.parts[0])
    df['date'] = df['acquisition_path'].apply(lambda p: p.parts[1])
    
    names = df["acquisition_path"].apply(lambda p: p.parts[-1])
    pattern = (
        r"^(?P<file_id>[^_]+)_"
        r"(?P<acq_full>.+)_"
        r"(?P<acq_date>\d{4}-\d{2}-\d{2})_"
        r"(?P<time>\d{2}-\d{2}-\d{2}-[AP]M)_"
        r"(?P<laterality>O[DS])"
    )
    parts = names.str.extract(pattern)

    df["acq_full"] = parts["acq_full"]  # e.g. "Angio (6mmx6mm)(1536x...)"
    df["acq_type"] = (
        parts["acq_full"].str.split("(", n=1).str[0].str.strip()
    )  # e.g. "Angio"
    df["acq_params"] = parts["acq_full"].str.findall(
        r"\(([^)]*)\)"
    )  # e.g. ["6mmx6mm", "1536x..."]
    df["laterality"] = parts["laterality"]
    df["acq_datetime"] = pd.to_datetime(
        parts["acq_date"] + " " + parts["time"],
        format="%Y-%m-%d %I-%M-%S-%p",
        errors="coerce",
    )

    return df



def reference_missing_octa_transfer() -> List[Path]:
    plex_acquisitions = list_acquisition_on_plex()



def _read_fundus(acquisition_folder: Path) -> Optional[np.ndarray]:
    """RGB fundus image of an acquisition. The file name case varies (Fundus.bmp / Fundus.BMP)."""
    for name in ("Fundus.bmp", "Fundus.BMP"):
        path = acquisition_folder / name
        if path.is_file():
            return cv2.imread(str(path), cv2.IMREAD_COLOR_RGB)
    return None


def is_ONH_volume(acquisition_path: Path, max_offset: float = 0.08) -> Optional[bool]:
    """
    Determine if an acquisition is an ONH volume.

    The fundus export is centred on the scan, and the green cross marks the fixation.
    Macular scans are centred on the fixation, so the cross sits at the image centre;
    ONH scans are centred on the disc, so the cross is displaced.

    Args:
        acquisition_path (Path): Relative path to the acquisition folder on the Plex server.
        max_offset (float, optional): Largest distance between the cross and the image
            centre, as a fraction of the image width, still counted as macular.
            Defaults to 0.08.

    Returns:
        Optional[bool]: None if the fundus image is missing or has no fixation cross.
    """
    fundus = _read_fundus(ROOT_PLEX_MNT / acquisition_path)
    if fundus is None:
        return None
    green = (fundus[:, :, 1] == 255) & (fundus[:, :, 2] == 0) & (fundus[:, :, 0] < 128)
    ys, xs = np.nonzero(green)
    if xs.size == 0:
        return None
    h, w = green.shape
    offset = np.hypot(xs.mean() - w / 2, ys.mean() - h / 2)
    return bool(offset > max_offset * w)


def are_ONH_volumes(
    acquisition_paths: Iterable[Path], max_workers: int = 32
) -> List[Optional[bool]]:
    """
    ``is_ONH_volume`` for many acquisitions, in input order.
    """
    paths = list(acquisition_paths)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(tqdm(pool.map(is_ONH_volume, paths), total=len(paths), desc="Fundus"))
