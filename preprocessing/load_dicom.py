import os
from typing import List

import numpy as np
import pydicom


def _read_dicom_file(path: str):
    try:
        dcm = pydicom.dcmread(path, force=True)
        return dcm
    except Exception:
        return None


def load_dicom_series(folder_path: str) -> np.ndarray:
    """Load a DICOM series from a folder and return a 3D numpy array.

    Returns array with shape (num_slices, H, W) where slices are ordered by
    ImagePositionPatient (Z) when available, otherwise InstanceNumber.

    This function applies RescaleSlope/RescaleIntercept when present.

    Args:
        folder_path: path to a folder containing DICOM slice files.

    Raises:
        ValueError: if no readable DICOM slices are found.

    """
    if not os.path.isdir(folder_path):
        raise ValueError(f"Folder not found: {folder_path}")

    entries: List[tuple] = []  # (sort_key, pydicom.Dataset)

    for name in os.listdir(folder_path):
        path = os.path.join(folder_path, name)
        if not os.path.isfile(path):
            continue
        dcm = _read_dicom_file(path)
        if dcm is None:
            continue
        if not hasattr(dcm, "PixelData"):
            continue

        # determine sorting key (z position preferred)
        sort_key = None
        if hasattr(dcm, "ImagePositionPatient"):
            try:
                sort_key = float(dcm.ImagePositionPatient[2])
            except Exception:
                sort_key = None
        if sort_key is None and hasattr(dcm, "InstanceNumber"):
            try:
                sort_key = int(dcm.InstanceNumber)
            except Exception:
                sort_key = None
        if sort_key is None:
            sort_key = len(entries)

        entries.append((sort_key, dcm))

    if len(entries) == 0:
        raise ValueError(f"No DICOM slices found in {folder_path}")

    entries.sort(key=lambda x: x[0])

    slices: List[np.ndarray] = []
    for _, dcm in entries:
        arr = dcm.pixel_array.astype(np.float32)
        slope = float(getattr(dcm, "RescaleSlope", 1.0))
        intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        slices.append(arr)

    volume = np.stack(slices, axis=0)
    return volume


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load a DICOM series and print shape")
    parser.add_argument("folder", help="Path to DICOM folder")
    args = parser.parse_args()
    vol = load_dicom_series(args.folder)
    print(f"Loaded volume shape: {vol.shape}")
