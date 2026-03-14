import os
from typing import Optional

import numpy as np


def load_rtstruct(ct_folder: str, rt_file: str, roi_name: Optional[str] = None) -> np.ndarray:
    """Load RTSTRUCT and return a 3D mask matching the CT volume shape.

    This function uses `rt_utils` if available. It looks up ROI names and
    returns the mask for `roi_name` if provided, otherwise the first ROI.

    Args:
        ct_folder: folder containing CT DICOM series (same input used by load_dicom_series)
        rt_file: path to RTSTRUCT DICOM file
        roi_name: optional ROI name to extract

    Returns:
        mask: numpy array of shape (num_slices, H, W) with dtype uint8

    Raises:
        ImportError: if `rt_utils` is not installed
        ValueError: if no ROI found or masks cannot be generated

    """
    try:
        from rt_utils import RTStructBuilder
    except Exception as e:
        raise ImportError("rt_utils is required for load_rtstruct. Install with `pip install rt-utils`") from e

    if not os.path.isdir(ct_folder):
        raise ValueError(f"CT folder not found: {ct_folder}")
    if not os.path.isfile(rt_file):
        raise ValueError(f"RTSTRUCT file not found: {rt_file}")

    rtstruct = RTStructBuilder.create_from(dicom_series_path=ct_folder, rt_struct_path=rt_file)

    # try to get ROI names
    names = []
    if hasattr(rtstruct, "get_roi_names"):
        try:
            names = rtstruct.get_roi_names()
        except Exception:
            names = []
    if not names and hasattr(rtstruct, "roi_names"):
        try:
            names = list(rtstruct.roi_names)
        except Exception:
            names = []

    if not names:
        # try to inspect attributes
        if hasattr(rtstruct, "structures"):
            names = list(rtstruct.structures.keys())

    if not names:
        raise ValueError("No ROI names found in RTSTRUCT")

    print("Available ROIs:", names)

    chosen = roi_name if roi_name is not None else names[0]

    print("Chosen ROI:", chosen)

    # try multiple method names for mask retrieval
    mask = None
    if hasattr(rtstruct, "get_roi_mask_by_name"):
        mask = rtstruct.get_roi_mask_by_name(chosen)
    elif hasattr(rtstruct, "get_roi_mask"):
        mask = rtstruct.get_roi_mask(chosen)
    elif hasattr(rtstruct, "get_mask_by_roi_name"):
        mask = rtstruct.get_mask_by_roi_name(chosen)
    else:
        # last resort: try indexing
        try:
            mask = rtstruct[chosen]
        except Exception:
            mask = None

    if mask is None:
        raise ValueError(f"Could not generate mask for ROI '{chosen}'")

    mask_arr = np.asarray(mask, dtype=np.uint8)

    # ensure mask is 3D
    if mask_arr.ndim == 2:
        mask_arr = mask_arr[np.newaxis, ...]

    # Try to match CT ordering: load CT shape and reorder mask if needed
    try:
        from preprocessing.load_dicom import load_dicom_series
        ct_vol = load_dicom_series(ct_folder)
        ct_shape = ct_vol.shape  # (Z, H, W)
        if mask_arr.shape == ct_shape:
            return mask_arr
        # if mask is (H, W, Z) -> transpose to (Z, H, W)
        if mask_arr.shape == (ct_shape[1], ct_shape[2], ct_shape[0]):
            mask_arr = mask_arr.transpose(2, 0, 1)
            return mask_arr
        # if mask is (H, W) and CT has single slice
        if mask_arr.ndim == 2 and ct_shape[0] == 1:
            return mask_arr[np.newaxis, ...]
    except Exception:
        # if CT cannot be loaded here, fall back to returned mask as-is
        pass

    return mask_arr


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load RTSTRUCT and print mask shape")
    parser.add_argument("ct_folder")
    parser.add_argument("rt_file")
    parser.add_argument("--roi", default=None)
    args = parser.parse_args()
    m = load_rtstruct(args.ct_folder, args.rt_file, roi_name=args.roi)
    print("Mask shape:", m.shape)
