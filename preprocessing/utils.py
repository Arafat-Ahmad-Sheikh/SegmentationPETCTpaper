import os
from typing import Optional, Tuple, Set

import pydicom

from preprocessing.load_dicom import load_dicom_series


def _get_ct_sop_uids(ct_folder: str) -> Set[str]:
    """Get all SOPInstanceUIDs in a CT folder."""
    uids = set()
    if not os.path.isdir(ct_folder):
        return uids
    for fname in os.listdir(ct_folder):
        fpath = os.path.join(ct_folder, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
            if hasattr(ds, "SOPInstanceUID"):
                uids.add(str(ds.SOPInstanceUID))
        except Exception:
            pass
    return uids


def _get_rt_referenced_uids(rt_file: str) -> Set[str]:
    """Get SOPInstanceUIDs referenced by an RTSTRUCT file."""
    refs = set()
    if not os.path.isfile(rt_file):
        return refs
    try:
        ds = pydicom.dcmread(rt_file, force=True)
        # ROIContourSequence -> ContourSequence -> ContourImageSequence -> ReferencedSOPInstanceUID
        if hasattr(ds, "ROIContourSequence"):
            for roi in ds.ROIContourSequence:
                if hasattr(roi, "ContourSequence"):
                    for contour in roi.ContourSequence:
                        if hasattr(contour, "ContourImageSequence"):
                            for item in contour.ContourImageSequence:
                                if hasattr(item, "ReferencedSOPInstanceUID"):
                                    refs.add(str(item.ReferencedSOPInstanceUID))
    except Exception:
        pass
    return refs


def find_case(root: str = "Dataset") -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Find a patient case with CT, PET and a matching RTSTRUCT.

    Returns (ct_folder, pet_folder, rt_file) or (None, None, None)
    """
    if not os.path.isdir(root):
        return None, None, None

    for patient in sorted(os.listdir(root)):
        ppath = os.path.join(root, patient)
        if not os.path.isdir(ppath):
            continue

        ct = None
        pet = None
        rt_candidates = []

        for name in sorted(os.listdir(ppath)):
            full = os.path.join(ppath, name)
            
            # Try to load folders as DICOM series
            if os.path.isdir(full):
                try:
                    vol = load_dicom_series(full)
                    h = vol.shape[1]
                    # Classify by in-plane size: CT ~512, PET ~128
                    if h >= 400 and ct is None:
                        ct = full
                    elif 100 <= h <= 200 and pet is None:
                        pet = full
                except Exception:
                    # Not a valid DICOM series, keep looking
                    pass
            
            # Collect RTSTRUCT files
            if "RTst" in name or "RTSTRUCT" in name:
                if os.path.isdir(full):
                    # Find files inside RTst folder
                    for fname in os.listdir(full):
                        fpath = os.path.join(full, fname)
                        if os.path.isfile(fpath):
                            rt_candidates.append(fpath)
                elif os.path.isfile(full):
                    rt_candidates.append(full)

        if ct and pet and rt_candidates:
            # Pick the RT file that references the most UIDs in the CT folder
            ct_uids = _get_ct_sop_uids(ct)
            best_rt = None
            best_overlap = 0
            for rt in rt_candidates:
                rt_refs = _get_rt_referenced_uids(rt)
                overlap = len(rt_refs & ct_uids)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_rt = rt
            # Require at least some overlap
            if best_rt and best_overlap > 0:
                return ct, pet, best_rt

    return None, None, None
