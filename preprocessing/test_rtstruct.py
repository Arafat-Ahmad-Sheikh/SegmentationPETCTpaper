import os
from preprocessing.load_dicom import load_dicom_series
from preprocessing.load_rtstruct import load_rtstruct


def find_case_with_rt(root="Dataset"):
    for patient in sorted(os.listdir(root)):
        ppath = os.path.join(root, patient)
        if not os.path.isdir(ppath):
            continue

        # find RTSTRUCT candidate files/folders
        rt_candidates = []
        ct_candidates = []
        for name in sorted(os.listdir(ppath)):
            full = os.path.join(ppath, name)
            if "RTst" in name or "RTSTRUCT" in name or name.lower().startswith("patient") and "rtst" in name.lower():
                # collect files inside folder or file itself
                if os.path.isdir(full):
                    files = [os.path.join(full, f) for f in os.listdir(full) if os.path.isfile(os.path.join(full, f))]
                    rt_candidates.extend(files)
                elif os.path.isfile(full):
                    rt_candidates.append(full)
            # CT candidate: directory containing DICOM slices (heuristic)
            if os.path.isdir(full) and ("_CT_" in name or "CT" in name):
                ct_candidates.append(full)

        # validate ct_candidates by trying to load
        valid_ct = None
        for c in ct_candidates:
            try:
                _ = load_dicom_series(c)
                valid_ct = c
                break
            except Exception:
                continue

        if valid_ct and rt_candidates:
            return valid_ct, rt_candidates[0]
    return None, None


if __name__ == "__main__":
    ct_folder, rt_file = find_case_with_rt()
    if ct_folder is None:
        print("No case with CT+RT found under Dataset/")
    else:
        print("CT folder:", ct_folder)
        print("RT file:", rt_file)
        ct = load_dicom_series(ct_folder)
        print("CT shape:", ct.shape)
        mask = load_rtstruct(ct_folder, rt_file)
        print("Mask shape:", mask.shape)
        print("Shapes equal:", ct.shape == mask.shape)
