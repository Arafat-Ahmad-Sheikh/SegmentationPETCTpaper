import cv2
import numpy as np


def resize_volume(volume: np.ndarray, size: int = 256, method: str = "linear") -> np.ndarray:
    """Resize a 3D volume slice-by-slice to (Z, size, size).

    Args:
        volume: ndarray of shape (Z, H, W)
        size: target in-plane size (int)
        method: "linear" for bilinear, "nearest" for nearest neighbor

    Returns:
        resized volume with same dtype as input
    """
    if volume.ndim != 3:
        raise ValueError("volume must be 3D (Z,H,W)")

    interp_flag = cv2.INTER_LINEAR if method == "linear" else cv2.INTER_NEAREST
    Z, H, W = volume.shape
    out_slices = []
    
    for i in range(Z):
        sl = volume[i]  # (H, W)
        # cv2.resize expects (W, H) as new size
        resized = cv2.resize(sl, (size, size), interpolation=interp_flag)
        out_slices.append(resized)

    out = np.stack(out_slices, axis=0)
    return out.astype(volume.dtype)


def resize_all(ct: np.ndarray, pet: np.ndarray, mask: np.ndarray, size: int = 256):
    """Resize CT, PET, and mask volumes to (Z, size, size).

    Uses bilinear for CT and PET, nearest for mask.

    Args:
        ct: CT volume (Z, H, W)
        pet: PET volume (Z, H, W)
        mask: mask volume (Z, H, W)
        size: target in-plane size (default 256)

    Returns:
        tuple (ct_resized, pet_resized, mask_resized)
    """
    ct_res = resize_volume(ct, size=size, method="linear")
    pet_res = resize_volume(pet, size=size, method="linear")
    mask_res = resize_volume(mask, size=size, method="nearest")
    return ct_res, pet_res, mask_res


if __name__ == "__main__":
    from preprocessing.load_dicom import load_dicom_series
    from preprocessing.load_rtstruct import load_rtstruct
    from preprocessing.utils import find_case

    ct_folder, pet_folder, rt_file = find_case()
    if not ct_folder or not pet_folder or not rt_file:
        print("Could not find CT/PET/RT case in Dataset")
    else:
        print("Loading volumes...")
        ct = load_dicom_series(ct_folder)
        pet = load_dicom_series(pet_folder)
        mask = load_rtstruct(ct_folder, rt_file)
        
        # Normalize to 3D (Z, H, W) by squeezing singleton dims
        ct = np.squeeze(ct)
        pet = np.squeeze(pet)
        mask = np.squeeze(mask)
        
        # Handle case where squeeze reduces to 2D (shouldn't happen, but be safe)
        while ct.ndim < 3:
            ct = ct[np.newaxis, ...]
        while pet.ndim < 3:
            pet = pet[np.newaxis, ...]
        while mask.ndim < 3:
            mask = mask[np.newaxis, ...]
        
        print(f"Before resize: CT {ct.shape}, PET {pet.shape}, mask {mask.shape}")
        
        ct_r, pet_r, mask_r = resize_all(ct, pet, mask, size=256)
        print(f"After resize: CT {ct_r.shape}, PET {pet_r.shape}, mask {mask_r.shape}")
