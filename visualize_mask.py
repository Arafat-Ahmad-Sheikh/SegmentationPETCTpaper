"""
Visualization tool to overlay mask on CT scan.
Not part of the main pipeline — for debugging/visualization only.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from preprocessing.load_dicom import load_dicom_series
from preprocessing.load_rtstruct import load_rtstruct
from preprocessing.resize import resize_all
from preprocessing.utils import find_case


def normalize_hu(ct_slice, window_center=40, window_width=400):
    """Normalize CT Hounsfield units to [0, 1] for display."""
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2
    ct_normalized = np.clip(ct_slice, lower, upper)
    ct_normalized = (ct_normalized - lower) / (upper - lower)
    return ct_normalized


def overlay_mask_on_ct(ct_slice, mask_slice, alpha=0.4, mask_color=(1, 0, 0)):
    """
    Overlay binary mask on CT slice.
    
    Args:
        ct_slice: 2D CT image (H, W), normalized to [0, 1]
        mask_slice: 2D binary mask (H, W), values 0 or 1
        alpha: transparency of mask overlay (0-1)
        mask_color: RGB color for mask (tuple of 3 floats in [0,1])
    
    Returns:
        overlaid: RGB image with mask overlay (H, W, 3)
    """
    # Create RGB image from CT (grayscale)
    ct_rgb = np.stack([ct_slice, ct_slice, ct_slice], axis=2)
    
    # Create colored mask layer
    mask_rgb = np.zeros((ct_slice.shape[0], ct_slice.shape[1], 3))
    for i in range(3):
        mask_rgb[:, :, i] = mask_slice * mask_color[i]
    
    # Blend
    overlaid = ct_rgb * (1 - alpha) + mask_rgb * alpha
    return np.clip(overlaid, 0, 1)


def visualize_case(slice_idx=None, output_path=None, figsize=(12, 5)):
    """
    Load a case, resize, and visualize mask overlap on a CT slice.
    
    Args:
        slice_idx: slice index to visualize (default: middle slice)
        output_path: if provided, save figure to this path
        figsize: matplotlib figure size
    """
    print("Finding case...")
    ct_folder, pet_folder, rt_file = find_case()
    if not ct_folder or not pet_folder or not rt_file:
        print("Could not find CT/PET/RT case")
        return
    
    print("Loading volumes...")
    ct = load_dicom_series(ct_folder)
    pet = load_dicom_series(pet_folder)
    mask = load_rtstruct(ct_folder, rt_file)
    
    # Normalize to 3D
    ct = np.squeeze(ct)
    pet = np.squeeze(pet)
    mask = np.squeeze(mask)
    
    # Optionally resize (comment out if you want original resolution)
    print("Resizing to 256x256...")
    ct, pet, mask = resize_all(ct, pet, mask, size=256)
    
    # Pick slice
    if slice_idx is None:
        slice_idx = ct.shape[0] // 2
    
    print(f"Visualizing slice {slice_idx} of {ct.shape[0]-1}")
    
    ct_slice = ct[slice_idx]
    mask_slice = mask[slice_idx].astype(float)
    pet_slice = pet[slice_idx]
    
    # Normalize CT for display
    ct_norm = normalize_hu(ct_slice)
    pet_norm = (pet_slice - pet_slice.min()) / (pet_slice.max() - pet_slice.min() + 1e-6)
    
    # Create overlay
    overlay = overlay_mask_on_ct(ct_norm, mask_slice, alpha=0.4, mask_color=(1, 0, 0))
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # CT with mask overlay
    axes[0].imshow(overlay)
    axes[0].set_title(f"CT + Mask Overlay (slice {slice_idx})")
    axes[0].axis('off')
    
    # PET
    axes[1].imshow(pet_norm, cmap='hot')
    axes[1].set_title(f"PET (slice {slice_idx})")
    axes[1].axis('off')
    
    # Mask alone
    axes[2].imshow(mask_slice, cmap='RdYlBu_r')
    axes[2].set_title(f"Mask (slice {slice_idx})")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_path}")
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    # Visualize middle slice
    visualize_case(output_path="output/mask_overlay.png")
