# PET-CT Segmentation Paper Implementation (Work in Progress)

This repository contains my ongoing implementation of the paper:

> Diffuse large B-cell lymphoma segmentation in PET-CT images via hybrid learning for feature fusion  
> (Medical Physics, 2021)

The goal of this work is to reproduce the preprocessing pipeline and segmentation setup described in the paper using a publicly available PET-CT dataset.

This implementation currently focuses on the data loading, mask extraction, resizing, and verification steps before training the model.

---

## Dataset Used

Since the exact dataset used in the paper is not publicly available, I used the following open dataset:

Y-90 patients PET/CT & SPECT/CT and corresponding contours dataset  
https://deepblue.lib.umich.edu/data/concern/data_sets/st74cq55j

Description:

- Contains PET, CT, SPECT, and RTSTRUCT contour data
- DICOM format
- Manual organ/tumor annotations provided as RTSTRUCT
- 4 patients available in the archive

After inspection of the dataset:

| Patient | CT | PET | RTSTRUCT | Used |
|--------|----|-----|----------|------|
| A | ✓ | ✓ | ✓ | ✓ |
| B | ✓ | ✓ | ✓ | ✓ |
| C | ✓ | ✓ | ✓ | ✓ |
| D | ✓ | ✗ | ✓ | not used |

Patient D does not contain PET, so it cannot be used for the PET-CT segmentation pipeline.

---

## Current Progress

The following preprocessing steps from the paper have been implemented.

### 1. Load DICOM volumes

Implemented:

```
preprocessing/load_dicom.py
```

- Reads a DICOM series from a folder
- Sorts slices using InstanceNumber
- Returns a 3D numpy volume

Output shape example:

```
(195, 512, 512)
```

---

### 2. Load RTSTRUCT mask

Implemented:

```
preprocessing/load_rtstruct.py
```

- Uses rt-utils to read RTSTRUCT
- Extracts ROI mask
- Matches mask with CT slices using SOPInstanceUID
- Returns mask aligned with CT

Example output:

```
CT shape:   (195, 512, 512)
Mask shape: (195, 512, 512)
Shapes equal: True
```

example available ROI in dataset for Patient A:

```
['LIVER']
```

So the current mask corresponds to liver segmentation.

---

### 3. Resize volumes to 256×256

Implemented:

```
preprocessing/resize.py
```

Paper uses fixed input size.

Resize rules:

- CT → bilinear
- PET → bilinear
- mask → nearest

Example:

```
Before: (195, 512, 512)
After:  (195, 256, 256)
```

---

### 4. Automatic case detection

Implemented:

```
preprocessing/utils.py
```

This script finds matching CT, PET, and RTSTRUCT by:

- Reading DICOM metadata
- Matching SOPInstanceUID
- Selecting correct RTSTRUCT for each CT

This avoids manual folder selection.

---

### 5. Mask visualization (verification step)

Implemented:

```
visualize_mask.py
```

This script:

- Loads CT, PET, mask
- Resizes to 256×256
- Overlays mask on CT slice
- Saves image

This was done to confirm:

- mask alignment is correct
- resize is correct
- RTSTRUCT is mapped correctly

Example output:

```
output/mask_overlay.png
output/slice.png
```

(see images below)

![Mask Overlay](output/mask_overlay.png)

![Slice Visualization](output/slice.png)

---

## Notes about the dataset

The dataset contains organ contours instead of lymphoma lesions.

However, the segmentation pipeline is identical:

- CT + PET input
- binary mask output
- slice-wise training

So this dataset is suitable for implementing the method even though the ROI is different.

---

## Next Steps

Planned steps based on the paper:

- create slice-wise dataset
- train segmentation model
- implement hybrid fusion network
- evaluate output masks


---

## Environment

Conda environment used:

```
conda create -n seg python
conda activate seg
pip install numpy pydicom rt-utils matplotlib opencv-python
```

---