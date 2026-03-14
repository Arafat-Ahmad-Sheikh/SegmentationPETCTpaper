from preprocessing.load_dicom import load_dicom_series
import os
import matplotlib.pyplot as plt


def find_first_ct_case(root="Dataset"):
    for patient in sorted(os.listdir(root)):
        ppath = os.path.join(root, patient)
        if not os.path.isdir(ppath):
            continue
        for name in sorted(os.listdir(ppath)):
            if "_CT_" in name or name.endswith("_CT_") or "CT_" in name:
                return os.path.join(ppath, name)
    return None


if __name__ == "__main__":
    ct_folder = find_first_ct_case()
    if ct_folder is None:
        print("No CT folder found under Dataset/")
    else:
        print(f"Loading CT folder: {ct_folder}")
        vol = load_dicom_series(ct_folder)
        print("Loaded volume shape:", vol.shape)
        mid = vol.shape[0] // 2

        os.makedirs("output", exist_ok=True)

        plt.imshow(vol[mid], cmap="gray")
        plt.axis("off")

        save_path = os.path.join("output", "slice.png")
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)

        print("Saved to:", save_path)