"""Read normal, bacterial and viral chest X-rays from class folders."""

from pathlib import Path


LABELS = ("normal", "bacteria", "virus")
CAPTIONS = {
    "normal": "A photo of a normal chest xray",
    "bacteria": "A photo of a chest xray with bacteria pneumonia",
    "virus": "A photo of a chest xray with virus pneumonia",
}
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def labeled_images(root):
    """Read Kaggle NORMAL/PNEUMONIA folders or generated normal/bacteria/virus folders."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    samples = []
    for folder in sorted(root.iterdir()):
        label = folder.name.lower()
        if not folder.is_dir() or label not in (*LABELS, "pneumonia"):
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            disease = label
            if label == "pneumonia":
                name = path.stem.lower()
                types = [kind for kind in ("bacteria", "virus") if kind in name]
                if len(types) != 1:
                    raise ValueError(f"Cannot determine the pneumonia type from {path.name}.")
                disease = types[0]
            samples.append((path, disease))
    if not samples:
        raise ValueError(f"No labeled images in {root}.")
    return samples
