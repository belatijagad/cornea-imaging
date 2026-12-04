from pathlib import Path

import yaml
from PIL import Image, ImageOps

from cornea.config import DEFAULT_CONFIG


def main():
    options = yaml.safe_load(DEFAULT_CONFIG.read_text())["preprocess"]
    output = Path(options["output"])
    precomputed = options["precomputed"]
    with Image.open(options["image"]) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    if not precomputed:
        from cornea.preprocessing.segmentation import MedSAMPreprocessor

        result = MedSAMPreprocessor(options["device"])(image)
    output.mkdir(parents=True)
    if not precomputed:
        result.raw_mask.save(output / "medsam_mask.png")
        result.ellipse.save(output / "ellipse_mask.png")
        image = result.image
        if result.used_box_fallback:
            print("No MedSAM mask passed the ellipse checks; used the central prompt box.")
    target = output / "processed.png"
    image.save(target)
    print(target)
    return target


if __name__ == "__main__":
    main()
