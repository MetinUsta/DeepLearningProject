from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np

def is_empty_image(img, white_thresh=245, min_content_ratio=0.02):
    gray = np.array(img.convert("L"))
    content = gray < white_thresh
    ratio = content.sum() / content.size
    return ratio < min_content_ratio

def split_image_sliding(
    img,
    out_dir,
    empty_dir,
    crop_w,
    crop_h,
    overlap_w=0,
    overlap_h=0,
    prefix=""
):
    out_dir.mkdir(parents=True, exist_ok=True)
    empty_dir.mkdir(parents=True, exist_ok=True)

    W, H = img.size
    step_x = crop_w - overlap_w
    step_y = crop_h - overlap_h

    idx = 0
    for y in range(0, H - crop_h + 1, step_y):
        for x in range(0, W - crop_w + 1, step_x):
            crop = img.crop((x, y, x + crop_w, y + crop_h))
            name = f"{prefix}_{idx:05d}.png"

            if is_empty_image(crop):
                crop.save(empty_dir / name)
            else:
                crop.save(out_dir / name)

            idx += 1

if __name__ == "__main__":
    input_dir = Path("output")
    output_dir = Path("dataset")
    crops_dir = output_dir / "crops"
    empty_dir = output_dir / "empty_crops"
    
    output_dir.mkdir(exist_ok=True)
    crops_dir.mkdir(exist_ok=True)
    empty_dir.mkdir(exist_ok=True)

    img_paths = sorted(input_dir.glob("*.png"))

    for img_path in tqdm(img_paths, desc="Cropping images"):
        img = Image.open(img_path).convert("RGB")

        split_image_sliding(
            img=img,
            out_dir=crops_dir,
            empty_dir=empty_dir,
            crop_w=1265,
            crop_h=1024,
            overlap_w=0,
            overlap_h=512,
            prefix=img_path.stem
        )