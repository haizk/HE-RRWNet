import argparse
import zipfile
from multiprocessing import Pool
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter
from skimage.io import imsave
from skimage.measure import label
from skimage.morphology import disk

EVALUATION_DATA = "https://github.com/j-morano/rrwnet/releases/download/preds-n-data/_Evaluation_Data.zip"
LES_AV = "https://ndownloader.figshare.com/files/21732282"
FUNDUS_AVSEG = "https://ndownloader.figshare.com/files/54093641"
WIDTH = 576


def fetch(url, folder):
    if not folder.exists():
        archive, _ = urlretrieve(url)
        with zipfile.ZipFile(archive) as files:
            files.extractall(folder)
    return folder


def resize_mask(mask, size):
    return np.array(Image.fromarray(mask).resize(size, Image.NEAREST))


def field_of_view(image):
    regions = label(image.max(axis=-1) > 20, connectivity=1)
    return binary_fill_holes(regions == 1 + np.argmax(np.bincount(regions.flat)[1:]))


def preprocess(image, mask):
    height, width = mask.shape
    inside = binary_erosion(mask, disk(5))[..., None]
    larger = Image.fromarray(image).resize((int(1.15 * width), int(1.15 * height)), Image.BICUBIC)
    left, top = larger.width // 2 - width // 2, larger.height // 2 - height // 2
    surroundings = np.array(larger.crop((left, top, left + width, top + height)))
    filled = np.where(inside, image, surroundings) / 255
    difference = (filled - gaussian_filter(filled, (10, 10, 0))) * inside
    return np.rint(255 * inside * (difference - difference.min()) / np.ptp(difference)).astype(np.uint8)


def convert_labels(annotation):
    red, green, blue = np.moveaxis(annotation > 127, -1, 0)
    return np.stack((red ^ green, blue ^ green, red | green | blue), axis=-1)


def save(folder, name, array):
    folder.mkdir(parents=True, exist_ok=True)
    imsave(folder / f"{name}.png", array.astype(np.uint8) * (255 if array.dtype == bool else 1), check_contrast=False)


def prepare(source, output, evaluation, name):
    full = Image.open(source / "images" / f"{name}.png").convert("RGB")
    size = WIDTH, WIDTH * full.height // full.width
    image = np.array(full.resize(size, Image.LANCZOS))
    if source.name == "LES-AV":
        mask = resize_mask(np.array(Image.open(source / "masks" / f"{name}_mask.gif")) > 0, size)
    else:
        mask = field_of_view(image)
        annotation = np.array(Image.open(source / "annotation" / f"{name}.png").convert("RGB"))
        save(evaluation / "labels", name, convert_labels(annotation))
        save(evaluation / "masks", name, resize_mask(mask, full.size))
    save(output / "original", name, image)
    save(output / "enhanced", name, preprocess(image, mask))
    save(output / "masks", name, mask)


def main():
    parser = argparse.ArgumentParser(description="Download the evaluation data of RRWNet and prepare LES-AV and Fundus-AVSeg.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data

    evaluation = fetch(EVALUATION_DATA, data / "evaluation")
    sources = [fetch(LES_AV, data / "downloads/LES-AV") / "LES-AV", fetch(FUNDUS_AVSEG, data / "downloads/Fundus-AVSeg") / "Fundus-AVSeg"]
    tasks = [
        (source, data / source.name / "test", evaluation / source.name, path.stem)
        for source in sources
        for path in sorted((source / "images").glob("*.png"))
    ]
    with Pool(4) as pool:
        pool.starmap(prepare, tasks, chunksize=1)


if __name__ == "__main__":
    main()
