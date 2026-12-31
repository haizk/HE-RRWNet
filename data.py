import random

import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import hsv2rgb, rgb2hsv
from skimage.io import imread
from skimage.transform import AffineTransform, SimilarityTransform, warp
from torch.utils.data import Dataset

VALIDATION_FOLDS = {
    "RITE": [
        ["33", "24", "36", "30", "25"],
        ["29", "40", "21", "37", "34"],
        ["35", "32", "27", "39", "26"],
        ["38", "28", "23", "31", "22"],
    ],
    "HRF": [
        ["06_dr", "06_g", "06_h", "07_dr", "07_g", "07_h", "08_dr", "08_g"],
        ["08_h", "09_dr", "09_g", "09_h", "10_dr", "10_g", "10_h", "11_dr"],
        ["11_g", "11_h", "12_dr", "12_g", "12_h", "13_dr", "13_g"],
        ["13_h", "14_dr", "14_g", "14_h", "15_dr", "15_g", "15_h"],
    ],
}


def read_image(folder, image_type, name):
    return imread(f"{folder}/{image_type}/{name}.png")[..., :3].astype(np.float32) / 255


def read_labels(folder, name):
    return imread(f"{folder}/av3/{name}.png")[..., :3] > 127


def read_mask(folder, name):
    mask = imread(f"{folder}/masks/{name}.png")
    return mask.reshape(*mask.shape[:2], -1)[..., :1] > 0


def padding(size):
    extra = 16 - size % 16
    return extra // 2, extra - extra // 2


def pad(array):
    return np.pad(array, (padding(array.shape[0]), padding(array.shape[1]), (0, 0)))


def jitter_color(image):
    hue, saturation, value = np.moveaxis(rgb2hsv(image), -1, 0)
    hue_shift = random.uniform(-0.02, 0.02)
    saturation_shift = random.uniform(-0.2, 0.2)
    value_shift = random.uniform(-0.2, 0.2)
    saturation_scale = random.uniform(0.8, 1.2)
    value_scale = random.uniform(0.8, 1.2)
    hue = hue + hue_shift
    hue = np.where(hue > 1, hue - 1, hue)
    hue = np.where(hue < 0, hue + 1, hue)
    saturation = np.clip(saturation_scale * (saturation + saturation_shift), 0, 1)
    value = np.clip(value_scale * (value + value_shift), 0, 1)
    return hsv2rgb(np.stack((hue, saturation, value), axis=-1)).astype(image.dtype)


def random_affine(image, labels, mask):
    rotation = np.deg2rad(random.uniform(-180, 180))
    zoom = random.uniform(0.7, 1.3)
    shear = np.deg2rad(random.uniform(-25, 25))
    center = np.array(image.shape[:2]) / 2
    transform = (
        SimilarityTransform(translation=-center)
        + AffineTransform(rotation=rotation, scale=(1 / zoom, 1 / zoom), shear=shear)
        + SimilarityTransform(translation=center)
    )
    return [
        warp(array, transform, output_shape=array.shape, order=order, preserve_range=True)
        for array, order in ((image, 3), (labels, 0), (mask, 0))
    ]


def random_flip(arrays, axis):
    if random.random() < 0.5:
        return [np.flip(array, axis=axis) for array in arrays]
    return arrays


def random_cutout(image, patches=16, relative_size=0.04):
    if random.random() >= 0.8:
        return image
    image = image.copy()
    height, width = (int(relative_size * size) for size in image.shape[:2])
    for _ in range(patches):
        top = random.randint(0, image.shape[0] - height)
        left = random.randint(0, image.shape[1] - width)
        image[top:top + height, left:left + width] = random.uniform(0.4, 0.6)
    return image


def augment(image, labels, mask):
    arrays = random_affine(jitter_color(image), labels, mask)
    arrays = random_flip(arrays, axis=0)
    image, labels, mask = random_flip(arrays, axis=1)
    return random_cutout(image), labels, mask


class VesselDataset(Dataset):
    def __init__(self, folder, image_type, names, augmented):
        self.folder = folder
        self.image_type = image_type
        self.names = names
        self.augmented = augmented

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = pad(read_image(self.folder, self.image_type, name))
        labels = pad(read_labels(self.folder, name).astype(np.float32))
        mask = pad(read_mask(self.folder, name).astype(np.float32))
        arrays = augment(image, labels, mask) if self.augmented else (image, labels, mask)
        return [torch.from_numpy(array.transpose(2, 0, 1).astype(np.float32)) for array in arrays]


@torch.no_grad()
def predict(model, folder, image_type, name):
    image, mask = read_image(folder, image_type, name), read_mask(folder, name)
    height, width = image.shape[:2]
    (top, bottom), (left, right) = padding(height), padding(width)
    x = F.pad(torch.from_numpy(image).permute(2, 0, 1)[None].cuda(), (left, right, top, bottom))
    stages = [torch.sigmoid(logits)[0, :, top:top + height, left:left + width] for logits in model(x)]
    return [(stage.permute(1, 2, 0).cpu().numpy() * mask * 255 + 0.5).astype(np.uint8) for stage in stages]
