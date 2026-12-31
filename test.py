import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch
from skimage.io import imread, imsave

from data import predict, read_mask
from metrics import GroundTruth, all_counts, pooled_scores, read_prediction
from models import SUBNETWORKS, build_model

DATASETS = {
    "RITE": {"folder": "RITE-test", "labels": "gt_hu", "width": 565, "paths": 1000},
    "HRF": {"folder": "HRF", "labels": "gt_chen", "width": 1024, "paths": 100},
    "LES-AV": {"folder": "LES-AV", "labels": "gt_orlando", "width": 576, "paths": 100},
    "Fundus-AVSeg": {"folder": "Fundus-AVSeg", "labels": "labels", "width": 576, "paths": 100},
}


def score_image(dataset, evaluation, reference, folders, number, name):
    settings = DATASETS[dataset]
    truth_folder = evaluation / settings["folder"]
    labels = imread(truth_folder / settings["labels"] / f"{name}.png")[..., :3] > 127
    inside = read_mask(truth_folder, name)[..., 0]
    truth = GroundTruth(labels, inside, settings["width"], settings["paths"], number)
    reference_map = read_prediction(reference / f"{name}.png", truth.shape) if reference.exists() else None
    return [
        (dataset, folder.name, name, measure, *counts)
        for folder in folders
        for measure, counts in all_counts(truth, read_prediction(folder / f"{name}.png", truth.shape), reference_map).items()
    ]


def score_folders(dataset, evaluation, reference, folders):
    names = sorted(path.stem for path in (evaluation / DATASETS[dataset]["folder"] / DATASETS[dataset]["labels"]).glob("*.png"))
    tasks = [(dataset, evaluation, reference, folders, number, name) for number, name in enumerate(names)]
    with Pool(4) as pool:
        rows = [row for result in pool.starmap(score_image, tasks, chunksize=1) for row in result]
    return pd.DataFrame(rows, columns=["Dataset", "Model", "Image", "Measure", "Count", "Total"])


def parse_arguments():
    parser = argparse.ArgumentParser(description="Predict the test images of a dataset and score the maps.")
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--weights", type=Path, help="folder with .pth files, by default weights/HRF for HRF and weights/RITE for the others")
    parser.add_argument("--model", choices=SUBNETWORKS, default="HE-RRWNet")
    parser.add_argument("--images", choices=("original", "enhanced"), default="original")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--reference", type=Path, help="maps of RRWNet for the accuracy on shared pixels")
    parser.add_argument("--score-only", action="store_true", help="score the maps that are already in the output folder")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("predictions"))
    return parser.parse_args()


def main():
    settings = parse_arguments()
    output = settings.output / settings.dataset
    if not settings.score_only:
        images = settings.data / settings.dataset / "test"
        weights = settings.weights or Path("weights") / ("HRF" if settings.dataset == "HRF" else "RITE")
        for path in sorted(weights.glob("*.pth")):
            model = build_model(settings.model, settings.iterations)
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.cuda().eval()
            (output / path.stem).mkdir(parents=True, exist_ok=True)
            for image in sorted((images / settings.images).glob("*.png")):
                imsave(output / path.stem / image.name, predict(model, images, settings.images, image.stem)[-1], check_contrast=False)

    evaluation = settings.data / "evaluation"
    folders = sorted(path for path in output.iterdir() if path.is_dir())
    reference = settings.reference or evaluation / DATASETS[settings.dataset]["folder"] / "rrwnet"
    counts = score_folders(settings.dataset, evaluation, reference, folders)
    counts.to_csv(output / "counts.csv", index=False)
    scores = pooled_scores(counts, ["Model"])
    print(scores.agg(["mean", "std"]).T.round(2).to_string())


if __name__ == "__main__":
    main()
