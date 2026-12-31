import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from skimage.io import imsave
from torch.utils.data import DataLoader

from data import VALIDATION_FOLDS, VesselDataset, predict, read_labels, read_mask
from metrics import GroundTruth, basic_counts, pooled_scores
from models import SUBNETWORKS, build_model


class ArteryVeinLoss(nn.Module):
    def __init__(self, vessel_weight):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.vessel_weight = vessel_weight

    def forward(self, logits, labels, mask):
        mask = torch.round(mask[:, 0])
        artery, vein, vessel = labels[:, 0], labels[:, 1], labels[:, 2]
        uncertain = torch.clamp(vessel - vein - artery, min=0)
        known = mask - uncertain > 0.5
        inside = mask > 0
        artery_loss = self.bce(logits[:, 0][known], artery[known])
        vein_loss = self.bce(logits[:, 1][known], vein[known])
        vessel_loss = self.bce(logits[:, 2][inside], vessel[inside])
        return artery_loss + vein_loss + self.vessel_weight * vessel_loss


class RecursiveLoss(nn.Module):
    def __init__(self, criterion):
        super().__init__()
        self.criterion = criterion

    def forward(self, stages, labels, mask):
        base, *refined = [self.criterion(logits, labels, mask) for logits in stages]
        if not refined:
            return base
        weights = range(1, len(refined) + 1)
        return base + sum(weight * loss for weight, loss in zip(weights, refined)) / sum(weights)


class Schedule:
    def __init__(self, optimizer, reduce_on_plateau):
        self.optimizer = optimizer
        self.reduce_on_plateau = reduce_on_plateau
        self.best = float("inf")
        self.bad_epochs = 0
        self.running = True

    def step(self, loss):
        improved = loss <= self.best if self.reduce_on_plateau else loss < self.best
        if improved:
            self.best, self.bad_epochs = loss, 0
        else:
            self.bad_epochs += 1
        if self.reduce_on_plateau and self.bad_epochs > 75:
            self.bad_epochs = 0
            self.reduce_learning_rate()
        if self.bad_epochs > 200:
            self.running = False
        return improved

    def reduce_learning_rate(self, factor=0.1, minimum=1e-8):
        for group in self.optimizer.param_groups:
            reduced = max(group["lr"] * factor, minimum)
            if reduced < group["lr"]:
                group["lr"] = reduced
            else:
                self.running = False


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            image, labels, mask = (tensor.cuda(non_blocking=True) for tensor in batch)
            with torch.amp.autocast("cuda"):
                loss = criterion(model(image), labels, mask)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item()
    return total / len(loader)


def validate(model, folder, image_type, names, output):
    (output / "maps").mkdir(exist_ok=True)
    rows = []
    for name in names:
        labels = read_labels(folder, name)
        truth = GroundTruth(labels, read_mask(folder, name)[..., 0], labels.shape[1])
        stages = predict(model, folder, image_type, name)
        for iteration, prediction in enumerate(stages):
            rows += [(iteration, name, measure, *counts) for measure, counts in basic_counts(truth, prediction).items()]
        imsave(output / "maps" / f"{name}.png", stages[-1], check_contrast=False)
    return pooled_scores(pd.DataFrame(rows, columns=["Iteration", "Image", "Measure", "Count", "Total"]), ["Iteration"])


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train one fold. The defaults are the final setting.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", choices=VALIDATION_FOLDS, default="RITE")
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--model", choices=SUBNETWORKS, default="HE-RRWNet")
    parser.add_argument("--images", choices=("original", "enhanced"), default="original")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--optimizer", choices=("Adam", "AdamW"), default="AdamW")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--vessel-weight", type=float, default=0.5)
    parser.add_argument("--reduce-on-plateau", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=100000)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    return parser.parse_args()


def main():
    settings = parse_arguments()
    random.seed(settings.seed + settings.fold)
    torch.manual_seed(settings.seed + settings.fold)
    torch.backends.cudnn.benchmark = True

    folder = settings.data / settings.dataset / "train"
    folds = VALIDATION_FOLDS[settings.dataset]
    training_names = [name for index, names in enumerate(folds) if index != settings.fold for name in names]
    training_set = VesselDataset(folder, settings.images, training_names, augmented=True)
    validation_set = VesselDataset(folder, settings.images, folds[settings.fold], augmented=False)
    training_loader = DataLoader(training_set, batch_size=1, shuffle=True, num_workers=4, pin_memory=True)
    validation_loader = DataLoader(validation_set, batch_size=1, num_workers=4, pin_memory=True)

    model = build_model(settings.model, settings.iterations).cuda()
    criterion = RecursiveLoss(ArteryVeinLoss(settings.vessel_weight))
    optimizer = getattr(torch.optim, settings.optimizer)(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    schedule = Schedule(optimizer, settings.reduce_on_plateau)

    output = settings.output / f"{settings.dataset}_{settings.images}_{settings.model}_seed{settings.seed}_fold{settings.fold}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "settings.json").write_text(json.dumps(vars(settings), indent=1, default=str))
    history = []
    while schedule.running and len(history) < settings.max_epochs:
        start = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        training_loss = run_epoch(model, training_loader, criterion, optimizer, scaler)
        validation_loss = run_epoch(model, validation_loader, criterion)
        if schedule.step(validation_loss):
            torch.save(model.state_dict(), output / "model.pth")
        history.append({"Epoch": len(history) + 1, "Training_Loss": training_loss, "Validation_Loss": validation_loss, "Learning_Rate": learning_rate})
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(f"epoch {len(history)} | train {training_loss:.5f} | val {validation_loss:.5f} | best {schedule.best:.5f} | {time.time() - start:.0f} s", flush=True)

    model.load_state_dict(torch.load(output / "model.pth"))
    scores = validate(model.eval(), folder, settings.images, folds[settings.fold], output)
    scores.to_csv(output / "validation_scores.csv")
    print(scores.round(2).to_string())


if __name__ == "__main__":
    main()
