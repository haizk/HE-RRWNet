import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.io import imread
from skimage.measure import label
from skimage.morphology import skeletonize
from skimage.transform import resize


def read_prediction(path, shape):
    prediction = imread(path)[..., :3]
    if prediction.shape[:2] == shape:
        return prediction
    channels = [resize(channel / 255, shape, order=2) for channel in np.moveaxis(prediction, -1, 0)]
    return np.stack([np.rint(255 * np.clip(channel, 0, 1)).astype(np.uint8) for channel in channels], axis=-1)


class Centerline:
    def __init__(self, vessel):
        self.points = np.argwhere(skeletonize(vessel))
        index = np.full(np.add(vessel.shape, 2), -1)
        index[tuple(self.points.T + 1)] = np.arange(len(self.points))
        edges = []
        for step in ((0, 1), (1, -1), (1, 0), (1, 1)):
            neighbors = index[tuple((self.points + 1 + step).T)]
            joined = neighbors >= 0
            edges.append((np.flatnonzero(joined), neighbors[joined], np.full(joined.sum(), np.hypot(*step))))
        starts, ends, lengths = map(np.concatenate, zip(*edges))
        self.graph = coo_matrix((lengths, (starts, ends)), shape=(len(self.points),) * 2).tocsr()

    def path_lengths(self, starts, ends):
        sources, rows = np.unique(starts, return_inverse=True)
        return dijkstra(self.graph, directed=False, indices=sources)[rows, ends]


def draw_paths(vessel, seed, count):
    centerline = Centerline(vessel)
    segments = connected_components(centerline.graph, directed=False)[1]
    order, sizes = np.argsort(segments, kind="stable"), np.bincount(segments)
    first = np.cumsum(sizes) - sizes
    random = np.random.default_rng(seed)
    starts = random.integers(len(segments), size=count)
    ends = order[first[segments[starts]] + random.integers(sizes[segments[starts]])]
    return centerline.points[starts], centerline.points[ends], centerline.path_lengths(starts, ends)


def score_paths(predicted, paths):
    starts, ends, lengths = paths
    regions = label(predicted)
    connected = (regions[tuple(starts.T)] > 0) & (regions[tuple(starts.T)] == regions[tuple(ends.T)])
    if not connected.any():
        return 0, len(connected)
    centerline = Centerline(predicted)
    nearest = [cKDTree(centerline.points).query(points[connected])[1] for points in (starts, ends)]
    predicted_lengths, lengths = centerline.path_lengths(*nearest), lengths[connected]
    correct = (predicted_lengths == 0) | ((0.9 * predicted_lengths <= lengths) & (lengths <= 1.1 * predicted_lengths))
    return correct.sum(), (~connected).sum()


class GroundTruth:
    def __init__(self, labels, inside, width, paths=0, seed=0):
        self.artery, self.vein = labels[..., 0], labels[..., 1]
        self.vessel = labels.any(axis=-1)
        self.inside = inside
        self.known = inside & ((self.artery != self.vein) | ~self.vessel)
        self.shape = self.vessel.shape
        self.classified = np.flatnonzero(self.artery != self.vein)
        self.is_artery = self.artery.flat[self.classified]
        self.classified_inside = inside.flat[self.classified]

        scale = width / self.shape[1]
        crossing = self.artery & self.vein
        nearest = distance_transform_edt(~skeletonize(self.vessel), return_distances=False, return_indices=True)
        widths = 2 * scale * distance_transform_edt(self.vessel)[tuple(nearest)].flat[self.classified]
        distances = np.full(len(self.classified), np.inf)
        if crossing.any():
            distances = scale * distance_transform_edt(~crossing).flat[self.classified]
        self.groups = {
            "Accuracy, thin": widths <= 3,
            "Accuracy, medium": (widths > 3) & (widths <= 6),
            "Accuracy, thick": widths > 6,
            "Accuracy, near a crossing": distances <= 10,
            "Accuracy, farther away": distances > 10,
        }
        self.paths = [draw_paths(vessel & inside, [seed, channel], paths) for channel, vessel in enumerate((self.artery, self.vein)) if paths]


def artery_vein_ratios(is_artery, called_artery):
    artery_correct, vein_wrong = called_artery[is_artery].sum(), called_artery[~is_artery].sum()
    arteries, veins = is_artery.sum(), (~is_artery).sum()
    return {
        "Accuracy": (artery_correct + veins - vein_wrong, arteries + veins),
        "Sensitivity": (artery_correct, arteries),
        "Specificity": (veins - vein_wrong, veins),
        "F1": (2 * artery_correct, artery_correct + vein_wrong + arteries),
    }


def classify(truth, prediction):
    artery, vein = prediction[..., 0], prediction[..., 1]
    called_artery = np.where((artery == 0) & (vein == 0), 0.5, artery >= vein)
    segmented = prediction[..., 2] > 127
    return called_artery, segmented, called_artery.flat[truth.classified], segmented.flat[truth.classified]


def basic_counts(truth, prediction):
    _, segmented, called, detected = classify(truth, prediction)
    segmented_inside, vessel_inside = segmented & truth.inside, truth.vessel & truth.inside
    return {
        **artery_vein_ratios(truth.is_artery[detected], called[detected]),
        "Dice, vessels": (2 * (segmented_inside & truth.vessel).sum(), segmented_inside.sum() + vessel_inside.sum()),
        "Vessel accuracy": ((segmented == truth.vessel)[truth.inside].sum(), truth.inside.sum()),
    }


def all_counts(truth, prediction, reference=None):
    called_artery, segmented, called, detected = classify(truth, prediction)

    def accuracy(chosen, called=called):
        return artery_vein_ratios(truth.is_artery[chosen], called[chosen])["Accuracy"]

    shared = {}
    if reference is not None:
        *_, reference_called, reference_detected = classify(truth, reference)
        both = detected & reference_detected
        shared = {"Accuracy, shared pixels": accuracy(both), "Accuracy of RRWNet, shared pixels": accuracy(both, reference_called)}
    found = segmented & truth.known
    paths = np.sum([score_paths(truth.inside & (prediction[..., channel] > 127), truth.paths[channel]) for channel in (0, 1)], axis=0)
    drawn = sum(len(lengths) for *_, lengths in truth.paths)
    return {
        **basic_counts(truth, prediction),
        **shared,
        "Accuracy, all vessel pixels": accuracy(truth.classified_inside),
        **{name: accuracy(detected & members) for name, members in truth.groups.items()},
        "Dice, arteries": (2 * called_artery[found & truth.artery].sum(), called_artery[found].sum() + (truth.known & truth.artery).sum()),
        "Dice, veins": (2 * (1 - called_artery[found & truth.vein]).sum(), (1 - called_artery[found]).sum() + (truth.known & truth.vein).sum()),
        "Detected vessel pixels": (detected[truth.classified_inside].sum(), truth.classified_inside.sum()),
        "Correct paths": (paths[0], drawn),
        "Interrupted paths": (paths[1], drawn),
    }


def pooled_scores(counts, by):
    pooled = counts.groupby([*by, "Measure"], sort=False)[["Count", "Total"]].sum()
    return (100 * pooled.Count / pooled.Total).unstack("Measure")[counts.Measure.unique()]
