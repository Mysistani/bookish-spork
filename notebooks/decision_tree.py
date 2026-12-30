import numpy as np

from config import categorical
from information_gain import split_score


def build_tree(frame, labels, depth=0):

    n = len(labels)

    positive = int(labels.sum())

    node = {
        "prediction": int(positive > n / 2),
        "n": n,
        "positive": positive
    }

    if positive in (0, n) or depth >= 5 or n < 20:
        return node

    best_gain = 0.0
    best = None

    for name in frame:

        values = frame[name].to_numpy()

        if values.min() == values.max():
            continue

        gain, cut = split_score(
            values,
            labels,
            name in categorical
        )

        if gain > best_gain:

            best_gain = gain
            best = (name, cut)

    if best is None:
        return node

    name, cut = best

    values = frame[name].to_numpy()

    groups = values if cut is None else values > cut

    node.update(
        feature=name,
        cut=cut,
        children={}
    )

    for key in np.unique(groups):

        mask = groups == key

        node["children"][key] = build_tree(
            frame.loc[mask],
            labels[mask],
            depth + 1
        )

    return node


def predict_one(node, row):

    while "children" in node:

        value = row[node["feature"]]

        key = (
            value
            if node["cut"] is None
            else value > node["cut"]
        )

        if key not in node["children"]:
            break

        node = node["children"][key]

    return node["prediction"]