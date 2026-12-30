import numpy as np


def entropy(positives, total):

    p = np.asarray(positives) / total
    q = 1 - p

    with np.errstate(divide="ignore", invalid="ignore"):

        a = np.where(p > 0, p * np.log2(p), 0)
        b = np.where(q > 0, q * np.log2(q), 0)

    return -(a + b)


def information_gain(parent_entropy, sizes, positives):

    weighted = sizes * entropy(positives, sizes)

    return parent_entropy - weighted.sum(axis=0) / sizes.sum(axis=0)


def split_score(values, labels, is_category):

    n = len(labels)

    parent = entropy(labels.sum(), n)

    if is_category:

        _, groups, sizes = np.unique(
            values,
            return_inverse=True,
            return_counts=True
        )

        positives = np.bincount(
            groups,
            weights=labels
        )

        return float(
            information_gain(parent, sizes, positives)
        ), None

    order = np.argsort(values, kind="stable")

    sorted_values = values[order]

    cuts = np.flatnonzero(
        sorted_values[:-1] != sorted_values[1:]
    ) + 1

    if len(cuts) == 0:
        return 0.0, None

    left = np.cumsum(labels[order])[cuts - 1]

    sizes = np.array([
        cuts,
        n - cuts
    ])

    positives = np.array([
        left,
        labels.sum() - left
    ])

    gains = information_gain(
        parent,
        sizes,
        positives
    )

    i = int(np.argmax(gains))

    cut = cuts[i]

    threshold = (
        sorted_values[cut - 1] + sorted_values[cut]
    ) / 2

    return float(gains[i]), float(threshold)