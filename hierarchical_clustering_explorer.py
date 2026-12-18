"""Agglomerative hierarchical clustering from scratch.

Every point starts as its own cluster.  The two closest
clusters merge repeatedly until one cluster remains, building
a dendrogram that can be cut at any height to get flat labels.
"""

import math


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def linkage_distance(cluster_a, cluster_b, points, linkage):
    """Distance between two clusters under the chosen linkage rule."""
    distances = [euclidean(points[i], points[j])
                 for i in cluster_a for j in cluster_b]
    if linkage == "single":
        return min(distances)
    if linkage == "complete":
        return max(distances)
    if linkage == "average":
        return sum(distances) / len(distances)
    raise ValueError(f"unknown linkage: {linkage}")


class Node:
    """One dendrogram node: a leaf point or a merged pair."""

    def __init__(self, members, height=0.0, left=None, right=None):
        self.members = members
        self.height = height
        self.left = left
        self.right = right


def build_tree(points, linkage="average"):
    """Merge clusters bottom-up; return (root_node, merge_log)."""
    clusters = [Node([i]) for i in range(len(points))]
    merge_log = []
    while len(clusters) > 1:
        best_pair, best_dist = None, float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = linkage_distance(clusters[i].members, clusters[j].members,
                                     points, linkage)
                if d < best_dist:
                    best_pair, best_dist = (i, j), d
        i, j = best_pair
        merged = Node(clusters[i].members + clusters[j].members,
                      height=best_dist, left=clusters[i], right=clusters[j])
        merge_log.append((list(clusters[i].members), list(clusters[j].members),
                          best_dist))
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)]
        clusters.append(merged)
    return clusters[0], merge_log


def cut_tree(root, n_clusters):
    """Cut the dendrogram to obtain exactly n_clusters flat labels."""
    groups = [root]
    while len(groups) < n_clusters:
        # Split the group that merged at the greatest height.
        splittable = [g for g in groups if g.left is not None]
        if not splittable:
            break
        target = max(splittable, key=lambda g: g.height)
        groups.remove(target)
        groups.extend([target.left, target.right])
    labels = {}
    for label, group in enumerate(groups):
        for member in group.members:
            labels[member] = label
    return [labels[i] for i in sorted(labels)]


def render_dendrogram(node, names, prefix="", is_last=True):
    """Render the tree as indented text lines."""
    branch = "`-- " if is_last else "|-- "
    if node.left is None:
        return [prefix + branch + names[node.members[0]]]
    lines = [prefix + branch + f"merge @ {node.height:.2f} "
             f"({len(node.members)} points)"]
    child_prefix = prefix + ("    " if is_last else "|   ")
    lines += render_dendrogram(node.left, names, child_prefix, False)
    lines += render_dendrogram(node.right, names, child_prefix, True)
    return lines


def main():
    names = ["A", "B", "C", "D", "E", "F", "G", "H"]
    points = [(1, 1), (1.4, 1.2), (1.2, 1.8), (5, 5),
              (5.3, 4.7), (4.8, 5.4), (9, 1), (9.4, 1.3)]
    print("Hierarchical Clustering Explorer")
    print("=" * 40)
    for linkage in ("single", "complete", "average"):
        root, log = build_tree(points, linkage)
        labels = cut_tree(root, 3)
        groups = {}
        for name, label in zip(names, labels):
            groups.setdefault(label, []).append(name)
        print(f"{linkage:9s} linkage -> 3 clusters: "
              f"{[groups[k] for k in sorted(groups)]} "
              f"(final merge height {root.height:.2f})")
    root, _ = build_tree(points, "average")
    print("\nDendrogram (average linkage):")
    print("\n".join(render_dendrogram(root, names)))


if __name__ == "__main__":
    main()
