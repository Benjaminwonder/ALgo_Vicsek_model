"""
Baseline Vicsek model.

Consistent with:
  Vicsek et al., Phys. Rev. Lett. 75, 1226 (1995)
  Ballerini et al., PNAS 105, 1232 (2008)
"""
import math
import random
import time


# Defining the Euclidian distance between two points
def distance(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.hypot(dx, dy)


# Metric rule
def metric_neighbors(positions, R):
    """Brute-force metric lists. Matches Metric-Neighbors in the checkpoint."""
    n = len(positions)
    lists = []
    for i in range(n):
        neigh = []
        for j in range(n):
            if j == i:
                continue
            if distance(positions[i], positions[j]) <= R:
                neigh.append(j)
        lists.append(neigh)
    return lists


# K Nearest Neighbor rule
def knn_neighbors(positions, k):
    """Brute-force k-NN with a full sort. Matches KNN-Neighbors in the checkpoint.

    If two agents are equally far, either may be kept. Sorting is stable
    on the (distance, index) pair, so equal distances keep the lower index.
    That is one valid choice, not a second rule.
    """
    n = len(positions)
    if not (1 <= k < n):
        raise ValueError("need 1 <= k < N")
    lists = []
    for i in range(n):
        pairs = []
        for j in range(n):
            if j == i:
                continue
            pairs.append((distance(positions[i], positions[j]), j))
        pairs.sort()
        lists.append([j for _, j in pairs[:k]])
    return lists


# Calculating the average heading of an agent or a point
def average_heading(headings, neigh):

    """Vector average. When we have empty list is undefined, the caller keeps the old heading.
    A zero direction-vector sum also returns None, so the caller keeps the heading """

    sx = 0.0
    sy = 0.0
    for j in neigh:
        sx += math.cos(headings[j])
        sy += math.sin(headings[j])
    if sx * sx + sy * sy < 1e-12:
        return None          # caller keeps the old heading
    return math.atan2(sy, sx)

# Updating the model with position changes, lists, speed, noise.
def vicsek_step(positions, headings, lists, speed, noise, dt):
    """One synchronous step. New headings are all computed before any move."""
    n = len(positions)
    new_headings = [0.0] * n
    for i in range(n):
        if not lists[i]:
            new_headings[i] = headings[i]
        else:
            avg = average_heading(headings, lists[i])
            if avg is None:
                new_headings[i] = headings[i]   # zero vector sum
            else:
                xi = random.uniform(-noise / 2.0, noise / 2.0)
                new_headings[i] = avg + xi
    for i in range(n):
        headings[i] = new_headings[i]
        positions[i][0] += speed * dt * math.cos(headings[i])
        positions[i][1] += speed * dt * math.sin(headings[i])


# Building the order alignment to check how well every agent points the same way
def order_parameter(headings):
    """Alignment. 1 means every agent points the same way. 0 means no net direction."""
    sx = 0.0
    sy = 0.0
    for theta in headings:
        sx += math.cos(theta)
        sy += math.sin(theta)
    n = len(headings)
    return math.hypot(sx, sy) / n


# Building actual agents
def make_agents(n, box, seed):
    rng = random.Random(seed)
    positions = [[rng.uniform(0, box), rng.uniform(0, box)] for _ in range(n)]
    headings = [rng.uniform(-math.pi, math.pi) for _ in range(n)]
    return positions, headings


# Defining a step (What does one step mean?)
def one_step(n, rule, R, k, seed=0, box=10.0, speed=0.03, noise=0.1, dt=1.0):
    positions, headings = make_agents(n, box, seed)
    if rule == "metric":
        lists = metric_neighbors(positions, R)
    elif rule == "knn":
        lists = knn_neighbors(positions, k)
    else:
        raise ValueError("rule must be 'metric' or 'knn'")
    vicsek_step(positions, headings, lists, speed, noise, dt)
    return lists, order_parameter(headings)




if __name__ == "__main__":
    # Four-agent check
    # A(0,0), B(1,0), C(3,0), D(6,0). R = 2, k = 2.
    pos = [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [6.0, 0.0]]
    metric = metric_neighbors(pos, 2.0)
    knn = knn_neighbors(pos, 2)
    print("metric", metric)
    print("knn   ", knn)
    print("expected metric: [[1], [0, 2], [1], []]")
    print("expected knn:    [[1, 2], [0, 2], [1, 0], [2, 1]]")
