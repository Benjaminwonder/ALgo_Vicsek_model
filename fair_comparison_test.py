import random

import Standard_Vicsek as sv
import math
from collections import deque


# Calculating the average neighbors per agent. 
def mean_degree(lists):
    """Average neighbors per agent. This is what we match across rules."""
    if not lists:
        return 0.0
    return sum(len(neigh) for neigh in lists) / len(lists)

# Checking neighborhoods 
def is_one_piece(lists):
    """True if every agent can be reached from agent 0 through the lists.

    The lists are directed. We treat an edge as usable both ways, because
    cohesion is about the group, not about who averages whom.
    """
    n = len(lists)
    if n == 0:
        return True

    adj = [set() for _ in range(n)]
    for i, neigh in enumerate(lists):
        for j in neigh:
            adj[i].add(j)
            adj[j].add(i)

    seen = {0}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                queue.append(j)
    return len(seen) == n




# Finding a radius R that gives about k neighbors per agent.
def match_radius(positions, k, r_min=0.1, r_max=20.0, steps=40):
    
    best_R = r_min
    best_gap = float("inf")
    for s in range(steps):
        R = r_min + (r_max - r_min) * s / (steps - 1)
        gap = abs(mean_degree(sv.metric_neighbors(positions, R)) - k)
        if gap < best_gap:
            best_gap = gap
            best_R = R
    return best_R


# ACtual experiment runner. Start with one set of agents, then run both rules from that start.
def run_pair(n, k, steps, seed=0, box=10.0, speed=0.03, noise=0.1, dt=1.0):

    """Same start, both rules. One row per step: degree, alignment, cohesion."""
    
    random.seed(seed)
    positions, headings = sv.make_agents(n, box, seed)
    R = match_radius(positions, k)

    metric_pos = [p[:] for p in positions]
    metric_head = headings[:]
    knn_pos = [p[:] for p in positions]
    knn_head = headings[:]

    rows = []
    for t in range(steps):
        m_lists = sv.metric_neighbors(metric_pos, R)
        k_lists = sv.knn_neighbors(knn_pos, k)
        rows.append({
            "t": t,
            "R": R,
            "metric_degree": mean_degree(m_lists),
            "knn_degree": mean_degree(k_lists),
            "metric_aligned": sv.order_parameter(metric_head),
            "knn_aligned": sv.order_parameter(knn_head),
            "metric_together": is_one_piece(m_lists),
            "knn_together": is_one_piece(k_lists),
        })
        sv.vicsek_step(metric_pos, metric_head, m_lists, speed, noise, dt)
        sv.vicsek_step(knn_pos, knn_head, k_lists, speed, noise, dt)
    return rows


if __name__ == "__main__":
    rows = run_pair(n=30, k=6, steps=5, seed=1)
    print("matched R", round(rows[0]["R"], 3))
    for row in rows:
        print(
            row["t"],
            "deg", round(row["metric_degree"], 2), row["knn_degree"],
            "align", round(row["metric_aligned"], 3), round(row["knn_aligned"], 3),
            "together", row["metric_together"], row["knn_together"],
        )





# The model already knows how to build lists and take one Vicsek step.
# This file only asks the comparison question.
#
# So, we begin with one shared set of agents. The metric rule needs a radius R.
# The k-NN rule needs a count k. If we pick those independently, one rule
# can have many more neighbors than the other, and the comparison is unfair.
# So the first job is: given k, find an R whose typical metric list is about
# that long.
#
# mean_degree is that length. match_radius tries a spread of radii and keeps
# the one whose mean degree is closest to k.
#
# Then we copy the start. Each rule has to begin from the same positions and
# headings. Open space does not wrap; that is already in the model.
#
# At every step we build both lists, then record two things.
# Alignment is the order parameter: 1 means the headings agree, 0 means
# they cancel. Cohesion is whether the neighbor graph is still one piece.
# is_one_piece walks the lists from one agent. If anyone is left out, the
# group split.
#
# Only after those numbers are stored do we move the agents. New headings
# are computed from the lists we just measured, not from lists built later.