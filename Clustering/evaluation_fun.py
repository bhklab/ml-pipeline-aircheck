import os
import numpy as np
from collections import defaultdict
import json
from stats import HyperGeomHits, HyperGeomClusters
from scipy.optimize import milp, LinearConstraint, Bounds

def get_labels(molecules, gold_dict):
    return [1 if m in gold_dict else 0 for m in molecules]

def topk_hits_and_clusters(molecules, gold_dict, prob_dist_cluster, prob_dist_hits):
    """
    molecules: list of molecules IDs
    gold_dict: dictinary containing the molecule IDs as keys and their scaffolds as values
    prob_dist_cluster: probability distribution describing the likelihood to hit K clusters
    prob_dist_hits: probability distribution describing the likelihood to hit K clusters

    return
    K_hits: number of hits
    p_hits: probability of finding k_hits or more by random selection
    K_clusters: number of unique clusters
    p_clusters: probability of finding k_clusters or more by random selection
    """
    hits = [mol for mol in molecules if mol in gold_dict]
    K_hits = len(hits)
    if K_hits == 0:
        return 0, 1, 0, 1
    p_hits = prob_dist_hits.distribution(len(molecules))[K_hits:].sum()
    K_clusters = find_min_cover([gold_dict[h] for h in hits])
    p_clusters = prob_dist_cluster.distribution(len(molecules))[K_clusters:].sum()

    return K_hits, p_hits.item(), K_clusters, p_clusters.item()

def find_min_cover(clusters):
    forced = {t for c in clusters if len(c) == 1 for t in c}
    left = [c for c in clusters if not (set(c) & forced)]
    if len(left) <= 1:
        return len(forced)+len(left)

    left_colors = sorted(set().union(*left))
    A = np.array([[c in b for c in colors] for b in left_colors], dtype=float)
    res = milp(c=np.ones(len(colors)),
               constraints=LinearConstraint(A, lb=1),
               integrality=np.ones(len(colors)),
               bounds=Bounds(0, 1))
    return len(forced) + round(res.fun)

def setup_hypergeom(gold_dict, library_size, prob_table=None):
    n = defaultdict(int)
    T = []
    N = library_size
    for v in gold_dict.values():
        if len(v) == 1:
            n[v[0]] += 1
        else:
            T.append(set(v))
    n = dict(n)
    return HyperGeomHits(len(gold_dict), N), HyperGeomClusters(n, T, N, path=prob_table)