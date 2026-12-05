"""Certification helpers for randomized smoothing on hypergraphs.

Convention:
    - ``b1`` / ``b2`` are attack budgets: numbers of injected nodes / hyperedges.
    - ``pn`` / ``pe`` are smoothing parameters whose meaning is selected by
      ``p_mode``:
        * ``p_mode == "n"``: integer counts of nodes / hyperedges to keep.
        * ``p_mode == "p"``: float drop probabilities in ``(0, 1]``.
"""

import os
import math
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import time
from tqdm import tqdm, trange
from scipy.stats import norm, binomtest
from statsmodels.stats.proportion import proportion_confint
from scipy.stats import ncx2
from utils import *


def compute_certify_probs(count1, count2, n_smoothing, conf_alpha, nclass):
    """Pre-compute pA/pB confidence intervals for all test nodes.

    proportion_confint is expensive; it does not depend on the certified radius
    (b1, b2), so we compute it once and reuse it across the whole 2-D grid.
    """
    alpha = 2 * conf_alpha / nclass
    pA_list = []
    pB_list = []
    for c1, c2 in zip(count1, count2):
        pABar = proportion_confint(c1, n_smoothing, alpha=alpha, method="beta")[0]
        pBBar = proportion_confint(c2, n_smoothing, alpha=alpha, method="beta")[1]
        pA_list.append(pABar)
        pB_list.append(pBBar)
    return np.asarray(pA_list, dtype=np.float64), np.asarray(pB_list, dtype=np.float64)


def certify(b1, b2, top2, count1, count2, nclass, n_node, n_he, args):
    """Certify one (b1, b2) attack-budget pair under the chosen smoothing mode.

    Args:
        b1: node injection budget to certify against.
        b2: hyperedge injection budget to certify against.
        top2: np array of shape [num_nodes, 2], top-2 predicted classes per node.
        count1: top-1 vote counts per node.
        count2: top-2 vote counts per node.
        nclass: number of classes.
        n_node: number of nodes in the clean hypergraph.
        n_he: number of hyperedges in the clean hypergraph.
        args: must contain ``p_mode`` (``"n"`` or ``"p"``), ``n_smoothing``,
            ``conf_alpha``, and the smoothing parameters ``pn`` / ``pe``.
            See the module docstring for the meaning of ``pn`` / ``pe``.

    Returns:
        cAHat_list: predicted class if certified, -1 otherwise (length num_nodes).
        certified_list: bool list indicating certification status.
    """
    pA_arr, pB_arr = compute_certify_probs(count1, count2, args.n_smoothing, args.conf_alpha, nclass)
    p_mode = getattr(args, "p_mode", "n")
    # pn/pe are mode-specific smoothing parameters (counts for n, probabilities for p)
    pn = getattr(args, "pn")
    pe = getattr(args, "pe")
    if p_mode == "n":
        return certify_fast(b1, b2, top2, count1, count2, pA_arr, pB_arr,
                            nclass, n_node, n_he,
                            args.n_smoothing, args.conf_alpha, pn, pe)
    if p_mode == "p":
        return certify_fast_probability(b1, b2, top2, count1, count2, pA_arr, pB_arr,
                                        nclass, n_node, n_he,
                                        args.n_smoothing, args.conf_alpha, pn, pe)
    raise ValueError(f"Unknown p_mode: {p_mode!r}, expected 'n' or 'p'.")


def certify_fast(b1, b2, top2, count1, count2, pA_arr, pB_arr,
                 nclass, n_node, n_he, n_smoothing, conf_alpha, pn, pe):
    """Vectorized certification for p_mode == 'n' (keep-count smoothing).

    Args:
        b1, b2: node / hyperedge injection budgets to certify against.
        top2, count1, count2: smoothing vote statistics.
        pA_arr, pB_arr: pre-computed confidence bounds.
        nclass, n_node, n_he: graph statistics.
        n_smoothing, conf_alpha: smoothing sample count and significance level.
        pn, pe: integer counts of nodes / hyperedges kept by the smoothing
            distribution (only meaningful for ``p_mode == "n"``).

    Returns:
        cAHat_list, certified_list.
    """
    cAHat_list = []
    certified_list = []

    n = n_node  # number of nodes in the clean hypergraph
    m = n_he    # number of hyperedges in the clean hypergraph

    # In n-mode pn/pe are keep counts; give them descriptive local names.
    keep_nodes = pn
    keep_edges = pe

    # math.comb requires 0 <= k <= n
    assert 0 <= keep_edges < m, f"keep_edges should be in [0, {m}), got {keep_edges}"
    assert 0 <= keep_nodes <= n, f"keep_nodes should be in [0, {n}], got {keep_nodes}"
    assert keep_nodes <= n + b1, f"keep_nodes ({keep_nodes}) should be <= n + b1 ({n + b1}) for math.comb"
    assert b2 <= m, f"b2 ({b2}) should be <= m ({m})"
    assert keep_edges <= m - b2, f"keep_edges ({keep_edges}) should be <= m - b2 ({m - b2}) for math.comb"

    # Pre-compute combinatorial quantities shared across all nodes for this (b1, b2).
    C_n_keep_nodes = math.comb(n, keep_nodes)
    C_n_b1_keep_nodes = math.comb(n + b1, keep_nodes)
    C_m_keep_edges = math.comb(m, keep_edges)
    C_m_b2_keep_edges = math.comb(m - b2, keep_edges)
    Rn = C_n_keep_nodes / C_n_b1_keep_nodes
    Rm = C_m_b2_keep_edges / C_m_keep_edges
    p_tilde = Rn * Rm

    # 为 binomtest 批量构造计数对（避免在循环内重复加和）
    total_counts = np.asarray(count1, dtype=np.int64) + np.asarray(count2, dtype=np.int64)

    for i in range(len(count1)):
        yAHat = top2[i, 0]
        pABar = pA_arr[i]
        pBBar = pB_arr[i]

        certified = (Rn * (max(pABar + Rm - 1, 0) - min(pBBar, Rm)) + p_tilde > 1) or (pABar > 1.5 - p_tilde)

        #print(f'count1[{i}]: {count1[i]}, count2[{i}]: {count2[i]}')
        s = binomtest(count1[i], total_counts[i], p=0.5)
        if s.pvalue < conf_alpha:
            cAHat_list.append(yAHat)
            certified_list.append(certified)
        else:
            cAHat_list.append(-1)
            certified_list.append(False)
            continue
    return cAHat_list, certified_list


def certify_fast_probability(b1, b2, top2, count1, count2, pA_arr, pB_arr,
                             nclass, n_node, n_he, n_smoothing, conf_alpha, pn, pe):
    """Vectorized certification for p_mode == 'p' (probability-based smoothing).

    Args:
        b1, b2: node / hyperedge injection budgets to certify against.
        top2, count1, count2: smoothing vote statistics.
        pA_arr, pB_arr: pre-computed confidence bounds.
        nclass, n_node, n_he: graph statistics.
        n_smoothing, conf_alpha: smoothing sample count and significance level.
        pn, pe: float drop probabilities in (0, 1] for independent node /
            hyperedge deletion (only meaningful for ``p_mode == "p"``).

    Certification condition:
        pABar - pBBar > 1/s + 1 - 2*a
    where the hyperedge budget is split into
        b_e1 = (b2 + 1) // 2  (budget for modifying existing hyperedges)
        b_e2 = b2 // 2        (budget for adding new hyperedges)
    and
        s = pn ** b1 * pe ** b_e2
        a = pe ** b_e1
    """
    cAHat_list = []
    certified_list = []

    # pn/pe must be probabilities; b1/b2 are non-negative attack budgets.
    assert 0 < pn <= 1, f"pn should be in (0, 1], got {pn}"
    assert 0 < pe <= 1, f"pe should be in (0, 1], got {pe}"
    assert b1 >= 0, f"b1 should be non-negative, got {b1}"
    assert b2 >= 0, f"b2 should be non-negative, got {b2}"

    # Split the hyperedge attack budget between modification and addition.
    b_e = b2
    b_n = b1
    b_e1 = (b_e + 1) // 2
    b_e2 = b_e // 2

    s = (pn ** b_n) * (pe ** b_e2)
    a = pe ** b_e1

    # 为 binomtest 批量构造计数对
    total_counts = np.asarray(count1, dtype=np.int64) + np.asarray(count2, dtype=np.int64)

    for i in range(len(count1)):
        yAHat = top2[i, 0]
        pABar = pA_arr[i]
        pBBar = pB_arr[i]

        certified = (pABar - pBBar) > (1.0 / s + 1.0 - 2.0 * a)

        s_binom = binomtest(count1[i], total_counts[i], p=0.5)
        if s_binom.pvalue < conf_alpha:
            cAHat_list.append(yAHat)
            certified_list.append(certified)
        else:
            cAHat_list.append(-1)
            certified_list.append(False)
            continue
    return cAHat_list, certified_list


def get_pA_pB(top2, count1, count2, sample_config, nclass, args, total_votes=None):
    pA_list = []
    pB_list = []
    yA_list = []
    for i in range(len(count1)):
        yAHat = top2[i, 0]

        pABar = proportion_confint(count1[i], args.n_smoothing, alpha=2 * args.conf_alpha / nclass, method="beta")[0]
        pBBar = proportion_confint(count2[i], args.n_smoothing, alpha=2 * args.conf_alpha / nclass, method="beta")[1]

        yA_list.append(yAHat)
        pA_list.append(pABar)
        pB_list.append(pBBar)
    return yA_list, pA_list, pB_list
