"""Clonal clustering, lineage tree reconstruction, parsimony, SHM motifs, and BASELINe selection.

Provides:
- Single-linkage TCRdist clonal neighborhood clustering.
- Neighbor-Joining (Saitou-Nei) and germline-rooted Minimum Spanning Arborescence
  (Chu-Liu / Edmonds directed branching) tree builders.
- Fitch maximum-parsimony ancestral nucleotide state reconstruction with exact
  replacement (R) vs silent (S) mutation annotation along branches.
- Somatic hypermutation (SHM) WRCY/RGYW hot-spot vs SYC/GRS cold-spot enrichment.
- BASELINe-inspired Bayesian log-odds selection pressure posterior ``Sigma``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betaln, logsumexp

from .alignment import pairwise_tcrdist_matrix
from .constants import (
    CODON_TABLE,
    SHM_COLDSPOT_GRS,
    SHM_COLDSPOT_SYC,
    SHM_HOTSPOT_RGYW,
    SHM_HOTSPOT_WRCY,
)
from .sequences import hamming_distance
from .types import LineageNode, LineageTree, TCRRecord, validate_nt_sequence


def cluster_clonotypes(records: list[TCRRecord], radius: float = 24.0) -> list[list[TCRRecord]]:
    """Cluster TCR-beta records into connected components under TCRdist <= ``radius``."""
    if not records:
        return []
    dist = pairwise_tcrdist_matrix(records)
    n = len(records)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] <= radius:
                _union(i, j)

    groups: dict[int, list[TCRRecord]] = {}
    for idx, rec in enumerate(records):
        groups.setdefault(_find(idx), []).append(rec)
    clusters = list(groups.values())
    clusters.sort(key=lambda g: sum(r.count for r in g), reverse=True)
    return clusters


def neighbor_joining_tree(
    labels: list[str],
    dist_matrix: np.ndarray,
) -> tuple[dict[str, list[tuple[str, float]]], str]:
    """Construct a Saitou-Nei Neighbor-Joining tree from a symmetric distance matrix.

    Returns ``(adjacency_list, root_id)`` where ``adjacency_list[u]`` lists
    ``(v, branch_length)`` undirected edges.
    """
    n = len(labels)
    if n < 2:
        raise ValueError("Neighbor-Joining requires at least 2 taxa")
    if dist_matrix.shape != (n, n):
        raise ValueError(f"Distance matrix shape {dist_matrix.shape} does not match {n} labels")

    active = list(labels)
    d = np.array(dist_matrix, dtype=np.float64, copy=True)
    adj: dict[str, list[tuple[str, float]]] = {lbl: [] for lbl in labels}
    internal_idx = 0

    while len(active) > 2:
        k = len(active)
        row_sums = d.sum(axis=1)
        q = np.full((k, k), np.inf, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                val = (k - 2) * d[i, j] - row_sums[i] - row_sums[j]
                q[i, j] = val
                q[j, i] = val
        flat = int(np.argmin(q))
        a, b = divmod(flat, k)
        if a > b:
            a, b = b, a

        delta = (row_sums[a] - row_sums[b]) / max(2.0 * (k - 2), 1.0)
        len_a = max(0.0, 0.5 * d[a, b] + delta)
        len_b = max(0.0, 0.5 * d[a, b] - delta)

        internal_idx += 1
        u = f"INT_{internal_idx}"
        adj[u] = [(active[a], float(len_a)), (active[b], float(len_b))]
        adj[active[a]].append((u, float(len_a)))
        adj[active[b]].append((u, float(len_b)))

        new_d = np.zeros((k - 1, k - 1), dtype=np.float64)
        keep = [idx for idx in range(k) if idx not in (a, b)]
        for r_i, old_i in enumerate(keep):
            for r_j, old_j in enumerate(keep):
                new_d[r_i, r_j] = d[old_i, old_j]
        for r_i, old_i in enumerate(keep):
            dist_u = max(0.0, 0.5 * (d[a, old_i] + d[b, old_i] - d[a, b]))
            new_d[r_i, -1] = dist_u
            new_d[-1, r_i] = dist_u

        active = [active[idx] for idx in keep] + [u]
        d = new_d

    # Connect final pair
    final_len = max(0.0, float(d[0, 1]))
    u, v = active[0], active[1]
    adj[u].append((v, final_len))
    adj[v].append((u, final_len))
    return adj, active[0]


def edmonds_arborescence(
    nodes: list[str],
    edges: dict[tuple[str, str], float],
    root: str,
) -> dict[str, str]:
    """Find Minimum Spanning Arborescence rooted at ``root`` via Chu-Liu/Edmonds algorithm.

    Parameters
    ----------
    nodes : list[str]
        All vertex identifiers.
    edges : dict[tuple[str, str], float]
        Directed weighted edges ``(parent, child) -> non-negative cost``.
    root : str
        Designated root vertex (e.g., germline sequence).

    Returns
    -------
    dict[str, str]
        Mapping ``child -> chosen_parent`` spanning all reachable nodes.
    """
    if root not in nodes:
        raise ValueError(f"Root '{root}' not present in nodes")

    # Select minimum incoming edge for every node != root
    min_in: dict[str, tuple[str, float]] = {}
    for (u, v), w in edges.items():
        if v == root or u == v:
            continue
        if v not in min_in or w < min_in[v][1]:
            min_in[v] = (u, w)

    # Detect directed cycle among chosen incoming edges
    visited: dict[str, int] = {}
    cycle: list[str] = []
    for node in nodes:
        if node == root or node not in min_in or visited.get(node, 0) == 2:
            continue
        path: list[str] = []
        path_pos: dict[str, int] = {}
        cur = node
        while cur != root and cur in min_in and visited.get(cur, 0) != 2:
            if cur in path_pos:
                cycle = path[path_pos[cur]:]
                break
            path_pos[cur] = len(path)
            path.append(cur)
            visited[cur] = 1
            cur = min_in[cur][0]
        for p in path:
            visited[p] = 2
        if cycle:
            break

    if not cycle:
        return {v: u for v, (u, _) in min_in.items()}

    # Contract detected cycle into a supernode and recurse
    cycle_set = set(cycle)
    super_node = f"__cycle_{'_'.join(sorted(cycle)[:3])}_{len(cycle)}"
    new_nodes = [n for n in nodes if n not in cycle_set] + [super_node]
    new_edges: dict[tuple[str, str], float] = {}
    origin: dict[tuple[str, str], tuple[str, str]] = {}

    for (u, v), w in edges.items():
        if u in cycle_set and v in cycle_set:
            continue
        if u not in cycle_set and v in cycle_set:
            adj_w = w - min_in[v][1]
            key = (u, super_node)
            if key not in new_edges or adj_w < new_edges[key]:
                new_edges[key] = adj_w
                origin[key] = (u, v)
        elif u in cycle_set and v not in cycle_set:
            key = (super_node, v)
            if key not in new_edges or w < new_edges[key]:
                new_edges[key] = w
                origin[key] = (u, v)
        else:
            key = (u, v)
            if key not in new_edges or w < new_edges[key]:
                new_edges[key] = w
                origin[key] = (u, v)

    sub_parent = edmonds_arborescence(new_nodes, new_edges, root)
    result: dict[str, str] = {}
    entered_cycle_node: str | None = None

    for v, u in sub_parent.items():
        orig_u, orig_v = origin[(u, v)]
        if v == super_node:
            entered_cycle_node = orig_v
        result[orig_v] = orig_u

    for c_node in cycle:
        if c_node != entered_cycle_node:
            result[c_node] = min_in[c_node][0]

    return result


def fitch_parsimony_reconstruct(
    nodes: dict[str, LineageNode],
    root_id: str,
) -> int:
    """Annotate inferred internal node sequences using Fitch maximum parsimony.

    Returns total minimum nucleotide mutation cost across all tree edges.
    """
    seq_len = len(nodes[root_id].sequence)
    total_cost = 0
    post_order: list[str] = []

    stack: list[tuple[str, bool]] = [(root_id, False)]
    while stack:
        nid, seen = stack.pop()
        if seen:
            post_order.append(nid)
        else:
            stack.append((nid, True))
            for ch in nodes[nid].children:
                stack.append((ch, False))

    inferred_chars: dict[str, list[str]] = {nid: list(nodes[nid].sequence) for nid in nodes}
    for pos in range(seq_len):
        sets: dict[str, set[str]] = {}
        for nid in post_order:
            node = nodes[nid]
            if not node.children:
                sets[nid] = {node.sequence[pos]}
            else:
                child_sets = [sets[ch] for ch in node.children]
                inter = set.intersection(*child_sets)
                if inter:
                    sets[nid] = inter
                else:
                    sets[nid] = set.union(*child_sets)
                    total_cost += len(child_sets) - 1

        # Top-down assignment preferring parent state or germline state
        pre_stack = [root_id]
        chosen: dict[str, str] = {}
        chosen[root_id] = nodes[root_id].sequence[pos]
        while pre_stack:
            nid = pre_stack.pop()
            p_base = chosen[nid]
            for ch in nodes[nid].children:
                if not nodes[ch].children:
                    chosen[ch] = nodes[ch].sequence[pos]
                else:
                    cand = sets[ch]
                    chosen[ch] = p_base if p_base in cand else sorted(cand)[0]
                    inferred_chars[ch][pos] = chosen[ch]
                pre_stack.append(ch)

    for nid, node in nodes.items():
        if node.is_inferred:
            node.sequence = "".join(inferred_chars[nid])
    return total_cost


def count_replacement_and_silent(parent_nt: str, child_nt: str) -> tuple[int, int]:
    """Count replacement (nonsynonymous) and silent (synonymous) codon substitutions."""
    n = min(len(parent_nt), len(child_nt))
    n = n - (n % 3)
    rep = 0
    sil = 0
    for i in range(0, n, 3):
        c1 = parent_nt[i: i + 3]
        c2 = child_nt[i: i + 3]
        if c1 == c2:
            continue
        diffs = sum(1 for a, b in zip(c1, c2) if a != b)
        aa1 = CODON_TABLE.get(c1, "*")
        aa2 = CODON_TABLE.get(c2, "*")
        if aa1 == aa2:
            sil += diffs
        else:
            rep += 1
            sil += max(0, diffs - 1)
    return rep, sil


def expected_replacement_fraction(germline_nt: str) -> float:
    """Compute baseline expected replacement fraction under uniform single-nt mutations."""
    seq = validate_nt_sequence(germline_nt)
    n = len(seq) - (len(seq) % 3)
    rep_opp = 0
    total_opp = 0
    for i in range(0, n, 3):
        codon = seq[i: i + 3]
        aa = CODON_TABLE.get(codon, "*")
        if aa == "*":
            continue
        for pos in range(3):
            for base in "ACGT":
                if base == codon[pos]:
                    continue
                mut = codon[:pos] + base + codon[pos + 1:]
                mut_aa = CODON_TABLE.get(mut, "*")
                if mut_aa == "*":
                    continue
                total_opp += 1
                if mut_aa != aa:
                    rep_opp += 1
    if total_opp == 0:
        return 0.72
    return float(rep_opp / total_opp)


def shm_hotspot_enrichment(germline_nt: str, mutated_seqs: list[str]) -> float:
    """Compute ratio of mutation frequency in WRCY/RGYW hot-spots vs SYC/GRS cold-spots."""
    gl = validate_nt_sequence(germline_nt)
    n = len(gl)
    hot_sites: set[int] = set()
    cold_sites: set[int] = set()
    for i in range(n - 3):
        mer4 = gl[i: i + 4]
        if mer4 in SHM_HOTSPOT_WRCY:
            hot_sites.add(i + 2)  # targeted C
        if mer4 in SHM_HOTSPOT_RGYW:
            hot_sites.add(i + 1)  # targeted G
    for i in range(n - 2):
        mer3 = gl[i: i + 3]
        if mer3 in SHM_COLDSPOT_SYC:
            cold_sites.add(i + 2)
        if mer3 in SHM_COLDSPOT_GRS:
            cold_sites.add(i)
    cold_sites -= hot_sites
    other_sites = set(range(n)) - hot_sites - cold_sites

    hot_mut = 0
    cold_mut = 0
    for seq in mutated_seqs:
        m = min(n, len(seq))
        for pos in range(m):
            if seq[pos] != gl[pos]:
                if pos in hot_sites:
                    hot_mut += 1
                elif pos in cold_sites:
                    cold_mut += 1

    # Add Laplace pseudocounts for numerical stability on short templates
    denom_hot = max(len(hot_sites) * len(mutated_seqs), 1)
    denom_cold = max((len(cold_sites) if cold_sites else len(other_sites)) * len(mutated_seqs), 1)
    rate_hot = (hot_mut + 0.5) / (denom_hot + 1.0)
    rate_cold = (cold_mut + 0.5) / (denom_cold + 1.0)
    return float(rate_hot / max(rate_cold, 1e-12))


def baseline_selection_posterior(
    obs_r: int,
    obs_s: int,
    expected_r_frac: float,
    *,
    n_grid: int = 401,
) -> tuple[float, float, float, str]:
    """Compute BASELINe-inspired Bayesian selection pressure ``Sigma`` posterior.

    Uses a Beta prior ``Beta(1, 1)`` over the observed replacement fraction ``p``
    and maps ``Sigma = ln((p / (1 - p)) / (p_0 / (1 - p_0)))`` via exact log-odds
    transformation.

    Returns ``(sigma_map, ci_95_low, ci_95_high, selection_call)``.
    """
    p0 = float(np.clip(expected_r_frac, 0.05, 0.95))
    odds0 = p0 / (1.0 - p0)
    a = 1.0 + max(0, obs_r)
    b = 1.0 + max(0, obs_s)

    p_grid = np.linspace(1e-4, 1.0 - 1e-4, n_grid)
    log_pdf = (a - 1.0) * np.log(p_grid) + (b - 1.0) * np.log(1.0 - p_grid) - float(betaln(a, b))
    # Jacobian |dp/dSigma| = p * (1 - p)
    log_post_sigma = log_pdf + np.log(p_grid * (1.0 - p_grid))
    log_post_sigma -= float(logsumexp(log_post_sigma))
    weights = np.exp(log_post_sigma)

    sigma_grid = np.log((p_grid / (1.0 - p_grid)) / odds0)
    map_idx = int(np.argmax(weights))
    sigma_map = float(sigma_grid[map_idx])

    cdf = np.cumsum(weights)
    low_idx = int(np.searchsorted(cdf, 0.025))
    high_idx = int(np.searchsorted(cdf, 0.975))
    ci_low = float(sigma_grid[min(low_idx, n_grid - 1)])
    ci_high = float(sigma_grid[min(high_idx, n_grid - 1)])

    if ci_low > 0.0:
        call = "positive_selection"
    elif ci_high < 0.0:
        call = "purifying_selection"
    else:
        call = "neutral"
    return sigma_map, ci_low, ci_high, call


def build_clonal_lineage_tree(
    germline_nt: str,
    member_seqs: dict[str, tuple[str, int]],
) -> LineageTree:
    """Reconstruct a rooted clonal lineage tree with parsimony, SHM, and selection stats.

    Parameters
    ----------
    germline_nt : str
        Putative unmutated germline nucleotide sequence.
    member_seqs : dict[str, tuple[str, int]]
        Mapping ``clone_id -> (nt_sequence, read_count)``. All sequences should
        share length with ``germline_nt`` (truncated/padded only if needed).
    """
    gl = validate_nt_sequence(germline_nt, name="germline_nt")
    norm_members: dict[str, tuple[str, int]] = {}
    for cid, (seq, cnt) in member_seqs.items():
        clean = validate_nt_sequence(seq, name=cid)
        if len(clean) == len(gl):
            norm_members[cid] = (clean, cnt)

    if not norm_members:
        raise ValueError("No clonal sequences match the germline length for lineage reconstruction")

    root_id = "GERMLINE"
    all_seqs: dict[str, str] = {root_id: gl}
    all_counts: dict[str, int] = {root_id: 0}
    for cid, (seq, cnt) in norm_members.items():
        all_seqs[cid] = seq
        all_counts[cid] = cnt

    node_ids = list(all_seqs.keys())
    # Build directed edge graph preferring closer/higher-abundance ancestors from germline outward
    edges: dict[tuple[str, str], float] = {}
    for u in node_ids:
        du_root = hamming_distance(gl, all_seqs[u])
        for v in node_ids:
            if u == v or v == root_id:
                continue
            dv_root = hamming_distance(gl, all_seqs[v])
            d_uv = hamming_distance(all_seqs[u], all_seqs[v])
            # Encourage germline-to-derived directionality with tiny tie-break on root depth
            dir_penalty = 0.0 if du_root <= dv_root else 0.5
            edges[(u, v)] = float(d_uv) + dir_penalty

    parent_map = edmonds_arborescence(node_ids, edges, root_id)
    nodes: dict[str, LineageNode] = {
        nid: LineageNode(
            node_id=nid,
            sequence=all_seqs[nid],
            parent_id=parent_map.get(nid),
            count=all_counts[nid],
            is_germline=(nid == root_id),
            is_inferred=False,
        )
        for nid in node_ids
    }
    total_len = 0.0
    total_r = 0
    total_s = 0
    for child_id, parent_id in parent_map.items():
        nodes[parent_id].children.append(child_id)
        d = hamming_distance(nodes[parent_id].sequence, nodes[child_id].sequence)
        nodes[child_id].branch_length = float(d)
        r_cnt, s_cnt = count_replacement_and_silent(nodes[parent_id].sequence, nodes[child_id].sequence)
        nodes[child_id].n_replacement = r_cnt
        nodes[child_id].n_silent = s_cnt
        total_r += r_cnt
        total_s += s_cnt
        total_len += float(d)

    parsimony = fitch_parsimony_reconstruct(nodes, root_id)
    shm_ratio = shm_hotspot_enrichment(gl, [s for s, _ in norm_members.values()])
    p0 = expected_replacement_fraction(gl)
    sigma_map, ci_lo, ci_hi, call = baseline_selection_posterior(total_r, total_s, p0)

    return LineageTree(
        root_id=root_id,
        nodes=nodes,
        total_branch_length=total_len,
        parsimony_cost=parsimony,
        shm_hotspot_ratio=shm_ratio,
        baseline_sigma_map=sigma_map,
        baseline_ci_low=ci_lo,
        baseline_ci_high=ci_hi,
        selection_call=call,
    )
