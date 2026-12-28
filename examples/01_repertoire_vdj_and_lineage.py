"""Example 1: V(D)J recombination P_gen DP, diversity spectrum, lineage tree, and clonal expansion."""

from __future__ import annotations

from thymora.alignment import assign_vj_germline, pairwise_tcrdist_matrix
from thymora.calibration import generate_affinity_maturation_lineage, generate_pre_post_repertoires
from thymora.lineage import build_clonal_lineage_tree, cluster_clonotypes
from thymora.recombination import (
    VDJModel,
    compute_diversity_metrics,
    jaccard_overlap,
    morisita_horn_overlap,
    vj_usage_matrix,
)
from thymora.statistics import differential_clonal_abundance
from thymora.viz import render_heatmap, render_lineage_tree


def main() -> None:
    model = VDJModel()
    pre_rep, post_rep = generate_pre_post_repertoires(n_clonotypes=35, seed=7)
    div_pre = compute_diversity_metrics(pre_rep)
    div_post = compute_diversity_metrics(post_rep)

    print("=== Thymora Example 1: V(D)J Recombination & Clonal Lineage ===")
    print(f"Pre  diversity: H={div_pre.shannon_entropy_bits:.3f} bits, "
          f"clonality={div_pre.clonality:.3f}, Chao1={div_pre.chao1_richness:.1f}")
    print(f"Post diversity: H={div_post.shannon_entropy_bits:.3f} bits, "
          f"clonality={div_post.clonality:.3f}, Chao1={div_post.chao1_richness:.1f}")
    print("Post Hill spectrum:", ", ".join(f"{k}={v:.2f}" for k, v in div_post.hill_numbers.items()))
    print(f"Repertoire overlap: Morisita-Horn={morisita_horn_overlap(pre_rep, post_rep):.3f}, "
          f"Jaccard={jaccard_overlap(pre_rep, post_rep):.3f}")

    top = post_rep[0]
    p_nt = model.pgen_nucleotide_exact(top.cdr3_nt, v_gene=top.v_gene, j_gene=top.j_gene)
    v_call, j_call, v_trim, j_trim, aln_sc = assign_vj_germline(top.cdr3_nt)
    print(f"\nTop clone: {top.clonotype_id} {top.cdr3_aa} (n={top.count})")
    print(f"  Exact P_gen(nt) = {p_nt:.3e} | assigned {v_call}/{j_call} "
          f"(trim V={v_trim}, J={j_trim}, score={aln_sc:.1f})")

    dist_mat = pairwise_tcrdist_matrix(post_rep[:12])
    clusters = cluster_clonotypes(post_rep, radius=30.0)
    print(f"  Mean pairwise TCRdist (top 12): {dist_mat[dist_mat > 0].mean():.2f} | "
          f"Clusters (r<=30): {len(clusters)}")

    diff = differential_clonal_abundance(pre_rep, post_rep, fdr_alpha=0.05, min_log2_fc=1.0)
    expanded = [d for d in diff if d.expanded]
    print(f"  Expanded clonotypes (BH FDR<=0.05, log2FC>=1.0): {len(expanded)}")
    for row in expanded[:5]:
        print(f"    {row.clonotype_id:<18s} pre={row.count_pre:>4d} post={row.count_post:>4d} "
              f"log2FC={row.log2_fc:+.2f} q={row.q_value_bh:.2e}")

    v_lbls, j_lbls, vj = vj_usage_matrix(post_rep)
    print("")
    print(render_heatmap(
        vj[:8, :8],
        [v.replace("TRBV", "V").replace("*01", "") for v in v_lbls[:8]],
        [j.replace("TRBJ", "J").replace("*01", "") for j in j_lbls[:8]],
        title="Post-Therapy V-J Gene Usage Heatmap (top 8x8)",
    ))

    gl, members = generate_affinity_maturation_lineage(seed=7)
    tree = build_clonal_lineage_tree(gl, members)
    print("")
    print(render_lineage_tree(tree))


if __name__ == "__main__":
    main()
