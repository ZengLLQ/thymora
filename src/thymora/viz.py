"""Pure 7-bit ASCII terminal visualizers for Thymora.

Every rendered character strictly obeys ``ord(c) < 128`` so output displays
cleanly across Windows ``cp1252``, headless Linux, and CI logs with zero
``UnicodeEncodeError`` risk.
"""

from __future__ import annotations

import numpy as np

from .constants import AMINO_ACIDS
from .types import LineageTree, TrajectoryResult, VaccineCassette

_HEAT_RAMP = " .:-=+*#@"


def assert_ascii_only(text: str) -> str:
    """Validate that a rendered string contains exclusively 7-bit ASCII characters."""
    for ch in text:
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII character U+{ord(ch):04X} detected in terminal visualization")
    return text


def render_horizontal_bars(
    items: list[tuple[str, float]],
    *,
    title: str = "",
    width: int = 34,
    value_fmt: str = "{:.3f}",
) -> str:
    """Render a clean ASCII horizontal bar chart."""
    lines: list[str] = []
    if title:
        lines.append(title)
        lines.append("-" * max(len(title), 40))
    if not items:
        return assert_ascii_only("\n".join(lines + ["(no data)"]))
    max_val = max(max(abs(v) for _, v in items), 1e-12)
    label_w = max(len(lbl) for lbl, _ in items)
    for lbl, val in items:
        n_fill = int(round((abs(val) / max_val) * width))
        n_fill = max(0, min(width, n_fill))
        bar = "#" * n_fill + "." * (width - n_fill)
        lines.append(f"{lbl:<{label_w}} |{bar}| {value_fmt.format(val)}")
    return assert_ascii_only("\n".join(lines))


def render_motif_logo(
    allele: str,
    pwm: np.ndarray,
    info_bits: list[float],
    *,
    height: int = 6,
) -> str:
    """Render a pure ASCII information-content sequence logo for a 9-mer HLA motif."""
    max_bits = float(np.log2(20))
    n_pos = pwm.shape[0]
    lines = [f"HLA Motif Logo: {allele} (max {max_bits:.2f} bits)"]
    lines.append("bits")
    for row in range(height, 0, -1):
        thresh = (row / float(height)) * max_bits
        row_chars: list[str] = []
        for p in range(n_pos):
            ic = info_bits[p]
            if ic >= thresh:
                top_aa = AMINO_ACIDS[int(np.argmax(pwm[p]))]
                row_chars.append(f" {top_aa} ")
            elif ic >= thresh - (0.5 * max_bits / height):
                row_chars.append(" : ")
            else:
                row_chars.append("   ")
        lines.append(f"{thresh:4.1f}|" + "".join(row_chars))
    lines.append("    +" + "---" * n_pos)
    lines.append("pos  " + "".join(f"P{p + 1:<2d}" for p in range(n_pos)))
    top_str = "".join(f" {AMINO_ACIDS[int(np.argmax(pwm[p]))]} " for p in range(n_pos))
    lines.append("top  " + top_str)
    return assert_ascii_only("\n".join(lines))


def render_heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    *,
    title: str = "",
    invert: bool = False,
) -> str:
    """Render a 2D numeric matrix as an ASCII density heatmap.

    When ``invert=True``, more negative values (e.g., favorable contact energies
    in kcal/mol) map to denser characters ``#`` and ``@``.
    """
    lines: list[str] = []
    if title:
        lines.append(title)
    if matrix.size == 0:
        return assert_ascii_only("\n".join(lines + ["(empty matrix)"]))
    data = -matrix if invert else matrix
    lo = float(np.min(data))
    hi = float(np.max(data))
    span = max(hi - lo, 1e-12)
    rw = max(len(r) for r in row_labels)
    header = " " * (rw + 2) + " ".join(f"{c[:3]:>3s}" for c in col_labels)
    lines.append(header)
    lines.append(" " * (rw + 1) + "+" + "-" * (4 * len(col_labels)))
    for i, rlbl in enumerate(row_labels):
        cells: list[str] = []
        for j in range(matrix.shape[1]):
            norm = (float(data[i, j]) - lo) / span
            idx = int(round(norm * (len(_HEAT_RAMP) - 1)))
            idx = max(0, min(len(_HEAT_RAMP) - 1, idx))
            cells.append(f" {_HEAT_RAMP[idx]} ")
        lines.append(f"{rlbl:<{rw}} |" + " ".join(cells))
    legend = "scale: [low] " + " ".join(_HEAT_RAMP) + " [high]"
    if invert:
        legend += " (more negative = denser)"
    lines.append(legend)
    return assert_ascii_only("\n".join(lines))


def render_lineage_tree(tree: LineageTree) -> str:
    """Render a rooted clonal lineage tree with R/S mutation counts in pure ASCII."""
    lines = [
        f"Clonal Lineage Tree (parsimony={tree.parsimony_cost}, "
        f"SHM={tree.shm_hotspot_ratio:.2f}x, Sigma={tree.baseline_sigma_map:+.2f} "
        f"[{tree.selection_call}])"
    ]

    def _walk(nid: str, prefix: str, is_last: bool) -> None:
        node = tree.nodes[nid]
        branch = "`-- " if is_last else "|-- "
        if node.is_germline:
            lines.append(f"{nid} (germline)")
        else:
            lines.append(
                f"{prefix}{branch}{nid} (d={int(node.branch_length)}, "
                f"R={node.n_replacement}, S={node.n_silent}, n={node.count})"
            )
        child_prefix = prefix + ("    " if is_last else "|   ") if not node.is_germline else ""
        children = node.children
        for idx, ch in enumerate(children):
            _walk(ch, child_prefix, idx == len(children) - 1)

    _walk(tree.root_id, "", True)
    return assert_ascii_only("\n".join(lines))


def render_trajectory_plot(
    result: TrajectoryResult,
    *,
    width: int = 58,
    height: int = 12,
    title: str = "Tumor-Immune Dynamics (log10 cell count)",
) -> str:
    """Render multi-series ASCII plot of ``T_sens`` (*), ``T_escape`` (x), and ``CTL`` (+)."""
    times = result.times
    s = result.states
    t_sens = np.log10(np.maximum(s[:, 0], 1.0))
    t_esc = np.log10(np.maximum(s[:, 2], 1.0))
    ctl = np.log10(np.maximum(s[:, 3], 1.0))
    y_min = float(min(t_sens.min(), t_esc.min(), ctl.min(), 1.0))
    y_max = float(max(t_sens.max(), t_esc.max(), ctl.max(), 2.0))
    span = max(y_max - y_min, 1e-6)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    x_indices = np.linspace(0, times.size - 1, width).astype(int)
    series_specs = ((t_esc, "x"), (ctl, "+"), (t_sens, "*"))
    for arr, glyph in series_specs:
        for col, ti in enumerate(x_indices):
            frac = (float(arr[ti]) - y_min) / span
            row = height - 1 - int(round(frac * (height - 1)))
            row = max(0, min(height - 1, row))
            grid[row][col] = glyph

    lines = [f"{title} [{result.solver} | regime={result.stability_regime}]"]
    for r in range(height):
        y_val = y_max - (r / float(max(height - 1, 1))) * span
        lines.append(f"{y_val:4.1f}|" + "".join(grid[r]))
    lines.append("    +" + "-" * width)
    t0, t1 = float(times[0]), float(times[-1])
    lines.append(f"     {t0:0.0f}d" + " " * max(1, width - 10) + f"{t1:0.0f}d")
    lines.append("     legend: (*) T_sens   (x) T_escape(B2M-loss)   (+) CTL")
    return assert_ascii_only("\n".join(lines))


def render_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    *,
    width: int = 34,
    height: int = 12,
    title: str = "ROC Curve",
) -> str:
    """Render an ASCII Receiver Operating Characteristic curve with diagonal reference."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for col in range(width):
        row = height - 1 - int(round((col / float(max(width - 1, 1))) * (height - 1)))
        grid[row][col] = "."
    for f, t in zip(fpr, tpr):
        col = int(round(float(np.clip(f, 0.0, 1.0)) * (width - 1)))
        row = height - 1 - int(round(float(np.clip(t, 0.0, 1.0)) * (height - 1)))
        grid[row][col] = "*"
    lines = [f"{title} (AUC = {auc:.3f})"]
    for r in range(height):
        yv = 1.0 - r / float(max(height - 1, 1))
        lines.append(f"{yv:3.1f}|" + "".join(grid[r]))
    lines.append("   +" + "-" * width)
    lines.append("   0.0" + " " * max(1, width - 8) + "1.0 FPR")
    return assert_ascii_only("\n".join(lines))


def render_vaccine_cassette_map(cassette: VaccineCassette) -> str:
    """Render tandem-minigene architecture and per-junction off-target binder risk."""
    lines = [
        f"mRNA Vaccine Cassette ({len(cassette.epitope_order)} minigenes, "
        f"{len(cassette.protein_sequence)} aa, {len(cassette.mrna_sequence)} nt)"
    ]
    lines.append(
        f"GC={cassette.gc_content * 100:.1f}%  CAI={cassette.cai_score:.3f}  "
        f"HLA_entropy={cassette.hla_coverage_entropy:.3f}  "
        f"JunctionRisk={cassette.total_junction_risk:.2f} "
        f"(vs {cassette.unoptimized_junction_risk:.2f}, -{cassette.junction_reduction_pct:.1f}%)"
    )
    risk_by_pair: dict[tuple[str, str], float] = {}
    for jr in cassette.junctional_risks:
        key = (jr.left_epitope_id, jr.right_epitope_id)
        risk_by_pair[key] = risk_by_pair.get(key, 0.0) + jr.risk_score

    parts: list[str] = []
    for i, eid in enumerate(cassette.epitope_order):
        short = eid.replace("MUT_", "")[:11]
        parts.append(f"[{short}]")
        if i < len(cassette.linkers):
            lk = cassette.linkers[i] or "FUSE"
            r_val = risk_by_pair.get((eid, cassette.epitope_order[i + 1]), 0.0)
            mark = "!" if r_val >= 1.0 else ("~" if r_val > 0.0 else "=")
            parts.append(f"{mark}{lk}{mark}")
    line = ""
    for token in parts:
        if len(line) + len(token) > 78:
            lines.append("  " + line)
            line = token
        else:
            line += token
    if line:
        lines.append("  " + line)
    lines.append("  key: =linker= safe | ~linker~ weak risk | !linker! strong risk")
    return assert_ascii_only("\n".join(lines))
