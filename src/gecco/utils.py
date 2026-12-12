from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd

from .tree import ModuleNode


def module_table(root: ModuleNode) -> pd.DataFrame:
    """One row per node; direct markers and complete subtree markers stay distinct."""
    rows = []
    for node, depth, path in _iter_nodes_with_depth_and_path(root):
        rows.append({
            "node_id": node.node_id,
            "parent_id": path[-2] if depth else None,
            "depth": depth,
            "direct_genes": sorted(node.genes),
            "total_genes": sorted(node.total_genes()),
            "n_direct": len(node.genes),
            "n_total": len(node.total_genes()),
            "path": "->".join(path),
        })
    return pd.DataFrame(rows)


def select_module_genes(
    root: ModuleNode, node_ids: list[str] | None = None, *, gene_source: str = "total"
) -> list[str]:
    """Select modules' genes in tree order, retaining each gene only once."""
    if gene_source not in {"direct", "total"}:
        raise ValueError("gene_source must be 'direct' or 'total'")
    nodes = list(_iter_nodes_with_depth_and_path(root))
    selected = set(node_ids) if node_ids is not None else {node.node_id for node, _, _ in nodes}
    unknown = selected - {node.node_id for node, _, _ in nodes}
    if unknown:
        raise ValueError(f"Unknown module IDs: {sorted(unknown)}")
    genes = []
    for node, _, path in nodes:
        include = node.node_id in selected if gene_source == "direct" else bool(selected.intersection(path))
        if include:
            genes.extend(sorted(node.genes))
    return list(dict.fromkeys(genes))


def add_depth_labels_to_obs(adata, result, *, include_true=False):
    """
    Write hierarchical labels from result.cell_assignments to adata.obs.
    Writes depth1/depth2/... by default; optionally true_depth1/true_depth2/....
    """
    ca = result.cell_assignments.reindex(adata.obs_names)

    def _depth_key(col):
        m = re.match(r"^depth(\d+)$", col)
        return int(m.group(1)) if m else 10**9

    depth_cols = sorted([c for c in ca.columns if re.match(r"^depth\d+$", c)], key=_depth_key)
    if not depth_cols:
        raise ValueError("result.cell_assignments has no depth columns")

    old_depth_cols = [c for c in adata.obs if re.match(r"^depth\d+$", str(c))]
    adata.obs.drop(columns=old_depth_cols, inplace=True)
    adata.obs[depth_cols] = ca[depth_cols].astype("object")

    if include_true:
        true_cols = sorted([c for c in ca.columns if re.match(r"^true_depth\d+$", c)], key=lambda x:
int(x[10:]))
        if true_cols:
            adata.obs[true_cols] = ca[true_cols].astype("object")
            



def _iter_nodes_with_depth_and_path(root: ModuleNode):
    stack: list[tuple[ModuleNode, int, list[str]]] = [(root, 0, [root.node_id])]
    while stack:
        node, depth, path = stack.pop()
        yield node, depth, path
        for child in reversed(node.children):
            stack.append((child, depth + 1, path + [child.node_id]))


def add_tree_labels_to_var(
    adata,
    tree_root: ModuleNode,
    *,
    gene_source: str = "direct",
    include_root: bool = True,
) -> None:
    """
    Label each gene with its tree levels and write them to adata.var.
    Labels follow plot_node_genes (gene_source / include_root have the same meaning).

    Output columns:
    - depth{d}: node ID at level d (columns created dynamically, not fixed to depth1-depth3)
    - tree_path: path of nodes containing the gene (multiple paths joined by ';')
    - tree_depth: deepest level at which the gene appears (0 if absent)
    """
    if gene_source not in {"direct", "total"}:
        raise ValueError("gene_source must be 'direct' or 'total'")

    # Remove existing depth columns so stale columns do not persist.
    old_depth_cols = [c for c in adata.var.columns if re.match(r"^depth\d+$", str(c))]
    if old_depth_cols:
        adata.var.drop(columns=old_depth_cols, inplace=True)

    gene_depth_nodes: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    gene_paths: dict[str, set[str]] = defaultdict(set)
    depth_levels: set[int] = set()

    for node, depth, path in _iter_nodes_with_depth_and_path(tree_root):
        if not include_root and node.node_id == "root":
            continue

        genes = node.total_genes() if gene_source == "total" else node.genes
        if not genes:
            continue

        depth_levels.add(depth)
        path_str = "->".join(path)
        for g in genes:
            gene_depth_nodes[g][depth].add(node.node_id)
            gene_paths[g].add(path_str)

    genes = adata.var_names.astype(str)
    sorted_depths = sorted(depth_levels)

    for d in sorted_depths:
        col = f"depth{d}"
        adata.var[col] = pd.Series(
            [
                "|".join(sorted(gene_depth_nodes.get(g, {}).get(d, set())))
                if gene_depth_nodes.get(g, {}).get(d)
                else "NA"
                for g in genes
            ],
            index=adata.var_names,
            dtype="object",
        )

    adata.var["tree_path"] = pd.Series(
        [
            ";".join(sorted(gene_paths.get(g, set()))) if gene_paths.get(g) else "NA"
            for g in genes
        ],
        index=adata.var_names,
        dtype="object",
    )

    adata.var["tree_depth"] = pd.Series(
        [
            max(gene_depth_nodes.get(g, {}).keys()) if gene_depth_nodes.get(g) else 0
            for g in genes
        ],
        index=adata.var_names,
        dtype="int64",
    )
