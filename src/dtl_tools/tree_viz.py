"""Gambar tree CART dengan parameter top-N (Bonus DTL).

``export_graph(model, top_n=15, path=...)`` menggambar N node pertama:
- ``strategy="bfs"``  : N node pertama penelusuran BFS dari akar
  (top-7 = akar sampai kedalaman 2, top-31 = sampai kedalaman 4).
- ``strategy="gain"`` : best-first dari akar, selalu membuka node dengan
  penurunan Gini tertimbang terbesar, jadi yang tampil adalah percabangan
  paling informatif dan gambar tetap tersambung.
Anak yang tidak terpilih digambar sebagai kotak "..." beserta jumlah sampelnya.

Isi kotak: kondisi split (numerik ``<=``, kategorikal ``in {...}``, atau
``= null``), n, proporsi kelas, kelas mayoritas. Label garis "ya"/"tidak",
ditambah "+ null" di cabang yang dilalui nilai null. Digambar manual dengan
kotak dan garis matplotlib (tanpa graphviz). Warna kotak = kelas mayoritas,
makin pekat makin murni.
"""
import heapq
from collections import deque
from itertools import count
from pathlib import Path

import numpy as np

from .node import get_root, gini_from_proba, is_leaf

DEFAULT_CLASS_COLORS = ["#4C78A8", "#E45756", "#54A24B", "#F58518", "#B279A2",
                        "#72B7B2", "#9D755D", "#BAB0AC"]


def split_gain(node):
    """Penurunan Gini tertimbang di node (dalam satuan sampel)."""
    if is_leaf(node):
        return 0.0
    return (node.n_samples * gini_from_proba(node.proba)
            - node.left.n_samples * gini_from_proba(node.left.proba)
            - node.right.n_samples * gini_from_proba(node.right.proba))


def select_nodes(root, top_n=15, strategy="bfs"):
    """Return set id(node) yang digambar penuh."""
    top_n = max(1, int(top_n))
    chosen = set()
    if strategy == "bfs":
        queue = deque([root])
        while queue and len(chosen) < top_n:
            node = queue.popleft()
            chosen.add(id(node))
            if not is_leaf(node):
                queue.extend((node.left, node.right))
    elif strategy == "gain":
        tie = count()
        heap = [(-split_gain(root), next(tie), root)]
        while heap and len(chosen) < top_n:
            _, _, node = heapq.heappop(heap)
            chosen.add(id(node))
            if not is_leaf(node):
                for child in (node.left, node.right):
                    heapq.heappush(heap, (-split_gain(child), next(tie), child))
    else:
        raise ValueError("strategy harus 'bfs' atau 'gain'")
    return chosen


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)


def split_text(node, feature_names=None, max_categories=3):
    fname = feature_names[node.feature_idx] if feature_names is not None else f"x[{node.feature_idx}]"
    if node.split_kind == "missing":
        return f"{fname} = null"
    if node.split_kind == "categorical":
        cats = sorted(map(_fmt, node.categories_left))
        shown = ", ".join(cats[:max_categories])
        if len(cats) > max_categories:
            shown += f", +{len(cats) - max_categories}"
        return f"{fname} in {{{shown}}}"
    return f"{fname} <= {_fmt(node.threshold)}"


def node_label(node, feature_names=None, class_names=None):
    proba = np.asarray(node.proba, dtype=float)
    k = int(proba.argmax())
    cname = class_names[k] if class_names is not None else str(k)
    lines = ["daun" if is_leaf(node) else split_text(node, feature_names),
             f"n = {node.n_samples}",
             "p = [" + ", ".join(f"{p:.2f}" for p in proba) + "]",
             f"kelas = {cname}"]
    return "\n".join(lines), k, float(proba[k])


def edge_label(parent, side, show_missing=True):
    label = "ya" if side == "L" else "tidak"
    if show_missing and parent.split_kind != "missing" and \
            bool(parent.missing_go_left) == (side == "L"):
        label += " + null"
    return label


def _blend(hex_color, strength):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1 - (1 - c) * strength)


def _layout(root, chosen):
    """Posisi x (dalam slot) dan y (kedalaman) tiap kotak.

    Daun dan kotak "..." ditaruh berurutan dari kiri, induk di tengah anaknya.
    Tepi kanan terakhir di setiap kedalaman dicatat supaya kotak di
    kedalaman yang sama tidak bertumpuk; kalau induk menabrak kotak di
    kirinya, seluruh subtree-nya digeser ke kanan.
    """
    items = []          # [kind, node, x, depth, parent_index, side]
    half = {"node": 0.5, "more": 0.3}   # setengah lebar kotak (slot)
    right_edge = {}                      # kedalaman -> tepi kanan terakhir
    next_x = [0.0]

    def place(idx, x):
        kind, d = items[idx][0], items[idx][3]
        x = max(x, right_edge.get(d, -np.inf) + half[kind])
        items[idx][2] = x
        right_edge[d] = x + half[kind]
        next_x[0] = max(next_x[0], right_edge[d])

    def visit(node, depth, parent, side):
        idx = len(items)
        kind = "node" if id(node) in chosen else "more"
        items.append([kind, node, None, depth, parent, side])
        if kind == "more" or is_leaf(node):
            place(idx, next_x[0] + half[kind])
            return idx
        li = visit(node.left, depth + 1, idx, "L")
        ri = visit(node.right, depth + 1, idx, "R")
        center = (items[li][2] + items[ri][2]) / 2
        shift = right_edge.get(depth, -np.inf) + half["node"] - center
        if shift > 0:                   # geser subtree (semua item setelah idx)
            for it in items[idx + 1:]:
                it[2] += shift
                right_edge[it[3]] = max(right_edge.get(it[3], -np.inf),
                                        it[2] + half[it[0]])
            center += shift
            next_x[0] += shift
        place(idx, center)
        return idx

    # kedalaman rekursi dibatasi top_n (node "..." tidak dibuka)
    visit(root, 0, None, None)
    return items


def export_graph(tree, top_n=15, path="output/figures/tree.png", feature_names=None,
                 class_names=None, strategy="bfs", title=None, show_missing=True,
                 class_colors=None, dpi=150, ax=None):
    """Gambar top-N node tree dan simpan ke ``path`` (PNG/PDF/SVG sesuai ekstensi).

    ``tree``: model ``DecisionTreeScratch`` yang sudah di-fit atau root-nya.
    ``class_colors``: list warna hex per kelas (urutan ``classes_``).
    Return figure matplotlib. ``path=None`` berarti tidak disimpan.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    root = get_root(tree)
    if class_names is None and hasattr(tree, "classes_"):
        class_names = [str(c) for c in tree.classes_]
    colors = list(class_colors or DEFAULT_CLASS_COLORS)

    chosen = select_nodes(root, top_n, strategy)
    items = _layout(root, chosen)
    x_min = min(it[2] for it in items)
    x_max = max(it[2] for it in items)
    depth = max(it[3] for it in items) + 1
    # lebar kotak menyesuaikan teks terpanjang (nama fitur panjang)
    longest = max(len(line) for it in items if it[0] == "node"
                  for line in node_label(it[1], feature_names, class_names)[0].split("\n"))
    box_w, box_h = max(2.3, 0.075 * longest + 0.2), 1.25
    x_gap, y_gap = box_w + 0.2, 1.9
    width_units = (x_max - x_min) * x_gap + 2 * box_w

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, width_units * 0.62), max(3.5, depth * 1.5)))
    else:
        fig = ax.figure

    for kind, node, x, d, parent, side in items:
        cx, cy = x * x_gap, -d * y_gap
        if parent is not None:
            pnode, px, py = items[parent][1], items[parent][2] * x_gap, -items[parent][3] * y_gap
            ax.plot([px, cx], [py - box_h / 2, cy + box_h / 2], color="#888888", lw=1, zorder=1)
            ax.text((px + cx) / 2, (py - box_h / 2 + cy + box_h / 2) / 2,
                    edge_label(pnode, side, show_missing), ha="center", va="center",
                    fontsize=7, color="#444444",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=3)
        if kind == "more":
            w, h = box_w * 0.55, box_h * 0.55
            ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2 + box_h / 4), w, h,
                                        boxstyle="round,pad=0.05", fc="#F2F2F2",
                                        ec="#AAAAAA", ls="--", zorder=2))
            ax.text(cx, cy + box_h / 4, f"...\nn = {node.n_samples}", ha="center",
                    va="center", fontsize=7, color="#666666", zorder=4)
            continue
        text, k, pk = node_label(node, feature_names, class_names)
        n_cls = len(node.proba)
        strength = 0.15 + 0.6 * (pk - 1 / n_cls) / (1 - 1 / n_cls) if n_cls > 1 else 0.5
        ax.add_patch(FancyBboxPatch((cx - box_w / 2, cy - box_h / 2), box_w, box_h,
                                    boxstyle="round,pad=0.05",
                                    fc=_blend(colors[k % len(colors)], strength),
                                    ec="#333333", lw=1.2 if is_leaf(node) else 0.8, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=7, zorder=4)

    ax.set_xlim(x_min * x_gap - box_w, x_max * x_gap + box_w)
    ax.set_ylim(-(depth - 1) * y_gap - box_h, box_h)
    ax.axis("off")
    shown = sum(1 for it in items if it[0] == "node")
    ax.set_title(title or f"CART, top-{top_n} node ({strategy}), {shown} node tampil",
                 fontsize=10)
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig


def export_dot(tree, top_n=15, feature_names=None, class_names=None, strategy="bfs"):
    """Teks DOT top-N (bisa dirender graphviz bila terpasang)."""
    root = get_root(tree)
    if class_names is None and hasattr(tree, "classes_"):
        class_names = [str(c) for c in tree.classes_]
    chosen = select_nodes(root, top_n, strategy)
    lines = ["digraph Tree {", 'node [shape=box, style="rounded", fontname="helvetica"];']
    ids = count()

    def esc(s):
        return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    def visit(node):
        i = next(ids)
        if id(node) not in chosen:
            lines.append(f'{i} [label="...\\nn = {node.n_samples}", style="dashed"];')
            return i
        text, _, _ = node_label(node, feature_names, class_names)
        lines.append(f'{i} [label="{esc(text)}"];')
        if not is_leaf(node):
            for child, side in ((node.left, "L"), (node.right, "R")):
                j = visit(child)
                lines.append(f'{i} -> {j} [label="{edge_label(node, side)}"];')
        return i

    visit(root)
    lines.append("}")
    return "\n".join(lines)
