# -*- coding: utf-8 -*-
"""Soft-palette visualization toolkit for AVAIL results.

Three high-value figures, usable from Python or the CLI:

    from avail_omics import viz
    viz.plot_network("results", data_root="mydata", out_path="figs/network")
    viz.plot_roc_calibration("results", out_path="figs/roc")
    viz.plot_availability("mydata", out_path="figs/availability")

Colors are deliberately muted so the figures remain readable in print and
for colour-vision deficiencies. No result values are invented: each function
reads the documented TSV outputs (or the generic data layout) and fails with a
clear message when the required input is absent.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

# Same core palette as the manuscript figures (figures_publication.py / CPAL).
SOFT = ["#2E5A87", "#5B9279", "#C77D9D", "#B0A7C9", "#3D2E5F",
        "#4393C3", "#4DAC26", "#D6604D", "#8C6D31", "#666666", "#762A83"]
POS = "#2E5A87"
NEG = "#B4525C"
GRID = "#DDE5EC"
INK = "#2F3A44"
MUTED = "#6B7A88"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]


def _auc_ci(y_bin, score, n_boot=400, seed=0):
    """Percentile bootstrap CI for a binary ROC-AUC (fixed seed)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    vals = []
    n = len(score)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_bin[idx]
        if len(np.unique(yb)) < 2:
            continue
        vals.append(roc_auc_score(yb, np.asarray(score)[idx]))
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.percentile(vals, [2.5, 97.5]))


def set_style(preset="nature"):
    """Journal-oriented typography; ``nature`` is the default.

    Nature-style: 7–8 pt sans-serif, thin rules, no top/right spines,
    vector PDF with 600 dpi raster companions.
    """
    base = {
        "figure.dpi": 300, "savefig.dpi": 600,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 9,
        "axes.titleweight": "bold", "axes.edgecolor": "#AEB9C2",
        "axes.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.fontsize": 6.5, "legend.frameon": False,
        "lines.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if preset != "nature":
        base.update({"font.size": 10, "axes.labelsize": 10,
                     "axes.titlesize": 11, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 8})
    mpl.rcParams.update(base)


def set_soft_style():
    """Backward-compatible alias for the journal style."""
    set_style("nature")


def _panel(ax, letter, x=-0.09, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left", color=INK)


def _save(fig, out_path):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    common = dict(bbox_inches=None, facecolor="white",
                  metadata={"Creator": "avail-omics"})
    fig.savefig(p.with_suffix(".pdf"), **common)
    fig.savefig(p.with_suffix(".png"), dpi=600, **common)
    try:
        fig.savefig(p.with_suffix(".tiff"), dpi=600,
                    pil_kwargs={"compression": "tiff_lzw"}, **common)
    except Exception:
        pass
    try:
        manifest = {
            "figure": p.name,
            "formats": ["pdf", "png", "tiff"],
            "dpi": 600,
            "size_inches": [round(v, 4) for v in fig.get_size_inches()],
            "bbox_inches": None,
            "background": "white",
            "palette": "CPAL (redundant markers/line styles in series plots)",
            "software": "avail-omics",
        }
        p.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    except Exception:
        pass
    plt.close(fig)
    print(f"  + {p}.pdf / {p}.png", flush=True)


def _read(out, *names):
    for n in names:
        q = Path(out) / n
        if q.exists():
            return pd.read_csv(q, sep="\t")
    return None


def _feature_tables(data_root):
    root = Path(data_root)
    feats = {}
    fdir = root / "features"
    if fdir.exists():
        for p in sorted(fdir.glob("*.tsv")):
            try:
                d = pd.read_csv(p, sep="\t")
                d["SampleID"] = d["SampleID"].astype(str).str.strip()
                feats[p.stem] = d.set_index("SampleID")
            except Exception:
                continue
    return feats


def _match(cols, name):
    s = str(name).strip()
    if s in cols:
        return s
    low = {str(c).strip().lower(): c for c in cols}
    return low.get(s.lower())


def _pack_layout(G, seed=7):
    """Spring layout per connected component, packed on a grid."""
    import math
    comps = sorted(__import__("networkx").connected_components(G),
                   key=len, reverse=True)
    if len(comps) <= 1:
        return __import__("networkx").spring_layout(
            G, seed=seed, k=1.0 / max(1, math.sqrt(len(G))),
            iterations=140, weight="weight")
    ncol = max(1, int(math.ceil(math.sqrt(len(comps)))))
    pos = {}
    for i, comp in enumerate(comps):
        sub = G.subgraph(comp)
        p = __import__("networkx").spring_layout(
            sub, seed=seed + i, k=1.0 / max(1, math.sqrt(len(sub))),
            iterations=100, weight="weight")
        xs = [v[0] for v in p.values()] or [0]
        ys = [v[1] for v in p.values()] or [0]
        w = max(1e-6, max(xs) - min(xs)); h = max(1e-6, max(ys) - min(ys))
        scale = 0.75 / max(w, h)
        col, row = i % ncol, i // ncol
        offx, offy = col * 1.05, -row * 1.05
        for n, (x, y) in p.items():
            pos[n] = ((x - min(xs)) * scale + offx,
                      (y - min(ys)) * scale + offy)
    return pos


def _corr_matrix(X, method="spearman"):
    """Correlation matrix; ``sparcc`` is a CLR-based SparCC approximation
    suitable for compositional (relative-abundance/count) tables."""
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    if method == "sparcc":
        # SparCC-like: CLR transform (pseudocount 0.5) then Pearson.
        Z = np.log(X + 0.5)
        Z = Z.sub(Z.mean(axis=1), axis=0)
        return Z.corr(method="pearson")
    if method == "pearson":
        return X.corr(method="pearson")
    return X.corr(method="spearman")


def plot_network(out, data_root=None, out_path=None, top_n=24,
                 threshold=0.30, largest_component=False, method="spearman",
                 max_edges=32, max_nodes=14):
    """Feature network from the top biomarkers.

    With ``data_root``: Spearman correlation between the selected features,
    edges with |r| >= threshold. Without it: a modality-feature bipartite
    graph weighted by biomarker importance (still useful, clearly labelled).
    """
    import networkx as nx
    set_soft_style()
    bio = _read(out, "biomarkers_top20_per_modality.tsv")
    if bio is None or not {"feature", "modality", "importance"}.issubset(bio.columns):
        raise FileNotFoundError(
            "biomarkers_top20_per_modality.tsv with feature/modality/importance "
            "is required for the network plot")
    bio = bio.sort_values("importance", ascending=False).head(int(top_n)).copy()
    bio["feature"] = bio["feature"].astype(str)
    bio["modality"] = bio["modality"].astype(str)
    # disambiguate features shared across modalities
    dup = bio["feature"].duplicated(keep=False)
    bio["node"] = np.where(dup, bio["modality"] + ": " + bio["feature"],
                           bio["feature"])
    bio = bio.drop_duplicates("node")
    nodes = bio.set_index("node")[["feature", "modality", "importance"]].to_dict("index")
    feats = _feature_tables(data_root) if data_root else {}
    G = nx.Graph()
    for name, meta in nodes.items():
        G.add_node(name, modality=str(meta["modality"]),
                   importance=float(meta["importance"]))
    real_edges = 0
    if feats:
        rows = []
        for node, meta in nodes.items():
            for m, df in feats.items():
                c = _match(df.columns, meta["feature"])
                if c is not None:
                    rows.append(df[c].astype(float).rename(node))
                    break
        if len(rows) >= 2:
            X = pd.concat(rows, axis=1)
            corr = _corr_matrix(X, method)
            for i, a in enumerate(corr.columns):
                for b in corr.columns[i + 1:]:
                    r = corr.loc[a, b]
                    if np.isfinite(r) and abs(r) >= threshold:
                        G.add_edge(a, b, weight=float(abs(r)), sign=float(r))
                        real_edges += 1
    fallback = real_edges == 0
    if fallback:
        for name, meta in nodes.items():
            G.add_node(str(meta["modality"]), modality=str(meta["modality"]),
                       importance=0.0, modality_node=True)
            G.add_edge(name, str(meta["modality"]),
                       weight=max(0.05, float(meta["importance"])),
                       sign=1.0)
        title = "Top biomarkers by modality (feature values unavailable)"
    else:
        label = "SparCC-like (CLR)" if method == "sparcc" else method.capitalize()
        title = f"Top biomarker network ({label} |r| >= {threshold:g})"
    if largest_component and G.number_of_edges():
        comp = max(nx.connected_components(G), key=len)
        G = G.subgraph(comp).copy()
    mods = sorted({d.get("modality", "?") for _, d in G.nodes(data=True)
                   if not d.get("modality_node")})
    cmap = {m: SOFT[i % len(SOFT)] for i, m in enumerate(mods)}
    # Curate the graph: top nodes by importance/degree, then top edges.
    if not fallback:
        rank = {n: (float(G.nodes[n].get("importance", 0)), G.degree(n))
                for n in G.nodes}
        keep_nodes = sorted(rank, key=lambda n: rank[n], reverse=True)[:int(max_nodes)]
        G = G.subgraph(keep_nodes).copy()
    if G.number_of_edges() > int(max_edges):
        keep_edges = sorted(G.edges(data=True), key=lambda e: e[2].get("weight", 0),
                            reverse=True)[:int(max_edges)]
        G = nx.Graph()
        G.add_nodes_from((n, d) for n, d in nx.Graph(G).nodes(data=True))
        for a, b, d in keep_edges:
            G.add_edge(a, b, **d)
    G.remove_nodes_from(list(nx.isolates(G)))
    circular = False
    if fallback:
        # one compact cluster per modality; features arranged radially
        pos = {}
        mod_nodes = [n for n, d in G.nodes(data=True) if d.get("modality_node")]
        for mi, mnode in enumerate(sorted(mod_nodes)):
            center = (mi * 2.0, 0.0)
            pos[mnode] = center
            feats_m = [n for n, d in G.nodes(data=True)
                       if d.get("modality") == G.nodes[mnode].get("modality")
                       and not d.get("modality_node")]
            for j, fnode in enumerate(sorted(feats_m)):
                ang = 2 * np.pi * j / max(1, len(feats_m))
                pos[fnode] = (center[0] + 0.62 * np.cos(ang),
                              center[1] + 0.62 * np.sin(ang))
    elif nx.is_connected(G) and G.number_of_edges() > 0.22 * (len(G) * (len(G) - 1) / 2):
        pos = nx.circular_layout(G, scale=1.0)
        circular = True
    else:
        pos = _pack_layout(G, seed=7)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    for a, b, d in G.edges(data=True):
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                color=POS if d.get("sign", 1) >= 0 else NEG,
                alpha=0.18 + 0.45 * min(1.0, d.get("weight", 0.2)),
                linewidth=0.6 + 2.2 * min(1.0, d.get("weight", 0.2)),
                zorder=1)
    sizes = []
    colors = []
    for n, d in G.nodes(data=True):
        if d.get("modality_node"):
            sizes.append(260)
            colors.append(cmap.get(d.get("modality", "?"), "#D9E2E9"))
        else:
            sizes.append(55 + 420 * min(0.12, float(d.get("importance", 0.01))))
            colors.append(cmap.get(d.get("modality", "?"), SOFT[0]))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors,
                           edgecolors="white", linewidths=1.1, alpha=0.95)
    top_labels = sorted(
        [n for n, d in G.nodes(data=True) if not d.get("modality_node")],
        key=lambda n: G.nodes[n].get("importance", 0), reverse=True)[:10]
    labels = {n: (n if len(n) <= 24 else n[:22] + "…") for n in top_labels}
    labels.update({n: n for n, d in G.nodes(data=True) if d.get("modality_node")})
    if fallback or circular:
        for n, lab in labels.items():
            x, y = pos[n]
            if G.nodes[n].get("modality_node"):
                ax.text(x, y - 0.17, lab, ha="center", va="top", fontsize=6.0,
                        color=INK, bbox=dict(facecolor="white", edgecolor="none",
                                             alpha=0.9, pad=0.15))
            else:
                ang = np.arctan2(y, x) if (abs(x) + abs(y)) else 0
                off = 0.16 if circular else 0.10
                ax.text(x + off * np.cos(ang), y + off * np.sin(ang), lab,
                        ha="left" if np.cos(ang) >= 0 else "right", va="center",
                        fontsize=5.4, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  alpha=0.88, pad=0.12))
    else:
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=5.6,
                                font_color=INK,
                                bbox=dict(facecolor="white", edgecolor="none",
                                          alpha=0.86, pad=0.18))
    for txt in ax.texts:
        txt.set_clip_on(False)
    suffix = "" if fallback else f" · top {min(int(max_edges), G.number_of_edges())} edges"
    ax.set_title(f"{title}{suffix}", loc="left", color=INK, fontsize=8)
    if circular:
        ax.set_aspect("equal")
        ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.45, 1.45)
    ax.set_axis_off()
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=8,
                          markerfacecolor=cmap[m], markeredgecolor="white",
                          label=m) for m in mods]
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncol=2,
                   title="modality", title_fontsize=7, fontsize=6.5,
                   frameon=False)
    _save(fig, out_path or Path(out) / "viz" / "network")


def plot_roc_calibration(out, out_path=None, model=None, n_bins=6):
    """One-vs-rest ROC and reliability curves from loo_predictions.tsv."""
    from sklearn.metrics import roc_curve, auc
    from sklearn.calibration import calibration_curve
    set_soft_style()
    loo = _read(out, "loo_predictions.tsv")
    if loo is None:
        raise FileNotFoundError("loo_predictions.tsv is required for ROC/calibration")
    if "y" not in loo.columns:
        raise ValueError("loo_predictions.tsv must contain a 'y' column")
    # model names are the prefixes before _<class>
    suffixes = {}
    for c in loo.columns:
        if "_" in c and c not in ("patient", "y"):
            pre, cls = c.rsplit("_", 1)
            suffixes.setdefault(pre, []).append(cls)
    if not suffixes:
        raise ValueError("no <model>_<class> probability columns found")
    if model is None:
        meta = _read(out, "meta_benchmark_3class_results.tsv",
                     "meta_benchmark_results.tsv")
        model = None
        if meta is not None and "macro_auc" in meta.columns:
            sub = meta[meta.get("subgroup", "all") == "all"] if "subgroup" in meta.columns else meta
            model = str(sub.sort_values("macro_auc", ascending=False).iloc[0]["model"])
        model = model if model in suffixes else sorted(suffixes)[0]
    if model not in suffixes:
        raise ValueError(f"model {model!r} not found in loo_predictions.tsv")
    classes = suffixes[model]
    y_raw = loo["y"].values
    uniq = sorted(pd.unique(y_raw))
    # map integer codes to class labels in column order; otherwise use labels
    if all(isinstance(v, (int, np.integer)) for v in uniq) and \
            set(int(v) for v in uniq) <= set(range(len(classes))):
        y_idx = y_raw.astype(int)
    else:
        order = {v: i for i, v in enumerate(uniq)}
        y_idx = np.array([order[v] for v in y_raw])
        if len(uniq) != len(classes):
            classes = [str(v) for v in uniq]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), layout="constrained")
    ax = axes[0]
    for k, cls in enumerate(classes):
        col = f"{model}_{cls}"
        if col not in loo.columns:
            continue
        prob = pd.to_numeric(loo[col], errors="coerce").values
        ok = np.isfinite(prob) & (y_idx == k)
        neg = np.isfinite(prob) & (y_idx != k)
        if ok.sum() == 0 or neg.sum() == 0:
            continue
        y_bin = (y_idx == k).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, prob)
        a = auc(fpr, tpr)
        lo, hi = _auc_ci(y_bin, prob, seed=k)
        n_k = int((y_idx == k).sum())
        ax.plot(fpr, tpr, color=SOFT[k % len(SOFT)], lw=1.7,
                linestyle=LINES[k % len(LINES)],
                marker=MARKERS[k % len(MARKERS)],
                markevery=max(1, len(fpr) // 8), markersize=3.2,
                markeredgecolor="white", markeredgewidth=0.4,
                label=f"{cls} (AUC {a:.2f} [{lo:.2f}-{hi:.2f}]; n={n_k})")
        ax = axes[1]
        try:
            frac, mean = calibration_curve(y_bin, prob, n_bins=n_bins,
                                           strategy="quantile")
            ax.plot(mean, frac, marker="o", ms=3.5,
                    color=SOFT[k % len(SOFT)], lw=1.4, label=str(cls))
        except Exception:
            pass
        ax = axes[0]
    axes[0].plot([0, 1], [0, 1], ls="--", color="#AEB9C2", lw=1)
    _panel(axes[0], "a")
    _panel(axes[1], "b")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title(f"ROC — {model}", loc="left")
    axes[0].set_xlim(-0.02, 1.02); axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_aspect("equal")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[0].legend().remove()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=3,
               fontsize=6.0, frameon=False)
    axes[1].plot([0, 1], [0, 1], ls="--", color="#AEB9C2", lw=1)
    axes[1].set_xlabel("Mean predicted probability")
    axes[1].set_ylabel("Observed frequency")
    axes[1].set_title("Reliability", loc="left")
    axes[1].set_xlim(-0.02, 1.02); axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="upper left", fontsize=6.2)
    for ax in axes:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    _save(fig, out_path or Path(out) / "viz" / "roc_calibration")


def plot_availability(data_root, out_path=None, group_col=None):
    """Availability heatmap, group coverage and pattern frequencies."""
    set_soft_style()
    root = Path(data_root)
    meta_path = root / "metadata.tsv"
    if not meta_path.exists():
        meta_path = root / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError("metadata.tsv is required for the availability plot")
    meta = pd.read_csv(meta_path, sep="\t" if meta_path.suffix == ".tsv" else ",",
                       dtype=str)
    id_col = "SampleID" if "SampleID" in meta.columns else ("sample" if "sample" in meta.columns else meta.columns[0])
    gcol = group_col or ("Group" if "Group" in meta.columns else ("group" if "group" in meta.columns else None))
    ids = meta[id_col].astype(str).str.strip().tolist()
    groups = meta[gcol].astype(str).tolist() if gcol else ["all"] * len(ids)
    feats = _feature_tables(root)
    if not feats:
        raise FileNotFoundError("features/*.tsv are required for the availability plot")
    mods = sorted(feats)
    A = np.zeros((len(ids), len(mods)), dtype=int)
    for j, m in enumerate(mods):
        df = feats[m]
        present = set(df.dropna(how="all").index.astype(str))
        A[:, j] = [1 if s in present else 0 for s in ids]
    order = np.lexsort((A.sum(1), np.array(groups),))
    A = A[order]; ids = [ids[i] for i in order]; groups = [groups[i] for i in order]
    fig = plt.figure(figsize=(7.2, 4.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[2.4, 1.0], height_ratios=[2.2, 1.0])
    ax = fig.add_subplot(gs[:, 0])
    from matplotlib.colors import ListedColormap
    ax.imshow(A, aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#EEF2F5", SOFT[0]]), vmin=0, vmax=1)
    ax.set_xticks(range(len(mods)))
    ax.set_xticklabels(mods, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Subjects (sorted by group, then coverage)", labelpad=9)
    # group boundaries and group names as y ticks
    start = 0
    centers, names = [], []
    for g in dict.fromkeys(groups):
        end = start + groups.count(g)
        if start:
            ax.axhline(start - 0.5, color=INK, lw=0.7, alpha=0.45)
        centers.append((start + end - 1) / 2)
        names.append(str(g))
        start = end
    ax.set_yticks(centers)
    ax.set_yticklabels(names, fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Modality availability per subject  (filled = available)", loc="left")
    _panel(ax, "a")

    # Coverage as a compact group x modality heatmap (no overlapping legend)
    ax2 = fig.add_subplot(gs[0, 1])
    gser = list(dict.fromkeys(groups))
    cov = np.array([[A[np.array(groups) == g, j].mean()
                     for j in range(len(mods))] for g in gser])
    im = ax2.imshow(cov, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto",
                    interpolation="nearest")
    ax2.set_xticks(range(len(mods)))
    ax2.set_xticklabels(mods, rotation=55, ha="right", fontsize=5.4)
    ax2.set_yticks(range(len(gser)))
    ax2.set_yticklabels(gser, fontsize=7)
    ax2.set_title("Coverage by group", loc="left")
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cb.set_label("fraction available", fontsize=6)
    cb.ax.tick_params(labelsize=5.6)
    _panel(ax2, "b")
    ax3 = fig.add_subplot(gs[1, 1])
    pat = pd.Series(["".join(map(str, row)) for row in A]).value_counts().head(12)
    ax3.barh(range(len(pat))[::-1], pat.values, color=SOFT[1], height=0.65)
    ax3.set_yticks(range(len(pat))[::-1])
    ax3.set_yticklabels(pat.index, fontsize=7)
    ax3.set_xlabel("subjects")
    ax3.set_title("Top availability patterns", loc="left")
    _panel(ax3, "c")
    for ax in (ax2, ax3):
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    _save(fig, out_path or root / "viz" / "availability")


__all__ = ["SOFT", "set_soft_style", "plot_network",
           "plot_roc_calibration", "plot_availability"]


def plot_umap(data_root, out_path=None, group_col=None, modality=None,
              n_neighbors=15, min_dist=0.10, random_state=0):
    """2-D UMAP of the concatenated feature space (PCA fallback if umap-learn
    is not installed). Points are coloured by group with the soft palette."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    set_soft_style()
    root = Path(data_root)
    meta_path = root / "metadata.tsv"
    if not meta_path.exists():
        meta_path = root / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError("metadata.tsv is required for the UMAP plot")
    meta = pd.read_csv(meta_path, sep="\t" if meta_path.suffix == ".tsv" else ",",
                       dtype=str)
    id_col = "SampleID" if "SampleID" in meta.columns else meta.columns[0]
    gcol = group_col or ("Group" if "Group" in meta.columns else ("group" if "group" in meta.columns else None))
    ids = meta[id_col].astype(str).str.strip().tolist()
    groups = meta[gcol].astype(str).tolist() if gcol else ["all"] * len(ids)
    feats = _feature_tables(root)
    if modality:
        feats = {k: v for k, v in feats.items() if str(k) == str(modality)}
    if not feats:
        raise FileNotFoundError("features/*.tsv are required for the UMAP plot")
    parts = []
    for m, df in sorted(feats.items()):
        d = df.reindex(ids)
        d = d.apply(pd.to_numeric, errors="coerce")
        d = d.loc[:, d.notna().any(axis=0)]
        if d.shape[1]:
            parts.append(d.add_prefix(f"{m}::"))
    if not parts:
        raise ValueError("no numeric features found")
    X = pd.concat(parts, axis=1)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    Xs = StandardScaler().fit_transform(X.values)
    evr = None
    try:
        import umap  # type: ignore
        emb = umap.UMAP(n_components=2, n_neighbors=int(n_neighbors),
                        min_dist=float(min_dist), random_state=random_state,
                        n_jobs=1).fit_transform(Xs)
        method = "UMAP"
    except Exception:
        pca = PCA(n_components=2, random_state=random_state)
        emb = pca.fit_transform(Xs)
        evr = pca.explained_variance_ratio_
        method = "PCA (install avail-omics[viz] for UMAP)"
    fig, ax = plt.subplots(figsize=(3.8, 2.9), layout="constrained")
    ug = list(dict.fromkeys(groups))
    for i, g in enumerate(ug):
        idx = [j for j, x in enumerate(groups) if x == g]
        ax.scatter(emb[idx, 0], emb[idx, 1], s=30, alpha=0.88,
                   color=SOFT[i % len(SOFT)], marker=MARKERS[i % len(MARKERS)],
                   edgecolor="white", linewidth=0.45, label=str(g))
    short = method.split(" (")[0]
    if evr is not None:
        ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}%)")
    else:
        ax.set_xlabel(f"{short}-1")
        ax.set_ylabel(f"{short}-2")
    ax.set_title(f"Feature embedding ({short})", loc="left")
    if "install" in method:
        ax.text(0.99, 0.01, "install avail-omics[viz] for UMAP",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color=MUTED)
    ax.legend(title=gcol or "group", loc="best")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _save(fig, out_path or root / "viz" / "umap")


def plot_volcano(out, out_path=None, comparison=None, modality=None,
                 q_thresh=0.05, fc_thresh=1.0):
    """Volcano plot from diff_abundance_*.tsv (log2 fold change vs q-value)."""
    set_soft_style()
    out = Path(out)
    if modality:
        cand = out / f"diff_abundance_{modality}.tsv"
        candidates = [cand] if cand.exists() else []
    else:
        candidates = [out / "diff_abundance_all.tsv"] + sorted(out.glob("diff_abundance_*.tsv"))
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("diff_abundance_*.tsv is required for the volcano plot")
    d = pd.read_csv(path, sep="\t")
    need = {"feature", "log2fc"}
    if not need.issubset(d.columns):
        raise ValueError(f"{path.name} needs feature and log2fc columns")
    if comparison is not None and "comparison" in d.columns:
        d = d[d["comparison"].astype(str) == str(comparison)]
    elif "comparison" in d.columns and d["comparison"].nunique() > 1:
        first = d["comparison"].astype(str).iloc[0]
        d = d[d["comparison"].astype(str) == first]
    pcol = "q_value" if "q_value" in d.columns else ("p_value" if "p_value" in d.columns else None)
    if pcol is None:
        raise ValueError("diff_abundance file needs q_value or p_value")
    x = pd.to_numeric(d["log2fc"], errors="coerce")
    p = pd.to_numeric(d[pcol], errors="coerce").clip(lower=1e-300)
    y = -np.log10(p)
    ok = np.isfinite(x) & np.isfinite(y)
    d = d[ok].copy(); x = x[ok]; y = y[ok]
    sig = (p[ok].values <= q_thresh) & (np.abs(x.values) >= fc_thresh)
    up = sig & (x.values > 0)
    down = sig & (x.values < 0)
    fig, ax = plt.subplots(figsize=(3.9, 2.9), layout="constrained")
    ax.scatter(x[~sig], y[~sig], s=14, color="#C9D2D9", alpha=0.65,
               edgecolor="white", linewidth=0.3, label="not significant")
    ax.scatter(x[up], y[up], s=22, color=NEG, alpha=0.9,
               edgecolor="white", linewidth=0.4, label="up")
    ax.scatter(x[down], y[down], s=22, color=POS, alpha=0.9,
               edgecolor="white", linewidth=0.4, label="down")
    ax.axhline(-np.log10(q_thresh), color=MUTED, ls="--", lw=0.9)
    for v in (-fc_thresh, fc_thresh):
        ax.axvline(v, color=MUTED, ls="--", lw=0.9)
    if sig.any():
        score = y.values * (np.abs(x.values) + 1.0)
        top = d.assign(_y=y.values, _score=score)[sig].sort_values(
            "_score", ascending=False).head(6)
        xr = max(1e-6, float(np.nanmax(np.abs(x.values))))
        yr = max(1e-6, float(np.nanmax(y.values)))
        for i, (_, r) in enumerate(top.iterrows()):
            xv = float(r["log2fc"]); yv = float(r["_y"])
            xo = 0.015 * xr * (1 if xv >= 0 else -1)
            yo = 0.035 * yr * (i % 3 + 1)
            ax.annotate(str(r["feature"])[:26], (xv, yv),
                        xytext=(xv + xo, yv + yo), textcoords="data",
                        fontsize=6.0, color=INK,
                        ha="left" if xv >= 0 else "right")
    else:
        ax.text(0.98, 0.72, "No features pass thresholds",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=6.2, color=MUTED)
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel(f"-log10({pcol})")
    comp = ""
    if "comparison" in d.columns and d["comparison"].nunique():
        comp = f" — {d['comparison'].astype(str).iloc[0]}"
    ax.set_title(f"Volcano{comp}", loc="left")
    if sig.any():
        leg = ax.legend(loc="upper left", fontsize=7, frameon=True,
                        facecolor="white", edgecolor="none", framealpha=1.0)
        leg.set_zorder(20)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _save(fig, out_path or out / "viz" / "volcano")


def plot_forest(out, out_path=None, table=None, label_col=None,
                effect_col=None, lo_col=None, hi_col=None, title=None):
    """Forest plot for a table with effect + 95% CI columns.

    Accepted column aliases include label/competitor/feature/model/term,
    effect/delta/log2fc/estimate/mean, lo95/ci_low/lower/ci_lo and
    hi95/ci_high/upper/ci_hi.
    """
    set_soft_style()
    out = Path(out)
    path = Path(table) if table else None
    if path is None or not path.exists():
        for name in ("forest.tsv", "effect_sizes.tsv", "effects.tsv",
                     "TableS5_delta_ci_multi.tsv", "TableS5_delta_ci_binary.tsv"):
            q = out / name
            if q.exists():
                path = q
                break
    if path is None or not path.exists():
        raise FileNotFoundError(
            "forest plot needs a table with effect and 95% CI columns "
            "(e.g. forest.tsv / TableS5_delta_ci_*.tsv)")
    d = pd.read_csv(path, sep="\t")
    def pick(*names):
        for n in names:
            if n in d.columns:
                return n
        return None
    lab = label_col or pick("label", "competitor", "feature", "model", "term")
    eff = effect_col or pick("delta", "effect", "log2fc", "estimate", "mean")
    lo = lo_col or pick("lo95", "ci_low", "lower", "ci_lo")
    hi = hi_col or pick("hi95", "ci_high", "upper", "ci_hi")
    if not all((lab, eff, lo, hi)):
        raise ValueError(f"{path.name} needs label/effect/lo/hi columns; "
                         f"found {list(d.columns)}")
    d = d[[lab, eff, lo, hi]].dropna()
    d[eff] = pd.to_numeric(d[eff], errors="coerce")
    d[lo] = pd.to_numeric(d[lo], errors="coerce")
    d[hi] = pd.to_numeric(d[hi], errors="coerce")
    d = d.dropna().sort_values(eff)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(4.0, max(2.5, 0.28 * len(d) + 0.9)), layout="constrained")
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    for i, (_, r) in enumerate(d.iterrows()):
        c = NEG if r[eff] > 0 else POS
        ax.plot([r[lo], r[hi]], [i, i], color=c, lw=1.8, solid_capstyle="round")
        ax.plot(r[eff], i, "o", color=c, ms=6, markeredgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([str(v)[:38] for v in d[lab]], fontsize=8)
    ax.set_xlabel("effect (95% CI)")
    ax.set_title(title or f"Forest — {path.stem}", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _save(fig, out_path or out / "viz" / "forest")


__all__ = ["SOFT", "set_soft_style", "plot_network",
           "plot_roc_calibration", "plot_availability",
           "plot_umap", "plot_volcano", "plot_forest"]


def plot_network_modules(data_root, out_path=None, modality=None,
                         top_n=60, threshold=0.30, max_modules=6,
                         taxonomy=None, hub_top=2, label_top=6,
                         min_module_size=3, method="sparcc", combined=False):
    """Module-aware correlation network, inspired by multi-module microbiome
    figures: communities are detected automatically (greedy modularity),
    laid out in separate panels, hubs are highlighted, and nodes can be
    coloured by an optional taxonomy/group table.

    taxonomy: path to a TSV with columns feature, group (or taxon/phylum).
    If omitted, nodes are coloured by module and labelled by feature name.
    """
    import math
    import networkx as nx
    from matplotlib.lines import Line2D
    set_soft_style()
    root = Path(data_root)
    feats = _feature_tables(root)
    if not feats:
        raise FileNotFoundError("features/*.tsv are required")
    if modality:
        if modality not in feats:
            raise ValueError(f"modality {modality!r} not found")
        table = feats[modality]
    else:
        table = max(feats.values(), key=lambda d: d.shape[1])
        modality = next(k for k, v in feats.items() if v is table)
    X = table.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = X.loc[:, X.var().sort_values(ascending=False).head(int(top_n)).index]
    corr = _corr_matrix(X, method)
    G = nx.Graph()
    for f in corr.columns:
        G.add_node(str(f))
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            r = corr.loc[a, b]
            if np.isfinite(r) and abs(r) >= threshold:
                G.add_edge(str(a), str(b), weight=float(abs(r)), sign=float(r))
    if G.number_of_edges() == 0:
        raise ValueError("no edges survive the correlation threshold")
    try:
        comms = list(nx.algorithms.community.greedy_modularity_communities(
            G, weight="weight"))
    except Exception:
        comms = list(nx.connected_components(G))
    comms = [set(c) for c in comms if len(c) >= int(min_module_size)]
    comms = sorted(comms, key=len, reverse=True)[:int(max_modules)]
    if not comms:
        comms = [set(max(nx.connected_components(G), key=len))]
    # optional taxonomy colouring
    tax = {}
    if taxonomy:
        td = pd.read_csv(taxonomy, sep="\t")
        fcol = "feature" if "feature" in td.columns else td.columns[0]
        gcol = next((c for c in ("group", "taxon", "phylum", "class", "family")
                     if c in td.columns), None)
        if gcol:
            tax = dict(zip(td[fcol].astype(str), td[gcol].astype(str)))
    node_mod = {n: k for k, comp in enumerate(comms) for n in comp}
    selected = set(node_mod)
    G = G.subgraph(selected).copy()
    cross = []
    for a, b, d in G.edges(data=True):
        ma, mb = node_mod.get(a), node_mod.get(b)
        if ma != mb:
            cross.append({"source": a, "source_module": f"Module {chr(65 + ma)}",
                          "target": b, "target_module": f"Module {chr(65 + mb)}",
                          "weight": round(float(d.get("weight", 0)), 4),
                          "sign": int(np.sign(d.get("sign", 1)))})
    dest = Path(out_path) if out_path else root / "viz" / "network_modules"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if cross:
        pd.DataFrame(cross).sort_values("weight", ascending=False).to_csv(
            dest.parent / "cross_module_edges.tsv", sep="\t", index=False)
    if combined:
        pos = _pack_layout(G, seed=7)
        fig, ax = plt.subplots(figsize=(10.5, 8.2))
        deg = dict(G.degree(weight="weight"))
        hubs = set(sorted(deg, key=deg.get, reverse=True)[:max(2, int(hub_top) * 2)])
        for a, b, d in G.edges(data=True):
            same = node_mod.get(a) == node_mod.get(b)
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                    color=POS if d.get("sign", 1) >= 0 else NEG,
                    lw=(0.6 if same else 1.2) + 1.4 * min(1.0, d.get("weight", 0.2)),
                    ls="-" if same and d.get("sign", 1) >= 0 else "--",
                    alpha=0.22 if same else 0.55, zorder=1)
        colors = [SOFT[node_mod.get(n, 0) % len(SOFT)] for n in G.nodes]
        sizes = [40 + 34 * deg.get(n, 1) for n in G.nodes]
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes,
                               node_color=colors, edgecolors="white",
                               linewidths=0.7, alpha=0.95)
        lab = sorted(G.nodes, key=lambda n: deg.get(n, 0), reverse=True)[:18]
        nx.draw_networkx_labels(G, pos, labels={n: (n if len(str(n)) <= 24 else str(n)[:22] + "…") for n in lab},
                                ax=ax, font_size=6, font_color=INK)
        for n in hubs:
            ax.scatter([pos[n][0]], [pos[n][1]], s=150, facecolors="none",
                       edgecolors="#B4525C", linewidths=1.6, zorder=4)
        handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                          markerfacecolor=SOFT[k % len(SOFT)],
                          markeredgecolor="white", label=f"Module {chr(65 + k)}")
                   for k in range(len(comms))]
        handles += [Line2D([0], [0], color=POS, lw=1.2, label="positive"),
                    Line2D([0], [0], color=NEG, lw=1.2, ls="--", label="negative"),
                    Line2D([0], [0], color=MUTED, lw=1.6, ls="--", label="cross-module"),
                    Line2D([0], [0], marker="o", linestyle="", markersize=9,
                           markerfacecolor="none", markeredgecolor="#B4525C",
                           label="hub")]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=7, title="modules / edges", frameon=False)
        ax.set_axis_off()
        ax.set_title(f"Combined module network — {modality}  ({method} |r| ≥ {threshold:g})",
                     loc="left")
        _save(fig, dest)
        return
    ncol = 2 if len(comms) > 1 else 1
    nrow = int(math.ceil(len(comms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 6.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    all_groups = []
    for k, comp in enumerate(comms):
        ax = axes[k]
        sub = G.subgraph(comp).copy()
        pos = nx.spring_layout(sub, seed=11 + k, k=1.25 / math.sqrt(len(sub)),
                               iterations=160, weight="weight")
        deg = dict(sub.degree(weight="weight"))
        hubs = set(sorted(deg, key=deg.get, reverse=True)[:int(hub_top)])
        for a, b, d in sub.edges(data=True):
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                    color=POS if d.get("sign", 1) >= 0 else NEG,
                    lw=0.5 + 2.0 * min(1.0, d.get("weight", 0.2)),
                    ls="-" if d.get("sign", 1) >= 0 else "--",
                    alpha=0.30 + 0.35 * min(1.0, d.get("weight", 0.2)),
                    zorder=1)
        if tax:
            groups = [tax.get(n, "unassigned") for n in sub.nodes]
            all_groups += groups
            uniq = list(dict.fromkeys(groups))
            cmap = {g: SOFT[i % len(SOFT)] for i, g in enumerate(uniq)}
            colors = [cmap[g] for g in groups]
        else:
            colors = [SOFT[k % len(SOFT)]] * len(sub.nodes)
        sizes = [40 + 38 * deg.get(n, 1) for n in sub.nodes]
        nx.draw_networkx_nodes(sub, pos, ax=ax, node_size=sizes,
                               node_color=colors, edgecolors="white",
                               linewidths=0.7, alpha=0.95)
        labels = {n: (n if len(str(n)) <= 24 else str(n)[:22] + "…")
                  for n in sorted(sub.nodes, key=lambda n: deg.get(n, 0),
                                  reverse=True)[:int(label_top)]}
        nx.draw_networkx_labels(sub, pos, labels=labels, ax=ax, font_size=6,
                                font_color=INK)
        for n in hubs:
            ax.scatter([pos[n][0]], [pos[n][1]], s=140, facecolors="none",
                       edgecolors="#B4525C", linewidths=1.6, zorder=4)
            if n in labels:
                idx = [i for i, t in enumerate(ax.texts) if t.get_text() == labels[n]]
                if idx:
                    ax.texts[idx[0]].set_fontweight("bold")
        ax.set_title(f"Module {chr(65 + k)}  ·  {len(sub)} nodes", loc="left")
        ax.set_axis_off()
    for ax in axes[len(comms):]:
        ax.set_axis_off()
    if tax:
        uniq = list(dict.fromkeys(all_groups))
        handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                          markerfacecolor=SOFT[i % len(SOFT)],
                          markeredgecolor="white", label=g)
                   for i, g in enumerate(uniq[:16])]
    else:
        handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                          markerfacecolor=SOFT[k % len(SOFT)],
                          markeredgecolor="white", label=f"Module {chr(65 + k)}")
                   for k in range(len(comms))]
    handles += [Line2D([0], [0], color=MUTED, lw=1.2, label="positive"),
                Line2D([0], [0], color=MUTED, lw=1.2, ls="--", label="negative"),
                Line2D([0], [0], marker="o", linestyle="", markersize=9,
                       markerfacecolor="none", markeredgecolor="#B4525C",
                       label="hub")]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Correlation network — {modality}  ({method} |r| ≥ {threshold:g})",
                 x=0.01, ha="left", fontsize=12)
    fig.subplots_adjust(bottom=0.12, hspace=0.18, wspace=0.08)
    _save(fig, out_path or root / "viz" / "network_modules")


__all__ += ["plot_network_modules"]


def plot_module_summary(data_root, out_path=None, modality=None, top_n=70,
                        threshold=0.25, max_modules=5, method="sparcc",
                        min_module_size=3):
    """Clean three-panel alternative to a hairball network.

    A: module sizes; B: module–module cross-correlation heatmap;
    C: strongest cross-module biomarker pairs. Exports
    ``cross_module_edges.tsv`` and ``module_summary.tsv``.
    """
    import networkx as nx
    set_soft_style()
    root = Path(data_root)
    feats = _feature_tables(root)
    if not feats:
        raise FileNotFoundError("features/*.tsv are required")
    if modality:
        table = feats[modality]
    else:
        table = max(feats.values(), key=lambda d: d.shape[1])
        modality = next(k for k, v in feats.items() if v is table)
    X = table.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = X.loc[:, X.var().sort_values(ascending=False).head(int(top_n)).index]
    corr = _corr_matrix(X, method)
    G = nx.Graph()
    G.add_nodes_from(map(str, corr.columns))
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            r = corr.loc[a, b]
            if np.isfinite(r) and abs(r) >= threshold:
                G.add_edge(str(a), str(b), weight=float(abs(r)), sign=float(r))
    if not G.number_of_edges():
        raise ValueError("no edges survive the threshold")
    comms = [set(c) for c in nx.community.greedy_modularity_communities(
        G, weight="weight") if len(c) >= int(min_module_size)]
    comms = sorted(comms, key=len, reverse=True)[:int(max_modules)]
    node_mod = {n: k for k, c in enumerate(comms) for n in c}
    G = G.subgraph(node_mod).copy()
    cross = []
    for a, b, d in G.edges(data=True):
        if node_mod[a] != node_mod[b]:
            cross.append({"source": a, "target": b,
                          "source_module": f"Module {chr(65 + node_mod[a])}",
                          "target_module": f"Module {chr(65 + node_mod[b])}",
                          "weight": round(float(d["weight"]), 4),
                          "sign": int(np.sign(d["sign"]))})
    cross = pd.DataFrame(cross).sort_values("weight", ascending=False) if cross else pd.DataFrame()
    dest = Path(out_path) if out_path else root / "viz" / "module_summary"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(cross):
        cross.to_csv(dest.parent / "cross_module_edges.tsv", sep="\t", index=False)
    summ = pd.DataFrame([
        {"module": f"Module {chr(65 + k)}", "nodes": len(c),
         "edges": G.subgraph(c).number_of_edges()}
        for k, c in enumerate(comms)])
    summ.to_csv(dest.parent / "module_summary.tsv", sep="\t", index=False)

    fig = plt.figure(figsize=(12.5, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.9, 2.4], wspace=0.62)
    # A — module sizes
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(range(len(comms)), [len(c) for c in comms],
           color=[SOFT[k % len(SOFT)] for k in range(len(comms))],
           width=0.65, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(comms)))
    ax.set_xticklabels([f"Module {chr(65 + k)}" for k in range(len(comms))])
    ax.set_ylabel("features")
    ax.set_title("Module size", loc="left")
    _panel(ax, "a")
    # B — module cross-link heatmap
    ax = fig.add_subplot(gs[0, 1])
    n = len(comms)
    M = np.zeros((n, n)); C = np.zeros((n, n), dtype=int)
    for _, r in (cross.iterrows() if len(cross) else []):
        i = ord(r["source_module"][-1]) - 65
        j = ord(r["target_module"][-1]) - 65
        M[i, j] += r["weight"]; C[i, j] += 1
        M[j, i] += r["weight"]; C[j, i] += 1
    ax.imshow(M, cmap="Blues", vmin=0, vmax=max(1e-9, M.max()))
    for i in range(n):
        for j in range(n):
            if C[i, j]:
                ax.text(j, i, str(C[i, j]), ha="center", va="center",
                        fontsize=6.5, color=INK)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([chr(65 + k) for k in range(n)])
    ax.set_yticklabels([chr(65 + k) for k in range(n)])
    ax.set_title("Cross-module links\n(number; colour = mean |r|)", loc="left")
    _panel(ax, "b")
    # C — strongest cross-module pairs
    ax = fig.add_subplot(gs[0, 2])
    top = cross.head(12).iloc[::-1] if len(cross) else cross
    if len(top):
        y = np.arange(len(top))
        labels = [f"{r.source[:18]} — {r.target[:18]}" for r in top.itertuples()]
        ax.hlines(y, 0, top["weight"].values,
                  color=[POS if s >= 0 else NEG for s in top["sign"]],
                  lw=1.2)
        ax.scatter(top["weight"].values, y,
                   color=[POS if s >= 0 else NEG for s in top["sign"]], s=18,
                   edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=4.8)
        ax.yaxis.tick_right()
        ax.tick_params(axis="y", length=0, pad=2)
        ax.set_xlabel("|correlation|")
    ax.set_title("Top cross-module pairs", loc="left")
    _panel(ax, "c")
    fig.suptitle(f"Module summary — {modality}  ({method} |r| ≥ {threshold:g})",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.subplots_adjust(top=0.80, bottom=0.22)
    _save(fig, dest)


__all__ += ["plot_module_summary"]


def _module_graph(data_root, modality=None, top_n=55, threshold=0.3,
                  method="spearman", max_modules=4, min_module_size=3):
    import networkx as nx
    root = Path(data_root)
    feats = _feature_tables(root)
    if not feats:
        raise FileNotFoundError("features/*.tsv are required")
    if modality:
        table = feats[modality]
    else:
        table = max(feats.values(), key=lambda d: d.shape[1])
        modality = next(k for k, v in feats.items() if v is table)
    X = table.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = X.loc[:, X.var().sort_values(ascending=False).head(int(top_n)).index]
    corr = _corr_matrix(X, method)
    G = nx.Graph(); G.add_nodes_from(map(str, corr.columns))
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            r = corr.loc[a, b]
            if np.isfinite(r) and abs(r) >= threshold:
                G.add_edge(str(a), str(b), weight=float(abs(r)), sign=float(r))
    comms = [set(c) for c in nx.community.greedy_modularity_communities(
        G, weight="weight") if len(c) >= int(min_module_size)]
    comms = sorted(comms, key=len, reverse=True)[:int(max_modules)]
    node_mod = {n: k for k, c in enumerate(comms) for n in c}
    G = G.subgraph(node_mod).copy()
    return G, comms, node_mod, modality


def plot_module_panels(data_root, out_path=None, modality=None, top_n=55,
                       threshold=0.30, method="spearman", max_modules=2,
                       max_nodes=12, hub_top=2, label_top=6):
    """Two selected module networks + module-link heatmap (no hairball).

    Designed for the Nature-style module figure: a small, fully labelled
    network per module, hub boxes, signed edges, and a compact cross-module
    heatmap. Exports the edge table and a provenance-tagged figure.
    """
    import networkx as nx
    from matplotlib.lines import Line2D
    set_style("nature")
    G, comms, node_mod, modality = _module_graph(
        data_root, modality, top_n, threshold, method, max_modules)
    if not comms:
        raise ValueError("no modules found")
    dest = Path(out_path) if out_path else Path(data_root) / "viz" / "module_panels"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cross = []
    for a, b, d in G.edges(data=True):
        if node_mod[a] != node_mod[b]:
            cross.append({"source": a, "target": b,
                          "source_module": node_mod[a], "target_module": node_mod[b],
                          "weight": float(d["weight"]), "sign": int(np.sign(d["sign"]))})
    if cross:
        pd.DataFrame(cross).sort_values("weight", ascending=False).to_csv(
            dest.parent / "cross_module_edges.tsv", sep="\t", index=False)
    fig = plt.figure(figsize=(183 / 25.4, 78 / 25.4), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.8])
    handles_mod = []
    for k, comp in enumerate(comms[:2]):
        ax = fig.add_subplot(gs[0, k])
        deg = {n: G.degree(n, weight="weight") for n in comp}
        keep = sorted(comp, key=lambda n: deg.get(n, 0), reverse=True)[:int(max_nodes)]
        sub = G.subgraph(keep).copy()
        pos = nx.circular_layout(sub, scale=1.0)
        ax.set_xlim(-1.62, 1.62)
        ax.set_ylim(-1.55, 1.55)
        for a, b, d in sub.edges(data=True):
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                    color=POS if d["sign"] >= 0 else NEG,
                    lw=0.45 + 1.8 * d["weight"],
                    ls="-" if d["sign"] >= 0 else "--",
                    alpha=0.35 + 0.35 * d["weight"], zorder=1)
        colors = [SOFT[k % len(SOFT)]] * len(sub.nodes)
        dmax = max([deg.get(n, 1) for n in sub.nodes] + [1e-9])
        sizes = [26 + 74 * (deg.get(n, 0) / dmax) for n in sub.nodes]
        nx.draw_networkx_nodes(sub, pos, ax=ax, node_size=sizes,
                               node_color=colors, edgecolors="white",
                               linewidths=0.6, alpha=0.95)
        lab_nodes = sorted(sub.nodes, key=lambda n: deg.get(n, 0),
                           reverse=True)[:int(label_top)]
        for n in lab_nodes:
            x, y = pos[n]
            r = max(1e-6, np.hypot(x, y))
            tx, ty = x * 1.24 / r, y * 1.24 / r
            lab = str(n) if len(str(n)) <= 18 else str(n)[:16] + "…"
            ax.annotate(lab, xy=(x, y), xytext=(tx, ty),
                        ha="left" if x >= 0 else "right", va="center",
                        fontsize=5.2, color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.35,
                                        color="#9AA7B2", shrinkA=0, shrinkB=2),
                        bbox=dict(facecolor="white", edgecolor="none",
                                  alpha=0.9, pad=0.12), zorder=6)
        for txt in ax.texts:
            txt.set_clip_on(False)
        hubs = sorted(sub.nodes, key=lambda n: deg.get(n, 0), reverse=True)[:int(hub_top)]
        for n in hubs:
            ax.scatter([pos[n][0]], [pos[n][1]], s=120, facecolors="none",
                       edgecolors="#B4525C", linewidths=1.3, zorder=4)
        ax.set_title(f"Module {chr(65 + k)}  (n={len(sub)})", loc="left")
        ax.set_axis_off()
        handles_mod.append(Line2D([0], [0], marker="o", linestyle="", markersize=5,
                                  markerfacecolor=SOFT[k % len(SOFT)],
                                  markeredgecolor="white", label=f"Module {chr(65 + k)}"))
        _panel(ax, chr(97 + k))
    # module-link heatmap
    ax = fig.add_subplot(gs[0, 2])
    n = len(comms)
    M = np.zeros((n, n)); Cnt = np.zeros((n, n), dtype=int)
    for r in cross:
        i, j = int(r["source_module"]), int(r["target_module"])
        M[i, j] += r["weight"]; Cnt[i, j] += 1
        M[j, i] += r["weight"]; Cnt[j, i] += 1
    ax.imshow(M, cmap="Blues", vmin=0, vmax=max(1e-9, M.max()))
    for i in range(n):
        for j in range(n):
            if Cnt[i, j]:
                frac = M[i, j] / max(1e-9, M.max())
                ax.text(j, i, f"{Cnt[i,j]}\n{M[i,j]/Cnt[i,j]:.2f}",
                        ha="center", va="center", fontsize=5.5,
                        color="white" if frac > 0.55 else INK)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([chr(65 + k) for k in range(n)])
    ax.set_yticklabels([chr(65 + k) for k in range(n)])
    ax.set_title("Cross-module links\n(n; mean |r|)", loc="left", pad=10)
    _panel(ax, "c", x=-0.18, y=1.04)
    handles = handles_mod + [
        Line2D([0], [0], color=POS, lw=1.2, label="positive"),
        Line2D([0], [0], color=NEG, lw=1.2, ls="--", label="negative"),
        Line2D([0], [0], marker="o", linestyle="", markersize=7,
               markerfacecolor="none", markeredgecolor="#B4525C", label="hub")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=6)
    fig.suptitle(f"Module networks — {modality}  ({method} |r| ≥ {threshold:g})",
                 x=0.01, ha="left", fontsize=8, fontweight="bold")
    fig.savefig(dest.with_suffix(".pdf"))
    fig.savefig(dest.with_suffix(".png"), dpi=600)
    fig.savefig(dest.with_suffix(".tiff"), dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    (dest.parent / "figure_provenance.json").write_text(json.dumps({
        "figure": "module_panels", "data_root": str(data_root),
        "modality": modality, "top_n": top_n, "threshold": threshold,
        "method": method, "max_nodes": max_nodes,
        "modules": [sorted(c) for c in comms[:2]],
        "note": "research figure; no compliance claim",
    }, indent=2))
    print(f"  + {dest}.pdf / .png / .tiff", flush=True)


__all__ += ["plot_module_panels"]
