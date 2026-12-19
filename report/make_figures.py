import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", Path(__file__).parent / "figures"
BLUE, ORANGE, GREY, DARK, INK, GRID = "#2a78d6", "#eb6834", "#8a8983", "#52514e", "#0b0b0b", "#e3e2dd"
PALE_BLUE, PALE_GREY = "#dbe9fb", "#f0efec"
WIDTH = 3.45  # one IEEE column, in inches
RTX, TITAN, CPU = "NVIDIA GeForce RTX 2080 Ti", "NVIDIA TITAN V", "CPU x12 threads"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 8, "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": DARK, "axes.linewidth": 0.5, "xtick.color": DARK, "ytick.color": INK, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.handletextpad": 0.4, "legend.columnspacing": 1.2, "pdf.fonttype": 42,
})


def load(path):
    return json.loads((RESULTS / path).read_text())


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def benchmark_rows(model):
    return {(r["device"], r["method"]): r for r in load(f"benchmark/{model}.json")["rows"] if r["subset"] == "report50k"}


def scores():
    question = [(0.10, 0.60), (0.27, 0.84), (0.19, 0.34), (0.38, 0.56), (0.31, 0.14)]
    passage = [(0.62, 0.72), (0.78, 0.90), (0.92, 0.66), (0.70, 0.46), (0.88, 0.40), (0.64, 0.16), (0.84, 0.10)]
    mean = lambda pts: tuple(sum(c) / len(pts) for c in zip(*pts))
    panels = [("Cosine", "average vs. average", [(mean(question), mean(passage))], False, False),
              ("Pooled ED", "$n$ tokens vs. average", [(q, mean(passage)) for q in question], True, False),
              ("Cloud ED", "$n$ tokens vs. $m$ tokens", [(q, p) for q in question for p in passage], True, True)]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.6), layout="constrained")
    for ax, (title, sub, lines, keep_q, keep_p) in zip(axes, panels):
        for a, b in lines:
            ax.plot(*zip(a, b), color=GREY, lw=0.5 if len(lines) > 5 else 0.9, zorder=1)
        ax.scatter(*zip(*question), s=20, color=BLUE, alpha=1 if keep_q else 0.25, lw=0, zorder=2)
        ax.scatter(*zip(*passage), s=20, color=ORANGE, marker="s", alpha=1 if keep_p else 0.25, lw=0, zorder=2)
        if not keep_q:
            ax.scatter(*mean(question), s=52, color=BLUE, edgecolor=INK, lw=0.8, zorder=3)
        if not keep_p:
            ax.scatter(*mean(passage), s=52, color=ORANGE, marker="s", edgecolor=INK, lw=0.8, zorder=3)
        ax.set(xlim=(0, 1.02), ylim=(0, 1), xticks=[], yticks=[])
        ax.set_title(title, fontsize=8, fontweight="bold", pad=3)
        ax.set_xlabel(sub, fontsize=7.5, labelpad=3)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set(visible=True, color=GRID, lw=0.6)
    keys = [Line2D([], [], marker="o", ls="", color=BLUE, ms=4.5, label="question token"),
            Line2D([], [], marker="s", ls="", color=ORANGE, ms=4.5, label="passage token"),
            Line2D([], [], marker="o", ls="", color="white", mec=INK, mew=0.8, ms=6.5, label="average of a cloud (outlined)"),
            Line2D([], [], color=GREY, lw=0.9, label="distance that enters the score")]
    fig.legend(handles=keys, loc="outside lower center", ncols=2, handlelength=1.2)
    save(fig, "scores")


def fusion():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.12))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    line = 0.058

    def box(x, y, w, h, head, body, fill=PALE_GREY, edge=GREY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", fc=fill, ec=edge, lw=0.7))
        rows = body.count("\n") + 2
        top = y + h / 2 + rows * line / 2
        ax.text(x + w / 2, top - line / 2, head, ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.text(x + w / 2, top - line, body, ha="center", va="top", fontsize=7, color=DARK, linespacing=1.3)

    def arrow(x, top, bottom):
        ax.add_patch(FancyArrowPatch((x, top), (x, bottom), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=DARK,
                                     shrinkA=0, shrinkB=0))

    box(0.01, 0.855, 0.98, 0.135, "Matrix multiplication (float32)",
        "dot products of every question token with every passage token")
    ax.text(0.245, 0.775, "PyTorch backend", ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(0.755, 0.775, "Fused backend", ha="center", va="center", fontsize=8, fontweight="bold")
    box(0.01, 0.535, 0.47, 0.195, "Distances", "$\\times(-2)$, $+\\Vert x\\Vert^2$, $+\\Vert y\\Vert^2$, clamp, root\nfive in-place passes")
    box(0.01, 0.36, 0.47, 0.135, "Mean over question tokens", "one batched product")
    box(0.01, 0.185, 0.47, 0.135, "Mean over passage tokens", "on the smaller result")
    box(0.52, 0.185, 0.47, 0.545, "One CUDA kernel",
        "one block of 128 threads\nfor each (question, passage) pair\n\ndistances and both means\nin a single pass, summed by a\ntree reduction in shared memory",
        fill=PALE_BLUE, edge=BLUE)
    box(0.01, 0.01, 0.98, 0.135, "Self terms and top-$k$",
        "subtract $B$ and $C$ (float64), keep the best $k$ passages on the GPU")
    for x in (0.245, 0.755):
        arrow(x, 0.855, 0.805)
        arrow(x, 0.185, 0.145)
    arrow(0.245, 0.535, 0.495)
    arrow(0.245, 0.36, 0.32)
    save(fig, "fusion")


def scoring_time():
    rows = benchmark_rows("ed-lr2e-05-s100")
    picked = [("Our kernel, CPU", rows[CPU, "ed"], GREY), ("Prior loop, GPU", rows[RTX, "ed-prior"], GREY),
              ("Our pipeline, GPU", rows[RTX, "ed"], BLUE)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 1.28), sharey=True, width_ratios=[1.2, 1], layout="constrained")
    for y, (label, r, colour) in enumerate(picked):
        left.barh(y, r["score_s"], height=0.52, color=colour)
        left.plot([r["score_s_min"], r["score_s_max"]], [y, y], color=INK, lw=0.8)
        left.text(r["score_s_max"] + 0.7, y, f"{r['score_s']:.2f} s", va="center", fontsize=7.5)
        if r["peak_gib"] is None:
            right.text(0.25, y, "no GPU used", va="center", fontsize=7.5, color=DARK)
        else:
            right.barh(y, r["peak_gib"], height=0.52, color=colour)
            right.text(r["peak_gib"] + 0.25, y, f"{r['peak_gib']:.1f} GiB", va="center", fontsize=7.5)
    left.set(yticks=range(3), yticklabels=[p[0] for p in picked], xlim=(0, 25), xlabel="Scoring and top-$k$ (s)")
    right.set(xlim=(0, 14.5), xlabel="Peak GPU memory (GiB)", xticks=[0, 5, 10])
    left.invert_yaxis()
    for ax in (left, right):
        ax.spines["left"].set_color(DARK)
    save(fig, "scoring_time")


def stages():
    pooled, cloud = benchmark_rows("ed-lr2e-05-s100"), benchmark_rows("edcloud-lr2e-05-s100")
    bars = [("Pooled ED, CPU", pooled[CPU, "ed"], "encode_docs_s"), ("Pooled ED, GPU", pooled[RTX, "ed"], "encode_docs_s"),
            ("Cloud ED, GPU", cloud[RTX, "ed-cloud"], "encode_doc_clouds_s")]
    parts = [("Encode questions", DARK), ("Encode passages", GREY), ("Scoring and top-$k$", BLUE)]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.36), layout="constrained")
    for y, (label, r, docs) in enumerate(bars):
        seconds = [r["encode_queries_s"], r[docs], r["score_s"]]
        total, start = sum(seconds), 0.0
        for s, (_, colour) in zip(seconds, parts):
            share = 100 * s / total
            ax.barh(y, share, left=start, height=0.5, color=colour, edgecolor="white", lw=1.2)
            start += share
        ax.text(102, y, f"{100 * seconds[2] / total:.1f}% of {total:.0f} s", va="center", fontsize=7.5)
    ax.set(yticks=range(3), yticklabels=[b[0] for b in bars], xlim=(0, 100), xticks=range(0, 101, 25),
           xlabel="Share of encoding and scoring time (%)")
    ax.invert_yaxis()
    ax.text(102, -0.72, "Scoring share", va="center", fontsize=7.5, color=DARK)
    ax.spines["left"].set_color(DARK)
    keys = [plt.Rectangle((0, 0), 1, 1, color=c, label=name) for name, c in parts]
    fig.legend(handles=keys, loc="outside upper left", ncols=3, handlelength=0.9, handleheight=0.8)
    save(fig, "stages")


def routing():
    data = load("full/winner_classifier__s100-L128.json")
    names = [("values-raw", "Singular values, raw"), ("values", "Singular values / \u221a$n$"),
             ("vectors", "Singular vectors"), ("values+vectors", "Values and vectors"),
             ("length+values", "Length and values"), ("length", "Question length only")]
    shown = lambda r: r["labels"] == "seed42" and r["embed_model"] in ("-", "models/ed-lr2e-05-s100") and r["variant"] in ("-", "uncentred")
    fig, ax = plt.subplots(figsize=(WIDTH, 1.75), layout="constrained")
    ax.axvline(0.5, color=INK, lw=0.7)
    ax.text(0.5, -0.85, "chance", ha="center", va="center", fontsize=7.5, color=DARK, bbox=dict(fc="white", ec="none", pad=1.5))
    for y, (key, _) in enumerate(names):
        rows = [r for r in data["rows"] if r["features"] == key]
        ax.scatter([r["auc"] for r in rows if not shown(r)], [y] * sum(not shown(r) for r in rows), s=20, color=GREY,
                   edgecolor="white", lw=0.6, zorder=2)
        main = next(r for r in rows if shown(r))
        ax.scatter(main["auc"], y, s=30, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
        ax.text(0.627, y, f"{main['auc']:.3f}", va="center", ha="right", fontsize=7.5)
    ax.axhline(4.5, color=GRID, lw=0.6)
    ax.set(yticks=range(len(names)), yticklabels=[n for _, n in names], xlim=(0.47, 0.63), ylim=(5.6, -1.15),
           xticks=[0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60], xlabel="ROC AUC of predicting the winner")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    keys = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="configuration in the text (value at right)"),
            Line2D([], [], marker="o", ls="", color=GREY, ms=4.5, label="other configurations")]
    fig.legend(handles=keys, loc="outside upper left", ncols=2, handlelength=1)
    save(fig, "routing")


def tradeoff():
    methods = [("Cosine", "cos-lr2e-05-s100", "cos", GREY), ("Pooled ED", "ed-lr2e-05-s100", "ed", GREY),
               ("Cloud ED", "edcloud-lr2e-05-s100", "ed-cloud", BLUE)]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.62), layout="constrained")
    for label, model, sim, colour in methods:
        seconds = benchmark_rows(model)[RTX, sim]["score_s"]
        values = [load(f"report50k/{model}{suffix}/{sim}_cuda.json")["metrics"]["ndcg@10"] for suffix in ("", "-seed43")]
        ax.scatter(seconds, values[0], s=34, color=colour, marker="o", edgecolor="white", lw=0.6, zorder=3)
        ax.scatter(seconds, values[1], s=26, color=colour, marker="D", edgecolor="white", lw=0.6, zorder=3)
        time = f"{seconds:.2f} s" if seconds < 10 else f"{seconds:.0f} s"
        ax.text(seconds, max(values) + 0.0018, f"{label}\n{time}", ha="center", va="bottom", fontsize=7.5, linespacing=1.15)
    ax.set(xscale="log", xlim=(0.06, 400), ylim=(0.800, 0.8295), xticks=[0.1, 1, 10, 100],
           xticklabels=["0.1 s", "1 s", "10 s", "100 s"], yticks=[0.800, 0.805, 0.810, 0.815, 0.820, 0.825],
           xlabel="Scoring and top-$k$ time on report50k (log scale)", ylabel="NDCG@10")
    ax.minorticks_off()
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(True)
    ax.spines["left"].set_visible(False)
    keys = [Line2D([], [], marker="o", ls="", color=DARK, ms=5, label="seed 42"),
            Line2D([], [], marker="D", ls="", color=DARK, ms=4.3, label="seed 43")]
    ax.legend(handles=keys, loc="lower right", ncols=2, handlelength=1, borderaxespad=0.3)
    save(fig, "tradeoff")


def fused_timing():
    small = next(s for s in load("fused/trained_t4_20261215/tiny_small_summary.json")["subsets"] if s["name"] == "small")
    series = [("torch", "PyTorch", GREY, "o"), ("numba", "Fused kernel", BLUE, "s")]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.5), layout="constrained")
    rounds = range(1, 7)
    for (key, label, colour, marker), dx in zip(series, (-0.11, 0.11)):
        ms = [1000 * s for s in small["raw_s"][key]]
        median = 1000 * small["median_s"][key]
        ax.axhline(median, color=colour, lw=0.8, zorder=1)
        ax.text(6.55, median, f"median\n{median:.1f} ms", va="center", fontsize=7.5, linespacing=1.1)
        ax.scatter([i + dx for i in rounds], ms, s=30, color=colour, marker=marker, edgecolor="white", lw=0.6, zorder=3, label=label)
    ax.set(xlim=(0.5, 6.4), ylim=(685, 765), xticks=list(rounds), yticks=range(690, 761, 10), xlabel="Measurement round",
           ylabel="Time (ms)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.spines["left"].set_visible(False)
    fig.legend(loc="outside upper left", ncols=2, handlelength=1)
    save(fig, "fused_timing")


for draw in (scores, fusion, scoring_time, stages, routing, tradeoff, fused_timing):
    draw()
