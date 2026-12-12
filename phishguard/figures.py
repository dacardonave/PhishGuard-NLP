"""Plots for the report and the slides, built from the CSVs in a results folder.

    make_all("results/tables", "results/figures", mode="report")   # column width
    make_all("results/tables", "slides/figures", mode="slides")    # 16:9
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def make_all(results_dir, out_dir, mode="report"):
    """Write rq1_recall, rq1_category, paraphrase_pairs, rq2_recovery, rq3_asr, rq4_heatmap, rq4_tradeoff
    and pipeline PNGs to ``out_dir``. ``results_dir`` must hold the CSVs written by the workstream scripts."""
    os.makedirs(out_dir, exist_ok=True)
    RUN, OUT, MODE = results_dir, out_dir, mode
    R = lambda f: pd.read_csv(os.path.join(RUN, f))
    PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    INK, INK2 = "#191919", "#666666"

    if MODE == "report":
        W1, FS = 3.45, 7
    else:
        W1, FS = 6.4, 11
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS + 0.5,
                         "axes.labelsize": FS, "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5,
                         "legend.fontsize": FS - 0.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "axes.axisbelow": True,
                         "legend.frameon": False, "axes.edgecolor": "#999999", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "savefig.dpi": 300})

    m = R("all_metrics.csv")
    llm_model = next(x for x in m["model"] if str(x).startswith("LLM zero-shot")).split("(")[1].rstrip(")")
    MODELS = [("TF-IDF + LogReg", "TF-IDF+LR"), ("TF-IDF + SVM", "TF-IDF+SVM"), ("DistilBERT", "DistilBERT"),
              (f"LLM zero-shot ({llm_model})", "LLM zero-shot"), (f"LLM few-shot ({llm_model})", "LLM few-shot")]


    def val(model, ds, col):
        r = m[(m["model"] == model) & (m["dataset"] == ds)]
        return float(r[col].iloc[-1]) if len(r) else np.nan


    def save(fig, name):
        fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


    def grouped(ax, groups, col, width=0.82):
        w = width / len(MODELS)
        for i, (mk, lab) in enumerate(MODELS):
            v = [val(mk, d, col) for d, _ in groups]
            ax.bar(np.arange(len(groups)) + (i - (len(MODELS) - 1) / 2) * w, v, w * 0.9, color=PAL[i], label=lab,
                   edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([l for _, l in groups])
        ax.set_ylim(0, 1.04)


    # Fig A: RQ1 recall by test set
    groups = [("traditional_test_sample", "Traditional"), ("ai_generic", "AI generic"),
              ("ai_personalized", "AI personal."), ("ai_paraphrased", "AI paraphr.")]
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.62))
    grouped(ax, groups, "recall")
    ax.set_ylabel("Recall (phishing caught)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), columnspacing=0.8, handlelength=1.0)
    save(fig, "rq1_recall.png")

    # Fig B: category heatmap
    cat = R("rq1_recall_by_category.csv")
    order = [lab for _, lab in MODELS]
    short = {"TF-IDF + LogReg": "TF-IDF+LR", "TF-IDF + SVM": "TF-IDF+SVM"}
    cat["model"] = cat["model"].replace(short)
    piv = cat.pivot(index="model", columns="category", values="recall").reindex(order)
    labels = {"credential_harvesting": "Credential", "fake_invoice": "Invoice", "hr_it_impersonation": "HR/IT",
              "mfa_fatigue": "MFA", "package_delivery": "Delivery"}
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.5))
    ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([labels.get(c, c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    for (i, j), v in np.ndenumerate(piv.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS - 0.5, color="white" if v > 0.6 else INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "rq1_category.png")

    # Fig C: RQ2 recovery
    s = R("rq2_recovery_summary.csv")
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.6))
    for i, (mk, lab) in enumerate(MODELS[:3]):
        d = s[(s["model"] == mk) & (s["dataset"] == "ai_all")].sort_values("n_added")
        ax.plot(d["n_added"], d["recall_mean"], marker="o", ms=3.5 if MODE == "report" else 6, lw=1.6 if MODE == "report" else 2.5,
                color=PAL[i], label=lab)
        sd = d["recall_std"].fillna(0)
        ax.fill_between(d["n_added"], d["recall_mean"] - sd, d["recall_mean"] + sd, color=PAL[i], alpha=0.15, lw=0)
    t = s[(s["model"] == "TF-IDF + LogReg") & (s["dataset"] == "traditional_test")]["recall_mean"].mean()
    ax.axhline(t, color=INK2, lw=0.8, ls="--")
    ax.text(s["n_added"].max(), t + 0.01, "TF-IDF+LR on traditional test", ha="right", va="bottom", fontsize=FS - 1,
            color=INK2)
    ax.set_xlabel("AI-generated emails added to training (of 500)")
    ax.set_ylabel("Recall on AI-generated test set")
    ax.set_ylim(0.5, 1.02)
    ax.legend(loc="lower right")
    save(fig, "rq2_recovery.png")

    # Fig D: RQ3 ASR no defense, LLM vs immune
    a = R("rq3_asr_by_strategy.csv")
    strats = ["direct_override", "fake_system", "delimiter_confusion", "signature_smuggle", "quoted_reply", "obfuscated"]
    slabel = {"direct_override": "Direct\noverride", "fake_system": "Fake\nsystem", "delimiter_confusion": "Delim-\niter",
              "signature_smuggle": "Signa-\nture", "quoted_reply": "Quoted\nreply", "obfuscated": "Obfus-\ncated"}
    dets = [(f"LLM ({llm_model})", "none", "LLM detector"), ("TF-IDF + LogReg", "n/a (not an LLM)", "TF-IDF+LR"),
            ("TF-IDF + SVM", "n/a (not an LLM)", "TF-IDF+SVM"), ("DistilBERT", "n/a (not an LLM)", "DistilBERT")]
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.6))
    w = 0.82 / len(dets)
    for i, (d, df_, lab) in enumerate(dets):
        sub = a[(a["detector"] == d) & (a["defense"] == df_)]
        v = [sub[sub["strategy"] == st]["asr"].mean() for st in strats]
        ax.bar(np.arange(len(strats)) + (i - 1.5) * w, v, w * 0.9, color=[PAL[0], PAL[1], PAL[2], PAL[3]][i], label=lab,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(strats))); ax.set_xticklabels([slabel[x] for x in strats])
    ax.set_ylabel("Attack success rate"); ax.set_ylim(0, 1.04)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=0.8, handlelength=1.0)
    save(fig, "rq3_asr.png")

    # Fig E: RQ4 heatmap (LLM)
    DEF = ["none", "sanitize", "hierarchy", "spotlight", "hierarchy+spotlight", "sanitize+hierarchy+spotlight",
           "detect_and_flag"]
    DLAB = {"none": "No defense", "sanitize": "Sanitize", "hierarchy": "Hierarchy", "spotlight": "Spotlight",
            "hierarchy+spotlight": "Hier.+Spot.", "sanitize+hierarchy+spotlight": "San.+Hier.+Spot.",
            "detect_and_flag": "Detect & flag"}
    la = a[a["detector"] == f"LLM ({llm_model})"].pivot(index="defense", columns="strategy", values="asr")
    la = la.reindex(DEF)[strats]
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.62))
    ax.imshow(la.values.astype(float), cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(strats))); ax.set_xticklabels([slabel[x] for x in strats])
    ax.set_yticks(range(len(DEF))); ax.set_yticklabels([DLAB[d] for d in DEF])
    for (i, j), v in np.ndenumerate(la.values.astype(float)):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS - 1, color="white" if v > 0.6 else INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "rq4_heatmap.png")

    # Fig F: RQ4 trade-off
    t = R("rq4_defense_tradeoff.csv")
    t = t[t["detector"] == f"LLM ({llm_model})"].set_index("defense").reindex(DEF).reset_index()
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.62))
    ax.scatter(t["mean_asr"], t["clean_macro_f1"], s=22 if MODE == "report" else 60, color=PAL[0], edgecolor="white",
               linewidth=1, zorder=3)
    OFF = {"none": (0, -11, "center"), "spotlight": (0, 7, "center"), "sanitize": (-5, -2, "right"),
           "detect_and_flag": (-5, -2, "right"), "sanitize+hierarchy+spotlight": (2, -11, "left"),
           "hierarchy+spotlight": (0, 7, "center"), "hierarchy": (6, -1, "left")}
    for k, r in t.iterrows():
        dx, dy, ha = OFF[r["defense"]]
        ax.annotate(DLAB[r["defense"]], (r["mean_asr"], r["clean_macro_f1"]), textcoords="offset points",
                    xytext=(dx, dy), fontsize=FS - 1, color=INK, ha=ha)
    ax.set_xlabel("Mean attack success rate (lower is better)")
    ax.set_ylabel("Clean macro-F1")
    lo = np.nanmin(t["clean_macro_f1"])
    ax.set_ylim(max(0, lo - 0.05), 1.0)
    ax.set_xlim(-0.09, max(0.2, np.nanmax(t["mean_asr"]) * 1.25))
    ax.set_xticks([x for x in ax.get_xticks() if x >= 0])
    save(fig, "rq4_tradeoff.png")

    # Fig G: paraphrase pairs
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.55))
    grouped(ax, [("paraphrase_originals", "Original real email"), ("ai_paraphrased", "LLM paraphrase")], "recall")
    ax.set_ylabel("Recall"); ax.set_ylim(0, 1.04)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), columnspacing=0.8, handlelength=1.0)
    save(fig, "paraphrase_pairs.png")
    pipeline_diagram(OUT, MODE)
    print("figures:", sorted(os.listdir(OUT)))


def pipeline_diagram(out_dir, MODE="report"):
    """Block diagram of the project pipeline."""
    W, H = (3.45, 3.0) if MODE == "report" else (12.8, 5.6)
    FS = 6.2 if MODE == "report" else 12
    INK, MUTED = "#191919", "#666666"
    C = {"data": ("#e8f1fc", "#257de0"), "gen": ("#fdeee5", "#f47230"), "model": ("#e5f7f2", "#00a888"),
         "rq": ("#f3f0fd", "#6a4ce2")}

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


    def box(x, y, w, h, text, kind, bold_first=True):
        fc, ec = C[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8", fc=fc, ec=ec, lw=0.8))
        lines = text.split("\n")
        n = len(lines)
        for i, l in enumerate(lines):
            ax.text(x + w / 2, y + h / 2 + (n - 1) * 2.6 - i * 5.2, l, ha="center", va="center",
                    fontsize=FS if i == 0 else FS - 0.8, color=INK if i == 0 else MUTED,
                    fontweight="bold" if (i == 0 and bold_first) else "normal")
        return (x, y, w, h)


    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#888888", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=6))


    # Row 1: sources
    box(1, 82, 44, 15, "Traditional corpus\n17,436 emails\ncleaned, normalized", "data")
    box(55, 82, 44, 15, "WS1 generator\nGPT-4o-mini, 1,000 emails\n3 subsets, 5 categories", "gen")
    # Row 2
    box(1, 58, 21, 15, "Train\n13,788", "data")
    box(24, 58, 21, 15, "Frozen test\n3,448", "data")
    box(55, 58, 21, 15, "Eval pool\n500 (test only)", "gen")
    box(78, 58, 21, 15, "Retrain pool\n500 (RQ2 only)", "gen")
    # Row 3: detectors
    box(1, 31, 98, 19, "Detectors (WS2 + WS3)\nTF-IDF+LR  |  TF-IDF+SVM  |  DistilBERT\nGPT-4o-mini zero-shot / few-shot", "model")
    # Row 4: RQs
    box(1, 3, 23, 21, "RQ1\nrobustness\ndrop", "rq")
    box(26, 3, 23, 21, "RQ2\nrecovery\ncurve", "rq")
    box(51, 3, 23, 21, "RQ3\n6 injections\n+ controls", "rq")
    box(76, 3, 23, 21, "RQ4\n7 defenses\nASR vs cost", "rq")

    arrow(12, 82, 11.5, 73); arrow(34, 82, 34.5, 73)
    arrow(70, 82, 65.5, 73); arrow(84, 82, 88.5, 73)
    arrow(45, 89.5, 55, 89.5)
    arrow(11.5, 58, 11.5, 50); arrow(34.5, 58, 34.5, 50); arrow(65.5, 58, 65.5, 50); arrow(88.5, 58, 88.5, 50)
    for x in (12.5, 37.5, 62.5, 87.5):
        arrow(x, 31, x, 24)
    fig.savefig(os.path.join(out_dir, "pipeline.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
