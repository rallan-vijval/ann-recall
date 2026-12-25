#!/usr/bin/env python
"""Figures for the CSC2508 report, built from the results/ folder written by the experiment scripts.

    python scripts/paper/make_figures.py --results results --out paper/figures

Each figure is saved as a vector PDF (for LaTeX) and a PNG preview. Sizes follow the ACM
sigconf layout: one column = 3.33 in, full width = 7.0 in.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------------------- style
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# One color per method, fixed across every figure (validated categorical slots 1-3).
C_ACI, C_STATIC, C_DARTH = "#257de0", "#f47230", "#00b894"
C_REF = "#666666"            # reference lines (alpha, targets), secondary ink
# Audit-key accuracy is ordinal (same method, ACI): light -> dark steps of the ACI blue ramp.
C_KEY_LO, C_KEY_HI = "#84b9f3", "#1757ac"
COL, FULL = 3.33, 7.0

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

ROOT = "results"
IDX = "hnsw_faiss_M32_efc200"


def path(ds, *parts):
    return os.path.join(ROOT, ds, IDX, *parts)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def rolling(x, w):
    c = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype="float64"))])
    return (c[w:] - c[:-w]) / w


def ref_line(ax, y, label, x_frac=0.99, va="bottom"):
    ax.axhline(y, color=C_REF, lw=1.0, ls=(0, (5, 3)), zorder=1.5)
    ax.text(x_frac, y, label, transform=ax.get_yaxis_transform(), ha="right", va=va,
            color=INK2, fontsize=6.5)


def pct(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ----------------------------------------------------------------------------- figure 1
def fig_recall_at_stop(out):
    """Where DARTH's searches end: true recall when it stops at Rt = 0.95 (SIFT1M test)."""
    p = np.load(path("sift1m", "test", "darth", "k50_ef1024", "perquery.npz"))
    rec = p["darth_t0.95_d+0.000__recall"]
    k = 50
    hits = np.round(rec * k).astype(int)
    vals, counts = np.unique(hits, return_counts=True)
    share = counts / counts.sum()
    lo = 40
    xs = np.arange(lo, k + 1)
    ys = np.array([share[vals == h].sum() for h in xs]) + 0 * xs
    below_share = share[vals < 47.5].sum() + 0
    # bucket everything under lo into the first bar
    ys[0] = share[vals <= lo].sum()

    fig, ax = plt.subplots(figsize=(COL, 1.75))
    colors = [C_STATIC if h < 47.5 else "#b3b3b3" for h in xs]
    ax.bar(xs / k, ys, width=0.8 / k, color=colors, zorder=2)
    ax.axvline(0.95, color=C_REF, lw=1.0, ls=(0, (5, 3)))
    ax.text(0.947, ys.max() * 0.97, "target $R_t$ = 0.95", color=INK2, fontsize=6.5, va="top", ha="right")
    ax.text(0.86, ys.max() * 0.62, f"{below_share:.0%} of queries\nbelow the target\n(mean recall {rec.mean():.3f})",
            color=INK, fontsize=7, ha="center")
    ax.set_xlabel("Recall@50 when DARTH stops (first bar: 0.80 or lower)")
    ax.set_ylabel("Share of queries")
    pct(ax)
    ax.set_xlim(0.79, 1.01)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig1_recall_at_stop")


# ----------------------------------------------------------------------------- figure 3
def fig_margin_forms(out):
    """Additive margin (stop at Rt + d) vs shortfall margin (1 - p <= (1 - Rt) e^-d)."""
    darth = pd.read_csv(path("sift1m", "test", "darth", "k50_ef1024", "summary.csv"))
    cal = pd.read_csv(path("sift1m", "darth_models", "k50_ef1024", "static_calibration.csv"))
    plain = darth[darth.method == "plain"].mean_ndis.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.1), sharey=True)
    for ax, t in zip(axes, (0.95, 0.99)):
        a = darth[(darth.method == "darth") & np.isclose(darth.target, t)].sort_values("delta")
        s = cal[np.isclose(cal.target, t) & (cal.delta >= 0)].sort_values("delta")
        ax.plot(s.mean_ndis, s.violation_rate, color=C_ACI, marker="o", ms=3.5, mec="white", mew=0.8,
                label="shortfall margin")
        ax.plot(a.mean_ndis, a.violation_rate, color=C_STATIC, marker="s", ms=3.5, mec="white", mew=0.8,
                ls=(0, (3, 2)), label="additive margin")
        ax.axvline(plain, color=C_REF, lw=1.0, ls=(0, (5, 3)))
        ax.text(plain * 0.97, 0.29, "full search", ha="right", color=INK2, fontsize=6.5)
        ax.set_title(f"$R_t$ = {t:.2f}", loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))
        pct(ax)
    fig.supxlabel("Mean distance computations per query", fontsize=7.5, y=-0.04)
    axes[0].set_ylabel("Violation rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.08))
    save(fig, out, "fig3_margin_forms")


# ----------------------------------------------------------------------------- figure 4
def fig_darth_streams(out, w=500):
    """DARTH (no margin) along each shifted stream: violation rate and work relative to the oracle."""
    t = 0.95
    cases = [
        ("SIFT1M, S3 topic shift", "sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20"),
        ("SIFT1M, S1 noise 0 to 30%", "sift1m", "noise_ramp_0.3", "k50_ef1024"),
        ("T2I-1M, S2 image to text", "t2i1m", "crossmodal_ramp", "k50_ef1024_img"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 2.9), sharex="col")
    for j, (title, ds, split, model) in enumerate(cases):
        p = np.load(path(ds, split, "darth", model, "perquery.npz"))
        rec, nd = p[f"darth_t{t:.2f}_d+0.000__recall"], p[f"darth_t{t:.2f}_d+0.000__ndis"]
        ond = p[f"oracle_t{t:.2f}__ndis"]
        x = np.arange(len(rec) - w + 1) + w
        viol = rolling(rec < t - 1e-6, w)
        ratio = rolling(nd, w) / rolling(ond, w)
        axes[0, j].plot(x, viol, color=C_DARTH)
        axes[1, j].plot(x, ratio, color=C_DARTH)
        axes[0, j].set_title(title, loc="left")
        axes[0, j].set_ylim(0, 0.5)
        pct(axes[0, j])
        axes[1, j].set_ylim(0.8, 3.0)
        axes[1, j].axhline(1.0, color=C_REF, lw=1.0, ls=(0, (5, 3)))
        axes[1, j].set_xlabel("Query position in stream")
        sw = SWITCH.get((ds, split))
        if sw:
            for ax in axes[:, j]:
                ax.axvline(sw, color=INK2, lw=0.8)
            axes[0, j].text(sw + 150, 0.45, "unseen topics", color=INK2, fontsize=6.5)
    axes[0, 0].set_ylabel(f"Violation rate\n(last {w} queries)")
    axes[1, 0].set_ylabel("Work / oracle work")
    axes[1, 0].text(800, 1.12, "oracle (= 1)", color=INK2, fontsize=6.5)
    save(fig, out, "fig4_darth_streams")


# ----------------------------------------------------------------------------- figure 5
def fig_controller_streams(out, w=500):
    """Headline: violation rate and margin along two shifted streams, DARTH vs static vs ACI."""
    cases = [
        ("T2I-1M, S2 image to text ($R_t$ = 0.95, $\\alpha$ = 10%)", "t2i1m", "crossmodal_ramp",
         "k50_ef1024_img_auditef4096", 0.95, 0.10),
        ("SIFT1M, S3 topic shift ($R_t$ = 0.95, $\\alpha$ = 5%)", "sift1m", "topic_shift_c20",
         "k50_ef1024_seen-topic_shift_c20", 0.95, 0.05),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 3.0), sharex="col",
                             gridspec_kw={"height_ratios": [1.6, 1]})
    for j, (title, ds, split, model, t, a) in enumerate(cases):
        p = np.load(path(ds, split, "controller", model, "perquery.npz"))
        tag = f"t{t:.2f}_a{a:.2f}"
        series = [("DARTH", [f"darth_{tag}_r0.000_s0"], C_DARTH, "-"),
                  ("static margin", [f"static_{tag}_r0.000_s0"], C_STATIC, "-"),
                  ("ACI, 5% audits", [f"aci_{tag}_r0.050_s{s}" for s in range(3)], C_ACI, "-")]
        n = len(p["plain_ndis"])
        x = np.arange(n - w + 1) + w
        for name, keys, c, ls in series:
            v = np.mean([rolling(p[k + "__recall"] < t - 1e-6, w) for k in keys], axis=0)
            axes[0, j].plot(x, v, color=c, ls=ls, label=name)
            if name != "DARTH":
                d = np.mean([p[k + "__delta"] for k in keys], axis=0)
                axes[1, j].plot(np.arange(n), d, color=c, ls=ls)
        ref_line(axes[0, j], a, f"$\\alpha$ = {a:.0%}", x_frac=0.12)
        axes[0, j].set_ylim(0, 0.45)
        pct(axes[0, j])
        axes[0, j].set_title(title, loc="left")
        axes[1, j].set_xlabel("Query position in stream")
        sw = SWITCH.get((ds, split))
        if sw:
            for ax in axes[:, j]:
                ax.axvline(sw, color=INK2, lw=0.8)
            axes[0, j].text(sw + 120, 0.40, "unseen topics", color=INK2, fontsize=6.5)
        else:
            axes[0, j].text(150, 0.40, "image queries", color=INK2, fontsize=6.5)
            axes[0, j].text(n - 150, 0.40, "text queries", color=INK2, fontsize=6.5, ha="right")
    axes[0, 0].set_ylabel(f"Violation rate\n(last {w} queries)")
    axes[1, 0].set_ylabel("Margin $\\delta$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    save(fig, out, "fig5_controller_streams")


# ----------------------------------------------------------------------------- figure 6
def collect_settings():
    """Every feasible (dataset, stream, target, alpha) with an accurate audit key."""
    runs = [
        ("SIFT1M", "sift1m", "test", "k50_ef1024", (0.90, 0.95, 0.99)),
        ("SIFT1M", "sift1m", "noise_ramp_0.3", "k50_ef1024", (0.90, 0.95, 0.99)),
        ("SIFT1M", "sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20", (0.90, 0.95, 0.99)),
        ("T2I-1M", "t2i1m", "crossmodal_ramp", "k50_ef1024_img_auditef4096", (0.90, 0.95, 0.99)),
        ("GloVe-100", "glove100", "test", "k50_ef1024_auditexact_lowt", (0.80, 0.85, 0.90)),
        ("GloVe-100", "glove100", "noise_ramp_0.3", "k50_ef1024_auditexact_lowt", (0.80, 0.85, 0.90)),
        ("GloVe-100", "glove100", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20_auditexact_lowt",
         (0.80, 0.85, 0.90)),
    ]
    rows = []
    for name, ds, split, model, targets in runs:
        d = pd.read_csv(path(ds, split, "controller", model, "summary_mean.csv"))
        plain = np.load(path(ds, split, "controller", model, "perquery.npz"))["plain_recall"]
        for t in targets:
            floor = float((plain < t - 1e-6).mean())
            for a in (0.05, 0.10):
                if floor >= a * 0.8:      # target unreachable for too many queries: skip
                    continue
                s = d[np.isclose(d.target, t) & np.isclose(d.alpha, a)]
                for _, r in s.iterrows():
                    rows.append(dict(dataset=name, stream=split, target=t, alpha=a, floor=floor,
                                     method=r.method, rate=r.audit_rate, viol=r.violation_rate,
                                     total=r.total_ndis, search=r.search_ndis))
    return pd.DataFrame(rows)


def fig_overview(out):
    df = collect_settings()
    cols = [("DARTH", "darth", 0.0, C_DARTH), ("static", "static", 0.0, C_STATIC),
            ("ACI 1%", "aci", 0.01, C_ACI), ("ACI 5%", "aci", 0.05, C_ACI), ("ACI 10%", "aci", 0.10, C_ACI)]
    marks = {"SIFT1M": "o", "T2I-1M": "s", "GloVe-100": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1), sharey=False)
    rng = np.random.default_rng(0)
    for ax, a in zip(axes, (0.05, 0.10)):
        sub = df[np.isclose(df.alpha, a)]
        for i, (lab, m, r, c) in enumerate(cols):
            s = sub[(sub.method == m) & np.isclose(sub.rate, r)]
            for dname, mk in marks.items():
                ss = s[s.dataset == dname]
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(ss)), ss.viol, s=16, marker=mk, color=c,
                           edgecolors="white", linewidths=0.6, zorder=3,
                           label=dname if i == 3 else None)
        ax.set_xticks(range(len(cols)), [c[0] for c in cols])
        ax.grid(axis="x", visible=False)
        ax.set_yscale("log")
        ax.set_ylim(0.015, 0.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.4])
        ax.axhline(a, color=C_REF, lw=1.0, ls=(0, (5, 3)), zorder=1.5)
        ax.text(-0.45, a * 1.06, f"$\\alpha$ = {a:.0%}", color=INK2, fontsize=6.5, va="bottom")
        ax.set_title(f"Allowed violation rate $\\alpha$ = {a:.0%} ({sub[sub.method == 'static'].shape[0]} settings)",
                     loc="left")
    axes[0].set_ylabel("Achieved violation rate (log)")
    leg = axes[1].legend(title=None, loc="upper right", handletextpad=0.2)
    for h in leg.legend_handles:
        h.set_color(INK2)
    save(fig, out, "fig6_overview")
    return df


# ----------------------------------------------------------------------------- figure 7
def fig_audit_keys(out):
    """Achieved ACI violation (5% audits) with a less vs more accurate audit answer key."""
    cases = [
        ("SIFT1M topic, $R_t$ 0.90, $\\alpha$ 5%", "sift1m", "topic_shift_c20",
         "k50_ef1024_seen-topic_shift_c20_auditef256", "k50_ef1024_seen-topic_shift_c20", 0.90, 0.05,
         "ef 256", "ef 1024"),
        ("SIFT1M topic, $R_t$ 0.95, $\\alpha$ 5%", "sift1m", "topic_shift_c20",
         "k50_ef1024_seen-topic_shift_c20_auditef256", "k50_ef1024_seen-topic_shift_c20", 0.95, 0.05,
         "ef 256", "ef 1024"),
        ("GloVe test, $R_t$ 0.80, $\\alpha$ 5%", "glove100", "test",
         "k50_ef1024_lowt", "k50_ef1024_auditexact_lowt", 0.80, 0.05, "ef 1024", "exact"),
        ("GloVe test, $R_t$ 0.80, $\\alpha$ 10%", "glove100", "test",
         "k50_ef1024_lowt", "k50_ef1024_auditexact_lowt", 0.80, 0.10, "ef 1024", "exact"),
        ("GloVe noise, $R_t$ 0.80, $\\alpha$ 10%", "glove100", "noise_ramp_0.3",
         "k50_ef1024_lowt", "k50_ef1024_auditexact_lowt", 0.80, 0.10, "ef 1024", "exact"),
        ("GloVe topic, $R_t$ 0.80, $\\alpha$ 10%", "glove100", "topic_shift_c20",
         "k50_ef1024_seen-topic_shift_c20_lowt", "k50_ef1024_seen-topic_shift_c20_auditexact_lowt", 0.80, 0.10,
         "ef 1024", "exact"),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    labels = []
    for i, (lab, ds, split, m_lo, m_hi, t, a, n_lo, n_hi) in enumerate(cases):
        y = len(cases) - 1 - i
        vals = []
        for m in (m_lo, m_hi):
            d = pd.read_csv(path(ds, split, "controller", m, "summary_mean.csv"))
            r = d[(d.method == "aci") & np.isclose(d.target, t) & np.isclose(d.alpha, a)
                  & np.isclose(d.audit_rate, 0.05)]
            vals.append(float(r.violation_rate.iloc[0]) - a)
        ax.plot(vals, [y, y], color="#c8c8c8", lw=1.4, zorder=1)
        ax.scatter([vals[0]], [y], s=24, color=C_KEY_LO, edgecolors="white", linewidths=0.8, zorder=3,
                   label="less accurate key" if i == 0 else None)
        ax.scatter([vals[1]], [y], s=24, color=C_KEY_HI, edgecolors="white", linewidths=0.8, zorder=3,
                   label="more accurate key" if i == 0 else None)
        labels.append(f"{lab}\nkeys: {n_lo} vs {n_hi}")
    ax.set_yticks(range(len(cases)), labels[::-1], fontsize=6.5)
    ax.axvline(0, color=C_REF, lw=1.0, ls=(0, (5, 3)))
    ax.set_xlabel("Achieved violation rate minus $\\alpha$ (ACI, 5% audits)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f} pts"))
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.5, len(cases) - 0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=2, handletextpad=0.1)
    save(fig, out, "fig7_audit_keys")


SWITCH: dict = {}


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/figures")
    args = ap.parse_args()
    ROOT = args.results
    os.makedirs(args.out, exist_ok=True)
    # topic-shift streams switch to unseen clusters halfway (make_shifted_queries.py, --switch 0.5)
    for ds in ("sift1m", "glove100"):
        p = path(ds, "topic_shift_c20", "controller", "k50_ef1024_seen-topic_shift_c20", "perquery.npz")
        if os.path.exists(p):
            SWITCH[(ds, "topic_shift_c20")] = len(np.load(p)["plain_ndis"]) // 2
    fig_recall_at_stop(args.out)
    fig_margin_forms(args.out)
    fig_darth_streams(args.out)
    fig_controller_streams(args.out)
    df = fig_overview(args.out)
    df.to_csv(os.path.join(args.out, "overview_settings.csv"), index=False)
    fig_audit_keys(args.out)


if __name__ == "__main__":
    main()
