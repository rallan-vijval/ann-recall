"""Build the report's LaTeX tables (bodies only) and a numbers file from the results folder.

    python scripts/paper/make_tables.py --results <path to results/> --out tables

Writes tables/t1_datasets.tex, t2_darth.tex, t3_main.tex, a_full_<stream>.tex, a_gamma.tex,
and tables/numbers.json with every number quoted in the text.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

R = None  # results root
IDX = "hnsw_faiss_M32_efc200"
EPS = 1e-6


def path(*p):
    return os.path.join(R, p[0], IDX, *p[1:])


def pct(x, d=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def num(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.0f}"


def t2i_is_text(n=10_000, seed=0):
    # Same draw as scripts/make_shifted_queries.py (make_crossmodal) in the repo.
    return np.random.default_rng(seed).random(n) < np.linspace(0.0, 1.0, n)


# Controller runs used as the main results (accurate audit keys).
MAIN = [
    # label, dataset, split, model folder, target
    ("SIFT1M, test", "sift1m", "test", "k50_ef1024", 0.95),
    ("SIFT1M, S1 noise", "sift1m", "noise_ramp_0.3", "k50_ef1024", 0.95),
    ("SIFT1M, S3 topic", "sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20", 0.95),
    ("T2I-1M, S2 image$\\to$text", "t2i1m", "crossmodal_ramp", "k50_ef1024_img_auditef4096", 0.95),
    ("GloVe-100, test", "glove100", "test", "k50_ef1024_auditexact_lowt", 0.80),
    ("GloVe-100, S1 noise", "glove100", "noise_ramp_0.3", "k50_ef1024_auditexact_lowt", 0.80),
    ("GloVe-100, S3 topic", "glove100", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20_auditexact_lowt", 0.80),
]
KEY_NAME = {"sift1m": "efSearch 1024", "t2i1m": "efSearch 4096", "glove100": "exact"}


def row(d, t, a, m, rate):
    s = d[np.isclose(d.target, t) & np.isclose(d.alpha, a) & (d.method == m) & np.isclose(d.audit_rate, rate)]
    return s.iloc[0] if len(s) else None


def table1(nums):
    lines = []
    specs = [("SIFT1M", "sift1m", "test", "k50_ef1024", "990,000", 128, "L2", "S1 noise, S3 topic"),
             ("GloVe-100", "glove100", "test", "k50_ef1024", "1,173,514", 100, "angular", "S1 noise, S3 topic"),
             ("T2I-1M", "t2i1m", "crossmodal_ramp", "k50_ef1024_img", "1,000,000", 200, "inner prod.",
              "S2 image$\\to$text")]
    nums["floors"] = {}
    for name, ds, split, model, nb, dim, metric, streams in specs:
        z = np.load(path(ds, split, "controller", model, "perquery.npz"))
        rec, nd = z["plain_recall"], z["plain_ndis"]
        if ds == "t2i1m":
            m = ~t2i_is_text()
            rec, nd = rec[m], nd[m]          # image queries: the in-distribution part
        fl = {t: float((rec < t - EPS).mean()) for t in (0.80, 0.90, 0.95, 0.99)}
        nums["floors"][ds] = fl
        nums.setdefault("full_search", {})[ds] = dict(recall=float(rec.mean()), ndis=float(nd.mean()))
        lines.append(f"{name} & {nb} & {dim} & {metric} & {rec.mean():.3f} & {nd.mean() / 1000:.1f}K & "
                     + " & ".join(pct(fl[t]) for t in (0.80, 0.90, 0.95, 0.99)) + " \\\\")
    # text queries of T2I, for the text
    z = np.load(path("t2i1m", "crossmodal_ramp", "controller", "k50_ef1024_img", "perquery.npz"))
    m = t2i_is_text()
    nums["floors"]["t2i1m_text"] = {t: float((z["plain_recall"][m] < t - EPS).mean()) for t in (0.80, 0.90, 0.95, 0.99)}
    return "\n".join(lines)


def table2(nums):
    lines = []
    nums["darth_indist"] = {}
    # SIFT and GloVe: official test queries
    for name, ds, targets in (("SIFT1M", "sift1m", (0.90, 0.95, 0.99)), ("GloVe-100", "glove100", (0.80, 0.90, 0.95))):
        s = pd.read_csv(path(ds, "test", "darth", "k50_ef1024", "summary.csv"))
        c = pd.read_csv(path(ds, "test", "contract.csv"))
        for i, t in enumerate(targets):
            dr = s[(s.method == "darth") & np.isclose(s.target, t) & (s.delta == 0)].iloc[0]
            orc = s[(s.method == "oracle") & np.isclose(s.target, t)].iloc[0]
            fm = c[(c.method == "fixed_ef_mean") & np.isclose(c.target, t)].iloc[0]
            fa = c[(c.method == "fixed_ef_alpha") & np.isclose(c.target, t)].iloc[0]
            nums["darth_indist"][f"{ds}_{t:.2f}"] = dict(
                recall=dr.mean_recall, viol=dr.violation_rate, ndis=dr.mean_ndis, oracle_ndis=orc.mean_ndis,
                floor=orc.violation_rate, fixed_mean=(fm.violation_rate, fm.mean_ndis),
                fixed_alpha=(fa.violation_rate, fa.mean_ndis))
            lab = name if i == 0 else ""
            lines.append(f"{lab} & {t:.2f} & {pct(orc.violation_rate)} & {dr.mean_recall:.3f} & "
                         f"\\textbf{{{pct(dr.violation_rate)}}} & {num(dr.mean_ndis)} & {num(orc.mean_ndis)} & "
                         f"{pct(fm.violation_rate)} & {num(fm.mean_ndis)} & {pct(fa.violation_rate)} & {num(fa.mean_ndis)} \\\\")
        lines.append("\\addlinespace")
    # T2I: image queries of the S2 stream (the model is trained on image queries)
    z = np.load(path("t2i1m", "crossmodal_ramp", "darth", "k50_ef1024_img", "perquery.npz"))
    m = ~t2i_is_text()
    for i, t in enumerate((0.90, 0.95, 0.99)):
        r = z[f"darth_t{t:.2f}_d+0.000__recall"][m]
        nd = z[f"darth_t{t:.2f}_d+0.000__ndis"][m]
        onr = z[f"oracle_t{t:.2f}__recall"][m]
        ond = z[f"oracle_t{t:.2f}__ndis"][m]
        fl = float((z["plain__recall"][m] < t - EPS).mean())
        v = float((r < t - EPS).mean())
        nums["darth_indist"][f"t2i1m_img_{t:.2f}"] = dict(recall=float(r.mean()), viol=v, ndis=float(nd.mean()),
                                                         oracle_ndis=float(ond.mean()), floor=fl)
        lab = "T2I-1M$^\\dagger$" if i == 0 else ""
        lines.append(f"{lab} & {t:.2f} & {pct(fl)} & {r.mean():.3f} & \\textbf{{{pct(v)}}} & {num(nd.mean())} & "
                     f"{num(ond.mean())} & -- & -- & -- & -- \\\\")
    # predictor quality
    nums["r2"] = {}
    for ds, model in (("sift1m", "k50_ef1024"), ("glove100", "k50_ef1024"), ("t2i1m", "k50_ef1024_img"),
                      ("sift1m_seen", "k50_ef1024_seen-topic_shift_c20")):
        meta = json.load(open(path(ds.split("_")[0], "darth_models", model, "meta.json")))
        nums["r2"][ds] = meta["validation"]
    return "\n".join(lines)


def table3(nums):
    lines = []
    nums["main"] = {}
    for label, ds, split, model, t in MAIN:
        d = pd.read_csv(path(ds, split, "controller", model, "summary_mean.csv"))
        darth = row(d, t, 0.05, "darth", 0.0)
        cells = [label, f"{t:.2f}", pct(darth.violation_rate)]
        rec = dict(darth=darth.violation_rate, darth_ndis=darth.search_ndis)
        for a in (0.05, 0.10):
            st = row(d, t, a, "static", 0.0)
            txt = pct(st.violation_rate)
            cells.append(f"\\textbf{{{txt}}}" if abs(st.violation_rate - a) <= 0.01 else txt)
            rec[f"static_{a}"] = (st.violation_rate, st.search_ndis)
            for rate in (0.01, 0.05, 0.10):
                ac = row(d, t, a, "aci", rate)
                v = ac.violation_rate
                txt = pct(v)
                if abs(v - a) <= 0.01:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
                rec[f"aci_{a}_{rate}"] = (ac.violation_rate, ac.search_ndis, ac.audit_ndis)
        st = row(d, t, 0.10, "static", 0.0)
        ac = row(d, t, 0.10, "aci", 0.05)
        cells.append(f"${100 * (ac.search_ndis / st.search_ndis - 1):+.0f}$")
        cells.append(num(ac.audit_ndis))
        nums["main"][f"{ds}_{split}"] = rec
        lines.append(" & ".join(cells) + " \\\\")
        if label.startswith("SIFT1M, S3") or label.startswith("T2I"):
            lines.append("\\addlinespace")
    return "\n".join(lines)


def full_tables(nums):
    """Appendix: one table body per stream, all targets x alpha x audit rate, accurate keys."""
    runs = [("sift1m", "test", "k50_ef1024"), ("sift1m", "noise_ramp_0.3", "k50_ef1024"),
            ("sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20"),
            ("t2i1m", "crossmodal_ramp", "k50_ef1024_img_auditef4096"),
            ("t2i1m", "crossmodal_ramp", "k50_ef1024_img"),
            ("glove100", "test", "k50_ef1024_auditexact_lowt"),
            ("glove100", "noise_ramp_0.3", "k50_ef1024_auditexact_lowt"),
            ("glove100", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20_auditexact_lowt"),
            ("glove100", "test", "k50_ef1024_lowt"),
            ("sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20_auditef256")]
    out = {}
    for ds, split, model in runs:
        d = pd.read_csv(path(ds, split, "controller", model, "summary_mean.csv"))
        lines = []
        for t in sorted(d.target.unique()):
            for a in (0.05, 0.10):
                dr = row(d, t, a, "darth", 0.0)
                st = row(d, t, a, "static", 0.0)
                cells = [f"{t:.2f}", f"{a:.2f}", f"{pct(dr.violation_rate)} / {num(dr.search_ndis)}",
                         f"{pct(st.violation_rate)} / {num(st.search_ndis)} ($\\delta$={st.delta0:g})"]
                for rate in (0.01, 0.05, 0.10):
                    ac = row(d, t, a, "aci", rate)
                    cells.append(f"{pct(ac.violation_rate)} / {num(ac.search_ndis)}")
                cold = row(d, t, a, "aci_cold", 0.05)
                cells.append(pct(cold.violation_rate))
                lines.append(" & ".join(cells) + " \\\\")
        aud = [row(d, sorted(d.target.unique())[0], 0.05, "aci", r).audit_ndis for r in (0.01, 0.05, 0.10)]
        out[f"{ds}_{split}_{model}"] = dict(body="\n".join(lines), audit=aud)
    return out


def gamma_table(nums):
    base = "k50_ef1024_seen-topic_shift_c20"
    lines = []
    nums["gamma"] = {}
    for t in (0.90, 0.95, 0.99):
        for rate in (0.01, 0.05, 0.10):
            cells = [f"{t:.2f}", f"{100 * rate:.0f}\\%"]
            ok = True
            for g, suf in ((0.03, "_gamma0.03"), (0.1, ""), (0.3, "_gamma0.3")):
                d = pd.read_csv(path("sift1m", "topic_shift_c20", "controller", base + suf, "summary_mean.csv"))
                w, c = row(d, t, 0.05, "aci", rate), row(d, t, 0.05, "aci_cold", rate)
                if w is None:
                    ok = False
                    break
                rq = w.recovery_queries
                cells.append(f"{pct(w.violation_rate)} ({pct(c.violation_rate)}) & {num(rq)}")
                nums["gamma"][f"{t}_{rate}_{g}"] = (w.violation_rate, c.violation_rate, rq)
            if ok:
                lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines)


def extra_numbers(nums):
    """Stream-level numbers quoted in the text."""
    # DARTH by fifths and halves
    nums["streams"] = {}
    for ds, split, model in (("sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20"),
                             ("sift1m", "noise_ramp_0.3", "k50_ef1024"),
                             ("t2i1m", "crossmodal_ramp", "k50_ef1024_img"),
                             ("glove100", "noise_ramp_0.3", "k50_ef1024"),
                             ("glove100", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20")):
        z = np.load(path(ds, split, "darth", model, "perquery.npz"))
        n = len(z["plain__recall"])
        res = {}
        for t in (0.80, 0.90, 0.95, 0.99):
            r = z[f"darth_t{t:.2f}_d+0.000__recall"]
            nd = z[f"darth_t{t:.2f}_d+0.000__ndis"]
            ond = z[f"oracle_t{t:.2f}__ndis"]
            h = n // 2
            res[t] = dict(viol_halves=[float((r[:h] < t - EPS).mean()), float((r[h:] < t - EPS).mean())],
                          viol_fifths=[float((r[i * n // 5:(i + 1) * n // 5] < t - EPS).mean()) for i in range(5)],
                          ndis_fifths=[float(nd[i * n // 5:(i + 1) * n // 5].mean()) for i in range(5)],
                          ratio_fifths=[float(nd[i * n // 5:(i + 1) * n // 5].mean() / ond[i * n // 5:(i + 1) * n // 5].mean())
                                        for i in range(5)],
                          ratio_halves=[float(nd[:h].mean() / ond[:h].mean()), float(nd[h:].mean() / ond[h:].mean())])
            if ds == "t2i1m":
                m = t2i_is_text()
                res[t]["text_viol"] = float((r[m] < t - EPS).mean())
                res[t]["img_viol"] = float((r[~m] < t - EPS).mean())
                res[t]["text_ratio"] = float(nd[m].mean() / ond[m].mean())
                res[t]["img_ratio"] = float(nd[~m].mean() / ond[~m].mean())
        nums["streams"][f"{ds}_{split}"] = res
    # recovery after the topic switch (SIFT, accurate key)
    d = pd.read_csv(path("sift1m", "topic_shift_c20", "controller", "k50_ef1024_seen-topic_shift_c20", "summary_mean.csv"))
    nums["recovery"] = d[d.method == "aci"][["target", "alpha", "audit_rate", "recovery_queries"]].values.tolist()
    # speedup versus a full search
    nums["speedup"] = {}
    for ds, split, model, t in (("sift1m", "test", "k50_ef1024", 0.95), ("t2i1m", "crossmodal_ramp", "k50_ef1024_img_auditef4096", 0.95),
                                ("glove100", "test", "k50_ef1024_auditexact_lowt", 0.80)):
        d = pd.read_csv(path(ds, split, "controller", model, "summary_mean.csv"))
        z = np.load(path(ds, split, "controller", model, "perquery.npz"))
        plain = float(z["plain_ndis"].mean())
        res = {}
        for m, rate in (("darth", 0.0), ("static", 0.0), ("aci", 0.01), ("aci", 0.05), ("aci", 0.10)):
            for a in (0.05, 0.10):
                r = row(d, t, a, m, rate)
                res[f"{m}_{rate}_{a}"] = dict(search=plain / r.search_ndis, total=plain / r.total_ndis)
        nums["speedup"][f"{ds}_{split}"] = res
    # T2I key accuracy
    z = np.load(path("t2i1m", "crossmodal_ramp", "controller", "k50_ef1024_img", "perquery.npz"))
    m = t2i_is_text()
    kr = z["audit_key_recall"]
    nums["t2i_key1024"] = dict(text_mean=float(kr[m].mean()), img_mean=float(kr[~m].mean()),
                               text_below95=float((kr[m] < 0.95 - EPS).mean()),
                               text_below99=float((kr[m] < 0.99 - EPS).mean()))
    for ds, split, model in (("glove100", "test", "k50_ef1024_lowt"), ("sift1m", "topic_shift_c20", "k50_ef1024_seen-topic_shift_c20_auditef256")):
        z = np.load(path(ds, split, "controller", model, "perquery.npz"))
        if "audit_key_recall" in z:
            nums.setdefault("key_recall", {})[f"{ds}_{model}"] = float(z["audit_key_recall"].mean())


def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    R = args.results
    os.makedirs(args.out, exist_ok=True)
    nums = {}
    write = lambda name, s: open(os.path.join(args.out, name), "w").write(s + "\n")
    write("t1_datasets.tex", table1(nums))
    write("t2_darth.tex", table2(nums))
    write("t3_main.tex", table3(nums))
    write("a_gamma.tex", gamma_table(nums))
    full = full_tables(nums)
    for k, v in full.items():
        write(f"a_full_{k}.tex", v["body"])
    nums["audit_per_query"] = {k: v["audit"] for k, v in full.items()}
    extra_numbers(nums)
    json.dump(nums, open(os.path.join(args.out, "numbers.json"), "w"), indent=1, default=float)
    print("wrote", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()
