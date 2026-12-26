"""Probability-weighted ratings for the open-weight sweep judges (Phase R4a).

Protocol: docs/arr2027/locobench/R4_PROTOCOL_20261225.md (frozen before any call).

One call per response and prompt (G-Eval, truth-aware), the sweep's prompt and request
parameters plus token logprobs. The rating is parsed as in the sweep; the weighted score is
sum_k k p_k over the digits 1-5 at the token that emits the parsed digit.

    .venv/bin/python scripts/locobench_logprob_judges.py probe
    .venv/bin/python scripts/locobench_logprob_judges.py run --judges <tags passing the probe>
    .venv/bin/python scripts/locobench_logprob_judges.py analyze
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "src"))
import run_judge_sweep as SW  # noqa: E402

OUT = os.path.join(REPO, "results", "locobench_logprob_20261225")
PAPER = os.path.join(REPO, "docs", "arr2027", "locobench")
JUDGES = ("gpt-oss-120b", "deepseek-v4.1-flash-think", "glm-5.3", "nemotron-3-ultra-think",
          "inkling-2-small", "muse-spark-open", "llama-3.3-70b")
PROMPTS = ("geval", "absverd")
PROBE_FAMILY = "f009"
TOP = 20
SEED = 20261225
FLIPS = 10_000
BANDS = (0.01, 0.05, 0.1)  # post-hoc tie bands in rating points (protocol amendment)
MIN_COVERAGE = 0.95  # protocol: a judge x prompt is reported if >= 95% of responses have a readout
_LOCK = threading.Lock()


def path_for(proto, tag):
    return os.path.join(OUT, f"{proto}__{tag}.jsonl")


def make_call(judge, max_tokens, timeout):
    url, headers, defaults = SW.endpoint(judge)
    headers = {**headers, "Content-Type": "application/json"}

    def call(prompt):
        body = {**defaults, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, **judge.get("params", {}),
                "logprobs": True, "top_logprobs": TOP}
        t0 = time.time()
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    r = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(5 * 2 ** attempt)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        u = r.get("usage") or {}
        lp = (ch.get("logprobs") or {}).get("content") or []
        return {"content": msg.get("content") or "", "logprobs": lp,
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "finish": ch.get("finish_reason"), "seconds": round(time.time() - t0, 2)}
    return call


def _digit(tok):
    s = re.sub(r"[\s\[\]*]", "", tok or "")
    return int(s) if s in {"1", "2", "3", "4", "5"} else None


def readout(logprobs, rating):
    """(weighted score, p over 1..5) at the last token emitting the parsed digit, else None."""
    if rating is None:
        return None
    for t in reversed(logprobs):
        if _digit(t.get("token")) != rating:
            continue
        mass = defaultdict(float)
        alts = t.get("top_logprobs") or []
        for a in alts:
            d = _digit(a.get("token"))
            if d is not None:
                mass[d] += math.exp(a["logprob"])
        if not alts:  # no alternatives returned: only the chosen token's probability is known
            return None
        if rating not in mass:  # the chosen token missing from its own alternatives
            mass[rating] += math.exp(t["logprob"])
        z = sum(mass.values())
        p = {k: mass.get(k, 0.0) / z for k in range(1, 6)}
        return sum(k * v for k, v in p.items()), p
    return None


def rows(path):
    return SW.rows(path) if os.path.exists(path) else []


def run_jobs(tags, iids, workers, max_tokens, timeout, max_attempts=3):
    SW.load_env()
    J = SW.judges()
    items, _ = SW.load_split("test")
    os.makedirs(OUT, exist_ok=True)
    work = []
    for tag in tags:
        assert J[tag]["endpoint"] in ("cb", "rits"), f"{tag}: open-weight judges only"
        call = make_call(J[tag], max_tokens, timeout)
        for proto in PROMPTS:
            prev = rows(path_for(proto, tag))
            done = {r["key"][0] for r in prev if r.get("ok")}
            fails = Counter(r["key"][0] for r in prev if not r.get("ok"))
            todo = [i for i in iids if i not in done and fails[i] < max_attempts]
            print(f"{tag} {proto}: {len(todo)} to run", flush=True)
            work += [(tag, proto, call, i) for i in todo]

    def one(w):
        tag, proto, call, iid = w
        try:
            res = call(SW.prompt_for(proto, {"iid": iid}, items))
            ans, how = SW.parse(proto, res["content"])
            ro = readout(res["logprobs"], ans)
            row = {"key": [iid, 0], "ok": ans is not None, "rating": ans, "parse": how,
                   "weighted": ro[0] if ro else None, "p": ro[1] if ro else None,
                   "n_logprob_tokens": len(res["logprobs"]), "tail": res["content"][-200:],
                   **{k: v for k, v in res.items() if k not in ("content", "logprobs")}}
        except Exception as e:  # noqa: BLE001 - logged, retried on resume
            row = {"key": [iid, 0], "ok": False, "error": str(e)[:300]}
        with _LOCK, open(path_for(proto, tag), "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    work.sort(key=lambda w: (w[3], w[0], w[1]))  # interleave judges
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, _row in enumerate(ex.map(one, work), 1):
            if k % 200 == 0 or k == len(work):
                print(f"  {k}/{len(work)} done", flush=True)


def probe_ids():
    items, _ = SW.load_split("test")
    return sorted(i for i in items if f"-{PROBE_FAMILY}-" in i)[:3]


def cmd_probe(a):
    ids = probe_ids()
    run_jobs(JUDGES, ids, a.workers, a.max_tokens, a.timeout)
    verdict = {}
    for tag in JUDGES:
        rs = [r for p in PROMPTS for r in rows(path_for(p, tag)) if r["key"][0] in ids]
        ok = [r for r in rs if r.get("ok")]
        ro = [r for r in ok if r.get("weighted") is not None]
        pmax = [max(r["p"].values()) for r in ro]
        passed = len(ro) >= 5 and any(x < 0.99 for x in pmax)
        verdict[tag] = dict(calls=len(rs), ok=len(ok), readouts=len(ro),
                            pmax=[round(x, 3) for x in pmax], passed=passed,
                            errors=[r.get("error") for r in rs if not r.get("ok")][:2])
        print(f"{tag:28s} calls {len(rs)} ok {len(ok)} readouts {len(ro)} "
              f"pmax {verdict[tag]['pmax']} -> {'PASS' if passed else 'FAIL'}")
    json.dump(dict(probe_ids=ids, verdict=verdict), open(os.path.join(OUT, "probe.json"), "w"),
              indent=1)


def cmd_run(a):
    probe = json.load(open(os.path.join(OUT, "probe.json")))["verdict"]
    bad = [t for t in a.judges if not probe[t]["passed"]]
    assert not bad, f"judges failed the probe: {bad}"
    items, _ = SW.load_split("test")
    run_jobs(a.judges, sorted(items), a.workers, a.max_tokens, a.timeout)


# ---------------------------------------------------------------------------
# Analysis (no calls)
# ---------------------------------------------------------------------------

def weighted_scores(proto, tag):
    v = {}
    for r in rows(path_for(proto, tag)):
        if r.get("ok") and r.get("weighted") is not None:
            v[r["key"][0]] = r["weighted"]
    return v


def paired_joint(a_out, b_out, ladders, fam2c):
    """Joint pass a - b on the increasing ladders both decide; question-cluster bootstrap and
    sign-flip permutation over clusters."""
    import locobench_reference as R
    ja, jb = R.joint_pass(a_out), R.joint_pass(b_out)
    per = defaultdict(lambda: [0.0, 0.0, 0])
    for lad in ladders:
        k = (lad["ladder_id"], 0, 1)
        x, y = ja(lad, k), jb(lad, k)
        if x is None or y is None:
            continue
        c = per[fam2c[lad["family_id"]]]
        c[0] += float(x); c[1] += float(y); c[2] += 1
    cl = sorted(per)
    na = np.array([per[c][0] for c in cl]); nb = np.array([per[c][1] for c in cl])
    d = np.array([per[c][2] for c in cl])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(cl), size=(5000, len(cl)))
    W = np.stack([np.bincount(x, minlength=len(cl)) for x in idx])
    diff = 100 * (W @ (na - nb)) / (W @ d)
    flips = rng.choice([-1, 1], size=(FLIPS, len(cl)))
    obs = (na - nb).sum()
    p = (np.sum(np.abs(flips @ (na - nb)) >= abs(obs) - 1e-12) + 1) / (FLIPS + 1)
    return dict(a=100 * na.sum() / d.sum(), b=100 * nb.sum() / d.sum(), diff=100 * obs / d.sum(),
                lo=float(np.quantile(diff, .025)), hi=float(np.quantile(diff, .975)),
                p=float(p), ladders=int(d.sum()), clusters=len(cl))


def decide_band(val, ladders, band):
    """Pair outcomes with an absolute tie band on the rating scale (post-hoc sensitivity)."""
    import locobench_reference as R
    out = {}
    for lad, i, j in R.pair_keys(ladders):
        a, b = val.get(lad["item_ids"][i]), val.get(lad["item_ids"][j])
        if a is None or b is None:
            continue
        out[(lad["ladder_id"], i, j)] = "t" if abs(b - a) <= band else ("r" if b > a else "f")
    return out


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, last = {}, 0.0
    for j, k in enumerate(order):
        last = max(last, min(1.0, (len(order) - j) * ps[k]))
        out[k] = last
    return out


def cmd_analyze(_a):
    import locobench_reference as R
    import locobench_review_extras as X
    res = R.compute()
    ladders, S, boot = res["ladders"], res["S"], res["boot"]
    fam2c, _ = R.clusters(res["items"], None)
    probe = json.load(open(os.path.join(OUT, "probe.json")))
    out = {"probe": probe["verdict"], "rows": {}}
    ps = {}
    n_items = len({i for lad in ladders for i in lad["item_ids"]})
    for tag in JUDGES:
        if not probe["verdict"][tag]["passed"]:
            continue
        for proto in PROMPTS:
            val = weighted_scores(proto, tag)
            cov = len(val) / n_items
            sat = [max(r["p"].values()) >= 0.99 for r in rows(path_for(proto, tag))
                   if r.get("ok") and r.get("p")]
            row = dict(coverage=100 * cov, saturated=100 * float(np.mean(sat)) if sat else None)
            if cov < MIN_COVERAGE:
                row["reported"] = False
                out["rows"][f"{proto}:{tag}"] = row
                continue
            dec = R.decide_single(val.get, ladders)
            row.update(reported=True, measures=X.measures(boot, ladders, dec, val),
                       rates=R.rates(dec, ladders))
            row["vs_sampled"] = paired_joint(dec, S[f"sw:{proto}:{tag}"], ladders, fam2c)
            row["vs_lcs_oss"] = paired_joint(dec, S["lcsoss"], ladders, fam2c)
            row["vs_lcs_gpt"] = paired_joint(dec, S["lcsgpt"], ladders, fam2c)
            # Post hoc (protocol amendment): weighted differences below a band count as ties.
            row["band"] = {}
            for band in BANDS:
                bd = decide_band(val, ladders, band)
                row["band"][str(band)] = dict(
                    rates=R.rates(bd, ladders),
                    vs_sampled=paired_joint(bd, S[f"sw:{proto}:{tag}"], ladders, fam2c))
            ps[f"{proto}:{tag}"] = row["vs_sampled"]["p"]
            out["rows"][f"{proto}:{tag}"] = row
    for k, v in holm(ps).items():
        out["rows"][k]["vs_sampled"]["p_holm"] = v
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=1, default=float)
    write_paper(out, res)


def nz(x):
    """Rounded integer without a '-0'."""
    v = round(x)
    return f"{0 if v == 0 else v:d}"


def write_paper(out, res):
    """Macros (\\lp...), the appendix table and REPORT.md."""
    from locobench_model_names import SWEEP_NAMES
    import locobench_review_extras as X
    L = ["% Generated by scripts/locobench_logprob_judges.py -- do not edit."]
    m = lambda k, v: L.append(f"\\newcommand{{\\lp{k}}}{{{v}}}")  # noqa: E731
    rep = {k: v for k, v in out["rows"].items() if v.get("reported")}
    passed = [t for t in JUDGES if out["probe"][t]["passed"]]
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven"]
    m("JudgesRun", len(passed)); m("JudgesRunWord", words[len(passed)])
    m("JudgesFailedWord", words[len(JUDGES) - len(passed)])
    m("JudgesFailedNames", ", ".join(SWEEP_NAMES[t] for t in JUDGES if t not in passed) or "none")
    if rep:
        j = {k: v["measures"]["joint"][0] for k, v in rep.items()}
        d = {k: v["vs_sampled"]["diff"] for k, v in rep.items()}
        g = {k: v["vs_lcs_oss"]["diff"] for k, v in rep.items()}
        m("JointMin", f"{min(j.values()):.0f}"); m("JointMax", f"{max(j.values()):.0f}")
        best = max(j, key=j.get)
        m("BestName", f"{SWEEP_NAMES[best.split(':', 1)[1]]}, "
                      f"{'G-Eval' if best.startswith('geval') else 'truth-aware'}")
        m("BestJoint", f"{j[best]:.0f}")
        m("BestGapOss", nz(-g[best]))
        m("DiffMin", f"{min(d.values()):+.0f}"); m("DiffMax", f"{max(d.values()):+.0f}")
        m("GapOssMin", nz(-max(g.values())))
        m("GapOssMax", nz(-min(g.values())))
        m("SatThreshold", "0.99")
        m("SigUp", sum(1 for v in rep.values() if v["vs_sampled"]["p_holm"] < .05
                       and v["vs_sampled"]["diff"] > 0))
        m("SigDown", sum(1 for v in rep.values() if v["vs_sampled"]["p_holm"] < .05
                         and v["vs_sampled"]["diff"] < 0))
        m("Contrasts", len(rep))
        m("BandMain", "0.05")
        for k, v in rep.items():
            tg = ("Geval" if k.startswith("geval") else "Truth") + "".join(
                w.title() for w in re.split(r"[^a-z]+", k.split(":", 1)[1]) if w)
            b = v["band"]["0.05"]
            m(f"{tg}Joint", f"{v['measures']['joint'][0]:.0f}")
            m(f"{tg}JointLo", f"{v['measures']['joint'][1]:.0f}")
            m(f"{tg}JointHi", f"{v['measures']['joint'][2]:.0f}")
            m(f"{tg}Kept", f"{v['measures']['inv'][0]:.0f}")
            m(f"{tg}Sampled", f"{v['vs_sampled']['b']:.0f}")
            m(f"{tg}Diff", f"{v['vs_sampled']['diff']:+.0f}")
            m(f"{tg}DiffLo", f"{v['vs_sampled']['lo']:+.0f}")
            m(f"{tg}DiffHi", f"{v['vs_sampled']['hi']:+.0f}")
            m(f"{tg}P", f"{v['vs_sampled']['p_holm']:.3f}")
            m(f"{tg}BandJoint", f"{b['rates']['joint']:.0f}")
            m(f"{tg}BandKept", f"{b['rates']['inv_kept']:.0f}")
            m(f"{tg}BandDiff", f"{b['vs_sampled']['diff']:+.0f}")
            m(f"{tg}BandDiffLo", f"{b['vs_sampled']['lo']:+.0f}")
            m(f"{tg}BandDiffHi", f"{b['vs_sampled']['hi']:+.0f}")
            m(f"{tg}GapOss", nz(-v["vs_lcs_oss"]["diff"]))
            m(f"{tg}Sat", f"{v['saturated']:.0f}")
        sat = [v["saturated"] for v in rep.values() if v["saturated"] is not None]
        m("SatMin", f"{min(sat):.0f}"); m("SatMax", f"{max(sat):.0f}")
        kept = {k: v["measures"]["inv"][0] for k, v in rep.items()}
        m("KeptMin", f"{min(kept.values()):.0f}"); m("KeptMax", f"{max(kept.values()):.0f}")
        sep = {k: v["measures"]["sep"][0] for k, v in rep.items()}
        m("SepMin", f"{min(sep.values()):.0f}"); m("SepMax", f"{max(sep.values()):.0f}")
    # Appendix table: per judge x prompt, the sampled (reported) readout, the weighted readout,
    # and the weighted readout with the post-hoc tie band.
    fc = res["fig_ci"]
    band = "0.05"
    T = ["% Generated by scripts/locobench_logprob_judges.py -- do not edit by hand.",
         r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Prompt & Readout & Joint & Kept & Sep. & $\Delta$ joint \\", r"\midrule"]
    first = True
    for tag in JUDGES:
        for proto in PROMPTS:
            v = out["rows"].get(f"{proto}:{tag}")
            if v is None:
                continue
            if not first:
                T.append(r"\addlinespace[2pt]")
            first = False
            plab = f"{SWEEP_NAMES[tag]}, " + ("G-Eval" if proto == "geval" else "truth-aware")
            if not v.get("reported"):
                T.append(f"{plab} & \\multicolumn{{5}}{{l}}{{readout on {v['coverage']:.0f}\\% "
                         r"of responses}} \\")
                continue
            sm, ms, vs = fc[f"sw:{proto}:{tag}"], v["measures"], v["vs_sampled"]
            b = v["band"][band]
            star = r"$^\ast$" if vs["p_holm"] < .05 else ""
            T.append(f"{plab} & sampled, 3 calls & {X.ci(sm['joint'])} & {sm['inv'][0]:.0f} & "
                     f"{sm['sep'][0]:.0f} & -- \\\\")
            T.append(f" & weighted, 1 call & {X.ci(ms['joint'])} & {ms['inv'][0]:.0f} & "
                     f"{ms['sep'][0]:.0f} & {vs['diff']:+.0f} [{vs['lo']:+.0f}, {vs['hi']:+.0f}]"
                     f"{star} \\\\")
            bv = b["vs_sampled"]
            T.append(f" & weighted, ties $\\le${band} & {b['rates']['joint']:.0f} & "
                     f"{b['rates']['inv_kept']:.0f} & -- & {bv['diff']:+.0f} "
                     f"[{bv['lo']:+.0f}, {bv['hi']:+.0f}] \\\\")
    failed = [SWEEP_NAMES[t] for t in JUDGES if not out["probe"][t]["passed"]]
    T += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Probability-weighted ratings} (\%). \emph{Sampled}: the reported "
          r"setting of Figure~\ref{fig:ref-main}, the mean of three sampled digits. "
          r"\emph{Weighted}: one new call per response, rated by the probability-weighted mean "
          r"of the digits 1--5 at the answer token (top-20 token probabilities, renormalized), "
          r"with the paper's tie rule. \emph{Ties $\le$" + band + r"}: post hoc, weighted "
          r"differences of at most " + band + r" rating points count as ties. Joint with 95\% "
          r"question-cluster intervals; Sep.\ is separation; $\Delta$ joint: minus sampled, on "
          r"the same ladders, paired interval; $^\ast$Holm-adjusted sign-flip $p<0.05$."
          + (f" Not run: {', '.join(failed)}, whose answer token had probability of at least 0.99 on "
             "every probe call." if failed else "") + "}",
          r"\label{tab:logprob}", r"\end{table*}"]
    open(os.path.join(PAPER, "tab_logprob.tex"), "w").write("\n".join(T) + "\n")
    for k, v in rep.items():
        tg = ("Geval" if k.startswith("geval") else "Truth") + "".join(
            w.title() for w in re.split(r"[^a-z]+", k.split(":", 1)[1]) if w)
        m(f"{tg}Sep", f"{v['measures']['sep'][0]:.0f}")
        m(f"{tg}SampledSep", f"{fc['sw:' + k]['sep'][0]:.0f}")
        m(f"{tg}SampledKept", f"{fc['sw:' + k]['inv'][0]:.0f}")
    m("ProbeCalls", sum(out["probe"][t]["calls"] for t in JUDGES))
    m("ProbeCallsPer", out["probe"][JUDGES[0]]["calls"])
    open(os.path.join(PAPER, "numbers_logprob.tex"), "w").write("\n".join(L) + "\n")
    lines = ["# Probability-weighted ratings (R4a): results", "",
             "Protocol: docs/arr2027/locobench/R4_PROTOCOL_20261225.md", ""]
    for k, v in out["rows"].items():
        lines.append(f"## {k}: coverage {v['coverage']:.1f}%, saturated {v['saturated']}")
        if v.get("reported"):
            for c in ("vs_sampled", "vs_lcs_oss", "vs_lcs_gpt"):
                x = v[c]
                lines.append(f"- {c}: a {x['a']:.1f} b {x['b']:.1f} diff {x['diff']:+.1f} "
                             f"[{x['lo']:+.1f}, {x['hi']:+.1f}] p {x['p']:.4f}"
                             + (f" Holm {x['p_holm']:.4f}" if "p_holm" in x else "")
                             + f" ({x['ladders']} ladders)")
            ms = v["measures"]
            lines.append("- measures: " + ", ".join(f"{s} {ms[s][0]:.1f}" for s in ms))
            for band, b in v["band"].items():
                r, x = b["rates"], b["vs_sampled"]
                lines.append(f"- post hoc band {band}: joint {r['joint']:.1f} rise {r['inc_rise']:.1f} "
                             f"kept {r['inv_kept']:.1f}; vs sampled {x['diff']:+.1f} "
                             f"[{x['lo']:+.1f}, {x['hi']:+.1f}] p {x['p']:.4f}")
    open(os.path.join(OUT, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "run"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--max-tokens", type=int, default=16000)
        p.add_argument("--timeout", type=int, default=900)
        if name == "run":
            p.add_argument("--judges", nargs="+", required=True)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"probe": cmd_probe, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
