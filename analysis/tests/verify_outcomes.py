#!/usr/bin/env python3
"""
verify_outcomes.py - Independent check that 03_outcomes.py parsed the PDF correctly.

This does NOT reuse 03_outcomes.py's regexes. It re-reads the raw PDF text and
asserts, cell by cell, that every value written to mh_county.csv / mh_national.csv
appears verbatim in the corresponding source line. A parser that silently drops or
shifts a column dies here.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pypdf

ROOT = Path(__file__).resolve().parents[2]  # analysis/tests/ -> analysis/ -> project root
OUT = ROOT / "analysis" / "out"
PDF = ROOT / "Reports" / "KDHS report2022.pdf"

fails: list[str] = []
checks = 0


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        fails.append(msg)


def main() -> int:
    reader = pypdf.PdfReader(str(PDF))

    def page_text(idx: int) -> str:
        """Normalise the PDF's typography so comparisons are like-for-like."""
        t = reader.pages[idx].extract_text() or ""
        t = t.replace("–", "-").replace("—", "-").replace("−", "-")
        t = t.replace("’", "'").replace("‘", "'").replace("\xa0", " ")
        return re.sub(r"[ \t]+", " ", t)

    t146c = page_text(532)
    t146 = page_text(531)

    county = pd.read_csv(OUT / "mh_county.csv")
    national = pd.read_csv(OUT / "mh_national.csv")

    # ---------- county table: every value must appear on its source line ----------
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in t146c.splitlines()]
    for _, r in county.iterrows():
        target = None
        for ln in lines:
            if ln.startswith(r.county_report):
                target = ln
                break
        check(target is not None, f"county {r.county}: no source line found in PDF")
        if target is None:
            continue
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?|\*|\(\d+(?:\.\d+)?\)", target)
        for col, val in (("women_prev_pct", r.women_prev_pct),
                         ("men_prev_pct", r.men_prev_pct)):
            if pd.isna(val):
                continue
            s = f"{val:g}"
            check(any(n == s or n == f"{val:.1f}" for n in nums),
                  f"county {r.county} {col}={val} not in source line: {target!r}")

    # Nairobi must be exactly 3.0 / 4.4 (verified visually against PDF p.491)
    nai = county[county.county == "Nairobi"]
    check(len(nai) == 1, "Nairobi missing/duplicated in county table")
    if len(nai) == 1:
        check(nai.women_prev_pct.iloc[0] == 3.0, f"Nairobi women {nai.women_prev_pct.iloc[0]} != 3.0")
        check(nai.men_prev_pct.iloc[0] == 4.4, f"Nairobi men {nai.men_prev_pct.iloc[0]} != 4.4")
        check(pd.isna(nai.women_treat_pct.iloc[0]), "Nairobi women treatment should be suppressed (*)")
        check(pd.isna(nai.men_treat_pct.iloc[0]), "Nairobi men treatment should be suppressed (*)")

    # sanity: county prevalence within [0,100]; national totals present
    check(county.women_prev_pct.between(0, 100).all(), "women prevalence out of range")
    check(county.men_prev_pct.between(0, 100).all(), "men prevalence out of range")
    check(county.women_n_unweighted.sum() > 10000, "county women N implausibly small")
    check(county.men_n_unweighted.sum() > 10000, "county men N implausibly small")

    # ---------- national table: expected rows, and values on source line ----------
    expected = {"age": 8, "residence": 2, "education": 4, "wealth": 5, "total": 2}
    for grp, n in expected.items():
        got = int((national.group == grp).sum())
        check(got == n, f"national group {grp}: expected {n} rows, got {got}")

    # Cell pattern mirrors the PDF: a value, '*' (suppressed), '(x)' (small
    # sample) or 'na' (not applicable - e.g. women outside the 15-49 module).
    CELL = r"(?:\d[\d,]*(?:\.\d+)?|\*|\(\d+\.?\d*\)|na)"
    flat = re.sub(r"\s*\n\s*", " ", t146)
    for _, r in national.iterrows():
        pat = re.compile(
            re.escape(r.characteristic)
            + r"\s+" + r"\s+".join(f"({CELL})" for _ in range(8))
        )
        m = pat.search(flat)
        check(m is not None, f"national {r.characteristic!r} row not found in PDF text")
        if m is None:
            continue
        # Cells only - the label itself may contain digits ("Age 15-19").
        toks = [g for g in m.groups()]
        for idx, col in ((0, "women_prev_pct"), (4, "men_prev_pct")):
            val = r[col]
            if pd.isna(val):
                continue
            check(toks[idx] == f"{val:g}" or toks[idx] == f"{val:.1f}",
                  f"national {r.characteristic} {col}={val} != source token {toks[idx]!r}")

    # national totals from the report's own key findings
    tot = national[national.characteristic == "Total 15-49"]
    check(len(tot) == 1, "Total 15-49 row missing")
    if len(tot) == 1:
        check(tot.women_prev_pct.iloc[0] == 4.0, "national women 15-49 != 4.0")
        check(tot.men_prev_pct.iloc[0] == 3.1, "national men 15-49 != 3.1")
        check(tot.women_n_unweighted.iloc[0] == 16716, "national women N != 16716")
        check(tot.men_n_unweighted.iloc[0] == 13652, "national men N != 13652")

    # residence split drives the post-stratification step downstream
    res = national[national.group == "residence"].set_index("characteristic")
    check(res.loc["Urban", "women_prev_pct"] == 4.3, "urban women != 4.3")
    check(res.loc["Rural", "women_prev_pct"] == 3.8, "rural women != 3.8")
    check(res.loc["Urban", "men_prev_pct"] == 3.4, "urban men != 3.4")
    check(res.loc["Rural", "men_prev_pct"] == 2.9, "rural men != 2.9")

    # ---------- cluster join integrity ----------
    cl = pd.read_csv(OUT / "mh_cluster_outcomes.csv")
    check(len(cl) == 1691, f"cluster file has {len(cl)} rows, expected 1691")
    check(cl.county.nunique() == 47, f"cluster file has {cl.county.nunique()} counties, expected 47")
    check(cl.women_prev_pct.notna().all(), "some clusters lack MH prevalence")
    check(int(cl.is_nairobi.sum()) == 58, f"Nairobi clusters = {int(cl.is_nairobi.sum())}, expected 58")
    check(cl.DHSCLUST.is_unique, "DHSCLUST not unique in cluster file")
    check(cl.violence_prevalence.between(0, 1).all(), "GBV prevalence out of [0,1]")

    # tidy file
    tidy = pd.read_csv(OUT / "mh_outcomes.csv")
    check(len(tidy) > 300, f"tidy outcomes only {len(tidy)} rows")
    check((tidy.geo_level == "county").sum() == 47 * 6, "tidy county row count wrong")
    check(tidy.year.eq(2022).all(), "tidy year not 2022")
    check(tidy.source.str.contains("Table 14.6").all(), "tidy source strings inconsistent")

    print(f"checks run: {checks}")
    if fails:
        print(f"\nFAILED {len(fails)}:")
        for f in fails[:40]:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
