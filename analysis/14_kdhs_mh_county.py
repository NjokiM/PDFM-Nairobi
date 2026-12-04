#!/usr/bin/env python3
"""
14_kdhs_mh_county.py -- Extract Kenya's ACTUAL mental-health outcome.

Finding
-------
KDHS 2022 Table 14.6C ("Depression diagnosis and treatment by county", report
page 491) reports, for all 47 counties and for women and men separately, the
percentage ever told by a healthcare provider that they have DEPRESSION OR
ANXIETY, plus the treatment rate and the unweighted case counts.

This is real mental-health data for Kenya -- unlike the IPV prevalence used
earlier as a stand-in. It is the outcome the thesis actually wants.

Critical caveat (carried into every downstream report)
------------------------------------------------------
The question is "ever been TOLD by a doctor or other healthcare worker". That
measures DIAGNOSED depression/anxiety, which conflates:
  (a) true prevalence of the condition, and
  (b) access to, and use of, diagnostic health services.
Counties with more clinics and more educated populations will look "worse".
So this is a diagnosis/awareness-adjusted indicator, NOT a population symptom
prevalence. Any map built from it inherits that bias and must say so.

Outputs (analysis/out/):
  kdhs_mh_county.csv     county x {women_pct, women_n, women_treat_pct,
                         men_pct, men_n, men_treat_pct}
  kdhs_mh_county.json    provenance + parsed totals + integrity checks
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
PDF = ROOT / "Reports" / "KDHS report2022.pdf"
TABLE_PAGE = 532          # 0-indexed page holding Table 14.6C

# county  w_pct  w_n  w_treat  w_treat_n  m_pct  m_n  m_treat  m_treat_n
ROW = re.compile(
    r"^(?P<county>[A-Za-z][A-Za-z'’/ .\-]+?)\s+"
    r"(?P<w_pct>[\d.]+)\s+(?P<w_n>[\d,]+)\s+"
    r"(?P<w_treat>\*|\([\d.]+\)|[\d.]+)\s+(?P<w_treat_n>[\d,]+)\s+"
    r"(?P<m_pct>[\d.]+)\s+(?P<m_n>[\d,]+)\s+"
    r"(?P<m_treat>\*|\([\d.]+\)|[\d.]+)\s+(?P<m_treat_n>[\d,]+)\s*$"
)

# KDHS 2022 county list, in table order, to validate the parse
EXPECTED = [
    "Mombasa", "Kwale", "Kilifi", "Tana River", "Lamu", "Taita/Taveta", "Garissa",
    "Wajir", "Mandera", "Marsabit", "Isiolo", "Meru", "Tharaka-Nithi", "Embu",
    "Kitui", "Machakos", "Makueni", "Nyandarua", "Nyeri", "Kirinyaga", "Murang’a",
    "Kiambu", "Turkana", "West Pokot", "Samburu", "Trans Nzoia", "Uasin Gishu",
    "Elgeyo/Marakwet", "Nandi", "Baringo", "Laikipia", "Nakuru", "Narok", "Kajiado",
    "Kericho", "Bomet", "Kakamega", "Vihiga", "Bungoma", "Busia", "Siaya", "Kisumu",
    "Homa Bay", "Migori", "Kisii", "Nyamira", "Nairobi City",
]


def clean_num(v: str) -> float:
    """'*' -> NaN (suppressed), '(10.0)' -> 10.0 (flagged 25-49 cases), '1,095' -> 1095."""
    if v is None:
        return np.nan
    v = v.strip()
    if v == "*":
        return np.nan
    v = v.strip("()").replace(",", "")
    try:
        return float(v)
    except ValueError:
        return np.nan


def main() -> int:
    reader = pypdf.PdfReader(str(PDF))
    text = reader.pages[TABLE_PAGE].extract_text() or ""

    rows = []
    for line in text.split("\n"):
        m = ROW.match(line.strip())
        if not m:
            continue
        d = m.groupdict()
        if d["county"].strip().lower().startswith(("county", "total", "note")):
            continue
        rows.append({
            "county": d["county"].strip(),
            "women_pct": clean_num(d["w_pct"]),
            "women_n": clean_num(d["w_n"]),
            "women_treat_pct": clean_num(d["w_treat"]),
            "women_treated_n": clean_num(d["w_treat_n"]),
            "men_pct": clean_num(d["m_pct"]),
            "men_n": clean_num(d["m_n"]),
            "men_treat_pct": clean_num(d["m_treat"]),
            "men_treated_n": clean_num(d["m_treat_n"]),
        })

    df = pd.DataFrame(rows)
    print(f"parsed {len(df)} county rows")

    # integrity: must match the published county list exactly
    got = [c.lower().replace("’", "'") for c in df["county"]]
    want = [c.lower().replace("’", "'") for c in EXPECTED]
    if got != want:
        print("!! county list mismatch")
        print("  missing:", [c for c in EXPECTED if c.lower() not in got])
        print("  extra  :", [c for c in df['county'] if c.lower() not in want])
    else:
        print("county list matches the KDHS 2022 list exactly (47 counties)")

    # published national totals for cross-check (women 4.0/n=16,716, men 3.1/n=13,652)
    w_mean = float(np.average(df["women_pct"], weights=df["women_n"].fillna(0)))
    m_mean = float(np.average(df["men_pct"], weights=df["men_n"].fillna(0)))
    print(f"weighted national mean  women={w_mean:.2f}%  men={m_mean:.2f}%  "
          f"(published: 4.0% / 3.1%)")
    print(f"total women={df['women_n'].sum():,.0f} men={df['men_n'].sum():,.0f} "
          f"(published: 16,716 / 13,652)")

    nai = df[df["county"] == "Nairobi City"].iloc[0]
    print(f"Nairobi City: women {nai['women_pct']}% (n={nai['women_n']:.0f}), "
          f"men {nai['men_pct']}% (n={nai['men_n']:.0f})")
    top = df.nlargest(5, "women_pct")[["county", "women_pct", "women_n"]]
    print("\nhighest women prevalence:\n" + top.to_string(index=False))

    df["county_key"] = (df["county"].str.lower()
                        .str.replace("’", "'", regex=False)
                        .str.replace(" ", "_", regex=False))
    df.to_csv(OUT / "kdhs_mh_county.csv", index=False)

    manifest = {
        "source": "Kenya DHS 2022, Table 14.6C (Depression diagnosis and treatment by county)",
        "pdf": str(PDF.relative_to(ROOT)),
        "pdf_page_index": TABLE_PAGE,
        "report_page": 491,
        "question": ("Percentage of women and men age 15-49 who have been told by a "
                     "healthcare provider that they have depression or anxiety"),
        "n_counties": int(len(df)),
        "national_women_pct": 4.0,
        "national_men_pct": 3.1,
        "parsed_weighted_women_pct": round(w_mean, 3),
        "parsed_weighted_men_pct": round(m_mean, 3),
        "nairobi_women_pct": float(nai["women_pct"]),
        "nairobi_men_pct": float(nai["men_pct"]),
        "temporal": "CROSS-SECTIONAL ONLY -- KDHS 2022 is a single survey wave here.",
        "caveat": ("Diagnosis-based indicator: reflects both true prevalence and access "
                   "to diagnostic services. Counties with better healthcare access will "
                   "read higher. Not a symptom-prevalence measure."),
        "suppressed_cells": int(df["women_treat_pct"].isna().sum()),
        "note_asterisk": "asterisk = fewer than 25 unweighted cases, suppressed",
        "note_parens": "parentheses = based on 25-49 unweighted cases",
    }
    (OUT / "kdhs_mh_county.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {OUT/'kdhs_mh_county.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())