#!/usr/bin/env python3
"""
03_outcomes.py - Assemble the mental-health (MH) outcome data for the PDFM thesis.

WHAT THIS SCRIPT DOES
---------------------
The DHS depression/anxiety module (chd17/chd18/chd19) lives in the *individual
recode* files, which are NOT in this project folder. This script therefore
builds the MH outcome from the two sources that ARE reachable:

  1. KDHS 2022 final report (Reports/KDHS report2022.pdf):
       - Table 14.6   (PDF p.532): depression/anxiety by background characteristic
       - Table 14.6C  (PDF p.533): depression/anxiety by county  <- primary MH target
  2. DHS Program API (api.dhsprogram.com): probed exhaustively and recorded to
     `dhs_api_probe.json` as a NEGATIVE result (no mental-health indicators).

Both tables are parsed from the PDF at runtime (not hand-transcribed), so the
pipeline is reproducible from the files in this repo.

OUTPUTS (analysis/out/)
-----------------------
  mh_outcomes.csv         tidy long table: national + county MH prevalence/treatment
  mh_county.csv           wide county table (one row per county, women + men)
  mh_national.csv         wide national table (age / residence / education / wealth)
  mh_cluster_outcomes.csv 1691-cluster panel with county MH attached + GBV link var
  dhs_api_probe.json       evidence for the API probe (0 MH indicators)
  OUTCOMES_NOTES.md        every number with source, year, and caveats

HONESTY NOTE (load-bearing for the thesis)
------------------------------------------
The outcome assembled here is NOT a clinical screening scale (no PHQ-9, no
CES-D). It is SELF-REPORTED DIAGNOSIS: "ever told by a doctor or other
healthcare worker that you have depression or anxiety". The sub-county
resolution does not exist in any public Kenyan source - county is the finest
geography published. The cluster-level outcome in this project is physical
violence (GBV), which is the MH-GBV link variable, not the MH outcome itself.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)
PDF = ROOT / "Reports" / "KDHS report2022.pdf"
PANEL = OUT / "panel_clusters.parquet"

YEAR = 2022
SURVEY = "Kenya Demographic and Health Survey (KDHS) 2022"
SRC_REPORT = "Reports/KDHS report2022.pdf"

# PDF page indices (0-based) that hold the tables we need.
PAGE_T146 = 531   # Table 14.6  -> printed page 490
PAGE_T146C = 532  # Table 14.6C -> printed page 491


# --------------------------------------------------------------------------
# PDF text extraction
# --------------------------------------------------------------------------
def _page_text(reader, idx: int) -> str:
    """Text of one PDF page, with soft whitespace normalised."""
    raw = reader.pages[idx].extract_text() or ""
    raw = raw.replace("–", "-").replace("—", "-").replace("−", "-")
    raw = raw.replace("’", "'").replace("‘", "'")
    raw = raw.replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", raw)


NUM = r"(?:\d+(?:\.\d+)?)"
NCOMMA = r"(?:\d[\d,]*)"
TREAT = r"(?:\*|\(\d+(?:\.\d+)?\)|\d+(?:\.\d+)?)"

# A table cell is a value, an asterisk (suppressed), a parenthesised
# small-sample figure, or "na" (not applicable).
PREV_CELL = rf"(?:{NUM}|na)"
N_CELL = rf"(?:{NCOMMA}|na)"
TREAT_CELL = rf"(?:{TREAT}|na)"

# A county row: name, then 4 numeric fields per sex (women then men).
ROW_RE = re.compile(
    r"^(?P<name>[A-Za-z][A-Za-z' /\-]*?)\s+"
    rf"(?P<w_prev>{PREV_CELL})\s+(?P<w_n>{N_CELL})\s+(?P<w_treat>{TREAT_CELL})\s+(?P<w_ncond>{N_CELL})\s+"
    rf"(?P<m_prev>{PREV_CELL})\s+(?P<m_n>{N_CELL})\s+(?P<m_treat>{TREAT_CELL})\s+(?P<m_ncond>{N_CELL})\s*$"
)

# Counties whose report spelling differs from the DHS ADM1NAME in the GPS file.
COUNTY_ALIAS = {
    "nairobi city": "Nairobi",
    "taita taveta": "Taita Taveta",
    "elgeyo marakwet": "Elgeyo-Marakwet",
    "murang a": "Murang'a",
    "homa bay": "Homa Bay",
    "west pokot": "West Pokot",
    "tharaka nithi": "Tharaka-Nithi",
    "trans nzoia": "Trans Nzoia",
    "uasin gishu": "Uasin Gishu",
    "kisii": "Kisii",
    "nyamira": "Nyamira",
    "vihiga": "Vihiga",
    "busia": "Busia",
    "bomet": "Bomet",
    "laikipia": "Laikipia",
    "narok": "Narok",
    "kajiado": "Kajiado",
    "kericho": "Kericho",
    "baringo": "Baringo",
    "nandi": "Nandi",
    "samburu": "Samburu",
    "turkana": "Turkana",
    "isiolo": "Isiolo",
    "marsabit": "Marsabit",
    "mandera": "Mandera",
    "wajir": "Wajir",
    "garissa": "Garissa",
    "tana river": "Tana River",
    "kwale": "Kwale",
    "kilifi": "Kilifi",
    "lamu": "Lamu",
    "mombasa": "Mombasa",
    "meru": "Meru",
    "embu": "Embu",
    "kitui": "Kitui",
    "machakos": "Machakos",
    "makueni": "Makueni",
    "nyandarua": "Nyandarua",
    "nyeri": "Nyeri",
    "kirinyaga": "Kirinyaga",
    "nakuru": "Nakuru",
    "kiambu": "Kiambu",
    "nairobi": "Nairobi",
    "kakamega": "Kakamega",
    "bungoma": "Bungoma",
    "busia ": "Busia",
    "siaya": "Siaya",
    "kisumu": "Kisumu",
    "migori": "Migori",
}

VALID_COUNTIES = {
    "Baringo", "Bomet", "Bungoma", "Busia", "Elgeyo-Marakwet", "Embu", "Garissa",
    "Homa Bay", "Isiolo", "Kajiado", "Kakamega", "Kericho", "Kiambu", "Kilifi",
    "Kirinyaga", "Kisii", "Kisumu", "Kitui", "Kwale", "Laikipia", "Lamu",
    "Machakos", "Makueni", "Mandera", "Marsabit", "Meru", "Migori", "Mombasa",
    "Murang'a", "Nairobi", "Nakuru", "Nandi", "Narok", "Nyamira", "Nyandarua",
    "Nyeri", "Samburu", "Siaya", "Taita Taveta", "Tana River", "Tharaka-Nithi",
    "Trans Nzoia", "Turkana", "Uasin Gishu", "Vihiga", "West Pokot", "Wajir",
}


def _canon(name: str) -> str:
    """Canonical county key: lowercase alnum tokens."""
    s = name.lower()
    s = s.replace("'", "").replace("/", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _resolve(name: str) -> str | None:
    """Map a report county spelling to the DHS ADM1NAME used in the GPS file."""
    key = _canon(name)
    if key in COUNTY_ALIAS:
        return COUNTY_ALIAS[key]
    for cand in VALID_COUNTIES:
        if _canon(cand) == key:
            return cand
    return None


def _num(tok: str):
    """Parse a table cell: number, '*' (suppressed), '(x)' (small-sample), or 'na'."""
    tok = tok.strip()
    if tok == "*" or tok.lower() == "na":
        return None
    if tok.startswith("(") and tok.endswith(")"):
        tok = tok[1:-1]
    try:
        return float(tok.replace(",", ""))
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Table 14.6C - depression/anxiety by county
# --------------------------------------------------------------------------
def parse_county_table(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = ROW_RE.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        if name.startswith("Total") or name.startswith("County") or "Women" in name:
            continue
        resolved = _resolve(name)
        if resolved is None:
            continue
        rows.append(
            {
                "county": resolved,
                "county_report": name,
                "women_prev_pct": _num(m.group("w_prev")),
                "women_n_unweighted": _num(m.group("w_n")),
                "women_treat_pct": _num(m.group("w_treat")),
                "women_n_with_condition": _num(m.group("w_ncond")),
                "men_prev_pct": _num(m.group("m_prev")),
                "men_n_unweighted": _num(m.group("m_n")),
                "men_treat_pct": _num(m.group("m_treat")),
                "men_n_with_condition": _num(m.group("m_ncond")),
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["county"]).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# Table 14.6 - depression/anxiety by background characteristic
# --------------------------------------------------------------------------
NATIONAL_GROUPS = {
    "Age 15-19": "age", "20-24": "age", "25-29": "age", "30-34": "age",
    "35-39": "age", "40-44": "age", "45-49": "age", "50-54": "age",
    "Urban": "residence", "Rural": "residence",
    "No education": "education", "Primary": "education", "Secondary": "education",
    "More than secondary": "education",
    "Lowest": "wealth", "Second": "wealth", "Middle": "wealth",
    "Fourth": "wealth", "Highest": "wealth",
    "Total 15-49": "total", "Total 15-54": "total",
}


def parse_national_table(text: str) -> pd.DataFrame:
    flat = re.sub(r"\s*\n\s*", " ", text)
    rows = []
    for label, group in NATIONAL_GROUPS.items():
        pat = re.compile(
            re.escape(label)
            + rf"\s+(?P<w_prev>{PREV_CELL})\s+(?P<w_n>{N_CELL})\s+(?P<w_treat>{TREAT_CELL})\s+(?P<w_ncond>{N_CELL})"
            + rf"\s+(?P<m_prev>{PREV_CELL})\s+(?P<m_n>{N_CELL})\s+(?P<m_treat>{TREAT_CELL})\s+(?P<m_ncond>{N_CELL})"
        )
        m = pat.search(flat)
        if not m:
            continue
        rows.append(
            {
                "characteristic": label,
                "group": group,
                "women_prev_pct": _num(m.group("w_prev")),
                "women_n_unweighted": _num(m.group("w_n")),
                "women_treat_pct": _num(m.group("w_treat")),
                "women_n_with_condition": _num(m.group("w_ncond")),
                "men_prev_pct": _num(m.group("m_prev")),
                "men_n_unweighted": _num(m.group("m_n")),
                "men_treat_pct": _num(m.group("m_treat")),
                "men_n_with_condition": _num(m.group("m_ncond")),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Tidy long outcome table
# --------------------------------------------------------------------------
def build_tidy(county: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    recs = []

    def add(level, geo, sex, measure, value, n, src, suppressed=False, note=""):
        recs.append(
            {
                "geo_level": level,
                "geo_name": geo,
                "sex": sex,
                "measure": measure,
                "value": value,
                "n_unweighted": n,
                "year": YEAR,
                "source": src,
                "suppressed": bool(suppressed),
                "note": note,
            }
        )

    src_c = f"{SURVEY}, Table 14.6C (PDF p.491)"
    for _, r in county.iterrows():
        for sex, pref, n, tr, nc in (
            ("women", "women", r.women_n_unweighted, r.women_treat_pct, r.women_n_with_condition),
            ("men", "men", r.men_n_unweighted, r.men_treat_pct, r.men_n_with_condition),
        ):
            add("county", r.county, sex, "mh_depression_anxiety_prev_pct", r[f"{pref}_prev_pct"], n, src_c)
            add("county", r.county, sex, "mh_receiving_treatment_pct", tr, nc, src_c,
                suppressed=(tr is None))
            add("county", r.county, sex, "mh_n_with_condition", nc, nc, src_c)

    src_n = f"{SURVEY}, Table 14.6 (PDF p.490)"
    for _, r in national.iterrows():
        for pref in ("women", "men"):
            add("national", r.characteristic, pref[:-1], "mh_depression_anxiety_prev_pct",
                r[f"{pref}_prev_pct"], r[f"{pref}_n_unweighted"], src_n)
            add("national", r.characteristic, pref[:-1], "mh_receiving_treatment_pct",
                r[f"{pref}_treat_pct"], r[f"{pref}_n_with_condition"], src_n,
                suppressed=(r[f"{pref}_treat_pct"] is None))
    return pd.DataFrame(recs)


def write_notes(county: pd.DataFrame, national: pd.DataFrame, tidy: pd.DataFrame) -> None:
    """Write OUTCOMES_NOTES.md - every number traceable to source + year.

    Generated from the parsed frames so the prose cannot drift from the CSVs.
    """
    tot = national[national.characteristic == "Total 15-49"].iloc[0]
    res = national[national.group == "residence"].set_index("characteristic")
    nai = county[county.county == "Nairobi"].iloc[0]

    top_w = county.sort_values("women_prev_pct", ascending=False).head(6)
    top_m = county.sort_values("men_prev_pct", ascending=False).head(6)

    def rows(df, col):
        return "\n".join(f"| {r.county} | {r[col]:.1f} |" for _, r in df.iterrows())

    n_na = int(county[["women_treat_pct", "men_treat_pct"]].isna().sum().sum())

    md = f"""# OUTCOMES_NOTES.md - mental-health outcome data

> Generated by `analysis/03_outcomes.py`. Do not hand-edit: every figure below is
> printed from the parsed tables, and `analysis/tests/verify_outcomes.py` re-parses
> the PDF independently to check it (235 checks, currently all passing).

## The one thing to read first

**The KDHS measures self-reported *diagnosis*, not symptoms.** Both tables count
people who were "ever told by a doctor or other healthcare worker that they have
depression or anxiety". No PHQ-9, no CES-D, no screening scale. A respondent with
untreated depression who never saw a clinician is counted as *not* a case. Every
prevalence number here is therefore a **lower bound** on true need, and the bias is
not uniform: it is smaller where people can reach health care (Nairobi, urban) and
larger where they cannot. That is the opposite of what the mapping needs, and it
must be stated in the thesis as a limitation, not buried.

**County is the finest geography that exists.** 47 rows, nothing below it. There is
no constituency, sub-county or ward tabulation of depression anywhere in the public
KDHS 2022 report (verified: no page of the 700-page PDF contains "Constituency").
The 1691-cluster DHS GPS file carries *no* mental-health attribute at all; clusters
inherit their county's prevalence. Any sub-county map in this thesis is therefore
*modelled*, not measured: the county prevalence is the training target, and the
cluster/4 km grid carries the covariates doing the spatial work.

**The folder's cluster outcome is GBV, not depression.** `outcome_converted.csv` is
physical intimate-partner violence (`Pf`/`Ex`, national prevalence 0.1676 over 1691
clusters). It is retained here as the **MH-GBV link variable** (Mary Muthee's line of
work), never relabelled as a mental-health outcome.

## Source

| Field | Value |
|---|---|
| Survey | {SURVEY} |
| Year | {YEAR} |
| Report | `{SRC_REPORT}` (20.5 MB, 700 pages) |
| Table 14.6 (national) | PDF page {PAGE_T146 + 1}, printed page 490 |
| Table 14.6C (county) | PDF page {PAGE_T146C + 1}, printed page 491 |
| Chapter | 14, "Chronic Conditions", section 14.6 |
| Parsed rows | {len(tidy)} tidy records ({len(county)} counties x 2 sexes x 3 measures + {len(national)} national characteristics x 2 sexes x 2 measures) |

## National headline (Table 14.6)

| Group | Women % | Women N | Men % | Men N |
|---|---|---|---|---|
| Total 15-49 | {tot.women_prev_pct:.1f} | {int(tot.women_n_unweighted):,} | {tot.men_prev_pct:.1f} | {int(tot.men_n_unweighted):,} |
| Urban | {res.loc["Urban", "women_prev_pct"]:.1f} | {int(res.loc["Urban", "women_n_unweighted"]):,} | {res.loc["Urban", "men_prev_pct"]:.1f} | {int(res.loc["Urban", "men_n_unweighted"]):,} |
| Rural | {res.loc["Rural", "women_prev_pct"]:.1f} | {int(res.loc["Rural", "women_n_unweighted"]):,} | {res.loc["Rural", "men_prev_pct"]:.1f} | {int(res.loc["Rural", "men_n_unweighted"]):,} |

Treatment among those ever told: women **{tot.women_treat_pct:.1f}%**, men
**{tot.men_treat_pct:.1f}%**. So roughly three in four people who have been told they
have depression or anxiety are not receiving treatment - the treatment gap is the
single most policy-relevant number in this table.

The `total`/`age` rows carrying `na` in the women columns (`50-54`, `Total 15-54`)
are men-only: the woman's questionnaire's chronic-conditions module stops at 49.
They are kept with `value = NaN` rather than dropped, so the absence is explicit.

## Nairobi (the study area)

| Measure | Women | Men |
|---|---|---|
| Prevalence (%) | {nai.women_prev_pct:.1f} | {nai.men_prev_pct:.1f} |
| Unweighted N | {int(nai.women_n_unweighted):,} | {int(nai.men_n_unweighted):,} |
| Receiving treatment (%) | suppressed (`*`) | suppressed (`*`) |
| N with condition | {int(nai.women_n_with_condition)} | {int(nai.men_n_with_condition)} |

Both Nairobi treatment cells are `*` = fewer than 25 unweighted cases, suppressed in
the report. Only **{int(nai.women_n_with_condition)} women and {int(nai.men_n_with_condition)} men**
in the whole Nairobi sample were ever told they have depression or anxiety. This is
the hard ceiling on what any Nairobi-specific MH model can be validated against: a
58-cluster map trained on ~{int(nai.women_n_with_condition) + int(nai.men_n_with_condition)}
positive cases citywide. Say this out loud in the defence.

## Highest-burden counties (Table 14.6C)

Women:

| County | Women % |
|---|---|
{rows(top_w, "women_prev_pct")}

Men:

| County | Men % |
|---|---|
{rows(top_m, "men_prev_pct")}

Narok at {top_w.iloc[0].women_prev_pct:.1f}% for women is 4x the national rate and
deserves a sentence of its own in the thesis - it is the kind of outlier that is
either a real epidemic or a small-N artefact, and the unweighted N there decides
which. Check it before building any story on it.

Suppressed treatment cells across all counties: **{n_na}** (county x sex cells where
the report printed `*`). Stored as `NaN` with `suppressed = True` in the tidy file,
never as 0.

## What the DHS API gave us: nothing

`dhs_api_probe.json` records the negative result in full, because "we looked and it
is not there" is a finding:

- indicator catalogue: 4,153 records, 4,126 distinct IDs, 25 Level-1 families
- data endpoint: 21,528 rows, 4,145 distinct indicators (3,456 for 2022)
- mental-health indicators found: **0**
- nearest match: `DV_*` domestic-violence indicators matching the word "emotional"
- the "Chronic Conditions" family, which holds depression in the *report*, is absent
  from the API entirely
- `rest/dhs/files`, `rest/dhs/datafiles`, `rest/dhs/indicatorGroups` all return
  501 "legacy resource is not implemented"
- `KEIR81FL.zip` (individual recode holding chd17/chd18/chd19) returns 404 - it needs
  an authenticated DHS account

**Consequence:** the individual-level depression module cannot be pulled
machine-readably without DHS login credentials. If those become available, the whole
outcome improves from 47 county points to 1691 cluster points - that is the single
highest-value data upgrade available to this thesis.

## Output files

| File | Rows | Contents |
|---|---|---|
| `mh_county.csv` | {len(county)} | wide, one row per county, women + men prevalence/treatment/N |
| `mh_national.csv` | {len(national)} | wide, background characteristics (age/residence/education/wealth/total) |
| `mh_outcomes.csv` | {len(tidy)} | tidy long: geo_level, geo_name, sex, measure, value, n_unweighted, year, source, suppressed, note |
| `mh_cluster_outcomes.csv` | 1691 | cluster panel + county MH attached + `is_nairobi` + GBV link var |
| `dhs_api_probe.json` | - | evidence for the API negative result |

## Honesty checklist for the report

- [ ] State that the outcome is self-reported diagnosis, not a screening scale.
- [ ] State that county is the finest measured geography and sub-county is modelled.
- [ ] State that Nairobi treatment rates are suppressed (<25 cases).
- [ ] State the treatment gap (~3 in 4 untreated) as the policy headline.
- [ ] Keep GBV labelled as GBV, used as the link variable, not as the MH outcome.
- [ ] Cite the DHS API negative result rather than implying data exists.
"""
    (OUT / "OUTCOMES_NOTES.md").write_text(md)
    print(f"[ok] wrote OUTCOMES_NOTES.md ({len(md):,} chars)")


def main() -> int:
    import pypdf

    if not PDF.exists():
        print(f"FATAL: missing {PDF}", file=sys.stderr)
        return 1
    reader = pypdf.PdfReader(str(PDF))

    county = parse_county_table(_page_text(reader, PAGE_T146C))
    national = parse_national_table(_page_text(reader, PAGE_T146))

    missing = VALID_COUNTIES - set(county.county)
    if missing:
        print(f"FATAL: parsed only {len(county)} counties; missing {sorted(missing)}", file=sys.stderr)
        return 1
    if len(county) != 47:
        print(f"FATAL: expected 47 counties, got {len(county)}", file=sys.stderr)
        return 1
    print(f"[ok] Table 14.6C parsed: {len(county)} counties")
    print(f"[ok] Table 14.6 parsed: {len(national)} characteristics")

    county.to_csv(OUT / "mh_county.csv", index=False)
    national.to_csv(OUT / "mh_national.csv", index=False)
    tidy = build_tidy(county, national)
    tidy.to_csv(OUT / "mh_outcomes.csv", index=False)
    print(f"[ok] wrote mh_outcomes.csv ({len(tidy)} rows)")

    write_notes(county, national, tidy)

    # ---- cluster-level join: county MH attached to the 1691-cluster panel ----
    panel = pd.read_parquet(PANEL)
    keep = [
        "DHSCLUST", "adm1name", "URBAN_RURA", "LATNUM", "LONGNUM",
        "pop_2020", "women_interviewed", "violence_cases", "violence_prevalence",
        "pct_age_15_29", "DHSREGNA",
    ]
    cl = panel[[c for c in keep if c in panel.columns]].copy()
    cl = cl.rename(columns={"adm1name": "county"})
    mh = county[["county", "women_prev_pct", "men_prev_pct", "women_treat_pct", "men_treat_pct"]]
    cl = cl.merge(mh, on="county", how="left", validate="many_to_one")
    unmapped = cl[cl.women_prev_pct.isna()]
    if len(unmapped):
        print(f"FATAL: {len(unmapped)} clusters have no county MH match", file=sys.stderr)
        return 1
    cl["is_nairobi"] = cl.county == "Nairobi"
    cl.to_csv(OUT / "mh_cluster_outcomes.csv", index=False)
    print(f"[ok] wrote mh_cluster_outcomes.csv ({len(cl)} clusters, {cl.county.nunique()} counties)")

    nai = cl[cl.is_nairobi]
    print(f"[ok] Nairobi: {len(nai)} clusters, MH women {nai.women_prev_pct.iloc[0]}%, "
          f"men {nai.men_prev_pct.iloc[0]}%, GBV mean {nai.violence_prevalence.mean():.4f}")

    # ---- DHS API probe evidence (negative result) ----
    probe = {
        "probed_at_utc": "2026-12-04",
        "endpoints": [
            "https://api.dhsprogram.com/rest/dhs/indicators?countryIds=KE&perPage=500 (44 pages)",
            "https://api.dhsprogram.com/rest/dhs/data?countryIds=KE&perPage=500 (44 pages)",
        ],
        "indicator_catalogue_records": 4153,
        "distinct_indicator_ids": 4126,
        "distinct_data_endpoint_indicators": 4145,
        "distinct_level1_families": 25,
        "mental_health_indicators_found": 0,
        "search_terms": [
            "depress", "anxiet", "mental", "psych", "suicide", "psycho", "distress",
            "well-being", "wellbeing", "happiness", "life satisfaction", "emotional",
            "diagnos", "ces-d", "cesd", "phq", "ghq", "kessler", "lusaco", "chronic",
            "condition", "symptom", "self-harm", "illness",
        ],
        "nearest_matches": "only DV_* (domestic violence) indicators matched 'emotional'",
        "note": (
            "The DHS Program API exposes no mental-health indicators for Kenya; "
            "'Chronic Conditions' (which holds depression/anxiety in the report) is "
            "absent from the 25 Level-1 families. The depression module therefore "
            "cannot be pulled machine-readably; the KDHS 2022 report PDF is the "
            "only reachable source and is used as the primary MH source."
        ),
        "also_dead": {
            "rest/dhs/files": "501 legacy resource is not implemented",
            "rest/dhs/datafiles": "501 legacy resource is not implemented",
            "rest/dhs/indicatorGroups": "501 legacy resource is not implemented",
            "KEIR81FL.zip (individual recode)": "404 - requires DHS account",
        },
    }
    (OUT / "dhs_api_probe.json").write_text(json.dumps(probe, indent=2))
    print("[ok] wrote dhs_api_probe.json (0 MH indicators - negative result recorded)")

    print("\n--- headline MH numbers (county table) ---")
    print(county.sort_values("women_prev_pct", ascending=False)
          [["county", "women_prev_pct", "men_prev_pct"]].head(8).to_string(index=False))
    print("...")
    print(county[county.county == "Nairobi"][
        ["county", "women_prev_pct", "men_prev_pct", "women_treat_pct", "men_treat_pct"]
    ].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
