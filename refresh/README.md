# `refresh/` -- quarterly data refresh and integrity checks

Every number in this thesis traces back to an external dataset. This module
answers two questions, on a schedule:

1. **Has any source changed since we last looked?** (`probe.py`)
2. **Do the committed artifacts still add up?** (`reconcile.py`)

The output is a report you can read in ten seconds, plus a JSON file you can
diff. Nothing here downloads bulk data unless you explicitly ask it to.

---

## Quick start

```bash
# Offline: check the committed artifacts only. No network. Always safe.
.venv/bin/python -m refresh.run --verify

# Full check: probe every upstream source, then reconcile. No downloads.
.venv/bin/python -m refresh.run

# Check, then re-run the pipeline stages behind anything that moved.
.venv/bin/python -m refresh.run --refresh

# See what --refresh would run, without running it.
.venv/bin/python -m refresh.run --refresh --dry-run

# One source only.
.venv/bin/python -m refresh.run --source hdx-healthsites

# Machine-readable summary on stdout (for cron / CI).
.venv/bin/python -m refresh.run --json

# Regenerate DATA_SOURCES.md from the registry.
.venv/bin/python -m refresh.run --write-data-sources
```

Exit codes, so a wrapper can branch without parsing text:

| Code | Meaning | Action |
|---|---|---|
| `0` | all clear | nothing to do |
| `1` | data moved / new vintage / source unreachable | review the report |
| `2` | integrity **BREAK** | do not publish; fix the pipeline |

---

## The verdict ladder

The report's top-line verdict is the worst finding across both axes.

| Verdict | Meaning |
|---|---|
| **ALL CLEAR** | every source reachable and unchanged; every artifact reconciles |
| **DATA MOVED** | an upstream release changed, or a new data year exists |
| **INCOMPLETE** | a source could not be probed, so "no news" is not evidence |
| **BROKEN - DO NOT PUBLISH** | the artifacts contradict themselves |

Per-check statuses are finer:

- **OK** -- check ran and passed
- **DRIFT** -- internally consistent, but a headline number moved vs `lockfile.json`
- **BREAK** -- the artifacts contradict *themselves*; this is a bug
- **skip** -- a prerequisite artifact was absent (does not affect the verdict)

The distinction matters. `DRIFT` means "someone must decide whether this
change is wanted". `BREAK` means "the numbers are wrong right now". A network
failure is `INCOMPLETE`, never `OK` -- silence is not proof.

---

## What gets checked

The arithmetic checks encode invariants that the pipeline's three historical
bugs violated. They are regression guards, not decoration.

| Check | Invariant | Historical bug it catches |
|---|---|---|
| `rate_stability` | burden/population is constant across years on each surface | population and burden computed from different cells |
| `male_ipv_not_invented` | `ipv_linked` emits **null** for men | women's IPV prevalence copied onto men, doubling the headline |
| `treated_le_burden` | treatment never exceeds burden | unit slip in the treatment rate |
| `burden_total` | total equals the sum of non-null sex parts | a null silently treated as zero |
| `population_vs_lock` | 2021/2030 populations within 2% of the baseline | a boundary edit moving the denominator |
| `kdhs_parse_vs_published` | parsed table reconciles with published totals; 47 counties | a PDF re-parse silently dropping a row |
| `nairobi_rates_agree` | stage-16 rates equal the parsed county values | the two stages reading different sources |
| `mh_facility_count` | defensible MH facilities unchanged | a facility re-pull silently changing the supply gap |
| `admin_boundaries` | boundary report PASS; county area within 2% | a COD-AB release reshaping Nairobi |

There are two surfaces per year (`ipv_linked`, `diagnosis`) with burdens that
differ by roughly 5x. Every figure in the lockfile is keyed by surface so a
change on one can never be mistaken for a change on the other.

---

## The lockfile

`lockfile.json` records the last known state: one fingerprint per source and
the headline numbers a reader would quote. It is committed, so drift is
detectable across machines and across time.

```bash
# First run on a fresh clone: record the current state as the baseline.
.venv/bin/python -m refresh.run --seed-lock

# After a deliberate refresh you accept: move the baseline forward.
.venv/bin/python -m refresh.run --update-lock
```

`--seed-lock` never deletes a source it failed to probe; it only adds or
updates what it could actually read.

---

## Adding a source

One edit, `registry.py`:

```python
Entry(
    id="my-source",
    name="Human name",
    kind="dataset",
    licence="CC BY 4.0",
    licence_url="https://...",
    redistributable=True,
    cadence="annual",
    url="https://...landing-page",
    probe={"kind": "hdx", "dataset": "<hdx-slug>"},
    artifacts=("data/raw/whatever",),
    feeds=("17_facilities.py",),
    note="the caveat a future reader must not miss",
)
```

Then `--seed-lock` to record its baseline. `DATA_SOURCES.md` and the report
pick it up automatically. If a change to this source should trigger a
pipeline re-run, add it to `STAGE_BY_SOURCE` in `run.py`.

Probe kinds available: `hdx` (CKAN metadata), `head` (ETag/size), `status`
(liveness only), `dhs` (API page counts), `dirls` (Apache index listing),
`localfile` (sha256).

---

## Scheduling

Quarterly, on the 1st of January, April, July and October at 06:00 EAT
(`0 6 1 1,4,7,10 *`, tz `Africa/Nairobi`), via the OpenCrabs job
**PDFM Nairobi quarterly data refresh** (`cron_manage`, id
`629cfa7b-14e2-47f6-8d85-c98de6feb2cc`).

Everything the schedule does goes through one entry point:

```bash
./refresh/quarterly.sh --refresh
```

The script picks `.venv/bin/python` if present, runs `refresh.run`, and
translates the exit code into an instruction the agent can act on. It holds no
logic of its own -- the checks stay in `reconcile.py`.

| Exit | Meaning | What the job does next |
|------|---------|------------------------|
| `0` | all clear | commits the new report, nothing else |
| `1` | unreachable source or drift needing a judgement call | commits the report, states whether the published figures still hold |
| `2` | BREAK -- published numbers no longer reconcile | stops: no commit, no push, no deploy, reports what broke |

**Ordering matters: a run that exits `2` must never be followed by a push or a
redeploy.** That is the whole point of the gate -- a silent BREAK means the app
is serving figures the data no longer supports. The job is deliberately not
given push rights; it verifies and reports, and shipping stays a human decision.

Reports are timestamped and `LATEST.md` always points at the newest. Only the
last `KEEP_REPORTS` (12) runs are retained, so three years of quarters cannot
pile up in git.

---

## Design notes

- **Checking is cheap.** Probes read metadata, never payloads. A full check is
  a dozen small HTTP requests.
- **Refresh delegates.** `--refresh` shells out to the existing numbered stage
  scripts rather than reimplementing their logic. If a stage needs to change,
  change the stage.
- **Failures are loud.** An unreachable source is `ERROR`, which downgrades
  the verdict. It never passes silently.
- **The docs are generated.** `DATA_SOURCES.md` comes from the registry, so
  the licensing table cannot drift from the code that fetches the data.