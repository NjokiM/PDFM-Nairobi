#!/usr/bin/env python3
"""
refresh/report.py -- turn probe + reconcile results into a readable artifact.

Writes, under analysis/refresh_reports/:
    YYYY-MM-DDTHHMMZ.json   machine-readable, diffable, kept as history
    LATEST.md               the human report (also what the webapp can show)

Report is deliberately terse: status counts, anything not OK, and the
provenance table. A reader should know within ten seconds whether it is safe
to trust the numbers currently on the site.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

REPORT_DIR = Path("analysis/refresh_reports")
KEEP_REPORTS = 12          # three years of quarterly history

BADGE = {"ok": "OK", "drift": "DRIFT", "break": "BREAK",
         "error": "ERROR", "skip": "skip", "new": "NEW DATA"}


def _status_line(summary: dict) -> str:
    c = summary.get("counts", {})
    bits = [f"{BADGE.get('break')}: {len(summary.get('critical_breaks', []))}",
            f"drift: {c.get('drift', 0)}",
            f"ok: {c.get('ok', 0)}"]
    if c.get("skip"):
        bits.append(f"skipped: {c['skip']}")
    return "  |  ".join(bits)


def _source_rows(probes: list[dict], registry_by_id: dict) -> list[str]:
    rows = ["| Source | Licence | Cadence | Status | Detail |",
            "|---|---|---|---|---|"]
    for p in probes:
        e = registry_by_id.get(p.get("source_id"))
        if e is None:
            continue
        status = p.get("status", "?")
        if p.get("novel"):
            status = "new"
        rows.append(
            f"| {e.name} | {e.licence} | {e.cadence} | "
            f"{BADGE.get(status, status)} | {p.get('detail', '')} |"
        )
    return rows


def _check_rows(checks) -> list[str]:
    rows = ["| Check | Status | Detail |", "|---|---|---|"]
    for c in checks:
        rows.append(f"| {c.name} | {BADGE.get(c.status, c.status)} | {c.detail} |")
    return rows


def build(stamp: datetime, probes: list[dict], checks,
          summary: dict, registry_by_id: dict,
          lock_meta: dict) -> dict:
    """Assemble the report payload."""
    novel = []
    for p in probes:
        for n in p.get("novel", []):
            novel.append({"source": p.get("source_id"), "detail": n})

    unreachable = [p for p in probes if p.get("status") == "error"]
    drifted = [p for p in probes
               if p.get("status") == "ok" and not p.get("novel")]

    return {
        "generated_at": stamp.isoformat(timespec="seconds"),
        "previous_run": lock_meta.get("last_run", ""),
        "verdict": summary.get("status", "ok"),
        "counts": summary.get("counts", {}),
        "critical_breaks": summary.get("critical_breaks", []),
        "new_data": novel,
        "unreachable": [p.get("source_id") for p in unreachable],
        "sources": probes,
        "checks": [
            {"name": c.name, "status": c.status, "detail": c.detail,
             "critical": c.critical}
            for c in checks
        ],
    }


def render_md(payload: dict, registry_by_id: dict) -> str:
    verdict = payload["verdict"]
    head = {"ok": "ALL CLEAR", "drift": "DATA MOVED",
            "incomplete": "INCOMPLETE - retry the unreachable sources",
            "break": "BROKEN - DO NOT PUBLISH"}.get(verdict, verdict.upper())
    lines = [
        "# Data refresh report",
        "",
        f"**Generated:** {payload['generated_at']}  ",
        f"**Previous run:** {payload['previous_run'] or '(first run)'}  ",
        f"**Verdict:** **{head}**",
        "",
        _status_line({"counts": payload["counts"],
                      "critical_breaks": payload["critical_breaks"]}),
        "",
    ]

    if payload["critical_breaks"]:
        lines += ["> [!WARNING]",
                  "> Critical integrity breaks. The numbers currently "
                  "published do not reconcile. Fix before the next push.",
                  ""]

    if payload["new_data"]:
        lines += ["## New data available", ""]
        for n in payload["new_data"]:
            e = registry_by_id.get(n["source"])
            lines.append(f"- **{e.name if e else n['source']}**: {n['detail']}")
        lines.append("")

    actionable = [registry_by_id[s] for s in payload.get("actionable", [])
                  if s in registry_by_id]
    if actionable:
        lines += ["## Standing opportunities", "",
                  "Known upstream data that the pipeline does not yet use. "
                  "These do not change on their own; they need a decision.", ""]
        for e in actionable:
            lines.append(f"- **{e.name}**: {e.note}")
        lines.append("")

    if payload["unreachable"]:
        lines += ["## Unreachable sources", "",
                  "These could not be probed. Absence of news is not "
                  "evidence of no change - retry before trusting them.", ""]
        for sid in payload["unreachable"]:
            e = registry_by_id.get(sid)
            lines.append(f"- {e.name if e else sid}")
        lines.append("")

    lines += ["## Integrity checks", ""]
    lines += _check_rows(_as_checks(payload["checks"]))
    lines.append("")

    lines += ["## Sources", ""]
    lines += _source_rows(payload["sources"], registry_by_id)
    lines += ["",
              "Status ladder: **OK** unchanged | **DRIFT** upstream release "
              "changed | **NEW DATA** a new vintage/year exists | "
              "**BREAK** artifacts contradict themselves | **ERROR** could "
              "not reach the source.", ""]
    return "\n".join(lines)


class _C:
    """Tiny adapter so report.py can reuse the Check table renderer."""

    def __init__(self, d):
        self.name, self.status, self.detail = d["name"], d["status"], d["detail"]


def _as_checks(rows):
    return [_C(r) for r in rows]


def _prune(keep: int = KEEP_REPORTS) -> list[Path]:
    """Drop the oldest timestamped reports; keep LATEST.md untouched."""
    stamped = sorted(p for p in REPORT_DIR.glob("2*Z.*"))
    if len(stamped) <= keep * 2:
        return []
    # Reports come in .json/.md pairs; keep the newest `keep` pairs.
    pairs = sorted({p.stem[:13] for p in stamped})
    doomed = pairs[:-keep]
    removed = []
    for stem in doomed:
        for ext in (".json", ".md"):
            f = REPORT_DIR / f"{stem}{ext}"
            if f.exists():
                f.unlink()
                removed.append(f)
    return removed


def write(payload: dict, registry_by_id: dict) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = payload["generated_at"].replace(":", "").replace("-", "")[:13]
    jpath = REPORT_DIR / f"{stamp}Z.json"
    md = render_md(payload, registry_by_id)
    mpath = REPORT_DIR / f"{stamp}Z.md"
    jpath.write_text(json.dumps(payload, indent=2))
    mpath.write_text(md)
    (REPORT_DIR / "LATEST.md").write_text(md)
    _prune()
    return jpath, mpath


# --------------------------------------------------------- provenance doc ---

def render_data_sources(registry_by_id: dict, lock: dict) -> str:
    """DATA_SOURCES.md -- the data-provenance chapter, generated from code.

    Regenerated on every refresh so it can never drift from the registry.
    """
    lines = [
        "# Data sources and licensing",
        "",
        "Generated from `refresh/registry.py` -- do not edit by hand.",
        "Regenerate with `python -m refresh.run --write-data-sources`.",
        "",
        "## Licensing summary",
        "",
        "| Source | Licence | Redistributable | Cadence | Used by |",
        "|---|---|---|---|---|",
    ]
    for e in sorted(registry_by_id.values(), key=lambda x: x.name.lower()):
        lines.append(
            f"| {e.name} | {e.licence} | "
            f"{'yes' if e.redistributable else '**NO**'} | "
            f"{e.cadence} | {', '.join(e.feeds) or '-'} |"
        )

    restricted = [e for e in registry_by_id.values() if not e.redistributable]
    if restricted:
        lines += [
            "",
            "## Restricted sources",
            "",
            "These may not be redistributed. Raw files are held locally and "
            "git-ignored; only derived aggregates leave the machine.",
            "",
        ]
        for e in restricted:
            lines += [
                f"### {e.name}",
                "",
                f"- Licence: {e.licence}",
                f"- Terms: {e.licence_url}",
                f"- Consumed by: {', '.join(e.feeds) or '-'}",
                f"- Local artifacts (never committed): "
                f"{', '.join(e.artifacts) or '-'}",
                f"- Note: {e.note}",
                "",
            ]

    lines += ["", "## Per-source detail", ""]
    for e in sorted(registry_by_id.values(), key=lambda x: x.name.lower()):
        rec = lock.get("sources", {}).get(e.id, {})
        lines += [
            f"### {e.name}",
            "",
            f"- Landing page: {e.url}",
            f"- Probe: `{e.probe.get('kind')}`",
            f"- Cadence: {e.cadence}",
            f"- Last fingerprinted: {rec.get('recorded_at') or 'never'}",
        ]
        if e.note:
            lines.append(f"- Caveat: {e.note}")
        lines.append("")
    return "\n".join(lines)


def write_data_sources(registry_by_id: dict, lock: dict,
                       path: Path) -> Path:
    path.write_text(render_data_sources(registry_by_id, lock))
    return path