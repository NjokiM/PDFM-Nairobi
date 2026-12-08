#!/usr/bin/env python3
"""
refresh/registry.py -- the single source of truth for every external dataset.

Each entry records WHERE the data comes from, WHAT licence it carries, and HOW
to detect that it changed. The quarterly refresh (refresh/run.py) walks this
list; the provenance table in DATA_SOURCES.md is generated from it.

Adding a new data source means adding one Entry here -- nothing else should
need to know about it.

PROBE KINDS
-----------
{"kind": "hdx", "dataset": "<slug>"}          HDX CKAN package_show
{"kind": "head", "url": "<url>"}              HEAD -> etag/last-modified/length
{"kind": "status", "url": "<url>"}            status only (unstable APIs)
        optional "mirrors": ["<url>", ...]    fall-through hosts tried in
                                             order when the primary returns a
                                             5xx or times out. Which host
                                             answered is reported in the
                                             detail but NEVER in the
                                             fingerprint -- a mirror rotation
                                             is routing, not a data change,
                                             and would show up as false drift.
{"kind": "dhs", "country": "KE"}              DHS indicator + data page counts
{"kind": "dirls", "url": "<dir>", "pattern": "<regex>"}   Apache index listing
{"kind": "localfile", "path": "<path>"}       local sha256 only

FETCH SPECS
-----------
A probe tells you WHAT moved. A fetch spec tells the refresh how to pull the
new version into the cache, so a quarterly run can actually update the data
instead of only reporting that it changed.

{"kind": "hdx", "dataset": "<slug>", "resource": "<resource name>",
 "archive": "<path to keep the raw download>",
 "members": {"<member in archive>": "<destination>"}}   extract these members
 "extract_to": "<dir>"}                    or extract everything into a dir

Only the cache is written. Derived outputs (analysis/out, webapp/data) are
rebuilt by the analysis stages, never by the fetcher.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entry:
    """One external dataset. Frozen so the registry cannot drift at runtime."""

    id: str
    name: str
    kind: str                    # api | file | dataset | dir | local
    licence: str
    licence_url: str
    redistributable: bool
    cadence: str                 # static | annual | continuous | model
    url: str
    probe: dict
    artifacts: tuple[str, ...] = ()
    feeds: tuple[str, ...] = ()
    fetch: dict | None = None      # how to refresh the cache, if at all
    note: str = ""
    newest_expected_year: int | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)


WORLDPOP_OLD = "https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj"
WORLDPOP_NEW = (
    "https://data.worldpop.org/GIS/Population/"
    "Global_2021_2022_1km_UNadj/unconstrained"
)

SOURCES: tuple[Entry, ...] = (

    # ---------------------------------------------------------------- DHS ---
    Entry(
        id="dhs-api",
        name="DHS Program API (Kenya)",
        kind="api",
        licence="DHS Terms of Use (restricted)",
        licence_url="https://dhsprogram.com/data/terms-of-use.cfm",
        redistributable=False,
        cadence="static",          # a new wave lands every ~4-5 years
        url="https://api.dhsprogram.com/rest/dhs/indicators?countryIds=KE",
        probe={"kind": "dhs", "country": "KE"},
        artifacts=("analysis/out/dhs_api_probe.json",),
        feeds=("03_outcomes.py",),
        note="No mental-health indicators exist (verified negative: 0 of 4126). "
             "DV_* domestic-violence indicators only. Metadata is still worth "
             "re-probing each quarter in case a new wave lands.",
    ),
    Entry(
        id="dhs-gps-clusters",
        name="DHS GPS cluster coordinates (KEGE8AFL)",
        kind="local",
        licence="RESTRICTED - DHS Terms of Use, no redistribution",
        licence_url="https://dhsprogram.com/data/terms-of-use.cfm",
        redistributable=False,
        cadence="static",
        url="https://dhsprogram.com/data/",
        probe={"kind": "localfile", "path": "Data/GPS dataset/KEGE8AFL/KEGE8AFL.dbf"},
        artifacts=(
            "Data/GPS dataset/",
            "Data/KE_2022_DHS_09242023_959_193785/",
            "Data/Original Raw data/",
            "analysis/data-code/*.csv (cluster-level DHS extracts)",
            "analysis/data-code/*.xlsx, .RData, .Rhistory",
            "analysis/out/mh_cluster_outcomes.csv",
            "analysis/out/pop_series_clusters.csv",
            "analysis/out/panel_clusters.parquet",
            "analysis/out/embeddings_clusters.parquet",
            "analysis/out/gbv_mh_cluster_linkage.csv",
            "Data/kegc8afl_clusters.csv",
        ),
        feeds=("01_build_panel.py", "15_s2_clusters.py",
               "16_mh_forecast.py", "19_gbv_linkage.py"),
        note="Coordinates joined to IPV outcomes, at a finer resolution than "
             "DHS displacement. The Terms of Use bar redistribution 'directly "
             "or within any tool/dashboard'. Must stay off the public repo; "
             "derived county aggregates are fine.",
        tags=("restricted", "anchor"),
    ),
    Entry(
        id="kdhs-2022-report",
        name="KDHS 2022 report (Table 14.6C)",
        kind="local",
        licence="DHS report - cite, do not redistribute microdata",
        licence_url="https://dhsprogram.com/pubs/pdf/FR380/FR380.pdf",
        redistributable=True,      # the published report itself is citable
        cadence="static",
        url="https://dhsprogram.com/pubs/pdf/FR380/FR380.pdf",
        probe={"kind": "localfile", "path": "Reports/KDHS report2022.pdf"},
        artifacts=(
            "analysis/out/kdhs_mh_county.csv",
            "analysis/out/kdhs_mh_county.json",
        ),
        feeds=("14_kdhs_mh_county.py",),
        note="The thesis OUTCOME anchor. Numbers come from parsing this PDF, "
             "not from the API, so the integrity check is a re-parse + diff "
             "against the recorded national totals.",
        tags=("anchor",),
    ),

    # ----------------------------------------------------------- WorldPop ---
    Entry(
        id="worldpop-2000-2020",
        name="WorldPop 1km UNadj 2000-2020",
        kind="dir",
        licence="CC BY 4.0",
        licence_url="https://www.worldpop.org/terms_of_use/",
        redistributable=True,
        cadence="annual",
        url=WORLDPOP_OLD,
        probe={
            "kind": "dirls",
            "url": WORLDPOP_OLD + "/2020/KEN/",
            "pattern": r"ken_ppp_\d{4}_1km_Aggregated_UNadj\.tif",
        },
        artifacts=("analysis/cache/worldpop/ken_ppp_*_1km_Aggregated_UNadj.tif",),
        feeds=("04_population_forecast.py", "11_kenya_timeseries.py"),
        note="The 2000-2020 archive is frozen; WorldPop will not revise it. "
             "New years appear in a SEPARATE vintage (see worldpop-2021plus).",
        newest_expected_year=2020,
    ),
    Entry(
        id="worldpop-2021plus",
        name="WorldPop 1km UNadj 2021+ (newer vintage)",
        kind="dir",
        licence="CC BY 4.0",
        licence_url="https://www.worldpop.org/terms_of_use/",
        redistributable=True,
        cadence="annual",
        url=WORLDPOP_NEW,
        probe={
            "kind": "dirls",
            "url": WORLDPOP_NEW + "/2021/KEN/",
            "pattern": r"ken_ppp_\d{4}_1km_UNadj\.tif",
            "year_dir_base": WORLDPOP_NEW,
            "max_year_probe": 2,
        },
        artifacts=("analysis/cache/worldpop_v2/",),
        feeds=("04_population_forecast.py",),
        note="2021 and 2022 exist as ESTIMATES. The pipeline currently "
             "forecasts 2021-2025, so these can replace forecast years and "
             "score the forecast out-of-sample.",
        newest_expected_year=2022,
        tags=("actionable",),
    ),

    # ---------------------------------------------------------------- HDX ---
    Entry(
        id="hdx-healthsites",
        name="HDX Kenya Healthsites",
        kind="dataset",
        licence="ODbL",
        licence_url="https://data.humdata.org/dataset/kenya-healthsites",
        redistributable=True,      # ODbL: attribution + share-alike
        cadence="continuous",
        url="https://data.humdata.org/dataset/kenya-healthsites",
        probe={"kind": "hdx", "dataset": "kenya-healthsites"},
        artifacts=(
            "data/raw/kenya-healthsites.geojson",
            "data/raw/nairobi_health_facilities.csv",
            "data/raw/nairobi_mental_health_facilities.csv",
        ),
        feeds=("17_facilities.py", "18_facilities.py"),
        note="The one source that genuinely drifts month to month. The MH "
             "facility count (5 defensible) is the headline supply number, so "
             "a re-pull must re-derive it, not just re-download.",
        tags=("facilities",),
    ),
    Entry(
        id="hdx-hotosm-health",
        name="HDX HOTOSM Kenya health facilities",
        kind="dataset",
        licence="ODbL",
        licence_url="https://data.humdata.org/dataset/hotosm_ken_health_facilities",
        redistributable=True,
        cadence="continuous",
        url="https://data.humdata.org/dataset/hotosm_ken_health_facilities",
        probe={"kind": "hdx", "dataset": "hotosm_ken_health_facilities"},
        artifacts=("data/raw/hotosm_health/health_facilities.geojson",),
        feeds=("18_facilities.py",),
        note="Second facility layer, merged with healthsites. Divergence "
             "between the two is itself a signal worth reporting.",
    ),
    Entry(
        id="hdx-cod-ab",
        name="HDX COD-AB Kenya admin boundaries",
        kind="dataset",
        licence="CC BY-IGO",
        licence_url="https://data.humdata.org/dataset/cod-ab-ken",
        redistributable=True,
        cadence="continuous",
        url="https://data.humdata.org/dataset/cod-ab-ken",
        probe={"kind": "hdx", "dataset": "cod-ab-ken"},
        fetch={
            "kind": "hdx",
            "dataset": "cod-ab-ken",
            "resource": "ken_admin_boundaries.geojson.zip",
            "archive": "analysis/cache/admin/ken_admin_boundaries.geojson.zip",
            "members": {
                "ken_admin0.geojson": "analysis/cache/admin/ken_admin0.geojson",
                "ken_admin1.geojson": "analysis/cache/admin/ken_admin1.geojson",
                "ken_admin2.geojson": "analysis/cache/admin/ken_admin2.geojson",
                "ken_adminlines.geojson":
                    "analysis/cache/admin/ken_adminlines.geojson",
                "ken_adminpoints.geojson":
                    "analysis/cache/admin/ken_adminpoints.geojson",
            },
        },
        artifacts=(
            "analysis/cache/admin/ken_admin1.geojson",
            "analysis/cache/admin/ken_admin2.geojson",
            "analysis/out/nairobi_admin.geojson",
        ),
        feeds=("22_admin_boundaries.py",),
        note="County geometry drives every per-capita rate and the county "
             "clip. A silent boundary edit would move the Nairobi population "
             "total; the reconciliation check guards that.",
    ),
    Entry(
        id="hdx-wards",
        name="HDX Kenya admin level 3 (wards)",
        kind="dataset",
        licence="CC BY",
        licence_url="https://data.humdata.org/dataset/kenya-admin-level-3-wards",
        redistributable=True,
        cadence="continuous",
        url="https://data.humdata.org/dataset/kenya-admin-level-3-wards",
        probe={"kind": "hdx", "dataset": "kenya-admin-level-3-wards"},
        fetch={
            "kind": "hdx",
            "dataset": "kenya-admin-level-3-wards",
            "resource": "Kenya_Wards.zip",
            "archive": "analysis/cache/admin/kenya_wards.zip",
            "extract_to": "analysis/cache/admin/wards",
        },
        artifacts=("analysis/cache/admin/kenya_wards.zip",),
        feeds=("22_admin_boundaries.py",),
        note="Ward polygons; the finest official boundary the platform shows.",
    ),

    # ------------------------------------------------------------ signals ---
    Entry(
        id="osm-overpass",
        name="OpenStreetMap Overpass API",
        kind="api",
        licence="ODbL",
        licence_url="https://www.openstreetmap.org/copyright",
        redistributable=True,
        cadence="continuous",
        url="https://overpass-api.de/api/interpreter",
        probe={"kind": "status", "url": "https://overpass-api.de/api/status",
               "mirrors": ["https://maps.mail.ru/osm/tools/overpass/api/status",
                           "https://overpass.kumi.systems/api/status"]},
        artifacts=(),
        feeds=("overpass_fetch.py",),
        note="Live OSM query for facilities. Third-party mirror uptime varies, "
             "which is why the pipeline falls back across three endpoints.",
    ),
    Entry(
        id="google-trends",
        name="Google Trends (PDFM search signals)",
        kind="api",
        licence="Google Terms - no redistribution of raw series",
        licence_url="https://policies.google.com/terms",
        redistributable=False,
        cadence="continuous",
        url="https://trends.google.com/trends/",
        probe={"kind": "status", "url": "https://trends.google.com/trends/"},
        artifacts=("analysis/out/trends_cache/",),
        feeds=("03_trends_probe.py", "trends_client.py"),
        note="Unofficial endpoint; rate-limited and brittle. Cached locally, "
             "never committed (raw series not redistributable). Kenya has no "
             "sub-national Trends geography; the probe documents that.",
    ),
    Entry(
        id="timesfm-weights",
        name="TimesFM model weights",
        kind="local",
        licence="Apache-2.0",
        licence_url="https://huggingface.co/google/timesfm-1.0-200m-pytorch",
        redistributable=True,      # licence allows it; size says don't commit
        cadence="model",
        url="https://huggingface.co/google/timesfm-1.0-200m-pytorch",
        probe={
            "kind": "status",
            "url": "https://huggingface.co/api/models/"
                   "google/timesfm-1.0-200m-pytorch",
        },
        artifacts=("models/",),
        feeds=("04_population_forecast.py", "12_kenya_forecasting.py"),
        note="Pinned by checksum in the lockfile; a new upstream revision is "
             "a deliberate upgrade decision, not an automatic pull.",
    ),
)

BY_ID: dict[str, Entry] = {e.id: e for e in SOURCES}

# Raw payloads that must never appear in a public repo.
NON_REDISTRIBUTABLE: tuple[Entry, ...] = tuple(
    e for e in SOURCES if not e.redistributable
)


def by_tag(tag: str) -> tuple[Entry, ...]:
    """Every source carrying `tag` (e.g. 'facilities', 'anchor')."""
    return tuple(e for e in SOURCES if tag in e.tags)