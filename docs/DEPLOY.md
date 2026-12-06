# Deploying the planning platform

Live: <https://nairobi-mh-planning.pages.dev/>
Cloudflare Pages project: **nairobi-mh-planning**, account `6f2cb839aa7a1636348aa90e06da1713`.

`webapp/` is a plain static bundle — no framework, no build step, no CDN. A
deploy is a file upload.

## One command

```bash
./webapp/deploy.sh
```

The script stages `index.html`, `css/`, `js/`, `data/`, `_headers` and
`robots.txt` into `webapp/.deploy/` (git-ignored), then runs
`wrangler pages deploy` against the `main` branch and prints the production URL.
`shots/` is excluded on purpose: it is verification output, not site content.

Override the target with env vars when needed:

```bash
PROJECT=nairobi-mh-planning BRANCH=main ./webapp/deploy.sh
```

## Auth

`wrangler` needs Cloudflare credentials once. Either:

```bash
npx wrangler@4 login          # OAuth; stores creds in ~/Library/Preferences/.wrangler/
```

or export `CLOUDFLARE_API_TOKEN` (Account · Cloudflare Pages · **Edit**) and
`CLOUDFLARE_ACCOUNT_ID`. Node ≥ 22.12 is required; older Node fails before it
reaches the network.

## Caching

`_headers` is part of the bundle, and it matters:

| Path | Policy |
|---|---|
| `/index.html`, `/js/*`, `/css/*` | `max-age=0, must-revalidate` |
| `/data/*` | `max-age=60` |

The first deploy shipped `max-age=600` on the JS, and a reload after a redeploy
kept executing the previous build for ten minutes — a map fix looked like it had
not deployed at all. Filenames are not fingerprinted (no build step), so the
assets must revalidate; Cloudflare's edge cache is purged per deployment anyway,
and revalidation costs a 304.

The site is indexable: no `X-Robots-Tag` (it was `noindex, nofollow` while the
thesis was unpublished), `robots.txt` allows every crawler and points at
`sitemap.xml`, and `index.html` carries a canonical URL plus Open Graph tags.
`robots.txt` and `sitemap.xml` are at the site root for crawlers — the app is
hash-routed, so the six views are fragments of `/` rather than distinct URLs,
and the sitemap lists the single canonical page. Splitting them into real paths
would need prerendered HTML per route, which the no-build-step design avoids.

## Verifying a deploy

1. `curl -sI https://nairobi-mh-planning.pages.dev/` → `200`, with the expected
   `cache-control`.
2. All six routes render: `#/overview`, `#/map`, `#/forecast`, `#/areas`,
   `#/planning`, `#/methods`.
3. The map frames the county with margin on all four sides. The projection fits
   the data extent (`fitBounds`), so the check is numeric rather than visual:
   the data bbox is `36.6635 … 37.1037 E, -1.4422 … -1.1580 N`, and at 1440×952
   it projects to x 41–1399, y 37–915 — inside, with equal margins.
4. Zero console errors, and `document.documentElement.scrollWidth === clientWidth`
   at 1440 and 420 px (wide tables scroll inside `.table-scroll`, not the page).

## Custom domain

Pages → nairobi-mh-planning → Custom domains → set up a domain. DNS is managed in
the same Cloudflare account, so a `CNAME` to `nairobi-mh-planning.pages.dev` is
created for you.

## Rolling back

Every deployment is kept. Dashboard → Workers & Pages → nairobi-mh-planning →
Deployments → ⋯ → **Rollback** repoints production at an earlier upload without a
rebuild. Rolling back in git and redeploying records a new deployment instead.