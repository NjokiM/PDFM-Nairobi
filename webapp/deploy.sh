#!/usr/bin/env bash
# Publish the planning platform to Cloudflare Pages.
#
# Static bundle, no build step: index.html + css/ + js/ + data/ + _headers +
# robots.txt + sitemap.xml.
# shots/ is excluded — it is verification output, not site content.
#
# Requires wrangler auth (one-off: `npx wrangler@4 login`) against the account
# that owns the `nairobi-mh-planning` project. Node >= 22.12.
set -euo pipefail
cd "$(dirname "$0")"

PROJECT="${PROJECT:-nairobi-mh-planning}"
BRANCH="${BRANCH:-main}"
STAGE=".deploy"

rm -rf "$STAGE"
mkdir -p "$STAGE"
cp index.html _headers robots.txt sitemap.xml "$STAGE"/
cp -R css js data "$STAGE"/

commit=$(git -C .. rev-parse --short HEAD 2>/dev/null || echo manual)
echo "deploying $STAGE → $PROJECT ($BRANCH @ $commit)"

npx --yes wrangler@4 pages deploy "$STAGE" \
  --project-name "$PROJECT" \
  --branch "$BRANCH" \
  --commit-hash "$commit" \
  --commit-dirty=true

echo
echo "production: https://$PROJECT.pages.dev/"