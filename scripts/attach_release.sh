#!/usr/bin/env bash
# Attaches the tested package to release $TAG, then publishes the release as a prerelease that is not the latest.
#
# Release Please leaves a draft, made by the release app, after it pushes the tag. Assets go on the draft first
# so the published release is complete from its first moment. An asset already on the release must be the same
# bytes, so a retry never replaces anything; a published release only gets checked.
#
# Needs TAG (vX.Y.Z), VERSION (X.Y.Z), gh and GH_TOKEN. DIST is the package directory (default dist).
set -euo pipefail

: "${TAG:?}" "${VERSION:?}"
dist=${DIST:-dist}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
release=$(mktemp)
trap 'rm -f "$release"' EXIT

python3 "$here/package.py" verify "$dist"
python3 "$here/package.py" check "$dist/realmark_${VERSION}_any.tar.gz"

for _ in $(seq 1 "${RELEASE_WAIT_TRIES:-30}"); do
  gh release view "$TAG" --json isDraft,author,assets > "$release" && break
  sleep "${RELEASE_WAIT_SECONDS:-10}"
done
[ -s "$release" ] || { echo "no release for $TAG" >&2; exit 1; }

draft=$(jq -r .isDraft "$release")
if [ "$draft" = true ]; then
  jq -e '.author.login == "kindling-release-bot[bot]"' "$release" > /dev/null \
    || { echo "the draft for $TAG was not made by the release app" >&2; exit 1; }
fi

missing=()
for name in "realmark_${VERSION}_any.tar.gz" SHA256SUMS; do
  want=sha256:$(python3 "$here/package.py" digest "$dist/$name")
  have=$(jq -r --arg n "$name" '.assets[] | select(.name == $n) | .digest' "$release")
  if [ -z "$have" ]; then
    missing+=("$name")
  elif [ "$have" != "$want" ]; then
    echo "$name on $TAG is $have, this run built $want; refusing to replace it" >&2
    exit 1
  fi
done

if [ "${#missing[@]}" -gt 0 ]; then
  [ "$draft" = true ] || { echo "published release $TAG lacks ${missing[*]}" >&2; exit 1; }
  for name in "${missing[@]}"; do
    gh release upload "$TAG" "$dist/$name"
  done
fi

if [ "$draft" = true ]; then
  gh release edit "$TAG" --draft=false --prerelease --latest=false
fi
