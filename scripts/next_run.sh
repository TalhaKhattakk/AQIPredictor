#!/usr/bin/env bash
# Wait until 7 minutes past the next hour, then start the feature pipeline again.
# GitHub's own schedule only starts it every few hours.
set -euo pipefail

wait=$(( (7 * 60 - $(date +%s) % 3600 + 3600) % 3600 ))
echo "next run in $((wait / 60)) minutes"
sleep "$wait"

# A run started by hand or by the schedule keeps the chain going itself. Without this
# check there would be two chains.
newer=$(gh run list --workflow hourly.yml --limit 20 --json databaseId,conclusion \
    --jq "[.[] | select(.databaseId > $GITHUB_RUN_ID and .conclusion != \"cancelled\")] | length" || echo 0)
if [ "$newer" -gt 0 ]; then
    echo "a newer run is already there, nothing to start"
    exit 0
fi

for try in 1 2 3 4 5; do
    if gh workflow run hourly.yml --ref main; then
        exit 0
    fi
    sleep $((try * 20))
done
echo "::warning::could not start the next run, the schedule will do it"
exit 1
