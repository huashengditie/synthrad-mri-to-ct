#!/usr/bin/env bash
# Whole chain on 2 train / 1 val / 2 test patients, 1 epoch per member, in its own folder: checks data, code and cluster before the long run.
export SMOKE=1 EPOCHS=1 WALL_H=2
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/tags.sh"
bash "$HERE/job_prep.sh"
for t in $TAGS; do TAG=$t bash "$HERE/job_member.sh"; done
bash "$HERE/job_finish.sh"
