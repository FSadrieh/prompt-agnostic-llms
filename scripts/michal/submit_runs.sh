#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/launch_runs_qsub_array.sh"


GROUP="${1:?Usage: $0 <group>}"

qsub -v "RTYPE=rt_HF,GROUP=$GROUP" "${JOB_SCRIPT}"


