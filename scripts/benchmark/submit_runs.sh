#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/launch_runs_qsub_array.sh"


qsub -v RTYPE=rt_HF "${JOB_SCRIPT}"


