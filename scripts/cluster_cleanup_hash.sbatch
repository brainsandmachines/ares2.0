#!/bin/bash
# sha256 of every cluster file in tiers 2-4 of scripts/cluster_cleanup.py (read-only).
# CPU only, shared `main` partition; excludes nodes without /groups and the slow-NFS nodes.
#
#   sbatch scripts/cluster_cleanup_hash.sbatch [workdir]
#
#SBATCH --job-name=cleanup-hash
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=dt-3090-01,cs-3090-01,ise-6000p-01,ise-6000p-02
#SBATCH --output=/home/ashtomer/projects/ares/outs/cleanup_hash_%j.out

set -euo pipefail
cd /home/ashtomer/projects/ares
if [[ -n "${1:-}" ]]; then
    python3 scripts/cluster_cleanup.py remote-hash --workdir "$1" --threads 8
else
    python3 scripts/cluster_cleanup.py remote-hash --threads 8
fi
