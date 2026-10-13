#!/usr/bin/env bash
# Waits for the 2-node Standalone interface-overhead chains (GPU + CPU) to
# finish, then prints per-condition medians and the Direct-vs-CMI overhead.
set -u

KEYLB="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/key_loadbalancing"
LOG="${KEYLB}/watch_iface_2node.log"

cd "${KEYLB}" || exit 1

ids_from_manifest() {
    awk 'NF {print $NF}' "$1" | paste -sd, -
}

GPU_MANIFEST="gpu_iface_2node_jobs.txt"
CPU_MANIFEST="cpu_iface_2node_jobs.txt"
GPU_IDS="$(ids_from_manifest "${GPU_MANIFEST}")"
CPU_IDS="$(ids_from_manifest "${CPU_MANIFEST}")"

echo "[$(date)] iface_2node watcher started (gpu=${GPU_IDS} cpu=${CPU_IDS})" >> "${LOG}"

wait_for() {
    local ids="$1" label="$2"
    while squeue -h -j "${ids}" 2>/dev/null | grep -q .; do
        sleep 60
    done
    echo "[$(date)] ${label} chain left the queue" >> "${LOG}"
}

wait_for "${GPU_IDS}" "GPU"
wait_for "${CPU_IDS}" "CPU"
sleep 30

echo "=================== sacct: GPU ===================" >> "${LOG}"
sacct -j "${GPU_IDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1
echo "=================== sacct: CPU ===================" >> "${LOG}"
sacct -j "${CPU_IDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1

for m in "${GPU_MANIFEST}" "${CPU_MANIFEST}"; do
    echo "=================== ${m} ===================" >> "${LOG}"
    python3 analyze_replicates.py --job-list "${m}" >> "${LOG}" 2>&1
done

echo "[$(date)] iface_2node watcher finished" >> "${LOG}"
