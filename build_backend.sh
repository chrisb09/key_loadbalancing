#!/usr/bin/env bash
set -euo pipefail

# Build the optional C acceleration backend used by calculate_imbalance.py.
#
# Usage:
#   ./build_backend.sh [source.c] [output.so]
#
# Environment overrides:
#   CC       C compiler, default: gcc
#   CFLAGS   compiler flags
#   LDFLAGS  linker flags

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source_file="${1:-${script_dir}/redis_imbalance_backend.c}"
output_file="${2:-${script_dir}/.build/libredis_imbalance_backend.so}"

cc="${CC:-gcc}"
cflags="${CFLAGS:--O3 -ffast-math -fPIC -std=c11 -Wall -Wextra}"
ldflags="${LDFLAGS:--shared}"

mkdir -p "$(dirname -- "${output_file}")"

temporary_output="${output_file}.tmp.$$"
trap 'rm -f -- "${temporary_output}"' EXIT

# Intentional word splitting allows conventional multi-flag CFLAGS/LDFLAGS.
# shellcheck disable=SC2086
"${cc}" ${cflags} "${source_file}" ${ldflags} -o "${temporary_output}"

mv -f -- "${temporary_output}" "${output_file}"
trap - EXIT

printf 'Built %s\n' "${output_file}"
