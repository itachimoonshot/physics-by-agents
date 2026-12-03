#!/usr/bin/env bash
source /opt/openfoam13/etc/bashrc
set -eo pipefail

CASE_NAME="$1"
MODE="${2:-all}" # mesh | solve | vtk | all
NPROCS="${3:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN_RUNS="${RUNS_DIR:-${SCRIPT_DIR}/runs}"
SRC_DIR="${WIN_RUNS}/${CASE_NAME}"
WORK_ROOT="/tmp/of14_work"
WORK_DIR="${WORK_ROOT}/${CASE_NAME}"

mkdir -p "${WORK_ROOT}"

if [[ "${MODE}" == "mesh" || "${MODE}" == "all" ]]; then
    rm -rf "${WORK_DIR}"
    mkdir -p "${WORK_DIR}"
    cp -r "${SRC_DIR}/0" "${SRC_DIR}/constant" "${SRC_DIR}/system" "${WORK_DIR}/"
    cd "${WORK_DIR}"

    echo "[${CASE_NAME}] blockMesh..."
    blockMesh > log.blockMesh 2>&1

    echo "[${CASE_NAME}] splitMeshRegions..."
    splitMeshRegions -cellZones -overwrite > log.splitMeshRegions 2>&1

    echo "[${CASE_NAME}] checkMesh..."
    checkMesh -region fluid > log.checkMesh.fluid 2>&1
    checkMesh -region solid > log.checkMesh.solid 2>&1
    grep -E "cells:|Mesh OK|FAILED" log.checkMesh.fluid log.checkMesh.solid || true

    # Copy mesh & logs back if mesh-only
    if [[ "${MODE}" == "mesh" ]]; then
        rm -rf "${SRC_DIR}/constant/polyMesh" "${SRC_DIR}/constant/fluid/polyMesh" "${SRC_DIR}/constant/solid/polyMesh"
        cp -r "${WORK_DIR}/constant" "${SRC_DIR}/"
        cp "${WORK_DIR}"/log.* "${SRC_DIR}/"
    fi
fi

if [[ "${MODE}" == "solve" || "${MODE}" == "all" ]]; then
    cd "${WORK_DIR}"
    rm -f solver.done
    rm -rf processor*

    echo "[${CASE_NAME}] decomposePar (${NPROCS} ranks)..."
    decomposePar -allRegions > log.decomposePar 2>&1

    echo "[${CASE_NAME}] foamMultiRun (${NPROCS} ranks)..."
    mpirun --oversubscribe -np "${NPROCS}" foamMultiRun -parallel > log.run 2>&1
    SOLVER_RC=$?

    if [[ ${SOLVER_RC} -eq 0 ]]; then
        echo "[${CASE_NAME}] reconstructPar -latestTime..."
        reconstructPar -allRegions -latestTime > log.reconstructPar 2>&1
        echo "[${CASE_NAME}] foamToVTK -latestTime..."
        foamToVTK -region fluid -latestTime > log.vtk_fluid 2>&1
        foamToVTK -region solid -latestTime > log.vtk_solid 2>&1

        # Sync back cleanly to Windows Shared folder (no processor* dirs)
        rm -rf "${WORK_DIR}"/processor*
        rm -rf "${SRC_DIR}/postProcessing" "${SRC_DIR}/VTK"
        # Remove old numeric time dirs in SRC_DIR except 0
        find "${SRC_DIR}" -maxdepth 1 -regextype posix-extended -regex '.*/[0-9]+(\.[0-9]+)?' ! -name '0' -exec rm -rf {} +
        cp -r "${WORK_DIR}"/* "${SRC_DIR}/"
        echo "done" > "${SRC_DIR}/solver.done"
        echo "[${CASE_NAME}] COMPLETE."
    else
        cp "${WORK_DIR}"/log.* "${SRC_DIR}/" || true
        echo "failed" > "${SRC_DIR}/solver.done"
        echo "[${CASE_NAME}] FAILED (rc=${SOLVER_RC})."
        exit ${SOLVER_RC}
    fi
fi
