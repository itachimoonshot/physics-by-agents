#!/usr/bin/env python3
"""Post-processor and physics audit for Study #14 (OpenFOAM 13 steady laminar CHT).

Reads reconstructed OpenFOAM ASCII fields, polyMesh geometry, postProcessing logs,
and solver logs to produce:
  - results/cases.json (PLAN.md §7.2 schema + extended audit metrics)
  - results/die_profile_x_<CASE>.csv (x_mm, T_s_C along 28.3 mm die footprint)
  - Orifice area audit for jet cases
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path
import numpy as np

from make_case import (
    CASES, WATER, L_PLATE, DIE, X_DIE_0, X_DIE_1, Q_TOTAL,
    N_CH, W_CH, H_CH, PITCH_CH, N_JET, D_JET, C_ORIFICE, PITCH_JET,
    T_BASE, H_CAVITY, T_ORIFICE,
)


def latest_time_dir(case_dir: Path) -> str:
    times = []
    for p in case_dir.iterdir():
        if p.is_dir():
            try:
                t = float(p.name)
                if t > 0:
                    times.append((t, p.name))
            except ValueError:
                pass
    if not times:
        raise RuntimeError(f"No time directories found in {case_dir}")
    times.sort()
    return times[-1][1]


def parse_polymesh_points(mesh_dir: Path) -> np.ndarray:
    text = (mesh_dir / "points").read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"\n(\d+)\s*\n\(", text)
    if not m:
        raise RuntimeError(f"Cannot parse points in {mesh_dir}")
    n = int(m.group(1))
    start = m.end()
    end = text.find("\n)", start)
    block = text[start:end]
    nums = np.fromstring(block.replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64)
    return nums.reshape((n, 3))


def parse_polymesh_faces(mesh_dir: Path):
    text = (mesh_dir / "faces").read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"\n(\d+)\s*\n\(", text)
    if not m:
        raise RuntimeError(f"Cannot parse faces in {mesh_dir}")
    start = m.end()
    end = text.find("\n)", start)
    lines = text[start:end].strip().splitlines()
    faces = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        i0 = ln.find("(")
        i1 = ln.rfind(")")
        if i0 >= 0 and i1 > i0:
            faces.append([int(x) for x in ln[i0 + 1:i1].split()])
    return faces


def parse_boundary_patches(mesh_dir: Path) -> dict:
    text = (mesh_dir / "boundary").read_text(encoding="utf-8", errors="ignore")
    patches = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", text):
        name, body = m.group(1), m.group(2)
        if name == "FoamFile":
            continue
        nf = re.search(r"nFaces\s+(\d+);", body)
        sf = re.search(r"startFace\s+(\d+);", body)
        if nf and sf:
            patches[name] = (int(sf.group(1)), int(nf.group(1)))
    return patches


def face_centers_and_areas(points: np.ndarray, faces, start_face: int, n_faces: int):
    centers = np.zeros((n_faces, 3), dtype=np.float64)
    areas = np.zeros(n_faces, dtype=np.float64)
    for k in range(n_faces):
        f = faces[start_face + k]
        pts = points[f]
        c = pts.mean(axis=0)
        centers[k] = c
        # Fan triangulation from centroid
        p0 = pts - c
        p1 = np.roll(p0, -1, axis=0)
        cross = np.cross(p0, p1)
        areas[k] = 0.5 * np.linalg.norm(cross.sum(axis=0))
    return centers, areas


def parse_patch_field(field_path: Path, patch_name: str, is_vector: bool = False):
    text = field_path.read_text(encoding="utf-8", errors="ignore")
    # Locate boundaryField
    bf_idx = text.find("boundaryField")
    if bf_idx < 0:
        raise RuntimeError(f"No boundaryField in {field_path}")
    bf_text = text[bf_idx:]
    m = re.search(rf"\b{re.escape(patch_name)}\s*\{{", bf_text)
    if not m:
        raise RuntimeError(f"Patch {patch_name} not found in {field_path}")
    # Match balanced braces
    idx = m.end()
    depth = 1
    pos = idx
    while pos < len(bf_text) and depth > 0:
        if bf_text[pos] == "{":
            depth += 1
        elif bf_text[pos] == "}":
            depth -= 1
        pos += 1
    block = bf_text[idx:pos - 1]

    # Check nonuniform List
    nm = re.search(r"value\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\((.*?)\)\s*;", block, re.S)
    if nm:
        n = int(nm.group(2))
        raw = nm.group(3)
        if is_vector:
            arr = np.fromstring(raw.replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64)
            return arr.reshape((n, 3))
        return np.fromstring(raw, sep=" ", dtype=np.float64)

    um = re.search(r"value\s+uniform\s+([^;]+);", block)
    if um:
        val_str = um.group(1).strip()
        if is_vector:
            v = np.fromstring(val_str.replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64)
            return v
        return float(val_str)

    raise RuntimeError(f"Cannot parse value for patch {patch_name} in {field_path}")


def parse_internal_max_mag_U(u_path: Path) -> float:
    text = u_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\((.*?)\)\s*;", text, re.S)
    if not m:
        raise RuntimeError(f"Cannot parse internalField in {u_path}")
    n = int(m.group(1))
    arr = np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape((n, 3))
    mags = np.linalg.norm(arr, axis=1)
    return float(mags.max())


def read_dat_series(path: Path):
    rows = []
    if not path.exists():
        return rows
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            pass
    return rows


def parse_checkmesh_cells(log_path: Path) -> int:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"cells:\s+(\d+)", text)
    return int(m.group(1)) if m else 0


def parse_final_residuals(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    res = {}
    for field in ("Ux", "Uy", "Uz", "h", "p_rgh", "e"):
        matches = re.findall(rf"Solving for {field}, Initial residual = ([0-9eE.+\-]+)", text)
        if matches:
            res[field] = float(matches[-1])
    return res


def audit_jet_orifice_area(mesh_dir: Path) -> dict:
    """Measure total orifice cross-section directly from fluid polyMesh internal faces
    lying on z = T_BASE + H_CAVITY (z = 3.75 mm) or z = 4.75 mm, or via orificePlateWalls."""
    points = parse_polymesh_points(mesh_dir)
    faces = parse_polymesh_faces(mesh_dir)
    # Every horizontal face inside the orifice plate at z = T_BASE + H_CAVITY + 0.5*T_ORIFICE (or z=3.75mm)
    # Even cleaner: find all faces whose z-coords are all equal to z_mid = T_BASE + H_CAVITY + T_ORIFICE/2
    # Wait: with even nz_orf (6, 10, 14), there is an exact horizontal plane at z = 4.25 mm!
    z_target = T_BASE + H_CAVITY + 0.5 * T_ORIFICE  # 4.25 mm
    tol = 1e-7
    total_area = 0.0
    n_orf_faces = 0
    for f in faces:
        pts = points[f]
        if np.all(np.abs(pts[:, 2] - z_target) < tol):
            c = pts.mean(axis=0)
            p0 = pts - c
            p1 = np.roll(p0, -1, axis=0)
            a = 0.5 * np.linalg.norm(np.cross(p0, p1).sum(axis=0))
            total_area += a
            n_orf_faces += 1
    target_area = N_JET * (C_ORIFICE ** 2)
    err_pct = (total_area - target_area) / target_area * 100.0
    return {
        "n_orifice_midplane_faces": n_orf_faces,
        "measured_area_mm2": total_area * 1e6,
        "target_area_mm2": target_area * 1e6,
        "err_pct": err_pct,
        "pass_2pct": bool(abs(err_pct) <= 2.0),
    }


def extract_case(case_dir: Path, cid: str, results_dir: Path) -> dict:
    arch, flow_lpm, Tin_C, mesh_level = CASES[cid]
    w = WATER[Tin_C]
    Tin_K = 273.15 + Tin_C
    rho, mu, cp, k_f = w["rho"], w["mu"], w["cp"], w["k"]

    n_strips = N_CH if arch == "channel" else N_JET
    pitch = PITCH_CH if arch == "channel" else PITCH_JET
    Q_strip = Q_TOTAL / n_strips
    Vdot_total = flow_lpm / 60000.0
    A_die_strip = DIE * pitch

    t_dir = latest_time_dir(case_dir)
    fluid_t = case_dir / t_dir / "fluid"
    solid_t = case_dir / t_dir / "solid"
    fluid_mesh = case_dir / "constant" / "fluid" / "polyMesh"
    solid_mesh = case_dir / "constant" / "solid" / "polyMesh"

    n_fluid = parse_checkmesh_cells(case_dir / "log.checkMesh.fluid")
    n_solid = parse_checkmesh_cells(case_dir / "log.checkMesh.solid")
    n_cells = n_fluid + n_solid

    # Parse meshes
    f_pts = parse_polymesh_points(fluid_mesh)
    f_faces = parse_polymesh_faces(fluid_mesh)
    f_patches = parse_boundary_patches(fluid_mesh)

    s_pts = parse_polymesh_points(solid_mesh)
    s_faces = parse_polymesh_faces(solid_mesh)
    s_patches = parse_boundary_patches(solid_mesh)

    # 1. Die surface temperature (z = 0, solid side)
    die_sf, die_nf = s_patches["die"]
    die_c, die_a = face_centers_and_areas(s_pts, s_faces, die_sf, die_nf)
    T_die = parse_patch_field(solid_t / "T", "die", is_vector=False)
    if np.ndim(T_die) == 0:
        T_die = np.full(die_nf, float(T_die))
    A_die_meas = float(die_a.sum())
    T_s_avg_K = float(np.sum(T_die * die_a) / A_die_meas)
    T_s_max_K = float(T_die.max())
    T_s_min_K = float(T_die.min())
    T_s_avg_C = T_s_avg_K - 273.15
    T_s_max_C = T_s_max_K - 273.15
    T_s_min_C = T_s_min_K - 273.15
    dT_die_K = T_s_max_K - T_s_min_K

    # Export die_profile_x_<CASE>.csv (bin by unique x centers to y-average)
    x_round = np.round(die_c[:, 0] * 1e6, 2)  # um precision
    uniq_x = np.unique(x_round)
    prof_path = results_dir / f"die_profile_x_{cid}.csv"
    with prof_path.open("w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["x_mm", "T_s_C"])
        for ux in uniq_x:
            mask = (x_round == ux)
            t_avg_x = float(np.sum(T_die[mask] * die_a[mask]) / np.sum(die_a[mask])) - 273.15
            wr.writerow([f"{ux / 1e3:.4f}", f"{t_avg_x:.4f}"])

    # 2. Inlet & outlet mass flow, bulk T_out, total pressure drop
    in_sf, in_nf = f_patches["inlet"]
    _, in_a = face_centers_and_areas(f_pts, f_faces, in_sf, in_nf)
    out_sf, out_nf = f_patches["outlet"]
    _, out_a = face_centers_and_areas(f_pts, f_faces, out_sf, out_nf)

    phi_in = parse_patch_field(fluid_t / "phi", "inlet", is_vector=False)
    phi_out = parse_patch_field(fluid_t / "phi", "outlet", is_vector=False)
    if np.ndim(phi_in) == 0:
        phi_in = np.full(in_nf, float(phi_in))
    if np.ndim(phi_out) == 0:
        phi_out = np.full(out_nf, float(phi_out))

    mdot_in = float(np.abs(phi_in.sum()))
    mdot_out = float(np.abs(phi_out.sum()))
    mass_err = abs(mdot_out - mdot_in) / mdot_in if mdot_in > 0 else 1.0

    T_out = parse_patch_field(fluid_t / "T", "outlet", is_vector=False)
    if np.ndim(T_out) == 0:
        T_out = np.full(out_nf, float(T_out))
    # Exact mass-flow-weighted bulk outlet temperature: sum(phi * T) / sum(phi)
    T_out_bulk_K = float(np.sum(phi_out * T_out) / np.sum(phi_out))
    T_out_bulk_C = T_out_bulk_K - 273.15

    # Energy balance
    Q_fluid = mdot_out * cp * (T_out_bulk_K - Tin_K)
    energy_err_pct = (Q_fluid - Q_strip) / Q_strip * 100.0

    # Pressure drop: inlet total pressure (mass-flow-weighted) - outlet static pressure (area-avg, ~0)
    p_in = parse_patch_field(fluid_t / "p", "inlet", is_vector=False)
    if np.ndim(p_in) == 0:
        p_in = np.full(in_nf, float(p_in))
    U_in = parse_patch_field(fluid_t / "U", "inlet", is_vector=True)
    if U_in.ndim == 1:
        U_in = np.tile(U_in, (in_nf, 1))
    U_in_sq = np.sum(U_in ** 2, axis=1)
    ptot_in_face = p_in + 0.5 * rho * U_in_sq
    w_in = np.abs(phi_in)
    p_tot_in = float(np.sum(w_in * ptot_in_face) / np.sum(w_in))

    p_out = parse_patch_field(fluid_t / "p", "outlet", is_vector=False)
    if np.ndim(p_out) == 0:
        p_out = np.full(out_nf, float(p_out))
    p_stat_out = float(np.sum(p_out * out_a) / np.sum(out_a))

    dP_Pa = p_tot_in - p_stat_out
    P_pump_W = Vdot_total * dP_Pa

    # 3. Thermal resistance (plate-level OCP definition: (T_s,avg - T_in) / Q_TOTAL)
    R_th_KperW = (T_s_avg_K - Tin_K) / Q_TOTAL
    h_avg_plate = Q_strip / (A_die_meas * (T_s_avg_K - Tin_K))

    # 4. Convective impingement/wall heat transfer coefficient on fluid_to_solid over die footprint
    if_sf, if_nf = f_patches["fluid_to_solid"]
    if_c, if_a = face_centers_and_areas(f_pts, f_faces, if_sf, if_nf)
    T_if = parse_patch_field(fluid_t / "T", "fluid_to_solid", is_vector=False)
    q_if = parse_patch_field(fluid_t / "wallHeatFlux", "fluid_to_solid", is_vector=False)
    if np.ndim(T_if) == 0:
        T_if = np.full(if_nf, float(T_if))
    if np.ndim(q_if) == 0:
        q_if = np.full(if_nf, float(q_if))

    # Select interface faces over the die footprint x in [X_DIE_0, X_DIE_1]
    in_die_if = (if_c[:, 0] >= X_DIE_0 - 1e-9) & (if_c[:, 0] <= X_DIE_1 + 1e-9)
    A_if_die = float(if_a[in_die_if].sum())
    T_wall_imp_K = float(np.sum(T_if[in_die_if] * if_a[in_die_if]) / A_if_die)
    # Note: OpenFOAM wallHeatFlux on fluid patch is heat flux leaving fluid (negative when fluid is heated)
    Q_if_die = float(np.abs(np.sum(q_if[in_die_if] * if_a[in_die_if])))
    q_if_die = Q_if_die / A_if_die  # W/m^2 over wetted interface above die
    h_conv_impingement = q_if_die / (T_wall_imp_K - Tin_K)

    # Also compute overall interface heat transfer (all x) for diagnostics
    Q_if_all = float(np.abs(np.sum(q_if * if_a)))
    T_wall_all_K = float(np.sum(T_if * if_a) / float(if_a.sum()))

    # 5. Dimensionless numbers: Nu_d (jet) / Nu_Dh (channel), fRe_implied (channel)
    if arch == "jet":
        Nu_d = h_conv_impingement * D_JET / k_f
        Nu_d_plate_base = h_avg_plate * D_JET / k_f
        fRe_implied = 0.0
    else:
        Dh = 2.0 * W_CH * H_CH / (W_CH + H_CH)
        V_ch = Vdot_total / (N_CH * W_CH * H_CH)
        Re_ch = rho * V_ch * Dh / mu
        # PLAN §7.1: fRe = dP_plate * Dh / L * 2 / (rho * V^2) * Re
        fRe_implied = dP_Pa * (Dh / L_PLATE) * (2.0 / (rho * V_ch ** 2)) * Re_ch
        # Channel convective Nu_Dh (using bulk mean T_b = 0.5*(Tin + Tout) as local fluid ref, or Tin)
        T_bulk_mean_K = 0.5 * (Tin_K + T_out_bulk_K)
        h_conv_ch = q_if_die / (T_wall_imp_K - T_bulk_mean_K)
        Nu_d = h_conv_ch * Dh / k_f
        Nu_d_plate_base = h_avg_plate * Dh / k_f

    # 6. Max velocity anywhere in fluid
    V_max_m_s = parse_internal_max_mag_U(fluid_t / "U")

    # 7. Monitored convergence flatness over last 200 iterations
    t_hist = read_dat_series(case_dir / "postProcessing" / "solid" / "dieTavg" / "0" / "surfaceFieldValue.dat")
    p_hist = read_dat_series(case_dir / "postProcessing" / "fluid" / "inletP" / "0" / "surfaceFieldValue.dat")
    conv_dT_pct = 0.0
    conv_dP_pct = 0.0
    if len(t_hist) >= 21:
        t_now = t_hist[-1][1]
        t_prev = t_hist[-21][1]
        conv_dT_pct = abs(t_now - t_prev) / max(1e-9, abs(t_now - Tin_K)) * 100.0
    if len(p_hist) >= 21:
        p_now = p_hist[-1][1]
        p_prev = p_hist[-21][1]
        conv_dP_pct = abs(p_now - p_prev) / max(1e-9, abs(p_now)) * 100.0

    residuals = parse_final_residuals(case_dir / "log.run")

    rec = {
        "case": cid,
        "arch": arch,
        "flow_lpm": flow_lpm,
        "Tin_C": Tin_C,
        "mesh": mesh_level,
        "n_cells": n_cells,
        "n_cells_fluid": n_fluid,
        "n_cells_solid": n_solid,
        "latest_time": int(float(t_dir)),
        "Q_W": round(Q_strip, 6),
        "A_die_strip_mm2": round(A_die_meas * 1e6, 6),
        "mdot_kg_s": round(mdot_out, 8),
        "mass_err": round(mass_err, 8),
        "dP_Pa": round(dP_Pa, 2),
        "R_th_KperW": round(R_th_KperW, 6),
        "T_s_avg_C": round(T_s_avg_C, 3),
        "T_s_max_C": round(T_s_max_C, 3),
        "T_s_min_C": round(T_s_min_C, 3),
        "dT_die_K": round(dT_die_K, 3),
        "T_out_bulk_C": round(T_out_bulk_C, 3),
        "T_wall_impingement_C": round(T_wall_imp_K - 273.15, 3),
        "h_avg": round(h_avg_plate, 2),
        "h_conv_impingement": round(h_conv_impingement, 2),
        "Nu_d": round(Nu_d, 4),
        "Nu_d_plate_overall": round(Nu_d_plate_base, 4),
        "fRe_implied": round(fRe_implied, 3),
        "V_max_m_s": round(V_max_m_s, 4),
        "energy_err_pct": round(energy_err_pct, 4),
        "P_pump_W": round(P_pump_W, 5),
        "Q_interface_total_W": round(Q_if_all, 4),
        "conv_dT_last200_pct": round(conv_dT_pct, 5),
        "conv_dP_last200_pct": round(conv_dP_pct, 5),
        "final_residuals": residuals,
    }

    if arch == "jet":
        rec["orifice_audit"] = audit_jet_orifice_area(fluid_mesh)

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    results_dir = Path(args.out)
    results_dir.mkdir(parents=True, exist_ok=True)

    cids = args.cases if args.cases else [c for c in CASES if (runs_dir / c / "solver.done").exists()]
    records = []
    for cid in cids:
        cdir = runs_dir / cid
        if not (cdir / "solver.done").exists():
            print(f"Skipping {cid} (no solver.done)")
            continue
        rec = extract_case(cdir, cid, results_dir)
        records.append(rec)
        print(
            f"{cid}: cells={rec['n_cells']} dP={rec['dP_Pa']:.1f} Pa "
            f"R_th={rec['R_th_KperW']:.5f} K/W Ts_avg={rec['T_s_avg_C']:.2f} C "
            f"dT_die={rec['dT_die_K']:.2f} K Tout={rec['T_out_bulk_C']:.2f} C "
            f"Nu={rec['Nu_d']:.2f} fRe={rec['fRe_implied']:.2f} Vmax={rec['V_max_m_s']:.2f} m/s "
            f"E_err={rec['energy_err_pct']:.3f}% m_err={rec['mass_err']:.2e}"
        )
        if "orifice_audit" in rec:
            oa = rec["orifice_audit"]
            print(f"   orifice_audit: {oa['measured_area_mm2']:.5f} vs {oa['target_area_mm2']:.5f} mm^2 (err={oa['err_pct']:.4f}%)")

    out_json = results_dir / "cases.json"
    out_json.write_text(json.dumps({"cases": records}, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
