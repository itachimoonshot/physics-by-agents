# -*- coding: utf-8 -*-
"""
Abaqus Python (2.7) ODB extractor & 3D VTU exporter for Study #18
(robot-actuator-flexspline-link-stiffness).

Extracts from <job>.odb (Step 1 PRELOAD_OVALIZE & Step 2 RATED_TORQUE):
  - Open-rim radial ovalization u_r_max, u_r_min, and ovalization bending stress sigma_rim
  - Root fillet Von Mises stress sigma_vm_fillet (preload & loaded 63 N*m)
  - Wave-generator peak contact pressure CPRESS
  - Exact reaction torque equilibrium at CLAMP_BOSS and torsional stiffness k_flex (N*m/rad)
  - Full 360-deg angular profiles vs theta_deg
  - Full 360-deg 3D VTU (VTK_HEXAHEDRON, mm, axis +X, diaphragm X=0) with S_Mises_MPa & U_mm.

Usage:
  abaqus python extract_flexspline_odb.py <job_name> [--preload-vtu <p>] [--loaded-vtu <p>]
"""
from __future__ import division, print_function

import json
import math
import os
import sys

from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL, NODAL


def compute_nodal_stress(s_field, region_elset):
    """Average ELEMENT_NODAL von Mises and full Cartesian stress tensor (S11..S23) per node."""
    sub = s_field.getSubset(region=region_elset, position=ELEMENT_NODAL)
    mises_sum = {}
    tensor_sum = {}
    counts = {}
    for val in sub.values:
        lbl = val.nodeLabel
        m = float(val.mises)
        d = val.data  # (S11, S22, S33, S12, S13, S23)
        mises_sum[lbl] = mises_sum.get(lbl, 0.0) + m
        if lbl not in tensor_sum:
            tensor_sum[lbl] = [float(d[0]), float(d[1]), float(d[2]), float(d[3]), float(d[4]), float(d[5])]
            counts[lbl] = 1
        else:
            ts = tensor_sum[lbl]
            for k in range(6):
                ts[k] += float(d[k])
            counts[lbl] += 1
    mises_out = {}
    tensor_out = {}
    for lbl, cnt in counts.items():
        inv = 1.0 / float(cnt)
        mises_out[lbl] = mises_sum[lbl] * inv
        tensor_out[lbl] = [v * inv for v in tensor_sum[lbl]]
    return mises_out, tensor_out


def hoop_stress_from_cartesian(s_tensor, theta):
    """Transform Cartesian (S22=Syy, S33=Szz, S23=Syz) into cylindrical hoop stress S_theta_theta."""
    syy = s_tensor[1]
    szz = s_tensor[2]
    syz = s_tensor[5]
    st = math.sin(theta)
    ct = math.cos(theta)
    # Unit tangent e_theta = (0, -sin(th), cos(th))
    return (st * st) * syy + (ct * ct) * szz - 2.0 * st * ct * syz


def export_vtu_hex(vtu_path, nodes_list, elems_list, mises_by_lbl, disp_by_lbl):
    """Write ASCII XML .vtu (UnstructuredGrid, VTK_HEXAHEDRON cell type 12) in millimeters."""
    label_to_idx = {}
    coords = []
    mises_vals = []
    disp_vals = []

    for idx, nd in enumerate(nodes_list):
        lbl = nd.label
        label_to_idx[lbl] = idx
        coords.append((float(nd.coordinates[0]), float(nd.coordinates[1]), float(nd.coordinates[2])))
        mises_vals.append(float(mises_by_lbl.get(lbl, 0.0)))
        u = disp_by_lbl.get(lbl, (0.0, 0.0, 0.0))
        disp_vals.append((float(u[0]), float(u[1]), float(u[2])))

    conn_lines = []
    offsets = []
    types = []
    off = 0
    for el in elems_list:
        c = [label_to_idx[lbl] for lbl in el.connectivity]
        if len(c) != 8:
            continue
        conn_lines.append(" ".join(str(v) for v in c))
        off += 8
        offsets.append(off)
        types.append(12)  # VTK_HEXAHEDRON

    n_pts = len(coords)
    n_cells = len(types)

    with open(vtu_path, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <UnstructuredGrid>\n')
        f.write('    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (n_pts, n_cells))
        f.write('      <PointData Scalars="S_Mises_MPa" Vectors="U_mm">\n')
        f.write('        <DataArray type="Float32" Name="S_Mises_MPa" format="ascii">\n')
        for v in mises_vals:
            f.write("%.4f\n" % v)
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Float32" Name="U_mm" NumberOfComponents="3" format="ascii">\n')
        for ux, uy, uz in disp_vals:
            f.write("%.6f %.6f %.6f\n" % (ux, uy, uz))
        f.write('        </DataArray>\n')
        f.write('      </PointData>\n')
        f.write('      <Points>\n')
        f.write('        <DataArray type="Float32" NumberOfComponents="3" format="ascii">\n')
        for x, y, z in coords:
            f.write("%.4f %.4f %.4f\n" % (x, y, z))
        f.write('        </DataArray>\n')
        f.write('      </Points>\n')
        f.write('      <Cells>\n')
        f.write('        <DataArray type="Int32" Name="connectivity" format="ascii">\n')
        for line in conn_lines:
            f.write(line + "\n")
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Int32" Name="offsets" format="ascii">\n')
        for o in offsets:
            f.write("%d\n" % o)
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="UInt8" Name="types" format="ascii">\n')
        for tp in types:
            f.write("%d\n" % tp)
        f.write('        </DataArray>\n')
        f.write('      </Cells>\n')
        f.write('    </Piece>\n')
        f.write('  </UnstructuredGrid>\n')
        f.write('</VTKFile>\n')

    print("Exported 3D Hex VTU (%d points, %d hexes) -> %s" % (n_pts, n_cells, vtu_path))


def get_disp_dict(fr, region_nodes):
    out = {}
    for v in fr.fieldOutputs["U"].getSubset(region=region_nodes).values:
        out[v.nodeLabel] = (float(v.data[0]), float(v.data[1]), float(v.data[2]))
    return out


def get_cpress_dict(fr):
    out = {}
    if "CPRESS" in fr.fieldOutputs:
        for v in fr.fieldOutputs["CPRESS"].values:
            lbl = v.nodeLabel
            cp = float(v.data)
            if lbl not in out or cp > out[lbl]:
                out[lbl] = cp
    return out


def main():
    if len(sys.argv) < 2:
        print("Usage: abaqus python extract_flexspline_odb.py <job_name> [--preload-vtu <p>] [--loaded-vtu <p>]")
        sys.exit(1)

    job_name = sys.argv[1]
    preload_vtu = None
    loaded_vtu = None
    if "--preload-vtu" in sys.argv:
        preload_vtu = sys.argv[sys.argv.index("--preload-vtu") + 1]
    if "--loaded-vtu" in sys.argv:
        loaded_vtu = sys.argv[sys.argv.index("--loaded-vtu") + 1]

    solver_dir = os.getcwd()
    res_dir = os.path.join(solver_dir, "results")
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    odb = openOdb(path=os.path.join(solver_dir, job_name + ".odb"), readOnly=True)
    asm = odb.rootAssembly
    inst = asm.instances["PART-1-1"]

    elset_flex = inst.elementSets["FLEX_SOLID"]
    nset_clamp = inst.nodeSets["CLAMP_BOSS"]
    nset_fillet = inst.nodeSets["FILLET_NODES"]
    nset_rim = inst.nodeSets["OPEN_RIM_NODES"]

    # Collect only flexspline solid nodes (excluding cam shell nodes)
    flex_node_labels = set()
    for el in elset_flex.elements:
        for lbl in el.connectivity:
            flex_node_labels.add(lbl)

    node_coords = {}
    flex_nodes_list = []
    for nd in inst.nodes:
        if nd.label in flex_node_labels:
            flex_nodes_list.append(nd)
            node_coords[nd.label] = (float(nd.coordinates[0]), float(nd.coordinates[1]), float(nd.coordinates[2]))

    fillet_labels = [nd.label for nd in nset_fillet.nodes]
    rim_labels = [nd.label for nd in nset_rim.nodes]
    clamp_labels = set([nd.label for nd in nset_clamp.nodes])

    # Step 1 (PRELOAD_OVALIZE) final frame
    fr1 = odb.steps["PRELOAD_OVALIZE"].frames[-1]
    mises1, tensor1 = compute_nodal_stress(fr1.fieldOutputs["S"], elset_flex)
    disp1 = get_disp_dict(fr1, inst)
    cpress1 = get_cpress_dict(fr1)

    # Step 2 (RATED_TORQUE) final frame
    fr2 = odb.steps["RATED_TORQUE"].frames[-1]
    mises2, tensor2 = compute_nodal_stress(fr2.fieldOutputs["S"], elset_flex)
    disp2 = get_disp_dict(fr2, inst)
    cpress2 = get_cpress_dict(fr2)

    # Open-rim radial deflection & ovalization hoop/bending/VM stress (Step 1)
    ur_rim_list = []
    hoop_rim_list = []
    vm_rim_list = []
    rim_by_th = {}
    for lbl in rim_labels:
        x, y, z = node_coords[lbl]
        r = math.hypot(y, z)
        th = math.atan2(z, y)
        th_key = round((math.degrees(th) % 360.0), 2)
        if th_key >= 359.99:
            th_key = 0.0
        ux, uy, uz = disp1[lbl]
        ur = uy * math.cos(th) + uz * math.sin(th)
        sh = hoop_stress_from_cartesian(tensor1[lbl], th)
        ur_rim_list.append(ur)
        hoop_rim_list.append(abs(sh))
        vm_rim_list.append(mises1[lbl])
        rim_by_th.setdefault(th_key, []).append((r, sh))

    # Pure through-thickness hoop bending stress = (S_hoop_out - S_hoop_in) / 2
    rim_bend_list = []
    th_rads = []
    sb_signed = []
    for th_key in sorted(rim_by_th.keys()):
        pairs = sorted(rim_by_th[th_key], key=lambda p: p[0])
        s_in = pairs[0][1]
        s_out = pairs[-1][1]
        sb = 0.5 * (s_out - s_in)
        rim_bend_list.append(abs(sb))
        th_rads.append(math.radians(th_key))
        sb_signed.append(sb)

    n_th_rim = len(th_rads)
    sigma_rim_bending_theta0 = abs(sb_signed[0]) if sb_signed else 0.0
    sigma_rim_bending_cos2th = (
        abs((2.0 / float(n_th_rim)) * sum([sb * math.cos(2.0 * tr) for sb, tr in zip(sb_signed, th_rads)]))
        if n_th_rim > 0 else 0.0
    )

    u_r_max = max(ur_rim_list)
    u_r_min = min(ur_rim_list)
    sigma_rim_hoop_max = max(hoop_rim_list)
    sigma_rim_bending_max = max(rim_bend_list) if rim_bend_list else 0.0
    sigma_rim_vm_max = max(vm_rim_list)

    # Root fillet peak Von Mises (Step 1 preload & Step 2 loaded)
    sig_fillet_preload = max([mises1[lbl] for lbl in fillet_labels])
    sig_fillet_loaded = max([mises2[lbl] for lbl in fillet_labels])
    sig_global_preload = max(mises1.values())
    sig_global_loaded = max(mises2.values())

    # Peak contact pressure
    cpress_max_preload = max(cpress1.values()) if cpress1 else 0.0
    cpress_max_loaded = max(cpress2.values()) if cpress2 else 0.0

    # Exact reaction torque equilibrium about +X at CLAMP_BOSS (Step 2)
    rf2_vals = fr2.fieldOutputs["RF"].getSubset(region=nset_clamp).values
    t_rxn_nmm = 0.0
    for v in rf2_vals:
        x, y, z = node_coords[v.nodeLabel]
        rf2 = float(v.data[1])
        rf3 = float(v.data[2])
        t_rxn_nmm += (y * rf3 - z * rf2)

    # Torsional wind-up angle Delta_theta between Step 1 and Step 2 at OPEN_RIM_NODES
    dtheta_vals = []
    for lbl in rim_labels:
        x, y, z = node_coords[lbl]
        r = math.hypot(y, z)
        th = math.atan2(z, y)
        u1 = disp1[lbl]
        u2 = disp2[lbl]
        du_y = u2[1] - u1[1]
        du_z = u2[2] - u1[2]
        # Tangential component e_theta = (-sin(th), cos(th))
        du_th = -du_y * math.sin(th) + du_z * math.cos(th)
        dtheta_vals.append(du_th / r)

    delta_theta_rad = sum(dtheta_vals) / float(len(dtheta_vals))
    T_out_Nm = 63.0
    k_flex_Nm_rad = T_out_Nm / abs(delta_theta_rad) if abs(delta_theta_rad) > 1e-12 else 0.0

    # Angular profile vs theta_deg (binned by circumferential angle of nodes)
    # Collect unique angles in [0, 360) rounded to 0.1 deg
    by_theta = {}
    for lbl in rim_labels:
        x, y, z = node_coords[lbl]
        th = math.atan2(z, y)
        th_deg = round((math.degrees(th) % 360.0), 2)
        if th_deg >= 359.99:
            th_deg = 0.0
        ux, uy, uz = disp1[lbl]
        ur = uy * math.cos(th) + uz * math.sin(th)
        hoop = abs(hoop_stress_from_cartesian(tensor1[lbl], th))
        vm = mises1[lbl]
        if th_deg not in by_theta:
            by_theta[th_deg] = {"ur": [], "rim_hoop": [], "rim_vm": [], "fillet_pre": [], "fillet_load": [], "cpress": []}
        by_theta[th_deg]["ur"].append(ur)
        by_theta[th_deg]["rim_hoop"].append(hoop)
        by_theta[th_deg]["rim_vm"].append(vm)

    for lbl in fillet_labels:
        x, y, z = node_coords[lbl]
        th_deg = round((math.degrees(math.atan2(z, y)) % 360.0), 2)
        if th_deg >= 359.99:
            th_deg = 0.0
        if th_deg in by_theta:
            by_theta[th_deg]["fillet_pre"].append(mises1[lbl])
            by_theta[th_deg]["fillet_load"].append(mises2[lbl])

    for lbl, cp in cpress2.items():
        if lbl in node_coords:
            x, y, z = node_coords[lbl]
            th_deg = round((math.degrees(math.atan2(z, y)) % 360.0), 2)
            if th_deg >= 359.99:
                th_deg = 0.0
            if th_deg in by_theta:
                by_theta[th_deg]["cpress"].append(cp)

    theta_profile = []
    for th_deg in sorted(by_theta.keys()):
        b = by_theta[th_deg]
        theta_profile.append({
            "theta_deg": th_deg,
            "u_r_mm": sum(b["ur"]) / float(len(b["ur"])),
            "sigma_rim_hoop_MPa": max(b["rim_hoop"]) if b["rim_hoop"] else 0.0,
            "sigma_rim_vm_MPa": max(b["rim_vm"]) if b["rim_vm"] else 0.0,
            "sigma_fillet_preload_MPa": max(b["fillet_pre"]) if b["fillet_pre"] else 0.0,
            "sigma_fillet_loaded_MPa": max(b["fillet_load"]) if b["fillet_load"] else 0.0,
            "cpress_MPa": max(b["cpress"]) if b["cpress"] else 0.0,
        })

    # Optional VTU exports
    if preload_vtu is not None:
        export_vtu_hex(preload_vtu, flex_nodes_list, elset_flex.elements, mises1, disp1)
    if loaded_vtu is not None:
        export_vtu_hex(loaded_vtu, flex_nodes_list, elset_flex.elements, mises2, disp2)

    odb.close()

    out = {
        "job": job_name,
        "step1_preload": {
            "u_r_max_mm": u_r_max,
            "u_r_min_mm": u_r_min,
            "sigma_rim_bending_theta0_MPa": sigma_rim_bending_theta0,
            "sigma_rim_bending_cos2th_MPa": sigma_rim_bending_cos2th,
            "sigma_rim_bending_max_MPa": sigma_rim_bending_max,
            "sigma_rim_hoop_max_MPa": sigma_rim_hoop_max,
            "sigma_rim_vm_max_MPa": sigma_rim_vm_max,
            "sigma_vm_fillet_max_MPa": sig_fillet_preload,
            "sigma_vm_global_max_MPa": sig_global_preload,
            "cpress_max_MPa": cpress_max_preload,
        },
        "step2_loaded_63Nm": {
            "sigma_vm_fillet_max_MPa": sig_fillet_loaded,
            "sigma_vm_global_max_MPa": sig_global_loaded,
            "cpress_max_MPa": cpress_max_loaded,
            "T_rxn_Nmm": t_rxn_nmm,
            "T_rxn_Nm": t_rxn_nmm / 1000.0,
            "T_equilibrium_error_pct": abs(abs(t_rxn_nmm) - 63000.0) / 63000.0 * 100.0,
            "delta_theta_twist_rad": delta_theta_rad,
            "delta_theta_twist_arcmin": math.degrees(abs(delta_theta_rad)) * 60.0,
            "k_flex_Nm_rad": k_flex_Nm_rad,
        },
        "theta_profile": theta_profile,
    }

    out_json = os.path.join(res_dir, job_name + "_extracted.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    print("[%s] Preload: u_r=[%.4f, %.4f] mm, sig_rim_bend=%.2f MPa (hoop=%.2f), sig_fillet=%.2f MPa, cpress=%.2f MPa" % (
        job_name, u_r_min, u_r_max, sigma_rim_bending_max, sigma_rim_hoop_max, sig_fillet_preload, cpress_max_preload
    ))
    print("[%s] Loaded:  sig_fillet=%.2f MPa (global=%.2f MPa), T_rxn=%.2f Nm (err=%.4f%%), k_flex=%.1f Nm/rad" % (
        job_name, sig_fillet_loaded, sig_global_loaded, t_rxn_nmm / 1000.0,
        out["step2_loaded_63Nm"]["T_equilibrium_error_pct"], k_flex_Nm_rad
    ))


if __name__ == "__main__":
    main()
