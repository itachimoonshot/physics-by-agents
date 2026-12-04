# -*- coding: utf-8 -*-
"""
Abaqus Python (2.7) ODB extraction and 3D VTU stress-field exporter.

Extracts from <job>.odb:
  - Time histories: t_s, w_tip_mm, M_root_Nm (pair = 2*M_hinge), sigma_vm_fillet_MPa, sigma_vm_clevis_MPa
  - Peak latch-up metrics
  - Optional 3D VTU (XML UnstructuredGrid, millimeters, aligned to H1 (0, +/-140, 0))
    containing both +140 mm and mirrored -140 mm root hinges with nodal S_Mises_MPa and U_mm.

Usage:
  abaqus python extract_odb.py <job_name> [--export-vtu <output.vtu>]
"""
from __future__ import division, print_function

import json
import math
import os
import sys

from odbAccess import openOdb
from abaqusConstants import NODAL, ELEMENT_NODAL, INTEGRATION_POINT


def export_vtu_pair(vtu_path, nodes_list, elems_list, mises_by_label, disp_by_label):
    """
    Write ASCII XML .vtu (UnstructuredGrid) with VTK_QUADRATIC_TETRA (cell type 24)
    for BOTH the +140 mm root hinge and its Y-mirrored -140 mm twin (aligned to H1 (0, +/-140, 0) mm).
    """
    # Map Abaqus node label -> 0-based index for +Y hinge
    n_half = len(nodes_list)
    label_to_idx = {}
    coords = []
    mises_vals = []
    disp_vals = []

    for idx, nd in enumerate(nodes_list):
        lbl = nd.label
        label_to_idx[lbl] = idx
        x, y, z = float(nd.coordinates[0]), float(nd.coordinates[1]), float(nd.coordinates[2])
        coords.append((x, y, z))
        mises_vals.append(float(mises_by_label.get(lbl, 0.0)))
        u = disp_by_label.get(lbl, (0.0, 0.0, 0.0))
        disp_vals.append((float(u[0]), float(u[1]), float(u[2])))

    # Append mirrored -Y hinge nodes (y -> -y, Uy -> -Uy)
    for idx in range(n_half):
        x, y, z = coords[idx]
        coords.append((x, -y, z))
        mises_vals.append(mises_vals[idx])
        ux, uy, uz = disp_vals[idx]
        disp_vals.append((ux, -uy, uz))

    # Build connectivity for +Y hinge and mirrored -Y hinge
    # Mirror swaps vertices (1, 2) and mid-edges (4, 6), (8, 9) to keep positive Jacobian
    conn_lines = []
    offsets = []
    types = []
    off = 0

    for el in elems_list:
        c = [label_to_idx[lbl] for lbl in el.connectivity]
        if len(c) != 10:
            continue
        conn_lines.append(" ".join(str(v) for v in c))
        off += 10
        offsets.append(off)
        types.append(24)  # VTK_QUADRATIC_TETRA

    for el in elems_list:
        c = [label_to_idx[lbl] + n_half for lbl in el.connectivity]
        if len(c) != 10:
            continue
        # Swap (1<->2), (4<->6), (8<->9) for positive orientation under Y-reflection
        cm = [c[0], c[2], c[1], c[3], c[6], c[5], c[4], c[7], c[9], c[8]]
        conn_lines.append(" ".join(str(v) for v in cm))
        off += 10
        offsets.append(off)
        types.append(24)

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

    print("Exported 3D VTU (%d points, %d quadratic tets) -> %s" % (n_pts, n_cells, vtu_path))


def compute_nodal_mises(s_field, clevis_inst):
    """Average ELEMENT_NODAL von Mises stress to each node of CLEVIS_1."""
    sub = s_field.getSubset(region=clevis_inst, position=ELEMENT_NODAL)
    sums = {}
    counts = {}
    for val in sub.values:
        lbl = val.nodeLabel
        m = float(val.mises)
        sums[lbl] = sums.get(lbl, 0.0) + m
        counts[lbl] = counts.get(lbl, 0) + 1
    out = {}
    for lbl, s_tot in sums.items():
        out[lbl] = s_tot / float(counts[lbl])
    return out


def main():
    if len(sys.argv) < 2:
        print("Usage: abaqus python extract_odb.py <job_name> [--export-vtu <path>]")
        sys.exit(1)

    job_name = sys.argv[1]
    vtu_path = None
    if "--export-vtu" in sys.argv:
        idx = sys.argv.index("--export-vtu")
        if idx + 1 < len(sys.argv):
            vtu_path = sys.argv[idx + 1]

    fea_dir = os.getcwd()
    odb_path = os.path.join(fea_dir, job_name + ".odb")
    res_dir = os.path.join(fea_dir, "results")
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    odb = openOdb(path=odb_path, readOnly=True)
    asm = odb.rootAssembly
    inst_clevis = asm.instances["CLEVIS_1"]
    inst_wing = asm.instances["WING_1"]

    set_mount = asm.nodeSets["MOUNT_FACE"]
    set_fillet = asm.nodeSets["FILLET_NODES"]
    set_tip = asm.nodeSets["WING_TIP"]

    fillet_labels = set([nd.label for nd in set_fillet.nodes[0]])
    # Map mount face node labels to (X, Z) coords for reaction moment about pin (0, 0)
    mount_coords = {}
    for nd in set_mount.nodes[0]:
        mount_coords[nd.label] = (float(nd.coordinates[0]), float(nd.coordinates[2]))

    # Collect frames across LATCH_IMPACT and (optional) POST_LATCH_RING
    all_frames = []
    t_offset = 0.0
    for sname in ("LATCH_IMPACT", "POST_LATCH_RING"):
        if sname in odb.steps:
            st = odb.steps[sname]
            for f_i, fr in enumerate(st.frames):
                if sname == "POST_LATCH_RING" and f_i == 0:
                    continue  # avoid duplicate t=0.16 frame
                all_frames.append((t_offset + float(fr.frameValue), fr))
            t_offset += float(st.timePeriod)

    t_list = []
    w_tip_list = []
    m_root_list = []
    sig_fillet_list = []
    sig_clevis_list = []

    peak_sig_fillet = -1.0
    peak_frame_idx = 0

    for fidx, (t_val, fr) in enumerate(all_frames):
        t_list.append(t_val)

        # Tip deflection U3 (mm)
        u_tip_vals = fr.fieldOutputs["U"].getSubset(region=set_tip).values
        w_tip = float(u_tip_vals[0].data[2]) if len(u_tip_vals) > 0 else 0.0
        w_tip_list.append(w_tip)

        # Reaction moment about pin (X=0, Z=0) summed over MOUNT_FACE (N*mm -> N*m, x2 for pair)
        rf_mount = fr.fieldOutputs["RF"].getSubset(region=set_mount).values
        my_hinge_nmm = 0.0
        for v in rf_mount:
            x_n, z_n = mount_coords[v.nodeLabel]
            rf1 = float(v.data[0])
            rf3 = float(v.data[2])
            my_hinge_nmm += (z_n * rf1 - x_n * rf3)
        m_root_nm = 2.0 * my_hinge_nmm / 1000.0
        m_root_list.append(m_root_nm)

        # Nodal-averaged Von Mises stress on CLEVIS_1 and FILLET_NODES
        s_nodal = compute_nodal_mises(fr.fieldOutputs["S"], inst_clevis)
        sig_clevis = max(s_nodal.values()) if s_nodal else 0.0
        sig_fillet = max([s_nodal.get(lbl, 0.0) for lbl in fillet_labels]) if fillet_labels else 0.0
        sig_fillet_list.append(sig_fillet)
        sig_clevis_list.append(sig_clevis)

        if sig_fillet > peak_sig_fillet:
            peak_sig_fillet = sig_fillet
            peak_frame_idx = fidx

    # Peak metrics
    max_abs_w_tip = max([abs(w) for w in w_tip_list])
    max_abs_m_root = max([abs(m) for m in m_root_list])
    max_sig_clevis = max(sig_clevis_list)

    # Export 3D VTU at peak latch-up frame if requested
    if vtu_path is not None:
        _, fr_pk = all_frames[peak_frame_idx]
        mises_pk = compute_nodal_mises(fr_pk.fieldOutputs["S"], inst_clevis)
        u_sub = fr_pk.fieldOutputs["U"].getSubset(region=inst_clevis).values
        disp_pk = {}
        for v in u_sub:
            disp_pk[v.nodeLabel] = (float(v.data[0]), float(v.data[1]), float(v.data[2]))
        export_vtu_pair(vtu_path, inst_clevis.nodes, inst_clevis.elements, mises_pk, disp_pk)

    odb.close()

    out_data = {
        "job": job_name,
        "num_frames": len(all_frames),
        "t_end_s": t_list[-1] if t_list else 0.0,
        "peak_frame_idx": peak_frame_idx,
        "peak_time_s": t_list[peak_frame_idx] if t_list else 0.0,
        "sigma_vm_fillet_max_MPa": peak_sig_fillet,
        "sigma_vm_clevis_max_MPa": max_sig_clevis,
        "M_root_max_Nm": max_abs_m_root,
        "w_tip_max_mm": max_abs_w_tip,
        "t_s": t_list,
        "w_tip_mm": w_tip_list,
        "M_root_Nm": m_root_list,
        "sigma_vm_fillet_MPa": sig_fillet_list,
        "sigma_vm_clevis_MPa": sig_clevis_list,
    }

    out_json = os.path.join(res_dir, job_name + "_extracted.json")
    with open(out_json, "w") as f:
        json.dump(out_data, f, indent=2)

    print("[%s] Peak @ t=%.4f s: sigma_vm_fillet=%.2f MPa (clevis=%.2f MPa), M_root=%.2f N*m, w_tip=%.2f mm" % (
        job_name, out_data["peak_time_s"], peak_sig_fillet, max_sig_clevis, max_abs_m_root, max_abs_w_tip
    ))


if __name__ == "__main__":
    main()
