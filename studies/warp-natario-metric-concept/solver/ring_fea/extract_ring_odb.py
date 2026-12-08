# -*- coding: utf-8 -*-
"""
Abaqus Python (2.7) ODB extractor & 3D VTU exporter for Ohmframe Toroidal Field-Ring
(warp-natario-metric-concept/solver/ring_fea).

Exports concept_ring_fea.vtu in exact METERS with point arrays:
  - U (meters, 3-component vector)
  - S_Mises (MPa, scalar)
aligned to X in [-2.2, 2.2] m, Y,Z in [-10.4, 10.4] m.
"""
from __future__ import division, print_function

import json
import math
import os
import sys

from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL


def nodal_stress(fr, region):
    sub = fr.fieldOutputs["S"].getSubset(region=region, position=ELEMENT_NODAL)
    m_sum = {}
    t_sum = {}
    cnt = {}
    for v in sub.values:
        l = v.nodeLabel
        d = v.data
        m_sum[l] = m_sum.get(l, 0.0) + float(v.mises)
        if l not in t_sum:
            t_sum[l] = [float(x) for x in d]
            cnt[l] = 1
        else:
            ts = t_sum[l]
            for k in range(6):
                ts[k] += float(d[k])
            cnt[l] += 1
    mises = {}
    tensor = {}
    for l, c in cnt.items():
        inv = 1.0 / float(c)
        mises[l] = m_sum[l] * inv / 1.0e6  # Pa -> MPa
        tensor[l] = [x * inv / 1.0e6 for x in t_sum[l]]  # MPa
    return mises, tensor


def export_vtu_meters(vtu_path, nodes_list, elems_list, mises_mpa, disp_m):
    lbl_to_idx = {}
    coords = []
    m_vals = []
    u_vals = []
    for idx, nd in enumerate(nodes_list):
        l = nd.label
        lbl_to_idx[l] = idx
        coords.append((float(nd.coordinates[0]), float(nd.coordinates[1]), float(nd.coordinates[2])))
        m_vals.append(float(mises_mpa.get(l, 0.0)))
        u = disp_m.get(l, (0.0, 0.0, 0.0))
        u_vals.append((float(u[0]), float(u[1]), float(u[2])))

    conn_lines = []
    offsets = []
    types = []
    off = 0
    for el in elems_list:
        c = [lbl_to_idx[l] for l in el.connectivity]
        if len(c) != 8:
            continue
        conn_lines.append(" ".join(str(v) for v in c))
        off += 8
        offsets.append(off)
        types.append(12)  # VTK_HEXAHEDRON

    with open(vtu_path, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <UnstructuredGrid>\n')
        f.write('    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (len(coords), len(types)))
        f.write('      <PointData Scalars="S_Mises" Vectors="U">\n')
        f.write('        <DataArray type="Float32" Name="S_Mises" format="ascii">\n')
        for v in m_vals:
            f.write("%.4f\n" % v)
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Float32" Name="U" NumberOfComponents="3" format="ascii">\n')
        for ux, uy, uz in u_vals:
            f.write("%.6e %.6e %.6e\n" % (ux, uy, uz))
        f.write('        </DataArray>\n')
        f.write('      </PointData>\n')
        f.write('      <Points>\n')
        f.write('        <DataArray type="Float32" NumberOfComponents="3" format="ascii">\n')
        for x, y, z in coords:
            f.write("%.6f %.6f %.6f\n" % (x, y, z))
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
    print("Exported 3D VTU (meters, %d pts, %d hexes) -> %s" % (len(coords), len(types), vtu_path))


def main():
    job_name = sys.argv[1]
    vtu_path = None
    if "--export-vtu" in sys.argv:
        vtu_path = sys.argv[sys.argv.index("--export-vtu") + 1]

    work_dir = os.getcwd()
    odb = openOdb(path=os.path.join(work_dir, job_name + ".odb"), readOnly=True)
    inst = odb.rootAssembly.instances["PART-1-1"]
    coords = {nd.label: (float(nd.coordinates[0]), float(nd.coordinates[1]), float(nd.coordinates[2])) for nd in inst.nodes}

    fr = odb.steps["LORENTZ_AND_2G"].frames[-1]
    disp_m = {v.nodeLabel: (float(v.data[0]), float(v.data[1]), float(v.data[2])) for v in fr.fieldOutputs["U"].values}

    m_ring, t_ring = nodal_stress(fr, inst.elementSets["RING_SOLID"])
    m_strut, _ = nodal_stress(fr, inst.elementSets["STRUT_MAIN"])
    m_flex, _ = nodal_stress(fr, inst.elementSets["STRUT_FLEX"])
    m_all, _ = nodal_stress(fr, inst)

    bore_labels = [nd.label for nd in inst.nodeSets["RING_BORE_NODES"].nodes]
    hoop_bore = []
    ur_bore_mm = []
    for l in bore_labels:
        x, y, z = coords[l]
        th = math.atan2(z, y)
        st, ct = math.sin(th), math.cos(th)
        s = t_ring[l]
        s_th = (st * st) * s[1] + (ct * ct) * s[2] - 2.0 * st * ct * s[5]
        hoop_bore.append(s_th)
        ux, uy, uz = disp_m[l]
        ur = uy * ct + uz * st
        ur_bore_mm.append(ur * 1000.0)

    # Reaction forces on CORE_FLANGE (r = 3.2 m)
    rf_core = fr.fieldOutputs["RF"].getSubset(region=inst.nodeSets["CORE_FLANGE"]).values
    rf1_tot = 0.0
    rf_rad_tot = 0.0
    for v in rf_core:
        x, y, z = coords[v.nodeLabel]
        th = math.atan2(z, y)
        rf1_tot += float(v.data[0])
        rf_rad_tot += abs(float(v.data[1]) * math.cos(th) + float(v.data[2]) * math.sin(th))

    # Total outward Lorentz radial force = 2*pi*R_in*L_ax*P_mag
    p_mag = (20.0 ** 2) / (2.0 * 4.0 * math.pi * 1.0e-7)
    f_lorentz_rad = 2.0 * math.pi * 8.6 * 4.4 * p_mag  # N

    if vtu_path is not None:
        export_vtu_meters(vtu_path, inst.nodes, inst.elements, m_all, disp_m)

    odb.close()

    out = {
        "job": job_name,
        "ring_bore_hoop_max_MPa": max(hoop_bore),
        "ring_bore_hoop_mean_MPa": sum(hoop_bore) / float(len(hoop_bore)),
        "ring_vm_max_MPa": max(m_ring.values()),
        "strut_vm_max_MPa": max(m_strut.values()),
        "flexure_vm_max_MPa": max(m_flex.values()),
        "ring_bore_ur_max_mm": max(ur_bore_mm),
        "ring_bore_ur_mean_mm": sum(ur_bore_mm) / float(len(ur_bore_mm)),
        "total_axial_RF1_MN": rf1_tot / 1.0e6,
        "strut_radial_load_total_MN": rf_rad_tot / 1.0e6,
        "strut_radial_load_mean_MN": (rf_rad_tot / 6.0) / 1.0e6,
        "lorentz_radial_force_total_MN": f_lorentz_rad / 1.0e6,
        "strut_radial_share_pct": (rf_rad_tot / f_lorentz_rad) * 100.0,
    }

    with open(os.path.join(work_dir, job_name + "_extracted.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("[%s] bore hoop max=%.2f MPa (mean=%.2f), ring VM=%.2f MPa, u_r=%.2f mm, strut VM=%.2f MPa" % (
        job_name, out["ring_bore_hoop_max_MPa"], out["ring_bore_hoop_mean_MPa"],
        out["ring_vm_max_MPa"], out["ring_bore_ur_mean_mm"], out["strut_vm_max_MPa"]
    ))


if __name__ == "__main__":
    main()
