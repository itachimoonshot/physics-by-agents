"""Export Blender-ready 3D PLY (vertex-colored RGB uint8) and VTP meshes
from OpenFOAM 13 CHT VTK outputs for Study #14 (datacenter-coldplate-jet-vs-microchannel).

All coordinates are scaled from meters to millimeters (x1000) and shifted in Y
to align with the FreeCAD cutaway assemblies in cad_manifest.json:
  - Microchannel slice: y_of = 0.225 mm -> y = 22.480 mm (0.02 mm proud of y=22.50 mm)
  - Microchannel streamlines: y_of = 0.225 mm -> y = 22.500 mm (+ 5-channel array 22.725..24.525 mm)
  - Jet array slice: y_of = 1.022727 mm -> y = 23.500 mm (0.02 mm proud of y=23.5227 mm)
  - Jet array streamlines: y_of = 1.022727 mm -> y = 23.522727 mm (exact nozzle row 11 center)
"""
import json
import os
import numpy as np
import matplotlib
import matplotlib.colors as mcolors
import vtk
from vtk.util import numpy_support

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CFD_ROOT = os.environ.get("CFD_ROOT", os.path.join(BASE_DIR, "cfd"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(BASE_DIR, "paraview"))
os.makedirs(OUT_DIR, exist_ok=True)

# Shared LUT definitions
TEMP_RANGE = (30.0, 110.0)   # deg C
VEL_RANGE = (0.0, 4.0)       # m/s

TEMP_CMAP = matplotlib.colormaps["inferno"]
VEL_STOPS = [
    (0.00, "#0a1e40"),
    (0.25, "#1565c0"),
    (0.55, "#00b4d8"),
    (0.80, "#48f0ff"),
    (1.00, "#f0ffff"),
]
VEL_CMAP = mcolors.LinearSegmentedColormap.from_list("cyan_vel", VEL_STOPS, N=256)


def map_colors_uint8(values, vmin, vmax, cmap):
    norm = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
    rgba = cmap(norm)
    rgb = np.round(rgba[:, :3] * 255.0).astype(np.uint8)
    arr = numpy_support.numpy_to_vtk(rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    arr.SetNumberOfComponents(3)
    arr.SetName("RGB")
    return arr


def read_ug(path):
    r = vtk.vtkUnstructuredGridReader()
    r.SetFileName(path)
    r.ReadAllScalarsOn()
    r.ReadAllVectorsOn()
    r.Update()
    return r.GetOutput()


def add_T_C_and_Umag(ds):
    """Ensure point-data arrays T_C (deg C) and U_mag (m/s) exist."""
    c2p = vtk.vtkCellDataToPointData()
    c2p.SetInputData(ds)
    c2p.PassCellDataOn()
    c2p.Update()
    out = c2p.GetOutput()

    pd = out.GetPointData()
    t_arr = pd.GetArray("T")
    if t_arr is not None:
        t_np = numpy_support.vtk_to_numpy(t_arr).astype(np.float64) - 273.15
        tc_vtk = numpy_support.numpy_to_vtk(t_np, deep=True, array_type=vtk.VTK_FLOAT)
        tc_vtk.SetName("T_C")
        pd.AddArray(tc_vtk)

    u_arr = pd.GetArray("U")
    if u_arr is not None:
        u_np = numpy_support.vtk_to_numpy(u_arr).astype(np.float64)
        umag_np = np.linalg.norm(u_np, axis=1)
        um_vtk = numpy_support.numpy_to_vtk(umag_np, deep=True, array_type=vtk.VTK_FLOAT)
        um_vtk.SetName("U_mag")
        pd.AddArray(um_vtk)

    return out


def slice_y(ds, y_val_m):
    plane = vtk.vtkPlane()
    plane.SetOrigin(0.0, y_val_m, 0.0)
    plane.SetNormal(0.0, 1.0, 0.0)
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(ds)
    cutter.Update()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(cutter.GetOutputPort())
    tri.Update()
    return tri.GetOutput()


def transform_mm(polydata, y_shift_mm):
    tf = vtk.vtkTransform()
    tf.Translate(0.0, y_shift_mm, 0.0)
    tf.Scale(1000.0, 1000.0, 1000.0)
    f = vtk.vtkTransformPolyDataFilter()
    f.SetTransform(tf)
    f.SetInputData(polydata)
    f.Update()
    return f.GetOutput()


def write_ply_and_vtp(polydata, base_name, scalar_name, vmin, vmax, cmap):
    pd = polydata.GetPointData()
    arr = pd.GetArray(scalar_name)
    if arr is None:
        raise RuntimeError(f"Scalar {scalar_name} missing on {base_name}")
    vals = numpy_support.vtk_to_numpy(arr).astype(np.float64)
    rgb = map_colors_uint8(vals, vmin, vmax, cmap)
    pd.AddArray(rgb)
    pd.SetActiveScalars("RGB")

    # Clean duplicate points only lightly? Keep exact geometry for clean vertex colors
    vtp_path = os.path.join(OUT_DIR, base_name + ".vtp")
    ply_path = os.path.join(OUT_DIR, base_name + ".ply")

    w_vtp = vtk.vtkXMLPolyDataWriter()
    w_vtp.SetFileName(vtp_path)
    w_vtp.SetInputData(polydata)
    w_vtp.SetDataModeToBinary()
    w_vtp.Write()

    w_ply = vtk.vtkPLYWriter()
    w_ply.SetFileName(ply_path)
    w_ply.SetInputData(polydata)
    w_ply.SetFileTypeToBinary()
    w_ply.SetArrayName("RGB")
    w_ply.SetColorModeToDefault()
    w_ply.Write()

    b = polydata.GetBounds()
    return {
        "ply": ply_path,
        "vtp": vtp_path,
        "points": int(polydata.GetNumberOfPoints()),
        "cells": int(polydata.GetNumberOfCells()),
        "scalar": scalar_name,
        "scalar_min": round(float(np.min(vals)), 4),
        "scalar_max": round(float(np.max(vals)), 4),
        "bbox_mm": {
            "xmin": round(float(b[0]), 4), "xmax": round(float(b[1]), 4),
            "ymin": round(float(b[2]), 4), "ymax": round(float(b[3]), 4),
            "zmin": round(float(b[4]), 4), "zmax": round(float(b[5]), 4),
        },
    }


def make_combined_slice(fluid_ug, solid_ug, y_slice_m, y_shift_mm):
    sf = slice_y(fluid_ug, y_slice_m)
    ss = slice_y(solid_ug, y_slice_m)
    # Keep only T_C on both before appending so arrays match cleanly
    for p in (sf, ss):
        pd = p.GetPointData()
        tc = pd.GetArray("T_C")
        for i in range(pd.GetNumberOfArrays() - 1, -1, -1):
            name = pd.GetArrayName(i)
            if name != "T_C":
                pd.RemoveArray(name)
        cd = p.GetCellData()
        for i in range(cd.GetNumberOfArrays() - 1, -1, -1):
            cd.RemoveArray(cd.GetArrayName(i))

    app = vtk.vtkAppendPolyData()
    app.AddInputData(sf)
    app.AddInputData(ss)
    app.Update()
    return transform_mm(app.GetOutput(), y_shift_mm)


def make_streamlines_microchannel(fluid_ug, y_shift_mm, tube_radius_mm=0.045):
    """Seed streamlines at x = 0.0005 m across z in [0.00315, 0.00485] m at y = 0.000225 m."""
    fluid_ug.GetPointData().SetActiveVectors("U")
    pts = vtk.vtkPoints()
    zs = np.linspace(0.00315, 0.00485, 9)
    for z in zs:
        pts.InsertNextPoint(0.0005, 0.000225, float(z))
    seed_pd = vtk.vtkPolyData()
    seed_pd.SetPoints(pts)

    st = vtk.vtkStreamTracer()
    st.SetInputData(fluid_ug)
    st.SetSourceData(seed_pd)
    st.SetIntegrationDirectionToForward()
    st.SetIntegratorTypeToRungeKutta45()
    st.SetIntegrationStepUnit(vtk.vtkStreamTracer.CELL_LENGTH_UNIT)
    st.SetInitialIntegrationStep(0.2)
    st.SetMinimumIntegrationStep(0.01)
    st.SetMaximumIntegrationStep(0.5)
    st.SetMaximumPropagation(0.055)
    st.SetMaximumNumberOfSteps(4000)
    st.SetComputeVorticity(False)
    st.Update()

    # Transform lines to mm FIRST, then tube in mm
    lines_mm = transform_mm(st.GetOutput(), y_shift_mm)
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(lines_mm)
    tube.SetRadius(tube_radius_mm)
    tube.SetNumberOfSides(10)
    tube.CappingOn()
    tube.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(tube.GetOutputPort())
    tri.Update()
    return tri.GetOutput(), lines_mm


def make_streamlines_jet(fluid_ug, y_shift_mm, tube_radius_mm=0.045):
    """Seed streamlines inside all 22 orifices (x = (i+0.5)*S, z = 0.00425 m, y = 0.001022727 m)
    plus a few offset seeds across each orifice width so jet impingement & wall-jet spreading pop."""
    fluid_ug.GetPointData().SetActiveVectors("U")
    pitch = 0.045 / 22.0
    y_mid = pitch / 2.0
    pts = vtk.vtkPoints()
    for i in range(22):
        xc = (i + 0.5) * pitch
        # 3 seeds per orifice (center + +/- 0.07 mm in x) at mid-orifice z = 4.25 mm
        for dx in (-0.00007, 0.0, 0.00007):
            pts.InsertNextPoint(xc + dx, y_mid, 0.00425)
    seed_pd = vtk.vtkPolyData()
    seed_pd.SetPoints(pts)

    st = vtk.vtkStreamTracer()
    st.SetInputData(fluid_ug)
    st.SetSourceData(seed_pd)
    st.SetIntegrationDirectionToBoth()
    st.SetIntegratorTypeToRungeKutta45()
    st.SetIntegrationStepUnit(vtk.vtkStreamTracer.CELL_LENGTH_UNIT)
    st.SetInitialIntegrationStep(0.2)
    st.SetMinimumIntegrationStep(0.01)
    st.SetMaximumIntegrationStep(0.5)
    st.SetMaximumPropagation(0.060)
    st.SetMaximumNumberOfSteps(5000)
    st.SetComputeVorticity(False)
    st.Update()

    lines_mm = transform_mm(st.GetOutput(), y_shift_mm)
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(lines_mm)
    tube.SetRadius(tube_radius_mm)
    tube.SetNumberOfSides(10)
    tube.CappingOn()
    tube.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(tube.GetOutputPort())
    tri.Update()
    return tri.GetOutput(), lines_mm


def make_multichannel_array(tubes_at_22_5):
    """Create 5 copies spanning y = 22.725..24.525 mm (pitch 0.45 mm) for 3D parallax."""
    app = vtk.vtkAppendPolyData()
    for k in range(5):
        dy = 0.225 + k * 0.45  # 22.500 + 0.225 = 22.725, ..., 24.525
        tf = vtk.vtkTransform()
        tf.Translate(0.0, dy, 0.0)
        f = vtk.vtkTransformPolyDataFilter()
        f.SetTransform(tf)
        f.SetInputData(tubes_at_22_5)
        f.Update()
        app.AddInputData(f.GetOutput())
    app.Update()
    return app.GetOutput()


def main():
    cases_data = json.load(open(os.path.join(CFD_ROOT, "results", "cases.json")))
    case_map = {c["case"]: c for c in cases_data["cases"]}

    exports = {}

    # Microchannel cases: M4 (3 L/min), M2 (4 L/min), M5 (6 L/min)
    mc_specs = [
        ("M4", "3lpm"),
        ("M2", "4lpm"),
        ("M5", "6lpm"),
    ]
    y_mc_m = 0.000225
    y_mc_slice_shift = 22.480 - 0.225   # lands at y = 22.480 mm (0.02 mm proud of 22.50 mm)
    y_mc_stream_shift = 22.500 - 0.225  # lands at y = 22.500 mm

    for cid, tag in mc_specs:
        t = case_map[cid]["latest_time"]
        f_path = os.path.join(CFD_ROOT, "runs", cid, "VTK", "fluid", f"{cid}_{t}.vtk")
        s_path = os.path.join(CFD_ROOT, "runs", cid, "VTK", "solid", f"{cid}_{t}.vtk")
        print(f"Processing {cid} ({tag})...")
        fug = add_T_C_and_Umag(read_ug(f_path))
        sug = add_T_C_and_Umag(read_ug(s_path))

        sl = make_combined_slice(fug, sug, y_mc_m, y_mc_slice_shift)
        exports[f"slice_temp_{cid}_{tag}"] = write_ply_and_vtp(
            sl, f"slice_temp_{cid}_{tag}", "T_C", TEMP_RANGE[0], TEMP_RANGE[1], TEMP_CMAP
        )

        tubes, _ = make_streamlines_microchannel(fug, y_mc_stream_shift, tube_radius_mm=0.045)
        exports[f"streamlines_vel_{cid}_{tag}"] = write_ply_and_vtp(
            tubes, f"streamlines_vel_{cid}_{tag}", "U_mag", VEL_RANGE[0], VEL_RANGE[1], VEL_CMAP
        )

        if cid == "M2":
            # Also export temperature-colored streamlines & 5-channel parallax array
            tubes_t = vtk.vtkPolyData()
            tubes_t.DeepCopy(tubes)
            exports["streamlines_temp_M2_4lpm"] = write_ply_and_vtp(
                tubes_t, "streamlines_temp_M2_4lpm", "T_C", TEMP_RANGE[0], TEMP_RANGE[1], TEMP_CMAP
            )
            arr_tubes = make_multichannel_array(tubes)
            exports["streamlines_array_M2_4lpm"] = write_ply_and_vtp(
                arr_tubes, "streamlines_array_M2_4lpm", "U_mag", VEL_RANGE[0], VEL_RANGE[1], VEL_CMAP
            )

    # Jet cases: J4 (3 L/min), J2 (4 L/min), J5 (6 L/min)
    jet_specs = [
        ("J4", "3lpm"),
        ("J2", "4lpm"),
        ("J5", "6lpm"),
    ]
    y_jet_m = (0.045 / 22.0) / 2.0      # 0.0010227273 m
    y_jet_mm = y_jet_m * 1000.0         # 1.0227273 mm
    y_jet_slice_shift = 23.500 - y_jet_mm      # lands at y = 23.500 mm (0.0227 mm proud of 23.5227 mm)
    y_jet_stream_shift = 22.500                # lands at y = 23.522727 mm (exact nozzle row 11 center)

    for cid, tag in jet_specs:
        t = case_map[cid]["latest_time"]
        f_path = os.path.join(CFD_ROOT, "runs", cid, "VTK", "fluid", f"{cid}_{t}.vtk")
        s_path = os.path.join(CFD_ROOT, "runs", cid, "VTK", "solid", f"{cid}_{t}.vtk")
        print(f"Processing {cid} ({tag})...")
        fug = add_T_C_and_Umag(read_ug(f_path))
        sug = add_T_C_and_Umag(read_ug(s_path))

        sl = make_combined_slice(fug, sug, y_jet_m, y_jet_slice_shift)
        exports[f"slice_temp_{cid}_{tag}"] = write_ply_and_vtp(
            sl, f"slice_temp_{cid}_{tag}", "T_C", TEMP_RANGE[0], TEMP_RANGE[1], TEMP_CMAP
        )

        tubes, _ = make_streamlines_jet(fug, y_jet_stream_shift, tube_radius_mm=0.045)
        exports[f"streamlines_vel_{cid}_{tag}"] = write_ply_and_vtp(
            tubes, f"streamlines_vel_{cid}_{tag}", "U_mag", VEL_RANGE[0], VEL_RANGE[1], VEL_CMAP
        )

        if cid == "J2":
            tubes_t = vtk.vtkPolyData()
            tubes_t.DeepCopy(tubes)
            exports["streamlines_temp_J2_4lpm"] = write_ply_and_vtp(
                tubes_t, "streamlines_temp_J2_4lpm", "T_C", TEMP_RANGE[0], TEMP_RANGE[1], TEMP_CMAP
            )

    summary_path = os.path.join(OUT_DIR, "_exports_summary.json")
    with open(summary_path, "w") as f:
        json.dump(exports, f, indent=2)
    print(f"Done! Exported {len(exports)} mesh pairs (.ply + .vtp).")
    for k, v in exports.items():
        bb = v["bbox_mm"]
        print(f"  {k:28s} pts={v['points']:7d} cells={v['cells']:7d} "
              f"x=[{bb['xmin']:.2f},{bb['xmax']:.2f}] y=[{bb['ymin']:.3f},{bb['ymax']:.3f}] z=[{bb['zmin']:.2f},{bb['zmax']:.2f}] "
              f"{v['scalar']}=[{v['scalar_min']:.2f},{v['scalar_max']:.2f}]")


if __name__ == "__main__":
    main()
