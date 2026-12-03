"""Stage 1 of 2 (Flow Advection Trajectory Extraction) for Study #14
(datacenter-coldplate-jet-vs-microchannel).

Integrates dense RK45 streamlines through the solved OpenFOAM 13 fluid VTK
datasets (M4, M2, M5, J4, J2, J5), stitches plenum->orifice->impingement->crossflow
branches for jets, resamples every streamline at uniform physical IntegrationTime
(dt_sample = 50 us = 5e-5 s), scales to mm and shifts Y to match cad_manifest.json,
and writes:
  - flow_advection_data.npz  (allow_pickle=False safe flat arrays + offsets)
  - pv_colorbar_fluid_temp.png (transparent RGBA colorbar, 30-56 C Blue->Cyan->Yellow->Red)
  - flow_advection_manifest.json
  - advection_qc_preview.png (2-panel J2 & M2 diagnostic with t=0,5,10,15,20 ms markers)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
import vtk
from vtk.util import numpy_support

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CFD_ROOT = os.environ.get("CFD_ROOT", os.path.join(BASE_DIR, "cfd"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(BASE_DIR, "paraview"))
os.makedirs(OUT_DIR, exist_ok=True)

DT_SAMPLE = 5e-5  # 50 microseconds uniform physical time step

# Fluid-warming LUT: 30 C -> 56 C+
FLUID_T_MIN = 30.0
FLUID_T_MAX = 56.0
FLUID_LUT_SPEC = [
    (30.0, "#0066FF"),
    (34.0, "#00E5FF"),
    (40.0, "#FFD83D"),
    (48.0, "#FF6B1A"),
    (56.0, "#FF2A2A"),
]
FLUID_STOPS = [((v - FLUID_T_MIN) / (FLUID_T_MAX - FLUID_T_MIN), h) for v, h in FLUID_LUT_SPEC]
FLUID_CMAP = mcolors.LinearSegmentedColormap.from_list("fluid_warming", FLUID_STOPS, N=256)

BG = "#0b0f1a"
CARD_BG = "#111827"
FG = "#f1f5f9"
MUTED = "#94a3b8"


def load_fluid_ug(cid, latest_time):
    path = os.path.join(CFD_ROOT, "runs", cid, "VTK", "fluid", f"{cid}_{latest_time}.vtk")
    r = vtk.vtkUnstructuredGridReader()
    r.SetFileName(path)
    r.ReadAllScalarsOn()
    r.ReadAllVectorsOn()
    r.Update()
    c2p = vtk.vtkCellDataToPointData()
    c2p.SetInputConnection(r.GetOutputPort())
    c2p.Update()
    ug = c2p.GetOutput()
    pd = ug.GetPointData()

    t_arr = numpy_support.vtk_to_numpy(pd.GetArray("T")).astype(np.float64) - 273.15
    tc_vtk = numpy_support.numpy_to_vtk(t_arr, deep=True, array_type=vtk.VTK_FLOAT)
    tc_vtk.SetName("T_C")
    pd.AddArray(tc_vtk)

    u_arr = numpy_support.vtk_to_numpy(pd.GetArray("U")).astype(np.float64)
    um_vtk = numpy_support.numpy_to_vtk(np.linalg.norm(u_arr, axis=1), deep=True, array_type=vtk.VTK_FLOAT)
    um_vtk.SetName("U_mag")
    pd.AddArray(um_vtk)

    pd.SetActiveVectors("U")
    return ug


def run_stream_tracer(ug, seed_coords_m, direction="forward", max_prop=0.060):
    pts = vtk.vtkPoints()
    for p in seed_coords_m:
        pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
    seed_pd = vtk.vtkPolyData()
    seed_pd.SetPoints(pts)

    st = vtk.vtkStreamTracer()
    st.SetInputData(ug)
    st.SetSourceData(seed_pd)
    if direction == "forward":
        st.SetIntegrationDirectionToForward()
    elif direction == "backward":
        st.SetIntegrationDirectionToBackward()
    else:
        st.SetIntegrationDirectionToBoth()
    st.SetIntegratorTypeToRungeKutta45()
    st.SetIntegrationStepUnit(vtk.vtkStreamTracer.CELL_LENGTH_UNIT)
    st.SetInitialIntegrationStep(0.15)
    st.SetMinimumIntegrationStep(0.005)
    st.SetMaximumIntegrationStep(0.35)
    st.SetMaximumPropagation(max_prop)
    st.SetMaximumNumberOfSteps(6000)
    st.SetComputeVorticity(False)
    st.Update()
    return st.GetOutput()


def extract_polylines(polydata):
    """Return list of dicts with pts_m (N,3), t_raw (N,), T_C (N,), U_mag (N,), seed_id."""
    if polydata.GetNumberOfPoints() == 0 or polydata.GetNumberOfLines() == 0:
        return []
    pts_m = numpy_support.vtk_to_numpy(polydata.GetPoints().GetData()).astype(np.float64)
    pd = polydata.GetPointData()
    cd = polydata.GetCellData()
    t_arr = numpy_support.vtk_to_numpy(pd.GetArray("IntegrationTime")).astype(np.float64)
    tc_arr = numpy_support.vtk_to_numpy(pd.GetArray("T_C")).astype(np.float64)
    u_arr = numpy_support.vtk_to_numpy(pd.GetArray("U_mag")).astype(np.float64)
    seed_arr = numpy_support.vtk_to_numpy(cd.GetArray("SeedIds")) if cd.GetArray("SeedIds") else None

    lines = polydata.GetLines()
    lines.InitTraversal()
    id_list = vtk.vtkIdList()
    out = []
    idx = 0
    while lines.GetNextCell(id_list):
        ids = [id_list.GetId(k) for k in range(id_list.GetNumberOfIds())]
        if len(ids) >= 2:
            out.append({
                "seed_id": int(seed_arr[idx]) if seed_arr is not None else idx,
                "pts_m": pts_m[ids],
                "t": t_arr[ids],
                "T_C": tc_arr[ids],
                "U_mag": u_arr[ids],
            })
        idx += 1
    return out


def resample_uniform_time(pts_mm, t_raw, tc, umag, dt=DT_SAMPLE):
    """Ensure strictly monotonic t >= 0 and resample onto uniform dt grid."""
    # Sort by t_raw and deduplicate tiny non-monotonic steps
    order = np.argsort(t_raw)
    t_s = t_raw[order]
    pts_s = pts_mm[order]
    tc_s = tc[order]
    u_s = umag[order]

    # Keep strictly increasing timestamps
    keep = np.concatenate(([True], np.diff(t_s) > 1e-11))
    t_s = t_s[keep]
    pts_s = pts_s[keep]
    tc_s = tc_s[keep]
    u_s = u_s[keep]

    if len(t_s) < 3:
        return None
    t_s = t_s - t_s[0]
    t_max = float(t_s[-1])
    if t_max < dt * 8:
        return None

    t_grid = np.arange(0.0, t_max + 1e-12, dt, dtype=np.float64)
    if len(t_grid) < 8:
        return None

    x_i = np.interp(t_grid, t_s, pts_s[:, 0])
    y_i = np.interp(t_grid, t_s, pts_s[:, 1])
    z_i = np.interp(t_grid, t_s, pts_s[:, 2])
    tc_i = np.interp(t_grid, t_s, tc_s)
    u_i = np.interp(t_grid, t_s, u_s)

    pts_i = np.column_stack([x_i, y_i, z_i])
    if np.any(~np.isfinite(pts_i)) or np.any(~np.isfinite(tc_i)) or np.any(~np.isfinite(u_i)):
        return None
    return pts_i.astype(np.float32), t_grid.astype(np.float32), tc_i.astype(np.float32), u_i.astype(np.float32)


def extract_microchannel_case(ug):
    """Seed dense streamlines across channel height & width (core + heated wall boundary layers)
    and replicate across 5 exposed front channels (y = 22.50..24.30 mm, pitch 0.45 mm)."""
    # Channel in OpenFOAM: y in [0.00010, 0.00035] m (center 0.000225 m), z in [0.003, 0.005] m
    # Primary cutaway channel (y = 22.50 mm): 28 streamlines (core + near-bottom + near-fin walls)
    seeds_primary = []
    # Core & vertical shear profile at y = 0.225 mm (14 streamlines, biased toward bottom wall z=3.0)
    z_core = np.array([3.04, 3.08, 3.14, 3.22, 3.35, 3.55, 3.80, 4.00, 4.20, 4.45, 4.68, 4.82, 4.90, 4.95]) * 1e-3
    for z in z_core:
        seeds_primary.append((0.0003, 0.000225, z))
    # Near-fin-wall heated boundary layers (y = 0.125 mm and y = 0.325 mm, 7 z-levels each = 14)
    z_wall = np.array([3.06, 3.16, 3.35, 3.70, 4.10, 4.55, 4.88]) * 1e-3
    for y_w in (0.000125, 0.000325):
        for z in z_wall:
            seeds_primary.append((0.0003, y_w, z))

    # Secondary adjacent channels (y = 22.95, 23.40, 23.85, 24.30 mm): 8 streamlines per channel
    z_adj = np.array([3.08, 3.22, 3.50, 3.85, 4.15, 4.50, 4.78, 4.92]) * 1e-3
    seeds_adj = [(0.0003, 0.000225, float(z)) for z in z_adj]

    all_seeds = seeds_primary + seeds_adj
    pd_out = run_stream_tracer(ug, all_seeds, direction="forward", max_prop=0.055)
    raw_lines = extract_polylines(pd_out)

    y_shift_base = 22.275  # 0.225 mm -> 22.500 mm
    resampled = []

    for ln in raw_lines:
        sid = ln["seed_id"]
        pts_mm = ln["pts_m"] * 1000.0
        if sid < len(seeds_primary):
            p_copy = pts_mm.copy()
            p_copy[:, 1] += y_shift_base
            res = resample_uniform_time(p_copy, ln["t"], ln["T_C"], ln["U_mag"])
            if res is not None:
                resampled.append(res)
        else:
            # Replicate into 4 adjacent channels behind the cutaway (pitch 0.45 mm)
            for k in range(1, 5):
                p_copy = pts_mm.copy()
                p_copy[:, 1] += y_shift_base + k * 0.45
                res = resample_uniform_time(p_copy, ln["t"], ln["T_C"], ln["U_mag"])
                if res is not None:
                    resampled.append(res)
    return resampled


def extract_jet_case(ug):
    """Seed 8 streamlines inside EACH of the 22 orifices (176 total), integrate BOTH ways,
    stitch backward (clipped to z <= 5.6 mm in plenum) + forward (impingement + crossflow),
    and resample at uniform dt = 50 us."""
    pitch = 0.045 / 22.0
    y_mid = pitch / 2.0

    # 8 seeds per orifice: 4 along x at y_mid + 4 offset in y near orifice edges for wall-jet spread
    offsets = [
        (-0.000095,  0.000000),
        (-0.000035,  0.000000),
        ( 0.000035,  0.000000),
        ( 0.000095,  0.000000),
        (-0.000050, -0.000080),
        ( 0.000050, -0.000080),
        (-0.000050,  0.000080),
        ( 0.000050,  0.000080),
    ]
    seeds = []
    for i in range(22):
        xc = (i + 0.5) * pitch
        for dx, dy in offsets:
            seeds.append((xc + dx, y_mid + dy, 0.00425))

    pd_out = run_stream_tracer(ug, seeds, direction="both", max_prop=0.065)
    raw_lines = extract_polylines(pd_out)

    # Group forward & backward branches by seed_id
    by_seed = {}
    for ln in raw_lines:
        by_seed.setdefault(ln["seed_id"], []).append(ln)

    y_shift_mm = 22.500  # 1.022727 mm -> 23.522727 mm
    resampled = []

    for sid in sorted(by_seed.keys()):
        branches = by_seed[sid]
        bwd = None
        fwd = None
        for br in branches:
            if br["t"][-1] < 0.0:
                bwd = br
            else:
                fwd = br
        if fwd is None:
            continue

        parts_pts, parts_t, parts_tc, parts_u = [], [], [], []
        if bwd is not None:
            # Reverse backward branch so time runs forward from plenum -> orifice
            # Clip plenum start to z <= 0.0056 m so particle starts cleanly just above orifice plate
            z_b = bwd["pts_m"][:, 2]
            mask = z_b <= 0.0056
            if np.any(mask):
                pts_b = bwd["pts_m"][mask][::-1]
                t_b = bwd["t"][mask][::-1]
                tc_b = bwd["T_C"][mask][::-1]
                u_b = bwd["U_mag"][mask][::-1]
                # Drop last point if identical to fwd[0]
                if len(t_b) > 1:
                    parts_pts.append(pts_b[:-1])
                    parts_t.append(t_b[:-1])
                    parts_tc.append(tc_b[:-1])
                    parts_u.append(u_b[:-1])

        parts_pts.append(fwd["pts_m"])
        parts_t.append(fwd["t"])
        parts_tc.append(fwd["T_C"])
        parts_u.append(fwd["U_mag"])

        pts_m = np.concatenate(parts_pts, axis=0)
        t_raw = np.concatenate(parts_t, axis=0)
        tc = np.concatenate(parts_tc, axis=0)
        um = np.concatenate(parts_u, axis=0)

        pts_mm = pts_m * 1000.0
        pts_mm[:, 1] += y_shift_mm

        res = resample_uniform_time(pts_mm, t_raw, tc, um)
        if res is not None:
            resampled.append(res)

    return resampled


def pack_case(streamlines):
    offsets = np.zeros(len(streamlines) + 1, dtype=np.int32)
    pts_list, t_list, tc_list, u_list = [], [], [], []
    t_maxs = []
    for i, (pts, t, tc, u) in enumerate(streamlines):
        offsets[i + 1] = offsets[i] + len(t)
        pts_list.append(pts)
        t_list.append(t)
        tc_list.append(tc)
        u_list.append(u)
        t_maxs.append(float(t[-1]))

    pts_all = np.concatenate(pts_list, axis=0).astype(np.float32)
    t_all = np.concatenate(t_list, axis=0).astype(np.float32)
    tc_all = np.concatenate(tc_list, axis=0).astype(np.float32)
    u_all = np.concatenate(u_list, axis=0).astype(np.float32)

    stats = {
        "n_streamlines": int(len(streamlines)),
        "total_points": int(len(t_all)),
        "dt_sample_s": DT_SAMPLE,
        "t_max_min_s": round(float(np.min(t_maxs)), 6),
        "t_max_median_s": round(float(np.median(t_maxs)), 6),
        "t_max_max_s": round(float(np.max(t_maxs)), 6),
        "vel_min_ms": round(float(np.min(u_all)), 4),
        "vel_max_ms": round(float(np.max(u_all)), 4),
        "temp_min_C": round(float(np.min(tc_all)), 3),
        "temp_max_C": round(float(np.max(tc_all)), 3),
        "bbox_mm": {
            "xmin": round(float(pts_all[:, 0].min()), 4),
            "xmax": round(float(pts_all[:, 0].max()), 4),
            "ymin": round(float(pts_all[:, 1].min()), 4),
            "ymax": round(float(pts_all[:, 1].max()), 4),
            "zmin": round(float(pts_all[:, 2].min()), 4),
            "zmax": round(float(pts_all[:, 2].max()), 4),
        },
    }
    return pts_all, t_all, tc_all, u_all, offsets, stats


def render_fluid_colorbar():
    fig = plt.figure(figsize=(5.4, 1.25), dpi=240, facecolor="none")
    ax = fig.add_axes([0.055, 0.48, 0.89, 0.25])
    norm = mcolors.Normalize(vmin=FLUID_T_MIN, vmax=FLUID_T_MAX)
    cb = matplotlib.colorbar.ColorbarBase(ax, cmap=FLUID_CMAP, norm=norm, orientation="horizontal", extend="max")
    ticks = [30, 34, 40, 48, 56]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["30", "34", "40", "48", "56+"])
    cb.ax.tick_params(labelsize=10.5, colors=FG, length=4, width=1.0)
    cb.set_label("Coolant Tracer Temperature T (°C)", fontsize=11.0, fontweight="bold", color=FG, labelpad=6)
    cb.outline.set_edgecolor("#94a3b8")
    cb.outline.set_linewidth(1.0)
    out_path = os.path.join(OUT_DIR, "pv_colorbar_fluid_temp.png")
    fig.savefig(out_path, dpi=240, transparent=True)
    plt.close(fig)
    return out_path


def render_qc_preview(npz_dict, stats_map):
    """2-panel diagnostic plot of J2 and M2 streamlines colored by fluid T_C (30-56 C)
    with white/magenta physical time-marker dots at t = 0, 5, 10, 15, 20 ms."""
    fig = plt.figure(figsize=(15.2, 8.4), dpi=150, facecolor=BG)
    fig.text(0.05, 0.945, "Flow Advection QC Preview — Lagrangian Streamlines & Isochrones (t = 0, 5, 10, 15, 20 ms)",
             fontsize=14.5, fontweight="bold", color=FG)
    fig.text(0.05, 0.912, "Uniform IntegrationTime resampling (dt = 50 µs)  |  Fluid T LUT: 30 °C (Blue) → 34 °C (Cyan) → 40 °C (Yellow) → 48 °C (Orange) → 56 °C+ (Red)",
             fontsize=9.5, color=MUTED)

    marker_times = [0.0, 0.005, 0.010, 0.015, 0.020]
    marker_colors = ["#ffffff", "#e2e8f0", "#cbd5e1", "#f472b6", "#c084fc"]
    norm = mcolors.Normalize(vmin=FLUID_T_MIN, vmax=FLUID_T_MAX)

    panels = [
        ("M2", "A. Microchannel M2 (4 L/min) — Parabolic Velocity Front & Wall-Layer Warming", [0.055, 0.51, 0.80, 0.34], (2.85, 5.15)),
        ("J2", "B. Confined Jet Array J2 (4 L/min) — 22 Orifices, Impingement & Crossflow Deflection", [0.055, 0.09, 0.80, 0.34], (2.85, 5.85)),
    ]

    for cid, title, rect, zlim in panels:
        ax = fig.add_axes(rect, facecolor=CARD_BG)
        pts = npz_dict[f"{cid}_pts_mm"]
        t = npz_dict[f"{cid}_t_sec"]
        tc = npz_dict[f"{cid}_temp_C"]
        offs = npz_dict[f"{cid}_offsets"]
        n_lines = len(offs) - 1

        segs, cols = [], []
        marker_pts = {mt: [] for mt in marker_times}

        for i in range(n_lines):
            a, b = int(offs[i]), int(offs[i + 1])
            # For M2, plot the primary cutaway channel (y in [22.3, 22.7]) so it's crystal clear
            if cid == "M2" and pts[a, 1] > 22.70:
                continue
            p_xz = pts[a:b, [0, 2]]
            t_i = t[a:b]
            tc_i = tc[a:b]
            seg = np.stack([p_xz[:-1], p_xz[1:]], axis=1)
            segs.append(seg)
            cols.append(0.5 * (tc_i[:-1] + tc_i[1:]))

            for mt in marker_times:
                if t_i[-1] >= mt:
                    idx = int(round(mt / DT_SAMPLE))
                    if idx < len(p_xz):
                        marker_pts[mt].append(p_xz[idx])

        lc = LineCollection(np.concatenate(segs, axis=0), cmap=FLUID_CMAP, norm=norm,
                            linewidths=1.05 if cid == "M2" else 0.75, alpha=0.88, zorder=3)
        lc.set_array(np.concatenate(cols, axis=0))
        ax.add_collection(lc)

        # Plot isochrone marker dots
        for mt, mc in zip(marker_times, marker_colors):
            if marker_pts[mt]:
                mp = np.array(marker_pts[mt])
                ax.scatter(mp[:, 0], mp[:, 1], s=14 if cid == "M2" else 8,
                           c=mc, edgecolors="#0b0f1a", linewidths=0.45,
                           label=f"t = {int(mt*1000)} ms", zorder=5)

        # Reference lines
        ax.axhline(3.0, color="#fb923c", lw=1.2, ls="--", alpha=0.75, zorder=2)
        if cid == "J2":
            ax.axhline(3.75, color="#94a3b8", lw=0.7, ls=":", alpha=0.55)
            ax.axhline(4.75, color="#94a3b8", lw=0.7, ls=":", alpha=0.55)
        else:
            ax.axhline(5.0, color="#94a3b8", lw=0.8, ls="--", alpha=0.55)

        # Die footprint indicator
        ax.plot([8.35, 36.65], [2.92, 2.92], color="#fb923c", lw=3.5, solid_capstyle="butt", zorder=4)

        st = stats_map[cid]
        ax.set_title(f"{title}   [N={st['n_streamlines']} lines, T={st['temp_min_C']:.1f}–{st['temp_max_C']:.1f} °C, |U|_max={st['vel_max_ms']:.2f} m/s, t_med={st['t_max_median_s']*1000:.1f} ms]",
                     fontsize=10.2, fontweight="bold", color=FG, loc="left", pad=6)
        ax.set_xlim(0.0, 45.0)
        ax.set_ylim(*zlim)
        ax.set_xlabel("x (mm)", fontsize=9.2, color=MUTED)
        ax.set_ylabel("z (mm)", fontsize=9.2, color=MUTED)
        ax.tick_params(labelsize=8.5, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#334155")
        ax.legend(loc="upper right", ncol=5, fontsize=8.0, facecolor=BG, edgecolor="#334155", framealpha=0.9, labelcolor=FG)

    cax = fig.add_axes([0.885, 0.14, 0.018, 0.68])
    sm = plt.cm.ScalarMappable(cmap=FLUID_CMAP, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, extend="max")
    cb.set_ticks([30, 34, 40, 48, 56])
    cb.set_ticklabels(["30 °C", "34 °C", "40 °C", "48 °C", "56+ °C"])
    cb.set_label("Fluid Tracer Temperature T (°C)", fontsize=10, fontweight="bold", color=FG)
    cb.ax.tick_params(labelsize=8.8, colors=FG)
    cb.outline.set_edgecolor("#475569")

    out_path = os.path.join(OUT_DIR, "advection_qc_preview.png")
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)
    return out_path


def main():
    cases_data = json.load(open(os.path.join(CFD_ROOT, "results", "cases.json")))
    case_map = {c["case"]: c for c in cases_data["cases"]}

    target_cases = [
        ("M4", "channel"),
        ("M2", "channel"),
        ("M5", "channel"),
        ("J4", "jet"),
        ("J2", "jet"),
        ("J5", "jet"),
    ]

    npz_dict = {}
    stats_map = {}

    for cid, arch in target_cases:
        t_latest = case_map[cid]["latest_time"]
        print(f"Extracting advection trajectories for {cid} ({arch}, t={t_latest})...")
        ug = load_fluid_ug(cid, t_latest)
        if arch == "channel":
            lines = extract_microchannel_case(ug)
        else:
            lines = extract_jet_case(ug)

        pts, t, tc, u, offs, st = pack_case(lines)
        npz_dict[f"{cid}_pts_mm"] = pts
        npz_dict[f"{cid}_t_sec"] = t
        npz_dict[f"{cid}_temp_C"] = tc
        npz_dict[f"{cid}_vel_ms"] = u
        npz_dict[f"{cid}_offsets"] = offs
        stats_map[cid] = st

        bb = st["bbox_mm"]
        print(f"  {cid}: lines={st['n_streamlines']:3d} pts={st['total_points']:6d} "
              f"t_med={st['t_max_median_s']*1000:5.2f}ms t_max={st['t_max_max_s']*1000:5.2f}ms "
              f"U=[{st['vel_min_ms']:.2f},{st['vel_max_ms']:.2f}] T=[{st['temp_min_C']:.1f},{st['temp_max_C']:.1f}] "
              f"y=[{bb['ymin']:.3f},{bb['ymax']:.3f}]")

    npz_path = os.path.join(OUT_DIR, "flow_advection_data.npz")
    np.savez_compressed(npz_path, **npz_dict)
    print(f"Saved {npz_path} ({os.path.getsize(npz_path)/1024:.1f} KB)")

    # Verify allow_pickle=False & zero NaNs
    loaded = np.load(npz_path, allow_pickle=False)
    for k in loaded.files:
        arr = loaded[k]
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values in {k}!")
    loaded.close()
    print("Verified allow_pickle=False load and zero NaNs across all arrays.")

    cb_path = render_fluid_colorbar()
    qc_path = render_qc_preview(npz_dict, stats_map)
    print("Rendered", os.path.basename(cb_path), "and", os.path.basename(qc_path))

    # Recommended animation slow-motion pacing:
    # At 24 fps, dt_phys_per_frame = 0.00010 s (100 us = 2 samples/frame = 417x slow motion):
    # - M2 core (t ~ 22 ms) crosses full 45 mm plate in ~220 frames (9.2 s), or ~15 mm every 3 s
    # - J2 jet shoots through 0.75 mm gap (V ~ 3 m/s -> ~0.25 ms) in 2.5 frames, then sweeps crossflow over ~15-25 ms (~150-250 frames)
    # Wait: dt_phys_per_frame = 0.00015 s (150 us = 3 samples/frame = 278x slow motion) gives snappy, readable transit (~6 s full plate)!
    # Provide both default 0.00010 s (417x) and 0.00015 s (278x) guidance in manifest.
    manifest = {
        "study": "datacenter-coldplate-jet-vs-microchannel",
        "stage": "Stage 1 of 2 — Flow Advection Trajectory Extraction",
        "script": os.path.join(OUT_DIR, "export_flow_advection.py"),
        "data_archive": npz_path,
        "allow_pickle_required": False,
        "zero_nans_verified": True,
        "dt_sample_s": DT_SAMPLE,
        "units": "mm (positions), s (IntegrationTime), deg C (fluid T), m/s (velocity magnitude |U|)",
        "alignment_mm": {
            "microchannel_primary_y_mm": 22.500,
            "microchannel_y_shift_mm": 22.275,
            "microchannel_exposed_channels_y_mm": [22.50, 22.95, 23.40, 23.85, 24.30],
            "jet_array_nozzle_row_y_mm": 23.522727,
            "jet_array_y_shift_mm": 22.500,
        },
        "fluid_temp_colormap": {
            "name": "fluid_warming",
            "range_C": [FLUID_T_MIN, FLUID_T_MAX],
            "clamp_high": True,
            "colorbar_png": cb_path,
            "stops": [
                {
                    "temp_C": v,
                    "t_norm": round((v - FLUID_T_MIN) / (FLUID_T_MAX - FLUID_T_MIN), 4),
                    "hex": h,
                    "rgb_uint8": [int(round(c * 255)) for c in mcolors.to_rgb(h)],
                    "rgb_float": [round(float(c), 4) for c in mcolors.to_rgb(h)],
                }
                for v, h in FLUID_LUT_SPEC
            ],
        },
        "animation_timing_recommendation": {
            "fps": 24,
            "dt_phys_per_frame_s": 0.00010,
            "samples_per_frame": 2,
            "slow_motion_factor": 416.7,
            "fast_option_dt_phys_per_frame_s": 0.00015,
            "notes": "At dt_phys_per_frame = 0.00010 s (417x slow motion, 2 samples/frame), M2 core tracers traverse ~2.1 mm/10 frames (full 45 mm in ~215 frames / 9.0 s) while J2 jets visibly plunge down the 0.30 mm nozzles, impinge on z=3 mm, and sweep rightward in crossflow with crystal clarity.",
        },
        "qc_preview_png": qc_path,
        "cases": stats_map,
    }
    mpath = os.path.join(OUT_DIR, "flow_advection_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote", mpath)


if __name__ == "__main__":
    main()
