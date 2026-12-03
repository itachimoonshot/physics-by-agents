# 2 kW AI GPU Cold Plate: 100 Microchannels vs. 22×22 Confined Jet Array (OpenFOAM 13)

Generic parametric geometry (no product, vendor, or customer data). All CAD assemblies, steady laminar conjugate heat transfer (CHT) cases, verification gates, and Lagrangian flow-advection exports are regenerated from the scripts in this folder.

## What it models
Two competing single-phase copper direct-to-chip cold plate cores on the identical **45.0 × 45.0 mm** wetted footprint (`3.0 mm` copper base, `28.3 × 28.3 mm` centered `2 kW` silicon die footprint, `q'' = 2.4972 MW/m²`, liquid water at `30 °C`, `3 / 4 / 6 L/min`):
1. **Parallel Microchannels (`M1–M5`):** 100 channels (`w = 0.25 mm`, `H = 2.00 mm`, fin `t = 0.20 mm`, `D_h = 0.4444 mm`, aspect ratio `γ = 0.125`, `1.0 mm` copper lid), periodic unit-strip (`0.45 mm` pitch).
2. **Confined-Submerged Jet Array (`J1–J5`):** 22 × 22 = 484 jets (`d = 0.30 mm`, square-equivalent `0.266 mm` in `blockMesh`, pitch `S = 2.0455 mm`, `S/d = 6.82`, standoff `H_j = 0.75 mm`, `H_j/d = 2.50`, `1.0 mm` orifice plate, `2.0 mm` inlet plenum, one-sided cavity outlet at `x = 45 mm`), periodic unit-strip (`2.0455 mm` pitch).

## Requirements
- **OpenFOAM 13** (`foamMultiRun` steady multi-region CHT, OpenFOAM Foundation) on Linux or WSL Ubuntu
- **Python 3** with `numpy`, `matplotlib`, `vtk` (or ParaView `pvpython`), and `cadquery` (for 3D CAD export)
- **bash**

## Files
| File | Purpose |
| --- | --- |
| `make_case.py` | Generates OpenFOAM 13 multi-region `blockMesh` cases (`M1–M5`, `J1–J5`) |
| `run_case.sh` | Runs `blockMesh`, `splitMeshRegions`, `checkMesh`, `foamMultiRun` (MPI), and `foamToVTK` |
| `extract_results.py` | Extracts `R_th`, `ΔP`, `T_s,avg/max/min`, `ΔT_die`, `Nu_d`, `f_D·Re`, energy/mass balance, and `die_profile_x_*.csv` |
| `verify.py` | Frozen analytical correlations & pass/fail check gate (Robinson & Schnitzler 2007, Shah & London 1978, 1D energy balance) |
| `build_coldplates.py` | Parametric CadQuery 2.8.0 builder for full & stepped-cutaway 3D assemblies (`STEP`/`STL`/`GLB`) |
| `export_blender_meshes.py` | Exports millimeter-aligned vertex-colored `.ply`/`.vtp` temperature slices & velocity streamlines |
| `export_flow_advection.py` | Integrates uniform-`IntegrationTime` (`50 μs`) Lagrangian flow trajectories (`flow_advection_data.npz`) |
| `results/cases.json` | Verified 10-case solver outputs (`M1–M5`, `J1–J5`) |
| `results/verify.json` | Output of `python verify.py --results results/cases.json --out results/verify.json` |
| `results/die_profile_x_*.csv` | Streamwise base-bottom temperature profiles along the `28.3 mm` die footprint |

## Reproduce verification & runs
```bash
# 1. Print 1D analytical references & verify solved results
python verify.py --analytic
python verify.py --results results/cases.json --out results/verify.json

# 2. Generate parametric 3D CAD (STEP, watertight STL, GLB)
python build_coldplates.py --out-dir ./cad

# 3. Generate & run OpenFOAM 13 CHT cases (example: 4 L/min baselines)
python make_case.py --out ./runs --cases M2 J2
RUNS_DIR=./runs ./run_case.sh M2 all 8
RUNS_DIR=./runs ./run_case.sh J2 all 8

# 4. Extract metrics & flow trajectories
python extract_results.py --runs ./runs --out ./results
CFD_ROOT=. OUT_DIR=./paraview python export_blender_meshes.py
CFD_ROOT=. OUT_DIR=./paraview python export_flow_advection.py
```

## Verified Results Summary (4 L/min, `30 °C` water, `2 kW`)
- **Microchannels (`M2`, 201,600 cells):** `R_th = 0.01601 K/W`, `T_s,avg = 62.02 °C`, `T_s,max = 66.71 °C`, `ΔT_die = 20.31 K`, `ΔP = 11.31 kPa`, `P_pump = 0.754 W`, `f_D·Re = 93.45` (`-2.66%` vs Shah–London 96, **PASS**), energy balance `+0.04%` (**PASS**), L2→L3 mesh shift `0.59% R_th / 1.31% ΔP` (**PASS**).
- **Confined Jet Array (`J2`, 141,504 cells):** `R_th = 0.03414 K/W`, `T_s,avg = 98.28 °C`, `T_s,max = 106.19 °C`, `ΔT_die = 28.16 K`, `ΔP = 8.40 kPa`, `P_pump = 0.560 W`, `V_max = 3.85 m/s` (exceeds OCP `1.5 m/s` guidance), orifice area audit `-0.000009%` (**PASS**), energy balance `+0.02%` (**PASS**).
- **Honest Gate Findings:** `J2` pitch-averaged `Nu_d = 10.10` vs Robinson & Schnitzler `25.79` (`-60.86%`, **FAIL** — local stagnation reaches `23.98`, but strictly steady laminar wall-jet decay + 22-row one-sided crossflow starves downstream jets). Jet L2→L3 mesh shift (`6.92% R_th`, `16.44% ΔP`) exceeds gate due to sharp square-orifice vena contracta and thin laminar stagnation boundary layers.

## Known Limits
Steady laminar single-phase water, constant fluid/copper properties, uniform manifold (no header losses), square-equivalent jet orifices in `blockMesh`, no TIM/solder/die conduction (plate-to-inlet `R_th`, not junction temperature).
