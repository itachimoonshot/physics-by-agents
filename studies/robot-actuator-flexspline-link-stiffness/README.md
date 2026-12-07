# Humanoid Hollow-Shaft Arm Link + Harmonic-Drive Flexspline Elliptical Contact & Root Fillet Stress (SIMULIA Abaqus 2023)

Generic parametric actuator geometry (no vendor, product, or customer data). All CAD assemblies, Abaqus/Standard `NLGEOM` surface-to-surface elliptical cam contact models, cantilever link stiffness verification, 3-mesh convergence, and charts are regenerated from the scripts in this folder.

## What it models
A generic humanoid robot elbow/shoulder actuator pairing a **4340 alloy steel cup flexspline** (`E = 205 GPa`, `ν = 0.29`, `σ_y = 835 MPa`, `σ_e = 420 MPa`, mean radius `R = 30.0 mm`, thin cup wall `t = 0.65 mm`, cup length `L = 36.0 mm`, diaphragm `t_d = 4.5 mm`) under **elliptical wave-generator `NLGEOM` contact** (`u_0 = 0.35 mm`, `μ = 0.05`) plus **`63.0 N·m` rated output torque**, coupled to a **350 mm hollow Al 7075-T6 arm link** (`OD 46 mm / ID 38 mm`, `180 N` tip payload).

Two diaphragm-to-cup transition fillets are compared:
1. **Case A — Baseline fillet (`r_f = 1.5 mm`):** Loaded root fillet Von Mises stress `166.77 MPa` (`Goodman SF = 2.37`), torsional stiffness `k_flex = 252.4 kN·m/rad`.
2. **Case B — Enlarged fillet (`r_f = 3.5 mm`):** Loaded root fillet Von Mises stress `173.52 MPa` (**`+4.1%` higher**, `Goodman SF = 2.26`), torsional stiffness `k_flex = 261.1 kN·m/rad` (`+3.5%`). Under fixed displacement-controlled ovalization (`u_0 = 0.35 mm`), enlarging `r_f` shortens the compliant cup faster than it reduces `K_t`.

## Requirements
- **SIMULIA Abaqus 2023** (`Abaqus/Standard`, `NLGEOM=YES`, surface-to-surface contact)
- **Python 3** with `numpy`, `scipy`, `matplotlib`, `vtk`, and `cadquery` (for 3D CAD export)

## Files
| File | Purpose |
| --- | --- |
| `run_link_check.py` | Abaqus `C3D8I` hollow Al 7075-T6 arm link cantilever stiffness check |
| `build_flexspline_decks.py` | Generates 3D full-360° `C3D8I` flexspline + rigid elliptical wave-generator contact `.inp` decks (`L1–L3`, `r_f = 1.5` & `3.5 mm`) |
| `run_flexspline_study.py` | Runs all Abaqus jobs and invokes `.odb` extraction |
| `extract_flexspline_odb.py` | Extracts peak fillet/rim stresses, contact pressure, `k_flex`, 360° angular profile CSV, and 3D `.vtu` stress fields |
| `assemble_study18.py` | Compiles `solver/results/cases.json` |
| `verify.py` | Frozen 4-gate verification script (`solver/results/verify.json`) |
| `build_flexspline_actuator.py` | Parametric CadQuery 2.8.0 builder for cutaway actuator + hollow arm link (`STEP`/`STL`/`GLB`) |
| `export_flexspline_stress.py` | Exports millimeter-aligned vertex-colored `.ply` flexspline stress meshes |
| `export_study18_charts.py` | Generates the 4 single-panel mobile-legible charts |
| `solver/results/cases.json`, `verify.json`, `flexspline_theta_profile.csv` | Verified Abaqus results (**4/4 gates PASS**) |

## Reproduce verification & runs
```bash
# 1. Verify all 4 physics & convergence gates against solved results
python verify.py

# 2. Generate parametric 3D cutaway CAD
python build_flexspline_actuator.py --out-dir ./cad

# 3. Run full Abaqus 2023 FEA suite (link check + L1/L2/L3 rf=1.5 + L2 rf=3.5)
python run_flexspline_study.py

# 4. Export charts & ParaView stress PLY meshes
STUDY_ROOT=. python export_study18_charts.py
STUDY_ROOT=. python export_flexspline_stress.py
```

## Verified Results Summary (4/4 `verify.py` Gates PASS)
- **Hollow Al 7075-T6 Arm Link (`2,240 C3D8I`, `180 N` tip):** Abaqus `0.3146 mm` vs analytical Timoshenko `0.3137 mm` (**`0.285%`** error, **PASS**); link bending accounts for **78.3%** (`0.3146 mm`) vs flexspline cup torsion **21.7%** (`0.0874 mm`) of total `0.4020 mm` tip deflection.
- **Open-Rim Ovalization (`u_0 = 0.35 mm`):** Abaqus `cos(2θ)` bending `74.82 MPa` (`θ = 0°`: `77.13 MPa`) vs thin-ring analytical `84.87 MPa` (`11.84%` diff, **PASS**).
- **Root Fillet `K_t` Ratio (`r_f = 1.5` vs `3.5 mm`):** Abaqus `0.961` vs Peterson/Pilkey `1.091` (`11.87%` diff, **PASS**).
- **3-Mesh Convergence (`3,584 → 12,096 → 29,696 C3D8I`):** Loaded fillet `σ_vm = 171.47 → 166.77 → 167.92 MPa` (`L2→L3` shift **`0.69%` ≤ 3%**, **PASS**); `u_r,max = 0.3489 → 0.3493 → 0.3494 mm` (**`0.03%` ≤ 2%**, **PASS**).

## Known Limits
Smooth equivalent flexspline rim in FEA (tooth-root local notch factor not resolved separately); linear-elastic 4340 steel (peak loaded `166.8–173.5 MPa` stays well below `835 MPa` yield); steady isothermal contact (`μ = 0.05`) without dynamic gear-mesh excitation.
