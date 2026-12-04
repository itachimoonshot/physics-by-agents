# SmallSat 3-Panel Solar Wing Deployment: Latch-Up Shock Stress & Reaction-Wheel Counter-Torque (SIMULIA Abaqus 2023)

Generic parametric spacecraft geometry (no product, mission, vendor, or customer data). All CAD assemblies, 4-DOF multibody deployment dynamics, 3D Abaqus latch-up impact FEA, 3-mesh convergence, verification gates, and charts are regenerated from the scripts in this folder.

## What it models
A generic **50 kg LEO SmallSat bus** (`420 × 420 × 620 mm`, pitch inertia `I_sat = 2.50 kg·m²`) deploying an accordion (Z-fold) **3-panel CFRP-honeycomb solar wing** (`3 × 600 × 400 × 16 mm`, `4.80 kg`, `1.86 m` deployed span, `I_wing_root = 5.526 kg·m²`, `EI = 1,561.6 N·m²`, `κGA = 1.116 MN`) via a pair of **Al 7075-T6** (`E = 71.7 GPa`, `σ_y = 503 MPa`) root latching clevis hinges at `Y = ±140 mm` with `R = 2.0 mm` hard-stop abutment fillets.

Two deployment configurations are compared in both free-floating microgravity and reaction-wheel-held attitude modes:
1. **Case A — Undamped torsion springs:** Minimal bearing friction (`c = [0.02, 0.02, 0.01] N·m·s/rad`), deploys in `2.05 s`, latches at `ω_latch = 0.855 rad/s` (`49.0 °/s`).
2. **Case B — Viscous rotary dampers:** Compact dampers (`c = [2.15, 0.45, 0.22] N·m·s/rad`), deploys in `6.01 s`, latches at `ω_latch = 0.262 rad/s` (`15.0 °/s` — **3.26× slower**, **10.62× lower shock kinetic energy**).

## Requirements
- **SIMULIA Abaqus 2023** (`Abaqus/Standard`, `NLGEOM=YES`, Implicit Dynamics + Lanczos Modal)
- **Python 3** with `numpy`, `scipy`, `matplotlib`, `vtk` (or ParaView `pvpython`), and `cadquery` (for 3D CAD export)

## Files
| File | Purpose |
| --- | --- |
| `multibody_sim.py` | Coupled 4-DOF Lagrangian multibody ODE solver (free-floating + RW-held, Undamped vs Damped) |
| `run_wing_check.py` | Abaqus 3-layer CFRP/Al-honeycomb `S4R` Timoshenko cantilever bending & Lanczos modal check |
| `build_hinge_models.py` | Builds 3D Al 7075-T6 root clevis `C3D10` + `B31` flexible wing Abaqus `.inp` decks (`L1`, `L2`, `L3`, Damped `L2`) |
| `run_abaqus_study.py` | Orchestrates Abaqus jobs, extraction, `kinematics.npz` assembly, and `cases.json` |
| `extract_odb.py` | Extracts peak fillet Von Mises stress, root moment, tip whip, time histories, and 3D `.vtu` stress fields via `abaqus python` |
| `verify.py` | Frozen 4-gate physics & convergence verification script (`fea/results/verify.json`) |
| `build_smallsat_wing.py` | Parametric CadQuery 2.8.0 builder for bus, root hinges, and 3-panel Z-fold wing (`STEP`/`STL`/`GLB`) |
| `export_hinge_stress.py` | Converts Abaqus `.vtu` root-hinge stress fields to millimeter-aligned vertex-colored `.ply` meshes |
| `export_study29_charts.py` | Generates the 4 single-panel mobile-legible verification & engineering charts |
| `fea/results/cases.json` | Verified multibody + Abaqus 5-job results (`M_root`, `σ_vm`, `w_tip`, `τ_RW`, 3-mesh convergence) |
| `fea/results/verify.json` | Output of `python verify.py` (**4/4 gates PASS**) |
| `fea/results/kinematics.npz` | Combined 26-array deployment & post-latch ringing trajectories (`allow_pickle=False` safe) |

## Reproduce verification & runs
```bash
# 1. Verify all 4 physics & convergence gates against solved results
python verify.py

# 2. Re-run 4-DOF multibody deployment ODE (no Abaqus license needed)
python multibody_sim.py

# 3. Generate parametric 3D CAD assemblies & pivot-local parts
python build_smallsat_wing.py --out-dir ./cad

# 4. Run full Abaqus 2023 FEA suite (wing Timoshenko check + L1/L2/L3 undamped + L2 damped)
python run_abaqus_study.py

# 5. Export charts & ParaView stress PLY meshes
STUDY_ROOT=. python export_study29_charts.py
STUDY_ROOT=. python export_hinge_stress.py
```

## Verified Results Summary (4/4 `verify.py` Gates PASS)
| Gate / Metric | Undamped (Case A) | Viscous-Damped (Case B) | Verification / Ratio |
| --- | ---: | ---: | --- |
| Root hard-stop fillet `σ_vm,max` (`L2`, 23.6k `C3D10`) | **`645.84 MPa`** (`SF = 0.78`, **YIELDS**) | **`197.36 MPa`** (`SF = 2.55`, **SAFE**) | `3.27×` lower stress (Al 7075-T6 `σ_y = 503 MPa`) |
| Peak latch-up root moment `M_root,max` | `67.95 N·m` | `20.82 N·m` | `0.59%` / `0.74%` vs 1-DOF coupled ref (**PASS**) |
| Peak post-latch wing tip whip `w_tip,max` | `114.55 mm` | `35.15 mm` | Coupled ringing `f_sys = 2.303 Hz` |
| RW-held peak counter-torque `τ_RW,max` | `18.05 N·m` | `0.857 N·m` | **`21.1×` lower torque** (`H_RW`: `2.62` vs `1.39 N·m·s`) |
| Free-floating bus counter-rotation `Δθ_bus` | `26.28°` (peak `31.8 °/s`) | `26.89°` (peak `9.5 °/s`) | `L` conservation error `5.84×10⁻⁷%` (**PASS**) |
| Timoshenko wing static `w_tip` & modal `f_1` | `12.28 mm` / `4.215 Hz` | — | `1.48%` / `0.85%` vs analytical (**PASS**) |
| 3-Mesh Convergence (`L1 9.96k → L2 23.6k → L3 60.9k`) | `642.66 → 645.84 → 642.28 MPa` | — | `L2→L3` shift `0.55%` `σ_vm`, `0.06%` `w_tip` (**PASS**) |

## Known Limits
Linear-elastic Al 7075-T6 hinge material (so Undamped `645.8 MPa` diagnoses local plastic yielding above `503 MPa` without modeling post-yield hardening); single-wing deployment without orbital gravity-gradient or aerodynamic torques; constant viscous rotary damping; rigid bus in RW-held torque mode.
