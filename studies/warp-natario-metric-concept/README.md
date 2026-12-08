# Natario vs. Alcubierre Warp Metrics & 20 T Field-Ring Spacecraft Testbed

Reproducible 3+1 ADM numerical relativity solver, SIMULIA Abaqus 2023 `C3D8I` superconducting ring structural FEA, CadQuery 2.8.0 parametric spacecraft CAD, VTK/ParaView mesh & chart scripts, and Blender PBR animation scripts.

## Quick Verification
```bash
python solver/run_adm_warp.py
python verify.py
```

## Key Verified Results (`4/4` ADM Gates PASS, Abaqus Lame & Mesh Convergence PASS)
- **Divergence-Free Natario Shear Penalty (`R = 100 m`, `Delta = 10 m`, `v_s = c`):** `div(X_Nat)/div(X_Alc) = 6.51e-4` (`L2`), `2.08e-4` (`L3`), costing `E_Nat = -0.41362 M_sun` (`21.9x` Alcubierre `E_Alc = -0.01887 M_sun`; `81.9x` at `Delta = 5 m`).
- **Subluminal Positive-Energy Regime (Bobrick-Martire `0.5 c`):** `E_BM = +0.02179 M_sun`, Weak Energy Condition satisfied everywhere (`T_00 >= 0`), zero causal horizon (`min v_+ = +0.5 c`).
- **Superluminal Horizon Cutoff (`1.5 c`):** Apparent event horizon at `r_h = 103.47 m` (`0.0005%` vs exact), preventing forward light/steering signals from reaching the front bubble wall.
- **20 T Superconducting Field-Ring Structural FEA (`1:10` Subscale Testbed, `R_out = 10.4 m`):** Cryo Inconel 718 inner-bore hoop `863.13 MPa` (`1.84%` vs Lame `847.52 MPa`), peak VM `940.92 MPa` (`SF = 1.32`), radial breathing `+35.81 mm` (`0.28%` vs Lame), compliant Ti-6Al-4V radial struts `463.27 MPa` (`SF = 2.37`, `0.53%` radial force share).
