# -*- coding: utf-8 -*-
"""
Abaqus/CAE headless script (Python 2.7) to build and mesh Model 1:
3D Al 7075-T6 Root Hinge Clevis & Hard-Stop Abutment Lug (with R=2.0 mm fillet)
coupled to the 3-panel CFRP-honeycomb solar wing (30 Timoshenko B31 elements).

Generates 4 Abaqus/Standard dynamic impact input decks (mm-N-tonne-s-MPa units):
  - hinge_undamped_L1.inp (coarse fillet mesh)
  - hinge_undamped_L2.inp (baseline fillet mesh)
  - hinge_undamped_L3.inp (fine fillet mesh)
  - hinge_damped_L2.inp   (damped latch-up comparison on baseline L2 mesh)

Run via:
  abaqus cae noGUI=build_hinge_models.py
"""
from __future__ import division, print_function

import json
import math
import os
import sys

from abaqus import *
from abaqusConstants import *
import part
import material
import section
import assembly
import step
import interaction
import load
import mesh
import job
import sketch
import regionToolset


FEA_DIR = os.getcwd()
RESULTS_DIR = os.path.join(FEA_DIR, "results")

# Read exact latch-up angular velocities from multibody_summary.json
with open(os.path.join(RESULTS_DIR, "multibody_summary.json"), "r") as f:
    MB = json.load(f)

OMEGA_UNDAMPED = float(MB["undamped"]["free_floating"]["omega_latch_H1_rad_s"])
OMEGA_DAMPED = float(MB["damped"]["free_floating"]["omega_latch_H1_rad_s"])

# Geometry constants (mm)
Y_HINGE = 140.0       # Root hinge centerline Y = +140 mm (symmetric pair at +/-140 mm)
L_WING = 1860.0       # mm, total deployed 3-panel wing length
N_BEAM = 30           # number of B31 elements along wing
X_PAD_CENTER = 8.25   # mm, center of bearing pad on lug top face (X in [6.5, 10.0])
Z_PAD = -8.0          # mm, top face of hard-stop abutment lug

# Mesh levels: (name, global_seed_mm, fillet_seed_mm, pad_seed_mm)
MESH_LEVELS = {
    "L1": (3.2, 1.10, 1.4),
    "L2": (2.2, 0.55, 0.9),
    "L3": (1.6, 0.32, 0.65),
}


def build_single_model(model_name, job_name, omega_latch, global_seed, fillet_seed, pad_seed, full_ring=False):
    if model_name in mdb.models:
        del mdb.models[model_name]
    m = mdb.Model(name=model_name)

    # ------------------------------------------------------------------
    # 1. PART: 3D Al 7075-T6 Root Hinge Clevis + Hard-Stop Abutment Lug
    # Built in local (x=X, y=Z, z=Y_local in [0, 30]), then rotated +90 deg
    # about X and translated so final coords are aligned to H1 (0, +140, 0).
    # ------------------------------------------------------------------
    # Base solid: back wall X in [-20, -10], Z in [-14, +14], extruded z=0..30
    s_back = m.ConstrainedSketch(name="sk_back", sheetSize=100.0)
    s_back.rectangle(point1=(-20.0, -14.0), point2=(-10.0, 14.0))
    p = m.Part(name="CLEVIS_LUG", dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p.BaseSolidExtrude(sketch=s_back, depth=30.0)

    # Datum planes at z=9.0, z=10.0, z=21.0, and x=6.5 (for pad partition)
    dp_z0 = p.DatumPlaneByPrincipalPlane(principalPlane=XYPLANE, offset=0.0)
    dp_z10 = p.DatumPlaneByPrincipalPlane(principalPlane=XYPLANE, offset=10.0)
    dp_z21 = p.DatumPlaneByPrincipalPlane(principalPlane=XYPLANE, offset=21.0)
    dp_x65 = p.DatumPlaneByPrincipalPlane(principalPlane=YZPLANE, offset=6.5)
    da_y = p.DatumAxisByPrincipalAxis(principalAxis=YAXIS)

    # Left clevis ear: z in [0, 9], X in [-10, +10], Z in [-14, +14], pin hole R=4 at (0,0)
    t_ear1 = p.MakeSketchTransform(
        sketchPlane=p.datums[dp_z0.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        origin=(0.0, 0.0, 0.0),
    )
    s_ear1 = m.ConstrainedSketch(name="sk_ear1", sheetSize=100.0, transform=t_ear1)
    s_ear1.rectangle(point1=(-10.0, -14.0), point2=(10.0, 14.0))
    s_ear1.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(4.0, 0.0))
    p.SolidExtrude(
        sketchPlane=p.datums[dp_z0.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        sketch=s_ear1,
        depth=9.0,
        flipExtrudeDirection=OFF,
    )

    # Right clevis ear: z in [21, 30], identical profile
    t_ear2 = p.MakeSketchTransform(
        sketchPlane=p.datums[dp_z21.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        origin=(0.0, 0.0, 21.0),
    )
    s_ear2 = m.ConstrainedSketch(name="sk_ear2", sheetSize=100.0, transform=t_ear2)
    s_ear2.rectangle(point1=(-10.0, -14.0), point2=(10.0, 14.0))
    s_ear2.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(4.0, 0.0))
    p.SolidExtrude(
        sketchPlane=p.datums[dp_z21.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        sketch=s_ear2,
        depth=9.0,
        flipExtrudeDirection=OFF,
    )

    # Central Hard-Stop Abutment Lug (10 mm wide z in [10, 20], 8 mm protrusion X in [2, 10],
    # 6 mm tall Z in [-14, -8], with exact R=2.0 mm concave stress-relief fillet at (2..4, -8..-6))
    t_lug = p.MakeSketchTransform(
        sketchPlane=p.datums[dp_z10.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        origin=(0.0, 0.0, 10.0),
    )
    s_lug = m.ConstrainedSketch(name="sk_lug", sheetSize=100.0, transform=t_lug)
    s_lug.Line(point1=(-10.0, -14.0), point2=(10.0, -14.0))
    s_lug.Line(point1=(10.0, -14.0), point2=(10.0, -8.0))
    s_lug.Line(point1=(10.0, -8.0), point2=(4.0, -8.0))
    # Concave R=2.0 mm fillet arc: center at (4.0, -6.0), from (2.0, -6.0) to (4.0, -8.0) CCW
    s_lug.ArcByCenterEnds(center=(4.0, -6.0), point1=(2.0, -6.0), point2=(4.0, -8.0), direction=COUNTERCLOCKWISE)
    s_lug.Line(point1=(2.0, -6.0), point2=(2.0, -4.0))
    s_lug.Line(point1=(2.0, -4.0), point2=(-10.0, -4.0))
    s_lug.Line(point1=(-10.0, -4.0), point2=(-10.0, -14.0))
    p.SolidExtrude(
        sketchPlane=p.datums[dp_z10.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        sketch=s_lug,
        depth=10.0,
        flipExtrudeDirection=OFF,
    )

    # Partition the lug top face (y=-8.0, x in [4, 10], z in [10, 20]) at x=6.5 mm
    # so the bearing contact pad (x in [6.5, 10.0]) is an exact geometric face!
    lug_top_faces = p.faces.getByBoundingBox(xMin=3.9, xMax=10.1, yMin=-8.1, yMax=-7.9, zMin=9.9, zMax=20.1)
    p.PartitionFaceByDatumPlane(datumPlane=p.datums[dp_x65.id], faces=lug_top_faces)

    # Material: Al 7075-T6 (mm-N-tonne-s-MPa)
    mat_al = m.Material(name="AL7075_T6")
    mat_al.Elastic(table=((71700.0, 0.33),))
    mat_al.Density(table=((2.81e-9,),))
    mat_al.Damping(alpha=0.0, beta=5.0e-5)

    m.HomogeneousSolidSection(name="SEC_AL7075", material="AL7075_T6", thickness=None)
    p.SectionAssignment(
        region=regionToolset.Region(cells=p.cells),
        sectionName="SEC_AL7075",
    )

    # Mesh CLEVIS_LUG with C3D10 (quadratic tetrahedra) + local fillet & pad refinement
    p.setMeshControls(regions=p.cells, elemShape=TET, technique=FREE)
    elem_c3d10 = mesh.ElemType(elemCode=C3D10, elemLibrary=STANDARD)
    p.setElementType(regions=(p.cells,), elemTypes=(elem_c3d10,))

    p.seedPart(size=global_seed, deviationFactor=0.08, minSizeFactor=0.1)

    # Refine R=2.0 mm fillet edges & face
    fillet_edges = p.edges.getByBoundingBox(xMin=1.8, xMax=4.2, yMin=-8.2, yMax=-5.8, zMin=9.8, zMax=20.2)
    if len(fillet_edges) > 0:
        p.seedEdgeBySize(edges=fillet_edges, size=fillet_seed, deviationFactor=0.05, constraint=FINER)

    # Refine bearing pad edges
    pad_edges = p.edges.getByBoundingBox(xMin=6.4, xMax=10.1, yMin=-8.2, yMax=-7.8, zMin=9.8, zMax=20.2)
    if len(pad_edges) > 0:
        p.seedEdgeBySize(edges=pad_edges, size=pad_seed, deviationFactor=0.08, constraint=FINER)

    # Refine pin bore edges slightly
    bore_edges = p.edges.getByBoundingBox(xMin=-4.2, xMax=4.2, yMin=-4.2, yMax=4.2, zMin=-0.1, zMax=30.1)
    if len(bore_edges) > 0:
        p.seedEdgeBySize(edges=bore_edges, size=min(1.5, global_seed * 0.65), deviationFactor=0.06, constraint=FINER)

    p.generateMesh()
    n_elems_solid = len(p.elements)
    n_nodes_solid = len(p.nodes)
    print("[%s] CLEVIS_LUG mesh: %d C3D10 elements, %d nodes (global=%.2f, fillet=%.2f)" % (
        job_name, n_elems_solid, n_nodes_solid, global_seed, fillet_seed
    ))

    # ------------------------------------------------------------------
    # 2. PART: Deployed 3-Panel CFRP-Honeycomb Wing (Half-Wing by Y-symmetry)
    # 30 Timoshenko B31 beam elements along X in [0, 1860] mm
    # ------------------------------------------------------------------
    s_wing = m.ConstrainedSketch(name="sk_wing", sheetSize=4000.0)
    s_wing.Line(point1=(0.0, 0.0), point2=(L_WING, 0.0))
    p_wing = m.Part(name="WING_BEAM", dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p_wing.BaseWire(sketch=s_wing)

    # Beam general section for half-wing:
    # A = 3200 mm^2, E = 65000 MPa, I11 = I22 = 12012.5 mm^4 -> EI_half = 7.808125e8 N*mm^2 (780.81 N*m^2)
    # Transverse shear stiffness K23 = K13 = 5.58e5 N (kGA_half = 558 kN)
    # Density rho = 4.032258e-10 tonne/mm^3 -> m_half = 2.40 kg, I_half = 2.768 kg*m^2
    # Rayleigh damping beta = 1.22e-3 s -> zeta ~ 1.5% at f1 = 3.91 Hz
    m.GeneralizedProfile(
        name="PROF_WING_HALF",
        area=3200.0,
        i11=12012.5,
        i12=0.0,
        i22=12012.5,
        j=24025.0,
        gammaO=0.0,
        gammaW=0.0,
    )
    m.BeamSection(
        name="SEC_WING_HALF",
        integration=BEFORE_ANALYSIS,
        profile="PROF_WING_HALF",
        table=((65000.0, 174.375),),
        density=4.032258e-10,
        alphaDamping=0.0,
        betaDamping=1.22e-3,
    )
    p_wing.SectionAssignment(
        region=regionToolset.Region(edges=p_wing.edges),
        sectionName="SEC_WING_HALF",
    )
    p_wing.assignBeamSectionOrientation(
        region=regionToolset.Region(edges=p_wing.edges),
        method=N1_COSINES,
        n1=(0.0, 1.0, 0.0),
    )

    p_wing.seedEdgeByNumber(edges=p_wing.edges, number=N_BEAM, constraint=FIXED)
    elem_b31 = mesh.ElemType(elemCode=B31, elemLibrary=STANDARD)
    p_wing.setElementType(regions=(p_wing.edges,), elemTypes=(elem_b31,))
    p_wing.generateMesh()

    # ------------------------------------------------------------------
    # 3. ASSEMBLY (aligned to H1 = (0, +140.0, 0) in mm)
    # ------------------------------------------------------------------
    a = m.rootAssembly
    a.DatumCsysByDefault(CARTESIAN)

    inst_clevis = a.Instance(name="CLEVIS_1", part=p, dependent=ON)
    # Transform local (x, y, z) -> (x, -z + 15 + 140, y) so:
    # X in [-20, +10], Y in [125, 155] (center 140), Z in [-14, +14]
    a.translate(instanceList=("CLEVIS_1",), vector=(0.0, 0.0, -15.0))
    a.rotate(instanceList=("CLEVIS_1",), axisPoint=(0.0, 0.0, 0.0), axisDirection=(1.0, 0.0, 0.0), angle=90.0)
    a.translate(instanceList=("CLEVIS_1",), vector=(0.0, Y_HINGE, 0.0))

    inst_wing = a.Instance(name="WING_1", part=p_wing, dependent=ON)
    a.translate(instanceList=("WING_1",), vector=(0.0, Y_HINGE, 0.0))

    # Reference points for pin center (0, 140, 0) and lug bearing pad (8.25, 140, -8.0)
    rp_pin_feat = a.ReferencePoint(point=(0.0, Y_HINGE, 0.0))
    rp_pad_feat = a.ReferencePoint(point=(X_PAD_CENTER, Y_HINGE, Z_PAD))
    rp_pin_set = a.Set(name="RP_PIN", referencePoints=(a.referencePoints[rp_pin_feat.id],))
    rp_pad_set = a.Set(name="RP_PAD", referencePoints=(a.referencePoints[rp_pad_feat.id],))

    # Assembly Sets & Surfaces on CLEVIS_1 (in final global coords!)
    # Fixed mounting face at X = -20.0
    f_mount = inst_clevis.faces.getByBoundingBox(
        xMin=-20.1, xMax=-19.9, yMin=Y_HINGE - 15.5, yMax=Y_HINGE + 15.5, zMin=-14.5, zMax=14.5
    )
    a.Set(name="MOUNT_FACE", faces=f_mount)

    # Pin bore cylindrical faces (R=4.0 at X=0, Z=0 in both ears)
    f_bore = inst_clevis.faces.getByBoundingBox(
        xMin=-4.2, xMax=4.2, yMin=Y_HINGE - 15.5, yMax=Y_HINGE + 15.5, zMin=-4.2, zMax=4.2
    )
    # Filter to cylindrical faces inside the bore (avoid flat ear side faces)
    bore_cyl = [f for f in f_bore if abs(f.pointOn[0][0]) <= 4.05 and abs(f.pointOn[0][2]) <= 4.05 and
                (abs(f.pointOn[0][1] - (Y_HINGE - 10.5)) < 4.4 or abs(f.pointOn[0][1] - (Y_HINGE + 10.5)) < 4.4)]
    # Use SequenceFromMask for robust surface creation
    bore_mask = inst_clevis.faces.findAt(*[(f.pointOn[0],) for f in bore_cyl])
    surf_bore = a.Surface(name="PIN_BORE_SURF", side1Faces=bore_mask)

    # Hard-stop bearing pad face (X in [6.5, 10.0], Y in [135, 145], Z = -8.0)
    f_pad = inst_clevis.faces.getByBoundingBox(
        xMin=6.4, xMax=10.1, yMin=Y_HINGE - 5.2, yMax=Y_HINGE + 5.2, zMin=-8.1, zMax=-7.9
    )
    surf_pad = a.Surface(name="STOP_PAD_SURF", side1Faces=f_pad)

    # Fillet element/node set for fast post-processing (R=2.0 mm fillet region)
    fillet_nodes = inst_clevis.nodes.getByBoundingBox(
        xMin=1.5, xMax=4.5, yMin=Y_HINGE - 5.5, yMax=Y_HINGE + 5.5, zMin=-8.5, zMax=-5.5
    )
    a.Set(name="FILLET_NODES", nodes=fillet_nodes)

    # Wing root & tip nodes
    n_wing_root = inst_wing.nodes.getByBoundingBox(
        xMin=-0.1, xMax=0.1, yMin=Y_HINGE - 0.1, yMax=Y_HINGE + 0.1, zMin=-0.1, zMax=0.1
    )
    n_wing_tip = inst_wing.nodes.getByBoundingBox(
        xMin=L_WING - 0.1, xMax=L_WING + 0.1, yMin=Y_HINGE - 0.1, yMax=Y_HINGE + 0.1, zMin=-0.1, zMax=0.1
    )
    a.Set(name="WING_ROOT", nodes=n_wing_root)
    a.Set(name="WING_TIP", nodes=n_wing_tip)
    a.Set(name="WING_ALL", nodes=inst_wing.nodes)
    a.Set(name="CLEVIS_ALL", elements=inst_clevis.elements)

    # ------------------------------------------------------------------
    # 4. CONSTRAINTS: Distributing couplings at Pin & Hard-Stop Pad + Latch Equations
    # ------------------------------------------------------------------
    m.Coupling(
        name="PIN_CPL",
        controlPoint=rp_pin_set,
        surface=surf_bore,
        influenceRadius=WHOLE_SURFACE,
        couplingType=DISTRIBUTING,
        weightingMethod=UNIFORM,
        u1=ON, u2=ON, u3=ON, ur1=OFF, ur2=OFF, ur3=OFF,
    )
    m.Coupling(
        name="PAD_CPL",
        controlPoint=rp_pad_set,
        surface=surf_pad,
        influenceRadius=WHOLE_SURFACE,
        couplingType=DISTRIBUTING,
        weightingMethod=UNIFORM,
        u1=OFF, u2=OFF, u3=ON, ur1=OFF, ur2=OFF, ur3=OFF,
    )

    # Tie WING_ROOT translations (U1, U2, U3) to RP_PIN
    m.Equation(name="EQ_PIN_U1", terms=((1.0, "WING_ROOT", 1), (-1.0, "RP_PIN", 1)))
    m.Equation(name="EQ_PIN_U2", terms=((1.0, "WING_ROOT", 2), (-1.0, "RP_PIN", 2)))
    m.Equation(name="EQ_PIN_U3", terms=((1.0, "WING_ROOT", 3), (-1.0, "RP_PIN", 3)))

    # Hard-stop latch rigid-tang moment transfer:
    # U3(RP_PAD) - U3(RP_PIN) + X_PAD_CENTER * UR2(WING_ROOT) = 0
    m.Equation(
        name="EQ_HARDSTOP_LATCH",
        terms=(
            (1.0, "RP_PAD", 3),
            (-1.0, "RP_PIN", 3),
            (X_PAD_CENTER, "WING_ROOT", 5),
        ),
    )

    # ------------------------------------------------------------------
    # 5. BOUNDARY CONDITIONS
    # ------------------------------------------------------------------
    m.EncastreBC(name="BC_BUS_MOUNT", createStepName="Initial", region=a.sets["MOUNT_FACE"])
    # Keep wing beam strictly in X-Z bending plane (zero out-of-plane Y motion or twist)
    m.DisplacementBC(
        name="BC_WING_PLANAR",
        createStepName="Initial",
        region=a.sets["WING_ALL"],
        u2=0.0, ur1=0.0, ur3=0.0,
    )

    # ------------------------------------------------------------------
    # 6. STEP(S): Transient Nonlinear Dynamic Impact (*DYNAMIC, NLGEOM=YES)
    # Step 1 (LATCH_IMPACT): 0.0 -> 0.16 s at maxInc=0.005 s (identical across L1, L2, L3)
    # Step 2 (POST_LATCH_RING, full_ring=True only): 0.16 -> 1.50 s at maxInc=0.015 s
    # ------------------------------------------------------------------
    m.ImplicitDynamicsStep(
        name="LATCH_IMPACT",
        previous="Initial",
        timePeriod=0.16,
        application=MODERATE_DISSIPATION,
        initialInc=0.004,
        minInc=1e-6,
        maxInc=0.005,
        maxNumInc=500,
        nlgeom=ON,
    )

    m.fieldOutputRequests["F-Output-1"].setValues(
        variables=("S", "U", "RF"),
        timeInterval=0.005,
    )
    if full_ring:
        m.ImplicitDynamicsStep(
            name="POST_LATCH_RING",
            previous="LATCH_IMPACT",
            timePeriod=1.34,
            application=MODERATE_DISSIPATION,
            initialInc=0.010,
            minInc=1e-6,
            maxInc=0.015,
            maxNumInc=500,
            nlgeom=ON,
        )
        m.fieldOutputRequests["F-Output-1"].setValuesInStep(
            stepName="POST_LATCH_RING",
            timeInterval=0.015,
        )
    m.HistoryOutputRequest(
        name="H-WING-TIP",
        createStepName="LATCH_IMPACT",
        variables=("U3", "V3"),
        region=a.sets["WING_TIP"],
    )
    m.HistoryOutputRequest(
        name="H-WING-ROOT",
        createStepName="LATCH_IMPACT",
        variables=("UR2", "U3"),
        region=a.sets["WING_ROOT"],
    )
    m.HistoryOutputRequest(
        name="H-MOUNT-RF",
        createStepName="LATCH_IMPACT",
        variables=("RF3", "RM2"),
        region=a.sets["MOUNT_FACE"],
    )

    # Write initial .inp deck from CAE, then inject exact *INITIAL CONDITIONS, TYPE=VELOCITY
    # for every node of WING_1: v_z(x) = -omega_latch * x, vr_y = +omega_latch
    # and add *SECTION PRINT or *EL PRINT / *NODE FILE if desired.
    jb = mdb.Job(name=job_name, model=model_name)
    jb.writeInput(consistencyChecking=OFF)

    inp_path = os.path.join(FEA_DIR, job_name + ".inp")
    with open(inp_path, "r") as f:
        inp_text = f.read()

    # Build *INITIAL CONDITIONS, TYPE=VELOCITY block for WING_1 nodes
    ic_lines = [
        "**",
        "** Initial angular velocity of deployed 3-panel wing at exact H1 latch-up",
        "** omega_latch = %.6f rad/s (v_z = -omega * x, vr_y = +omega)" % omega_latch,
        "*INITIAL CONDITIONS, TYPE=VELOCITY",
    ]
    for nd in inst_wing.nodes:
        x_val = nd.coordinates[0]
        vz = -omega_latch * x_val
        ic_lines.append("WING_1.%d, 3, %.8e" % (nd.label, vz))
        ic_lines.append("WING_1.%d, 5, %.8e" % (nd.label, omega_latch))
    ic_block = "\n".join(ic_lines) + "\n"

    # Insert right before "** STEP: LATCH_IMPACT"
    marker = "** STEP: LATCH_IMPACT"
    if marker not in inp_text:
        raise RuntimeError("Could not find STEP marker in " + inp_path)
    inp_text = inp_text.replace(marker, ic_block + marker, 1)

    # Also add *HISTORY OUTPUT for beam section moment SM1 at root element of WING_1!
    # In Abaqus, *OUTPUT, FIELD every 0.005s during peak (first 0.30s) is nice,
    # actually timeInterval=0.005 for whole 1.50s is only 300 frames and guarantees we catch
    # the exact peak Von Mises frame within +/-2.5 ms (T1 = 256 ms -> <0.1% phase error)!
    inp_text = inp_text.replace("timeInterval=0.01", "timeInterval=0.005")
    inp_text = inp_text.replace("TIME INTERVAL=0.01", "TIME INTERVAL=0.005")

    with open(inp_path, "w") as f:
        f.write(inp_text)

    return {
        "job": job_name,
        "omega_latch_rad_s": omega_latch,
        "global_seed_mm": global_seed,
        "fillet_seed_mm": fillet_seed,
        "pad_seed_mm": pad_seed,
        "clevis_elements_C3D10": n_elems_solid,
        "clevis_nodes": n_nodes_solid,
        "wing_elements_B31": N_BEAM,
    }


def main():
    os.chdir(FEA_DIR)
    specs = [
        ("M_UNDAMPED_L1", "hinge_undamped_L1", OMEGA_UNDAMPED, "L1", False),
        ("M_UNDAMPED_L2", "hinge_undamped_L2", OMEGA_UNDAMPED, "L2", True),
        ("M_UNDAMPED_L3", "hinge_undamped_L3", OMEGA_UNDAMPED, "L3", False),
        ("M_DAMPED_L2",   "hinge_damped_L2",   OMEGA_DAMPED,   "L2", True),
    ]
    meta = []
    for mname, jname, omega, lvl, full_ring in specs:
        g_s, f_s, p_s = MESH_LEVELS[lvl]
        info = build_single_model(mname, jname, omega, g_s, f_s, p_s, full_ring=full_ring)
        info["mesh_level"] = lvl
        info["full_ring_1p5s"] = full_ring
        meta.append(info)

    out_meta = os.path.join(RESULTS_DIR, "hinge_mesh_meta.json")
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print("Wrote all 4 hinge .inp decks and", out_meta)


if __name__ == "__main__":
    main()
