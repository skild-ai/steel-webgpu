# SPDX-License-Identifier: Apache-2.0
"""Export a Newton ``Model`` to the scene format of the WebGPU Steel port.

    from newton_export import export_model
    export_model(model, "assets/scenes/my_scene", name="my_scene")

Bodies, joints (fixed, revolute, prismatic, ball; free roots become free bodies),
drives, limits, damping and friction, collision filters, collision shapes as convex
hulls (spheres and capsules also keep their analytic form) and visual meshes.
"""

import json
import math
from pathlib import Path

import numpy as np
import warp as wp
import newton

CYL_SEGMENTS = 24
SDF_BRICK_SIZE = 8
SDF_COARSE_STRIDE = 2
SDF_EMPTY_BRICK = 0xFFFFFFFF


@wp.kernel
def _cook_sdf_coarse_kernel(
    mesh: wp.uint64,
    origin: wp.vec3,
    coarse_cell: wp.vec3,
    nx: int,
    ny: int,
    nz: int,
    out_dist: wp.array[float],
):
    tid = wp.tid()
    cx = tid % nx
    rem = tid // nx
    cy = rem % ny
    cz = rem // ny
    p = wp.vec3(
        origin[0] + coarse_cell[0] * float(cx),
        origin[1] + coarse_cell[1] * float(cy),
        origin[2] + coarse_cell[2] * float(cz),
    )
    res = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6)
    if res.result:
        cp = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
        out_dist[tid] = res.sign * wp.length(p - cp)
    else:
        out_dist[tid] = 1.0e6


@wp.kernel
def _cook_sdf_bricks_kernel(
    mesh: wp.uint64,
    origin: wp.vec3,
    cell: wp.vec3,
    brick_coords: wp.array[wp.vec3i],
    brick_table: wp.array[wp.uint32],
    brick_dims: wp.vec3i,
    coarse_dist: wp.array[float],
    coarse_dims: wp.vec3i,
    out_bricks: wp.array[float],
):
    tid = wp.tid()
    b_idx = tid >> 9
    local = tid & 511
    lx = local & 7
    ly = (local >> 3) & 7
    lz = (local >> 6) & 7
    bc = brick_coords[b_idx]
    bx = bc[0]
    by = bc[1]
    bz = bc[2]
    x0 = int(bx)
    if lx == 0 and bx > 0:
        x0 = bx - 1
    y0 = int(by)
    if ly == 0 and by > 0:
        y0 = by - 1
    z0 = int(bz)
    if lz == 0 and bz > 0:
        z0 = bz - 1
    touches_empty = int(0)
    for nz_i in range(z0, bz + 1):
        for ny_i in range(y0, by + 1):
            for nx_i in range(x0, bx + 1):
                flat = nx_i + brick_dims[0] * (ny_i + brick_dims[1] * nz_i)
                if brick_table[flat] == wp.uint32(0xFFFFFFFF):
                    touches_empty = 1
    gx = bx * 8 + lx
    gy = by * 8 + ly
    gz = bz * 8 + lz
    if touches_empty != 0:
        cx = wp.min(gx >> 1, coarse_dims[0] - 2)
        cy = wp.min(gy >> 1, coarse_dims[1] - 2)
        cz = wp.min(gz >> 1, coarse_dims[2] - 2)
        fx = 0.5 * float(gx & 1)
        fy = 0.5 * float(gy & 1)
        fz = 0.5 * float(gz & 1)
        sy = coarse_dims[0]
        sz = coarse_dims[0] * coarse_dims[1]
        base = cx + sy * cy + sz * cz
        d000 = coarse_dist[base]
        d100 = coarse_dist[base + 1]
        d010 = coarse_dist[base + sy]
        d110 = coarse_dist[base + sy + 1]
        d001 = coarse_dist[base + sz]
        d101 = coarse_dist[base + sz + 1]
        d011 = coarse_dist[base + sz + sy]
        d111 = coarse_dist[base + sz + sy + 1]
        z0v = (d000 + (d100 - d000) * fx) * (1.0 - fy) + (d010 + (d110 - d010) * fx) * fy
        z1v = (d001 + (d101 - d001) * fx) * (1.0 - fy) + (d011 + (d111 - d011) * fx) * fy
        out_bricks[tid] = z0v + (z1v - z0v) * fz
    else:
        p = wp.vec3(
            origin[0] + cell[0] * float(gx),
            origin[1] + cell[1] * float(gy),
            origin[2] + cell[2] * float(gz),
        )
        res = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6)
        if res.result:
            cp = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
            out_bricks[tid] = res.sign * wp.length(p - cp)
        else:
            out_bricks[tid] = 1.0e6


def cook_brick_sparse_sdf_warp(verts, indices, *, resolution=128, margin=None, dihedral_angle_deg=0.1):
    """Cook a brick-sparse narrow-band MeshSDF on CPU via Warp BVH, matching steel-webgpu sdf.js layout bit-for-bit."""
    verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
    # Weld coincident vertices (1e-7 m) and filter degenerate triangles, matching sdf.js / MeshContactEdges.swift
    qkey = np.rint(verts * 1e7).astype(np.int64)
    _, uniq_first, inv_map = np.unique(qkey, axis=0, return_index=True, return_inverse=True)
    wverts = verts[uniq_first]
    wtris = inv_map[tris]
    valid = (wtris[:, 0] != wtris[:, 1]) & (wtris[:, 1] != wtris[:, 2]) & (wtris[:, 2] != wtris[:, 0])
    wtris = wtris[valid]
    e1 = wverts[wtris[:, 1]] - wverts[wtris[:, 0]]
    e2 = wverts[wtris[:, 2]] - wverts[wtris[:, 0]]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1)
    wtris = wtris[fn_len > 1e-18]
    fn = fn[fn_len > 1e-18]
    fn_len = fn_len[fn_len > 1e-18]

    used = np.unique(wtris)
    compact = np.full(len(wverts), -1, dtype=np.int64)
    compact[used] = np.arange(len(used), dtype=np.int64)
    cverts = wverts[used]
    ctris = compact[wtris].astype(np.uint32)

    lo = cverts.min(axis=0)
    hi = cverts.max(axis=0)
    size = hi - lo
    center = 0.5 * (lo + hi)
    centered = (cverts - center).astype(np.float32)

    max_side = float(size.max())
    voxel_size = max_side / float(resolution)
    padding = float(margin) if margin is not None else 2.0 * voxel_size
    border = max(2.0 * voxel_size, padding)
    half = 0.5 * size + border
    dims = [int(math.ceil((2.0 * float(half[k])) / voxel_size)) + 1 for k in range(3)]
    origin = [-0.5 * voxel_size * (dims[k] - 1) for k in range(3)]
    cell_size = [voxel_size, voxel_size, voxel_size]

    brick_dims = [int(math.ceil(dims[k] / SDF_BRICK_SIZE)) for k in range(3)]
    coarse_per_brick = SDF_BRICK_SIZE // SDF_COARSE_STRIDE
    coarse_dims = [brick_dims[k] * coarse_per_brick + 1 for k in range(3)]

    wp_pts = wp.array(centered, dtype=wp.vec3, device="cpu")
    wp_idx = wp.array(ctris.reshape(-1).astype(np.int32), dtype=int, device="cpu")
    wp_mesh = wp.Mesh(points=wp_pts, indices=wp_idx, support_winding_number=True)

    # Stage 1: Dense 2x coarse grid
    coarse_count = coarse_dims[0] * coarse_dims[1] * coarse_dims[2]
    wp_coarse = wp.empty(coarse_count, dtype=float, device="cpu")
    wp.launch(
        _cook_sdf_coarse_kernel,
        dim=coarse_count,
        inputs=[
            wp_mesh.id,
            wp.vec3(*origin),
            wp.vec3(voxel_size * SDF_COARSE_STRIDE, voxel_size * SDF_COARSE_STRIDE, voxel_size * SDF_COARSE_STRIDE),
            coarse_dims[0],
            coarse_dims[1],
            coarse_dims[2],
            wp_coarse,
        ],
        device="cpu",
    )
    coarse_np = wp_coarse.numpy().astype(np.float32)

    # Stage 2: Active 8x8x8 brick selection (triangle AABB + narrow-band check)
    narrow_band = 2.0 * voxel_size
    cell_diag = math.sqrt(3.0) * voxel_size
    padded_band = narrow_band + cell_diag
    brick_ext = SDF_BRICK_SIZE * voxel_size
    brick_half_diag = 0.5 * math.sqrt(3.0) * brick_ext
    ext_thresh = padded_band + brick_half_diag
    int_reject = -(narrow_band + cell_diag + brick_half_diag)

    # Mark bricks overlapping any triangle's expanded AABB
    t_verts = centered[ctris]  # (nt, 3, 3)
    t_lo = t_verts.min(axis=1) - padded_band
    t_hi = t_verts.max(axis=1) + padded_band
    ori_arr = np.array(origin, dtype=np.float32)
    b_lo = np.clip(np.floor((t_lo - ori_arr) / brick_ext).astype(np.int32), 0, np.array(brick_dims) - 1)
    b_hi = np.clip(np.floor((t_hi - ori_arr) / brick_ext).astype(np.int32), 0, np.array(brick_dims) - 1)
    has_tri = np.zeros((brick_dims[2], brick_dims[1], brick_dims[0]), dtype=bool)
    for k in range(len(ctris)):
        has_tri[b_lo[k, 2] : b_hi[k, 2] + 1, b_lo[k, 1] : b_hi[k, 1] + 1, b_lo[k, 0] : b_hi[k, 0] + 1] = True

    coarse_3d = coarse_np.reshape(coarse_dims[2], coarse_dims[1], coarse_dims[0])
    half_cpb = coarse_per_brick // 2
    cz_idx = np.arange(brick_dims[2]) * coarse_per_brick + half_cpb
    cy_idx = np.arange(brick_dims[1]) * coarse_per_brick + half_cpb
    cx_idx = np.arange(brick_dims[0]) * coarse_per_brick + half_cpb
    d_center = coarse_3d[np.ix_(cz_idx, cy_idx, cx_idx)]
    active_mask = has_tri & (d_center <= ext_thresh) & (d_center >= int_reject)

    active_zyx = np.argwhere(active_mask)  # (N, 3) in z, y, x order
    brick_table = np.full(brick_dims[0] * brick_dims[1] * brick_dims[2], SDF_EMPTY_BRICK, dtype=np.uint32)
    active_xyz = np.empty((len(active_zyx), 3), dtype=np.int32)
    for idx_b, (bz, by, bx) in enumerate(active_zyx):
        flat = int(bx) + brick_dims[0] * (int(by) + brick_dims[1] * int(bz))
        brick_table[flat] = idx_b
        active_xyz[idx_b] = (bx, by, bz)

    # Stage 3: Cook active bricks with C0-continuous empty-brick stitching
    if len(active_xyz) > 0:
        wp_bcoords = wp.array(active_xyz, dtype=wp.vec3i, device="cpu")
        wp_btable = wp.array(brick_table, dtype=wp.uint32, device="cpu")
        wp_bricks = wp.empty(len(active_xyz) * 512, dtype=float, device="cpu")
        wp.launch(
            _cook_sdf_bricks_kernel,
            dim=len(active_xyz) * 512,
            inputs=[
                wp_mesh.id,
                wp.vec3(*origin),
                wp.vec3(*cell_size),
                wp_bcoords,
                wp_btable,
                wp.vec3i(*brick_dims),
                wp_coarse,
                wp.vec3i(*coarse_dims),
                wp_bricks,
            ],
            device="cpu",
        )
        bricks_np = wp_bricks.numpy().astype(np.float32)
    else:
        bricks_np = np.zeros(0, dtype=np.float32)

    total_floats = len(coarse_np) + len(bricks_np)
    padded_floats = ((total_floats + 3) // 4) * 4
    packed_floats = np.zeros(padded_floats, dtype=np.float32)
    packed_floats[: len(coarse_np)] = coarse_np
    packed_floats[len(coarse_np) : total_floats] = bricks_np

    # Stage 4: Dihedral-filtered contact edges (matching steel-metal MeshContactEdges.swift)
    cos_thresh = math.cos(math.radians(dihedral_angle_deg)) if dihedral_angle_deg > 0.0 else 2.0
    groups = {}
    for t_i, tri in enumerate(ctris):
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        for a, b in ((i0, i1), (i1, i2), (i0, i2)):
            ek = (a, b) if a < b else (b, a)
            groups.setdefault(ek, []).append((t_i, a, b))
    kept_edges = []
    for ek, slots in groups.items():
        if len(slots) != 2:
            kept_edges.append(slots[0][1:])
            continue
        ta, tb = slots[0][0], slots[1][0]
        cos_a = float(np.dot(fn[ta], fn[tb]) / (fn_len[ta] * fn_len[tb]))
        if cos_a <= cos_thresh:
            kept_edges.append(slots[0][1:])
    owned_verts = set()
    packed_edges = np.zeros((len(kept_edges), 8), dtype=np.float32)
    for idx_e, (a, b) in enumerate(kept_edges):
        owned = 0
        if a not in owned_verts:
            owned_verts.add(a)
            owned |= 1
        if b not in owned_verts:
            owned_verts.add(b)
            owned |= 2
        packed_edges[idx_e, 0:3] = centered[a]
        packed_edges[idx_e, 3] = float(owned)
        packed_edges[idx_e, 4:7] = centered[b]
        packed_edges[idx_e, 7] = 0.0

    print(
        f"  cooked MeshSDF res={resolution} dims={dims} active_bricks={len(active_xyz)}/{len(brick_table)} "
        f"edges={len(kept_edges)}/{len(groups)} floats={padded_floats / 1e6:.2f}M"
    )
    return {
        "center": [float(x) for x in center],
        "size": [float(x) for x in size],
        "origin": [float(x) for x in origin],
        "cell_size": [float(x) for x in cell_size],
        "voxel_size": float(voxel_size),
        "dims": dims,
        "packed_floats": packed_floats,
        "packed_table": brick_table,
        "packed_edges": packed_edges.reshape(-1),
        "edge_count": len(kept_edges),
    }


def hull_of(points):
    """Convex hull as vertices + polygon faces (coplanar triangles merged)."""
    from scipy.spatial import ConvexHull

    points = np.asarray(points, dtype=np.float64)
    hull = ConvexHull(points)
    used = np.unique(hull.simplices)
    remap = {int(v): i for i, v in enumerate(used)}
    verts = points[used]
    planes = []  # (normal, offset, [triangles])
    for tri, eq in zip(hull.simplices, hull.equations, strict=True):
        n, d = eq[:3], -eq[3]
        for p in planes:
            if np.dot(p[0], n) > 1.0 - 1e-6 and abs(p[1] - d) < 1e-6:
                p[2].append(tri)
                break
        else:
            planes.append([n, d, [tri]])
    faces = []
    for n, d, tris in planes:
        ids = sorted({remap[int(v)] for t in tris for v in t})
        c = verts[ids].mean(axis=0)
        u = verts[ids[0]] - c
        u /= np.linalg.norm(u) + 1e-30
        w = np.cross(n, u)
        ids.sort(key=lambda i: math.atan2(np.dot(verts[i] - c, w), np.dot(verts[i] - c, u)))
        faces.append({"n": n.tolist(), "d": float(d), "v": ids})
    return verts, faces


def shape_points(model, s):
    t = int(model.shape_type.numpy()[s])
    scale = model.shape_scale.numpy()[s]
    G = newton.GeoType
    if t == G.BOX:
        hx, hy, hz = scale
        return np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    if t == G.CYLINDER:
        r, h = scale[0], scale[1]
        a = np.arange(CYL_SEGMENTS) * 2 * math.pi / CYL_SEGMENTS
        ring = np.column_stack([r * np.cos(a), r * np.sin(a)])
        return np.vstack([np.column_stack([ring, np.full(len(a), z)]) for z in (-h, h)])
    if t == G.CAPSULE:
        r, h = scale[0], scale[1]
        pts = []
        for z0, sgn in ((h, 1), (-h, -1)):
            for el in np.linspace(0, math.pi / 2, 4):
                for az in np.arange(12) * 2 * math.pi / 12:
                    pts.append([r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), z0 + sgn * r * math.sin(el)])
        return np.unique(np.round(np.array(pts), 9), axis=0)
    if t == G.SPHERE:
        r = scale[0]
        pts = []
        for el in np.linspace(-math.pi / 2, math.pi / 2, 7):
            for az in np.arange(12) * 2 * math.pi / 12:
                pts.append([r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), r * math.sin(el)])
        return np.unique(np.round(np.array(pts), 9), axis=0)
    if t in (G.CONVEX_MESH, G.MESH):
        src = model.shape_source[s]
        return np.asarray(src.vertices, dtype=np.float64) * np.asarray(scale)
    raise ValueError(f"unsupported shape type {t}")


def export_model(
    model, out, *, name, solver=None, targets=None, driven=0, integral_count=0, control=None, info=None, twists=None,
    targets_held=False, mouse_drag=True, sdf_meshes=False, sdf_resolution=24, sdf_margin=None, sdf_precook=False,
    sdf_dihedral_deg=0.1, body_max_depen=None,
    mimics=None, rod_anchors=None, rod_clamps=None, visual_opacities=None,
):
    """Write ``scene.json`` and ``scene.bin`` for ``model`` into ``out``.

    ``twists`` (bodies x 6: COM linear velocity, angular velocity, world) sets initial free-body
    velocities. ``targets`` (frames x driven, 60 Hz) optionally drives the first ``driven`` dofs of the
    first articulation (interpolated per substep, or held per frame with ``targets_held`` for paths tuned
    against held targets); ``mouse_drag=False`` stops the viewer's mouse spring pulling any body;
    ``control`` names a per-substep controller; ``info`` is free-form
    scene metadata kept in the JSON.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(info or {})
    solver = {"substeps": 4, "iterations": 12, "enable_joint_friction": False, "enable_joint_velocity_limits": False, "enable_joint_limits": True, **(solver or {})}
    if targets is None:
        targets = np.zeros((0, max(driven, 1)), dtype=np.float32)
    G = newton.GeoType
    blob = bytearray()

    def put(arr, dtype):
        nonlocal blob
        a = np.ascontiguousarray(arr, dtype=dtype)
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob += a.tobytes()
        return {"off": off, "n": int(a.size)}

    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()
    body_twist = (np.zeros((model.body_count, 6)) if twists is None else np.asarray(twists, dtype=np.float64)).tolist()
    bodies = {
        "count": model.body_count,
        "mass": model.body_mass.numpy().tolist(),
        "inertia": model.body_inertia.numpy().reshape(-1, 9).tolist(),
        "com": model.body_com.numpy().tolist(),
        "q": body_q.tolist(),
        "twist": body_twist,
        "label": list(model.body_label),
        "kinematic": ((model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)) != 0).tolist() if getattr(model, "body_flags", None) is not None else [],
        "no_gravity": model.body_disable_gravity.numpy().astype(bool).tolist() if getattr(model, "body_disable_gravity", None) is not None else [],
    }
    # Steel's per-body attributes (steel:rigid_body_*), when the model registered them.
    steel = getattr(model, "steel", None)
    for key in ("angular_damping", "max_linear_velocity", "max_angular_velocity", "max_depenetration_velocity"):
        values = getattr(steel, f"rigid_body_{key}", None) if steel is not None else None
        if values is not None:
            bodies[key] = [float(v) if np.isfinite(v) else None for v in values.numpy()]
    if body_max_depen is not None and "max_depenetration_velocity" not in bodies:
        bodies["max_depenetration_velocity"] = [float(body_max_depen)] * model.body_count
    jt = model.joint_type.numpy()
    jparent = model.joint_parent.numpy()
    jchild = model.joint_child.numpy()
    jxp = model.joint_X_p.numpy()
    jxc = model.joint_X_c.numpy()
    jdof_dim = model.joint_dof_dim.numpy()
    jqd_start = model.joint_qd_start.numpy()
    jke = model.joint_target_ke.numpy()
    jkd = model.joint_target_kd.numpy()
    jlabel = list(model.joint_label)
    joint_stiffness_attr = getattr(model, "joint_stiffness", None)
    if joint_stiffness_attr is None:
        joint_stiffness_attr = getattr(model, "joint_spring_stiffness", None)
    jq_start = model.joint_q_start.numpy()
    jspring_ref_attr = getattr(model, "joint_spring_ref", None)
    jrest_q_attr = getattr(model, "joint_rest_q", None)
    if jspring_ref_attr is not None:
        spring_ref_list = jspring_ref_attr.numpy().tolist()
    elif jrest_q_attr is not None:
        rq = jrest_q_attr.numpy()
        spring_ref_list = [0.0] * int(jqd_start[model.joint_count])
        for j in range(model.joint_count):
            nd = int(jqd_start[j + 1] - jqd_start[j])
            nq = int(jq_start[j + 1] - jq_start[j])
            if nd == nq:
                for k in range(nd):
                    spring_ref_list[int(jqd_start[j]) + k] = float(rq[int(jq_start[j]) + k])
    else:
        spring_ref_list = []
    joints = {
        "count": model.joint_count,
        "type": jt.tolist(),
        "parent": jparent.tolist(),
        "child": jchild.tolist(),
        "X_p": jxp.tolist(),
        "X_c": jxc.tolist(),
        "axis": model.joint_axis.numpy().tolist(),
        "dof_dim": jdof_dim.tolist(),
        "mimic_joint": getattr(model, "joint_mimic_joint", None).numpy().tolist() if getattr(model, "joint_mimic_joint", None) is not None else [],
        "mimic_coeffs": model.joint_mimic_coeffs.numpy().tolist() if getattr(model, "joint_mimic_coeffs", None) is not None else [],
        "q_start": jq_start.tolist(),
        "qd_start": jqd_start.tolist(),
        "articulation": model.joint_articulation.numpy().tolist(),
        "q": model.joint_q.numpy().tolist(),
        "armature": model.joint_armature.numpy().tolist(),
        "ke": jke.tolist(),
        "kd": jkd.tolist(),
        "effort": model.joint_effort_limit.numpy().tolist(),
        "lower": model.joint_limit_lower.numpy().tolist(),
        "upper": model.joint_limit_upper.numpy().tolist(),
        "vel_limit": model.joint_velocity_limit.numpy().tolist(),
        "friction": model.joint_friction.numpy().tolist(),
        "friction_load_coefficient": getattr(getattr(model, "steel", None), "joint_friction_load_coefficient", None).numpy().tolist()
        if getattr(getattr(model, "steel", None), "joint_friction_load_coefficient", None) is not None
        else [],
        "spring_stiffness": joint_stiffness_attr.numpy().tolist() if joint_stiffness_attr is not None else [],
        "spring_ref": spring_ref_list,
        "passive_damping": model.joint_damping.numpy().tolist() if model.joint_damping is not None else [],
        "target_q": model.joint_target_q.numpy().tolist(),
        "target_qd": model.joint_target_qd.numpy().tolist(),
        "target_mode": model.joint_target_mode.numpy().tolist() if hasattr(model, "joint_target_mode") else [],
        "damping": jkd.tolist(),
        "articulation_start": model.articulation_start.numpy().tolist(),
        "label": jlabel,
    }
    # Export native cable/rod joints (JointType.ROD / JT.CABLE == 7) into scene.cables.
    jt_cable = int(getattr(newton.JointType, "ROD", getattr(newton.JointType, "CABLE", 7)))
    steel_mod = getattr(model, "steel", None)
    dahl_eps_arr = getattr(steel_mod, "dahl_eps_max", None) if steel_mod is not None else None
    dahl_tau_arr = getattr(steel_mod, "dahl_tau", None) if steel_mod is not None else None
    dahl_eps_np = dahl_eps_arr.numpy() if dahl_eps_arr is not None else None
    dahl_tau_np = dahl_tau_arr.numpy() if dahl_tau_arr is not None else None
    jrest_q_np = jrest_q_attr.numpy() if jrest_q_attr is not None else None
    cables = []
    for j in range(model.joint_count):
        if int(jt[j]) != jt_cable:
            continue
        p, c = int(jparent[j]), int(jchild[j])
        qd0 = int(jqd_start[j])
        ndof = int(jqd_start[j + 1] - qd0)
        q0 = int(jq_start[j])
        nq = int(jq_start[j + 1] - q0)
        nlin = int(jdof_dim[j][0])
        extensible = nlin > 0
        if p >= 0:
            rest_len = float(np.linalg.norm(body_q[c, :3] - body_q[p, :3]))
        else:
            rest_len = float(np.linalg.norm(body_q[c, :3] - jxp[j, :3]))
        if rest_len < 1e-6:
            rest_len = float(np.linalg.norm(jxp[j, :3]) + np.linalg.norm(jxc[j, :3]))
        # For Newton rods, linear DOFs are [shear_x, shear_y, stretch_z]; angular DOFs are [bend_x, bend_y, twist_z].
        shear_ke = float(jke[qd0]) if extensible else 0.0
        shear_kd = float(jkd[qd0]) if extensible else 0.0
        stretch_ke = float(jke[qd0 + min(2, nlin - 1)]) if extensible else 0.0
        stretch_kd = float(jkd[qd0 + min(2, nlin - 1)]) if extensible else 0.0
        bend_ke = float(jke[qd0 + nlin]) if ndof > nlin else 0.0
        bend_kd = float(jkd[qd0 + nlin]) if ndof > nlin else 0.0
        twist_ke = float(jke[qd0 + nlin + 2]) if ndof >= nlin + 3 else bend_ke
        twist_kd = float(jkd[qd0 + nlin + 2]) if ndof >= nlin + 3 else bend_kd
        entry = {
            "parent": p,
            "child": c,
            "extensible": extensible,
            "rest_length": rest_len,
            "shear_stiffness": shear_ke,
            "shear_damping": shear_kd,
            "stretch_stiffness": stretch_ke,
            "stretch_damping": stretch_kd,
            "bend_stiffness": bend_ke,
            "bend_damping": bend_kd,
            "twist_stiffness": twist_ke,
            "twist_damping": twist_kd,
            "label": jlabel[j],
        }
        if jrest_q_np is not None and nq >= 4:
            entry["rest_q"] = [float(x) for x in jrest_q_np[q0:q0 + nq]]
        if dahl_eps_np is not None and j < len(dahl_eps_np):
            entry["dahl_eps_max"] = float(dahl_eps_np[j])
        if dahl_tau_np is not None and j < len(dahl_tau_np):
            entry["dahl_tau"] = float(dahl_tau_np[j])
        cables.append(entry)
    flags = model.shape_flags.numpy()
    stype = model.shape_type.numpy()
    sbody = model.shape_body.numpy()
    sxf = model.shape_transform.numpy()
    mu = model.shape_material_mu.numpy()
    restitution = model.shape_material_restitution.numpy()
    mu_torsional = model.shape_material_mu_torsional.numpy()
    mu_rolling = model.shape_material_mu_rolling.numpy()
    shape_ke = model.shape_material_ke.numpy()
    shape_kd = model.shape_material_kd.numpy()
    gap = model.shape_gap.numpy() if hasattr(model, "shape_gap") else np.full(model.shape_count, 0.001)
    groups = model.shape_collision_group.numpy()
    worlds = model.shape_world.numpy()
    steel = getattr(model, "steel", None)
    condim = getattr(steel, "condim", None) if steel is not None else None
    condim = condim.numpy() if condim is not None else np.full(model.shape_count, 3)
    torsion_radius = getattr(steel, "min_torsional_patch_radius", None) if steel is not None else None
    torsion_radius = torsion_radius.numpy() if torsion_radius is not None else np.zeros(model.shape_count)
    colors = model.shape_color.numpy() if hasattr(model, "shape_color") else np.full((model.shape_count, 3), 0.7)
    hull_cache = {}
    shapes = []
    visuals = []
    textures = []

    sdf_index = getattr(model, "_shape_sdf_index", None)
    sdf_index = sdf_index.numpy() if sdf_index is not None else None
    sdf_data = getattr(model, "_texture_sdf_data", None)
    sdf_data = sdf_data.numpy() if sdf_data is not None else None
    # Both are private Newton fields. Without them a mesh collider's SDF cannot be read back, and the
    # shape would go out as its convex hull without a word, so refuse instead.
    mesh_colliders = sum(1 for s in range(model.shape_count) if int(stype[s]) == G.MESH and flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES))
    if mesh_colliders and (sdf_index is None or sdf_data is None):
        raise RuntimeError(
            f"{mesh_colliders} mesh colliders, but this Newton model has no _shape_sdf_index / _texture_sdf_data to read "
            "their SDFs from; update newton_export.py for this Newton version"
        )
    sdf_mesh_cache = {}

    def sdf_mesh(s, t, scale):
        """Triangle data and SDF settings of a mesh collider that has an SDF; empty for every other shape.

        A mesh collider exported without its triangles can only be read back as its convex hull, which
        fills holes and cavities. The settings are read back from the SDF the model built (the model
        keeps no copy of the requested resolution): the padding is the gap between the mesh bounds and
        the grid's lower corner, and ``sdf_resolution`` counts that grid's cells across the longest
        side of the padded box (the reference ``sdf_max_resolution``), so the cell size matches.
        """
        src = model.shape_source[s]
        if t != G.MESH or src is None or sdf_index is None or sdf_data is None or sdf_index[s] < 0:
            return {}
        sdf = sdf_data[sdf_index[s]]
        # The builder points a mesh without texture data at an empty record: it has no SDF to export.
        if not np.all(np.asarray(sdf["inv_sdf_dx"], dtype=np.float64) > 0):
            return {}
        size = np.abs(np.asarray(scale, dtype=np.float64))
        if not bool(sdf["scale_baked"]) and not np.allclose(size, size[0], rtol=1e-6, atol=0.0):
            # Newton pads an unbaked SDF by its margin in mesh space and scales it at query time, so the
            # padding differs per axis and the cells are not cubes. The scene format holds one padding
            # and one cell size, so the shape goes out as its convex hull.
            print(
                f"warning: mesh collider {model.shape_label[s]!r} has non-uniform scale {tuple(scale.tolist())} "
                "and an SDF built without the scale baked in; exporting its convex hull"
            )
            return {}
        verts = np.asarray(src.vertices, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
        unit = np.ones(3) if bool(sdf["scale_baked"]) else size
        lower = np.asarray(sdf["sdf_box_lower"], dtype=np.float64) * unit
        cell = unit / np.asarray(sdf["inv_sdf_dx"], dtype=np.float64)
        extents = np.ptp(verts, axis=0)
        axis = int(np.argmax(extents))
        pad = max(0.0, float(verts[:, axis].min() - lower[axis]))
        padded = extents + 2.0 * pad
        longest = int(np.argmax(padded))
        resolution = int(min(256, max(8, round(float(padded[longest]) / float(cell[longest])))))
        key = (id(src), tuple(np.round(scale, 9)))
        if key not in sdf_mesh_cache:
            sdf_mesh_cache[key] = {
                "v": put(verts, np.float32),
                "i": put(np.asarray(src.indices).reshape(-1), np.uint32),
            }
        return {"mesh": sdf_mesh_cache[key], "sdf_resolution": resolution, "sdf_padding": pad}

    for s in range(model.shape_count):
        collide = bool(flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES))
        t = int(stype[s])
        entry = {"sid": s, "body": int(sbody[s]), "xf": sxf[s].tolist(), "type": t, "color": colors[s].tolist()}
        material = {
            "mu": float(mu[s]),
            "gap": float(gap[s]),
            "restitution": float(restitution[s]),
            "mu_torsional": float(mu_torsional[s]),
            "mu_rolling": float(mu_rolling[s]),
            "group": int(groups[s]),
            "condim": int(condim[s]),
            "ke": float(shape_ke[s]),
            "kd": float(shape_kd[s]),
            "torsion_radius": float(torsion_radius[s]),
            "world": int(worlds[s]),
        }
        if t == G.PLANE:
            entry.update(plane=True, **material)
            shapes.append(entry)
            continue
        if collide:
            if sdf_meshes and t == G.MESH and model.shape_source[s] is not None:
                src = model.shape_source[s]
                scale = np.asarray(model.shape_scale.numpy()[s], dtype=np.float32)
                skey = ("sdf_mesh", id(src), tuple(np.round(scale, 9)))
                if skey not in hull_cache:
                    v = np.asarray(src.vertices, dtype=np.float32) * scale
                    idx = np.asarray(src.indices, dtype=np.uint32).reshape(-1)
                    mesh_entry = {
                        "v": put(v, np.float32),
                        "i": put(idx, np.uint32),
                        "nv": int(len(v)),
                        "nt": int(len(idx) // 3),
                    }
                    cooked_entry = None
                    if sdf_precook:
                        c_sdf = cook_brick_sparse_sdf_warp(
                            v, idx, resolution=int(sdf_resolution), margin=sdf_margin, dihedral_angle_deg=float(sdf_dihedral_deg)
                        )
                        cooked_entry = {
                            "center": c_sdf["center"],
                            "size": c_sdf["size"],
                            "origin": c_sdf["origin"],
                            "cell_size": c_sdf["cell_size"],
                            "voxel_size": c_sdf["voxel_size"],
                            "dims": c_sdf["dims"],
                            "floats": put(c_sdf["packed_floats"], np.float32),
                            "table": put(c_sdf["packed_table"], np.uint32),
                            "edges": put(c_sdf["packed_edges"], np.float32),
                            "edge_count": int(c_sdf["edge_count"]),
                        }
                    hull_cache[skey] = (mesh_entry, cooked_entry)
                mesh_entry, cooked_entry = hull_cache[skey]
                entry.update(
                    mesh=mesh_entry,
                    sdf=True,
                    sdf_resolution=int(sdf_resolution),
                    visible=bool(flags[s] & int(newton.ShapeFlags.VISIBLE)),
                    **material,
                )
                if cooked_entry is not None:
                    entry["sdf_cooked"] = cooked_entry
                if sdf_margin is not None:
                    entry["sdf_margin"] = float(sdf_margin)
                shapes.append(entry)
                if flags[s] & int(newton.ShapeFlags.VISIBLE):
                    mkey = ("vis", id(src), tuple(np.round(scale, 9)))
                    if mkey not in hull_cache:
                        v = np.asarray(src.vertices, dtype=np.float32) * scale
                        hull_cache[mkey] = {"v": put(v, np.float32), "i": put(np.asarray(src.indices, dtype=np.uint32), np.uint32)}
                    vis_entry = {"body": int(sbody[s]), "xf": sxf[s].tolist(), "color": colors[s].tolist(), "mesh": hull_cache[mkey]}
                    if visual_opacities and s in visual_opacities:
                        vis_entry["opacity"] = float(visual_opacities[s])
                    elif getattr(model, "shape_opacity", None) is not None:
                        op = float(model.shape_opacity.numpy()[s])
                        if op < 0.999:
                            vis_entry["opacity"] = op
                    visuals.append(vis_entry)
                continue
            key = (t, tuple(np.round(model.shape_scale.numpy()[s], 9)), id(model.shape_source[s]) if model.shape_source[s] is not None else 0)
            if key not in hull_cache:
                verts, faces = hull_of(shape_points(model, s))
                fv, fstart, fn = [], [], []
                for f in faces:
                    fstart.append(len(fv))
                    fv.extend(f["v"])
                    fn.extend(f["n"] + [f["d"]])
                hull_cache[key] = {
                    "verts": put(verts, np.float32),
                    "face_planes": put(fn, np.float32),
                    "face_start": put(fstart + [len(fv)], np.uint32),
                    "face_verts": put(fv, np.uint32),
                    "nv": len(verts),
                    "nf": len(faces),
                }
            entry.update(hull=hull_cache[key], visible=bool(flags[s] & int(newton.ShapeFlags.VISIBLE)), **material)
            scale = model.shape_scale.numpy()[s]
            if t == G.SPHERE:
                entry["prim"] = {"kind": 1, "r": float(scale[0]), "h": 0.0}
            elif t == G.CAPSULE:
                entry["prim"] = {"kind": 2, "r": float(scale[0]), "h": float(scale[1])}
            entry.update(sdf_mesh(s, t, scale))
            shapes.append(entry)
        elif flags[s] & int(newton.ShapeFlags.VISIBLE):
            src = model.shape_source[s]
            scale = np.asarray(model.shape_scale.numpy()[s])
            entry = {"body": int(sbody[s]), "xf": sxf[s].tolist(), "color": colors[s].tolist()}
            if t in (G.BOX, G.SPHERE, G.CAPSULE, G.CYLINDER):
                # Visual-only primitives draw as flat-shaded hulls.
                key = ("vprim", t, tuple(np.round(scale, 9)))
                if key not in hull_cache:
                    verts, faces = hull_of(shape_points(model, s))
                    hull_cache[key] = {"verts": put(verts, np.float32), "face_start": put([0] + list(np.cumsum([len(f["v"]) for f in faces])), np.uint32),
                                       "face_verts": put([i for f in faces for i in f["v"]], np.uint32), "nv": len(verts), "nf": len(faces)}
                visuals.append({**entry, "hull": hull_cache[key]})
                continue
            if src is None or t not in (G.MESH, G.CONVEX_MESH):
                continue
            mkey = ("vis", id(src), tuple(np.round(scale, 9)))
            if mkey not in hull_cache:
                v = np.asarray(src.vertices, dtype=np.float32) * scale
                hull_cache[mkey] = {"v": put(v, np.float32), "i": put(np.asarray(src.indices, dtype=np.uint32), np.uint32)}
                tex = getattr(src, "texture", None)
                uvs = getattr(src, "uvs", None)
                if tex is not None and uvs is not None and len(uvs) == len(v):
                    from PIL import Image

                    tex_name = f"tex{len(textures)}.png"
                    image = Image.open(tex) if isinstance(tex, str) else Image.fromarray(
                        np.asarray(tex if np.asarray(tex).dtype == np.uint8 else np.clip(np.asarray(tex) * 255, 0, 255), dtype=np.uint8))
                    image.convert("RGBA" if image.mode in ("RGBA", "LA", "P") else "RGB").save(out / tex_name, optimize=True)
                    textures.append(tex_name)
                    hull_cache[mkey].update(uv=put(np.asarray(uvs, dtype=np.float32), np.float32), texture=tex_name)
            visuals.append({**entry, "mesh": hull_cache[mkey]})
    index = {e["sid"]: i for i, e in enumerate(shapes)}
    filters = sorted(
        {tuple(sorted((index[a], index[c]))) for a, c in model.shape_collision_filter_pairs if a in index and c in index}
    )
    exported_mimics = (
        [
            {"follower": int(f), "leader": int(r), "c0": float(c0), "c1": float(c1), "enabled": bool(e)}
            for f, r, c0, c1, e in zip(
                *(getattr(model, f"constraint_mimic_{k}").numpy() for k in ("joint0", "joint1", "coef0", "coef1", "enabled"))
            )
        ]
        if getattr(model, "constraint_mimic_count", 0)
        else []
    )
    if mimics:
        exported_mimics.extend(mimics)
    # Also auto-extract MuJoCo joint equalities (mjEQ_JOINT == 2) when present and not already listed.
    mj_ns = getattr(model, "mujoco", None)
    if mj_ns is not None and getattr(mj_ns, "equality_constraint_type", None) is not None:
        eq_type = mj_ns.equality_constraint_type.numpy()
        eq_en = mj_ns.equality_constraint_enabled.numpy()
        eq_j1 = mj_ns.equality_constraint_joint1.numpy()
        eq_j2 = mj_ns.equality_constraint_joint2.numpy()
        eq_poly = mj_ns.equality_constraint_polycoef.numpy()
        existing = {(m["follower"], m["leader"]) for m in exported_mimics}
        for k in range(len(eq_type)):
            if int(eq_type[k]) == 2 and bool(eq_en[k]) and int(eq_j1[k]) >= 0 and int(eq_j2[k]) >= 0:
                pair = (int(eq_j1[k]), int(eq_j2[k]))
                if pair not in existing:
                    poly = eq_poly[k]
                    exported_mimics.append({
                        "follower": pair[0],
                        "leader": pair[1],
                        "c0": float(poly[0]),
                        "c1": float(poly[1]),
                        "enabled": True,
                    })
                    existing.add(pair)
    scene = {
        "gravity": _model_gravity(model),
        "fps": 60,
        "substeps": solver["substeps"],
        "iterations": solver["iterations"],
        "bodies": bodies,
        "joints": joints,
        "shapes": shapes,
        "visuals": visuals,
        "filters": [list(p) for p in filters],
        "mimics": exported_mimics,
        "targets": put(targets.astype(np.float32), np.float32),
        "target_frames": targets.shape[0],
        "driven": driven,
        "targets_held": bool(targets_held),
        "mouse_drag": bool(mouse_drag),
        "integral_count": int(integral_count),
        "demo": name,
        "control": control,
        "solver": solver,
        "info": json.loads(json.dumps(info, default=lambda o: np.asarray(o).tolist())),
        "joint_type_names": {m.name: int(m.value) for m in newton.JointType},
        "geo_type_names": {m.name: int(m.value) for m in newton.GeoType},
    }
    if cables:
        scene["cables"] = cables
    if rod_anchors:
        scene["rod_anchors"] = rod_anchors
    if rod_clamps:
        scene["rod_clamps"] = rod_clamps
    (out / "scene.json").write_text(json.dumps(scene))
    (out / "scene.bin").write_bytes(bytes(blob))
    share_assets(out)
    print(
        f"bodies {model.body_count} joints {model.joint_count} shapes {model.shape_count} "
        f"collide {sum(1 for s in shapes if 'hull' in s or s.get('sdf'))} "
        f"hulls {sum(1 for k in hull_cache if k[0] not in ('vis', 'vprim', 'sdf_mesh'))} "
        f"sdfs {sum(1 for k in hull_cache if k[0] == 'sdf_mesh')} "
        f"cables {len(cables)} "
        f"visuals {len(visuals)} bin {len(blob) / 1e6:.1f} MB filters {len(filters)}"
    )


def _model_gravity(model):
    """Extract the scene-wide gravity vector from a Newton model in its authored frame.

    Raises ValueError if a multi-world model specifies differing per-world gravity vectors,
    since scene.json encodes a single gravity vector for the scene."""
    raw = getattr(model, "gravity", None)
    if raw is None:
        return [0.0, 0.0, -9.81]
    arr = np.asarray(raw.numpy() if hasattr(raw, "numpy") else raw, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0, -9.81]
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ValueError(f"Expected gravity vector of shape (3,), got {arr.shape}")
        return [float(arr[0]), float(arr[1]), float(arr[2])]
    if arr.ndim == 2 and arr.shape[1] == 3:
        if arr.shape[0] > 1 and not np.allclose(arr, arr[0], atol=1e-6, rtol=0.0):
            raise ValueError(
                f"scene.json supports only a single gravity vector, but model.gravity differs across worlds: {arr.tolist()}"
            )
        return [float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])]
    raise ValueError(f"Unsupported model.gravity shape: {arr.shape}")


def _mesh_budget(verts):
    """Triangle budget for a visual mesh: up to 15k, fewer for small parts (by bounding-box diagonal)."""
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) if len(verts) else 0.0
    return int(max(5000, min(15000, 60000 * diag * diag)))


def _weld(verts, tris):
    """Merge coincident vertices (meshes often store each triangle's corners separately) and drop degenerates."""
    key = np.round(verts / 1e-6).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tris = inverse.reshape(-1)[tris]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    return verts[first], tris


def _crease_split(verts, tris, degrees=30.0):
    """Give each vertex one copy per cluster of its faces within ``degrees`` of each other, so normals the viewer
    averages over shared vertices stay smooth across curvature and break at hard edges (CAD meshes mix both)."""
    e1, e2 = verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]]
    normals = np.cross(e1, e2)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    corners = tris.reshape(-1)
    faces = np.repeat(np.arange(len(tris)), 3)
    order = np.argsort(corners, kind="stable")
    starts = np.flatnonzero(np.r_[True, corners[order][1:] != corners[order][:-1], True])
    remap = np.empty(len(corners), np.int64)
    out, cos = [], math.cos(math.radians(degrees))
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        seeds = []
        for c in order[a:b]:
            n = normals[faces[c]]
            hit = next((i for s, i in seeds if float(np.dot(s, n)) > cos), None)
            if hit is None:
                hit = len(out)
                out.append(verts[corners[c]])
                seeds.append((n, hit))
            remap[c] = hit
    return np.asarray(out, verts.dtype), remap.reshape(-1, 3)


def share_assets(out, shared=None):
    """Move a scene's visual meshes and textures into the content-addressed store ``<assets>/shared``.

    Identical meshes and textures across scenes (robot links, table textures) are then stored once.
    Untextured meshes over their triangle budget are decimated; indices use 16 bits when they fit.
    A mesh becomes ``{"file", "nv", "ni", "index", "uv"}``: positions (f32), indices, then UVs (f32),
    each section padded to 4 bytes. Collision and physics data stay in ``scene.bin``.
    """
    import hashlib

    out = Path(out)
    shared = Path(shared) if shared else out.parent / "shared"
    (shared / "meshes").mkdir(parents=True, exist_ok=True)
    (shared / "textures").mkdir(parents=True, exist_ok=True)
    scene = json.loads((out / "scene.json").read_text())
    blob = (out / "scene.bin").read_bytes()

    def view(ref, dtype):
        return np.frombuffer(blob, dtype=dtype, count=ref["n"], offset=ref["off"])

    def store(folder, data, suffix):
        name = hashlib.sha1(data).hexdigest()[:20] + suffix
        path = shared / folder / name
        if not path.exists():
            path.write_bytes(data)
        return f"../shared/{folder}/{name}"

    def pad4(b):
        return b + bytes(-len(b) % 4)

    meshes = {}
    for v in scene["visuals"]:
        m = v.get("mesh")
        if not m or "file" in m:
            continue
        key = m["v"]["off"]
        if key not in meshes:
            verts = view(m["v"], np.float32).reshape(-1, 3)
            tris = view(m["i"], np.uint32).reshape(-1, 3)
            uv = view(m["uv"], np.float32).reshape(-1, 2) if "uv" in m else None
            budget = _mesh_budget(verts)
            crease = False
            # Only meshes far over budget are simplified, on welded vertices so no holes open up;
            # the viewer then recomputes creased normals for them.
            if uv is None and len(tris) > 2 * budget:
                try:
                    import fast_simplification

                    wv, wt = _weld(verts.astype(np.float64), tris.astype(np.int64))
                    wv, wt = fast_simplification.simplify(wv, wt, target_reduction=1.0 - budget / len(wt))
                    verts, tris, crease = wv.astype(np.float32), wt.astype(np.uint32), True
                except ImportError:
                    pass
            if uv is None and not crease:
                verts, tris = _crease_split(*_weld(verts.astype(np.float64), tris.astype(np.int64)))
            u16 = len(verts) < 65536
            data = pad4(verts.astype(np.float32).tobytes()) + pad4(tris.astype(np.uint16 if u16 else np.uint32).tobytes())
            if uv is not None:
                data += uv.astype(np.float32).tobytes()
            entry = {"file": store("meshes", data, ".bin"), "nv": len(verts), "ni": int(tris.size), "index": "u16" if u16 else "u32", "uv": uv is not None}
            if crease:
                entry["crease"] = True
            if "texture" in m:
                tex = out / m["texture"]
                entry["texture"] = store("textures", tex.read_bytes(), ".png") if tex.exists() else m["texture"]
            meshes[key] = entry
        v["mesh"] = meshes[key]
    for tex in out.glob("tex*.png"):
        tex.unlink()

    # Repack scene.bin with the references that remain (all 4-byte elements); shared blocks stay shared.
    packed = bytearray()
    moved = {}

    def repack(node):
        if isinstance(node, dict):
            if "off" in node and "n" in node and len(node) == 2:
                key = (node["off"], node["n"])
                if key not in moved:
                    moved[key] = len(packed)
                    packed.extend(blob[node["off"] : node["off"] + node["n"] * 4])
                node["off"] = moved[key]
                return
            for value in node.values():
                repack(value)
        elif isinstance(node, list):
            for value in node:
                repack(value)

    repack(scene)
    (out / "scene.json").write_text(json.dumps(scene))
    (out / "scene.bin").write_bytes(bytes(packed))


if __name__ == "__main__":
    import sys

    # Migrate already exported scenes: python newton_export.py <scene dir>...
    for folder in sys.argv[1:]:
        share_assets(folder)
        print(folder, f"scene.bin {(Path(folder) / 'scene.bin').stat().st_size / 1e6:.2f} MB")
