"""
Blender script: import character model (GLB/FBX) + BVH animation,
retarget the animation onto the model's own skeleton (preserving proportions),
and export a self-contained animated GLB.

Uses a visual-matrix approach: at each frame, reads the BVH bone's world-space
matrix, then computes what model matrix_basis is needed to match it, tracking
parent transforms manually through the hierarchy.  This correctly handles
unmapped intermediate bones (e.g. BVH's "Pelvis" between Hips and UpLegs).

Usage:
  blender --background --python blender_export_glb.py -- \
    --model_file path/to/character.glb \
    --bvh_file  path/to/animation.bvh  \
    --output_glb path/to/output.glb
"""

import bpy
import sys
import argparse
import os
from mathutils import Matrix, Quaternion, Vector


# ─── helpers ──────────────────────────────────────────────────────────────────

def clean_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for col in (bpy.data.meshes, bpy.data.materials,
                bpy.data.armatures, bpy.data.actions):
        for block in list(col):
            if block.users == 0:
                col.remove(block)


def armature_height(arm):
    zs = [b.head_local[2] for b in arm.data.bones]
    return (max(zs) - min(zs)) if zs else 0


def get_fcurves(action):
    if hasattr(action, 'layers') and action.layers:
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, 'channelbags'):
                    for cb in strip.channelbags:
                        out.extend(cb.fcurves)
        return out
    if hasattr(action, 'fcurves'):
        return list(action.fcurves)
    return []


def scale_location_fcurves(arm, factor):
    if not arm.animation_data or not arm.animation_data.action:
        return
    n = 0
    for fc in get_fcurves(arm.animation_data.action):
        if '.location' in fc.data_path:
            for kp in fc.keyframe_points:
                kp.co[1] *= factor
                kp.handle_left[1] *= factor
                kp.handle_right[1] *= factor
            n += 1
    print(f'  Scaled {n} location fcurves by {factor:.6f}')


def frame_range_of(arm):
    if not arm.animation_data or not arm.animation_data.action:
        return 1, 250
    a = arm.animation_data.action
    fr = a.frame_range if hasattr(a, 'frame_range') else (a.frame_start, a.frame_end)
    return int(fr[0]), int(fr[1])


def detect_prefix(arm):
    name = arm.data.bones[0].name
    return name[:name.index(':') + 1] if ':' in name else ''


def hierarchy_order(arm):
    """Return bone names in root-to-leaf order."""
    order = []
    def visit(bone):
        order.append(bone.name)
        for child in bone.children:
            visit(child)
    for root in arm.data.bones:
        if root.parent is None:
            visit(root)
    return order


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_file', required=True)
    parser.add_argument('--bvh_file',   required=True)
    parser.add_argument('--output_glb', required=True)

    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    args = parser.parse_args(argv)

    clean_scene()

    # ── 1. Import character model ────────────────────────────────────────
    ext = os.path.splitext(args.model_file)[1].lower()
    if ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=args.model_file, use_anim=False)
    elif ext in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=args.model_file)
    else:
        sys.exit(f'Unsupported model format: {ext}')

    model_arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    if not model_arm:
        sys.exit('No armature found in model file')

    if model_arm.animation_data:
        model_arm.animation_data_clear()
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)

    mh = armature_height(model_arm)
    prefix = detect_prefix(model_arm)
    print(f'Model : {model_arm.name}  height={mh:.4f}m  '
          f'bones={len(model_arm.data.bones)}  prefix="{prefix}"')

    # ── 2. Import BVH ────────────────────────────────────────────────────
    bpy.ops.import_anim.bvh(filepath=args.bvh_file)
    bvh_arm = next((o for o in bpy.data.objects
                     if o.type == 'ARMATURE' and o != model_arm), None)
    if not bvh_arm:
        sys.exit('BVH armature not created')

    bh = armature_height(bvh_arm)
    print(f'BVH   : {bvh_arm.name}  height={bh:.2f}  '
          f'bones={len(bvh_arm.data.bones)}')

    # ── 3. Scale BVH armature to model coordinates ───────────────────────
    scale = mh / bh if bh > 0.1 else 0.01
    bvh_arm.scale = (scale, scale, scale)
    bpy.ops.object.select_all(action='DESELECT')
    bvh_arm.select_set(True)
    bpy.context.view_layer.objects.active = bvh_arm
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    scale_location_fcurves(bvh_arm, scale)
    print(f'Scale : {scale:.6f}')

    # ── 4. Build bone map ────────────────────────────────────────────────
    bone_map = {}  # model_bone_name → bvh_bone_name
    for mb in model_arm.data.bones:
        bare = mb.name.replace(prefix, '') if prefix else mb.name
        if bare in bvh_arm.data.bones:
            bone_map[mb.name] = bare

    print(f'Mapped: {len(bone_map)}/{len(model_arm.data.bones)} bones')

    # ── 5. Hierarchy-aware bake using visual matrices ────────────────────
    f_start, f_end = frame_range_of(bvh_arm)
    bpy.context.scene.frame_start = f_start
    bpy.context.scene.frame_end   = f_end
    n_frames = f_end - f_start + 1
    print(f'Frames: {f_start}–{f_end}  ({n_frames} frames)')

    bpy.context.view_layer.objects.active = model_arm
    model_arm.select_set(True)
    bpy.ops.object.mode_set(mode='POSE')

    root_model_name = model_arm.data.bones[0].name
    h_order = hierarchy_order(model_arm)

    for pb in model_arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'

    # Pre-compute local rest deltas for model bones
    local_rest = {}
    for mb in model_arm.data.bones:
        if mb.parent:
            local_rest[mb.name] = mb.parent.matrix_local.inverted() @ mb.matrix_local
        else:
            local_rest[mb.name] = mb.matrix_local.copy()

    for frame in range(f_start, f_end + 1):
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()

        # Track computed model bone world matrices through the hierarchy
        model_world = {}

        for m_name in h_order:
            m_pb = model_arm.pose.bones[m_name]
            mb = m_pb.bone
            lr = local_rest[m_name]

            # Parent world matrix (either tracked or armature world)
            if mb.parent and mb.parent.name in model_world:
                parent_w = model_world[mb.parent.name]
            elif mb.parent:
                parent_w = model_arm.matrix_world @ mb.parent.matrix_local
            else:
                parent_w = model_arm.matrix_world

            if m_name in bone_map:
                b_name = bone_map[m_name]
                b_pb = bvh_arm.pose.bones[b_name]

                # Target: BVH bone's evaluated world matrix
                target_w = b_pb.matrix.copy()

                # Compute model_basis: parent_w @ lr @ basis = target_w
                basis = (parent_w @ lr).inverted() @ target_w
                loc, rot, _ = basis.decompose()

                m_pb.rotation_quaternion = rot
                m_pb.keyframe_insert(
                    data_path='rotation_quaternion', frame=frame)

                if m_name == root_model_name:
                    m_pb.location = loc
                    m_pb.keyframe_insert(
                        data_path='location', frame=frame)

                model_world[m_name] = target_w
            else:
                # Unmapped bone: stays at rest pose
                model_world[m_name] = parent_w @ lr

    bpy.ops.object.mode_set(mode='OBJECT')
    print(f'  Baked {n_frames} frames × {len(bone_map)} bones')

    # ── 6. Clean up actions ──────────────────────────────────────────────
    if model_arm.animation_data and model_arm.animation_data.action:
        model_arm.animation_data.action.name = 'Animation'
    for act in list(bpy.data.actions):
        if act != (model_arm.animation_data.action
                   if model_arm.animation_data else None):
            bpy.data.actions.remove(act)

    # ── 7. Delete BVH armature ───────────────────────────────────────────
    bpy.ops.object.select_all(action='DESELECT')
    bvh_arm.select_set(True)
    bpy.context.view_layer.objects.active = bvh_arm
    bpy.ops.object.delete()

    # ── 8. Export GLB ────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output_glb)), exist_ok=True)

    bpy.ops.object.select_all(action='SELECT')
    bpy.context.view_layer.objects.active = model_arm

    bpy.ops.export_scene.gltf(
        filepath=args.output_glb,
        export_format='GLB',
        use_selection=True,
        export_animations=True,
    )
    print(f'SUCCESS: {args.output_glb}')


if __name__ == '__main__':
    main()
