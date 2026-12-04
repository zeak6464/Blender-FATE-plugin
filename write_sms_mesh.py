import mathutils

from .util import BYTE, FLOAT, SINT16, SINT32, UINT32, compress_normal
from .write_material import prepare_material_textures


def _expand_matrix(values):
    matrix = mathutils.Matrix.Identity(4)
    if values is None or len(values) != 16:
        return matrix
    for row in range(4):
        for col in range(4):
            matrix[row][col] = float(values[(row * 4) + col])
    return matrix


def _get_sms_bone_matrix(bone):
    stored_matrix = bone.get("fate_rest_local_matrix")
    if stored_matrix is not None:
        return _expand_matrix(stored_matrix)

    matrix = bone.matrix_local.copy()
    if bone.parent is not None:
        matrix = bone.parent.matrix_local.inverted_safe() @ matrix
    return matrix


def _get_sms_bone_world_matrix(bone, cache):
    if bone.name in cache:
        return cache[bone.name].copy()

    matrix = _get_sms_bone_matrix(bone)
    if bone.parent is not None:
        matrix = _get_sms_bone_world_matrix(bone.parent, cache) @ matrix

    cache[bone.name] = matrix.copy()
    return matrix


def _prepare_sms_geometry(data, material_ids):
    mesh = data.active_mesh
    uv_layer = mesh.uv_layers.active.data
    data.vertices = list(mesh.vertices)
    data.uvs = [None] * len(data.vertices)
    export_indices = {}

    for polygon in mesh.polygons:
        triangle = []
        for loop_index, vertex_index in zip(polygon.loop_indices, polygon.vertices):
            uv = tuple(uv_layer[loop_index].uv)
            key = (vertex_index, uv)
            export_index = export_indices.get(key)
            if export_index is None:
                if data.uvs[vertex_index] is None:
                    export_index = vertex_index
                    data.uvs[vertex_index] = uv
                else:
                    export_index = len(data.vertices)
                    data.vertices.append(mesh.vertices[vertex_index])
                    data.uvs.append(uv)
                export_indices[key] = export_index
            triangle.append(export_index)
        data.triangles.append(tuple(triangle))
        data.triangle_material_ids.append(material_ids.get(polygon.material_index, 0))


def _prepare_sms_export_data(wtr):
    active_object = wtr.context.active_object
    if active_object is None or active_object.type != "MESH":
        raise ValueError("Select a mesh object before exporting SMS.")
    if active_object.mode != "OBJECT":
        raise ValueError("Switch to Object Mode before exporting SMS.")

    active_mesh = active_object.data
    if active_mesh.uv_layers.active is None:
        raise ValueError("SMS export requires an active UV map.")

    if any(len(poly.vertices) != 3 for poly in active_mesh.polygons):
        raise ValueError("SMS export requires a triangulated mesh.")

    armature_obj = active_object.find_armature()
    if armature_obj is None:
        raise ValueError("SMS export requires an armature parent or modifier on the mesh.")

    wtr.mdl_data.active_object = active_object
    wtr.mdl_data.active_mesh = active_mesh
    wtr.mdl_data.armature_object = armature_obj
    wtr.mdl_data.model_scale = float(armature_obj.data.get("fate_model_scale", 1.0))

    slot_material_ids = {}
    material_ids = {}
    for slot_index, slot in enumerate(active_object.material_slots):
        material = slot.material
        if material is None:
            continue
        if material not in material_ids:
            material_ids[material] = len(wtr.mdl_data.materials)
            wtr.mdl_data.materials.append(material)
        slot_material_ids[slot_index] = material_ids[material]

    prepare_material_textures(wtr)
    _prepare_sms_geometry(wtr.mdl_data, slot_material_ids)


def write_basic_info(wtr):
    wtr.write_str("V2.0")
    _prepare_sms_export_data(wtr)
    if abs(wtr.mdl_data.model_scale) <= 1e-6:
        wtr.mdl_data.model_scale = 1.0

    wtr.write_num(wtr.mdl_data.model_scale, FLOAT) #model scale
    wtr.write_num(1, UINT32) #mesh count (for now only one object can be exported per file)

    wtr.write_num(len(wtr.mdl_data.vertices), UINT32) #vertex count
    # Reverse-engineering shows SMS can contain additional versioned sections.
    # This exporter currently emits only the base mesh block, so tags stay empty.
    wtr.write_num(0, UINT32)
    wtr.write_num(len(wtr.mdl_data.materials), UINT32) #materials count
    wtr.write_num(len(wtr.mdl_data.textures), UINT32) #textures count

def write_mesh_section(wtr):
    for i in range(1): # change later to be the number of objects
        mesh_offset = len(wtr.txt_data)
        mesh_object = wtr.mdl_data.active_mesh
        mesh_owner = wtr.mdl_data.active_object
        vertices = wtr.mdl_data.vertices
        faces = wtr.mdl_data.triangles
        mesh_name = mesh_object.name.encode("utf-8")[:67].decode("utf-8", errors="ignore")
        wtr.write(mesh_name.encode("utf-8").ljust(68, b"\0"))
        wtr.write_num(len(wtr.mdl_data.textures), UINT32)
        wtr.write_num(len(vertices), UINT32)
        wtr.write_num(len(faces), UINT32) #triangle count
        ptr_header_tri_start = len(wtr.txt_data) # save this address so we can go back and write it later
        wtr.write_num(0, UINT32) #triangle section start addr (maybe unused?)
        wtr.write_num(100, UINT32) #header size, idk why we need this (always the same)
        ptr_header_uv_start = len(wtr.txt_data) # save this address so we can go back and write it later
        wtr.write_num(0, UINT32) #location of UV header
        ptr_header_vert_start = len(wtr.txt_data) # save this address so we can go back and write it later
        wtr.write_num(0, UINT32) #location of verts header
        ptr_mesh_size = len(wtr.txt_data) # save this address so we can go back and write it later
        wtr.write_num(0, UINT32) #size of mesh
        
        #start triangle list
        header_tri_start = len(wtr.txt_data)
        for triangle, material_id in zip(faces, wtr.mdl_data.triangle_material_ids):
            for vertex_index in triangle:
                wtr.write_num(vertex_index)
            wtr.write_num(material_id, UINT32)
        
        #start uv list
        header_uv_start = len(wtr.txt_data)
        
        for uv in wtr.mdl_data.uvs:
            u, v = uv or (0.0, 0.0)
            wtr.write_num(u, FLOAT)
            wtr.write_num(1.0 - v, FLOAT)
        
        #start vertex list
        header_vert_start = len(wtr.txt_data)
        
        armature_object = wtr.mdl_data.armature_object
        armature = armature_object.data
        bones = list(armature.bones)
        bones_dict = {v.name: v for v in bones}
        model_scale = float(wtr.mdl_data.model_scale)
        mesh_to_armature = armature_object.matrix_world.inverted_safe() @ mesh_owner.matrix_world
        bone_world_cache = {}
        
        bone_indices = {bone.name: index for index, bone in enumerate(bones)}
        vertex_groups = list(wtr.mdl_data.active_object.vertex_groups)
        group_bones = {}
        for j in vertex_groups:
            if j.name in bone_indices:
                group_bones[j.index] = j.name
        for vert in vertices:
            vert_position = mesh_to_armature @ vert.co
            groups = []
            for k in vert.groups:
                bone_name = group_bones.get(k.group)
                if bone_name is None or k.weight <= 0.0:
                    continue
                groups.append((bones_dict[bone_name], bone_indices[bone_name], k.weight))
            wtr.write_num(len(groups)) #bone count
            for current_bone, bone_index, weight in groups:
                wtr.write_num(bone_index)
                bone_world = _get_sms_bone_world_matrix(current_bone, bone_world_cache)
                vert_rel = bone_world.inverted_safe() @ vert_position
                wtr.write_num(vert_rel[0] / model_scale, FLOAT)
                wtr.write_num(vert_rel[1] / model_scale, FLOAT)
                wtr.write_num(vert_rel[2] / model_scale, FLOAT)
                blender_normal = vert.normal.normalized() # the normal stored by blender
                au, av = compress_normal(blender_normal[0], blender_normal[1], blender_normal[2])
                wtr.write_num(au, BYTE)
                wtr.write_num(av, BYTE)
                wtr.write_num(weight, FLOAT)
        
        # skeleton time!
        
        wtr.write_num(len(bones))
        #now write the info
        for current_bone in bones:
            bone_name = current_bone.name
            bone_parent = -1
            bone_local = _get_sms_bone_matrix(current_bone)
            if current_bone.parent:
                bone_parent = bone_indices[current_bone.parent.name]
            wtr.write_str(bone_name)
            wtr.write_num(bone_parent, SINT32)
            bone_pos = bone_local.translation
            wtr.write_num(bone_pos[0] / model_scale, FLOAT)
            wtr.write_num(bone_pos[1] / model_scale, FLOAT)
            wtr.write_num(bone_pos[2] / model_scale, FLOAT)
            for matrix_row in bone_local.to_3x3().transposed():
                for matrix_col in matrix_row:
                    wtr.write_num(max(-32767, min(32767, round(matrix_col * 32767))), SINT16)
        
        mesh_end = len(wtr.txt_data)
        wtr.seek(ptr_header_tri_start)
        wtr.write_num(header_tri_start-mesh_offset)
        wtr.seek(ptr_header_uv_start)
        wtr.write_num(header_uv_start-mesh_offset)
        wtr.seek(ptr_header_vert_start)
        wtr.write_num(header_vert_start-mesh_offset)
        wtr.seek(ptr_mesh_size)
        wtr.write_num(mesh_end-mesh_offset)
        wtr.seek(mesh_end)
