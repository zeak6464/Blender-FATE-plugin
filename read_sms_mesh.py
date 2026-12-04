import mathutils

from .util import BYTE, FLOAT, SINT16, SINT32, UINT32, Bone_Data, Vertex_Data


def get_bone_order(bones):
    """Return skeleton indices with each parent preceding its children."""
    children = [[] for bone in bones]
    order = []
    for bone_index, bone in enumerate(bones):
        if bone.parent == -1:
            order.append(bone_index)
        elif 0 <= bone.parent < len(bones):
            children[bone.parent].append(bone_index)
        else:
            raise ValueError(f"SMS bone {bone_index} has an invalid parent index ({bone.parent}).")

    # Visit the children appended to the traversal as well as the original roots.
    for bone_index in order:
        order.extend(children[bone_index])
    if len(order) != len(bones):
        raise ValueError("The SMS skeleton contains a cycle.")
    return order


def read_basic_info(rdr):
    rdr.mdl_data.version = rdr.read_str()
    rdr.mdl_data.model_scale = rdr.read_num(FLOAT)
    rdr.mdl_data.object_count = rdr.read_num(UINT32)
    rdr.mdl_data.total_vertex_count = rdr.read_num(UINT32)
    rdr.mdl_data.tag_count = rdr.read_num(UINT32)
    rdr.mdl_data.material_count = rdr.read_num(UINT32)
    rdr.mdl_data.texture_count = rdr.read_num(UINT32)
    
def read_mesh_section(rdr):
    for i in range(rdr.mdl_data.tag_count):
        rdr.mdl_data.tag_names.append(rdr.read_str())
        if rdr.mdl_data.version.rstrip("\0") == "V2.0":
            has_user_data = rdr.read_num(SINT16)
            if has_user_data > 0:
                rdr.mdl_data.tag_user_data.append(rdr.read_str())
    for i in range(rdr.mdl_data.object_count):
        # read the mesh header
        mesh_name = rdr.read_block(68)
        rdr.mdl_data.object_names.append(mesh_name)
        rdr.read_num(UINT32)  # Mesh texture count
        vertex_count = rdr.read_num(UINT32)
        triangle_count = rdr.read_num(UINT32)
        rdr.read_num(UINT32)  # Triangle offset
        rdr.read_num(UINT32)  # Header size
        rdr.read_num(UINT32)  # UV offset
        rdr.read_num(UINT32)  # Vertex offset
        rdr.read_num(UINT32)  # Mesh size
        existing_verts = len(rdr.mdl_data.vertices)
        for j in range(triangle_count):
            indices = tuple(rdr.read_num(UINT32) for _ in range(3))
            material = rdr.read_num(UINT32)
            if any(index >= vertex_count for index in indices):
                raise ValueError(f"SMS mesh {i + 1} triangle {j + 1} references a missing vertex.")
            rdr.mdl_data.triangles.append(tuple(index + existing_verts for index in indices))
            rdr.mdl_data.triangle_material_ids.append(material)
        for j in range(vertex_count):
            u = rdr.read_num(FLOAT)
            v = 1.0 - rdr.read_num(FLOAT)
            rdr.mdl_data.uvs.append((u,v))
        for j in range(vertex_count):
            current_vertex = Vertex_Data()
            bone_count = rdr.read_num(UINT32)
            for k in range(bone_count):
                bone_index = rdr.read_num(UINT32)
                x = rdr.read_num(FLOAT) * rdr.mdl_data.model_scale
                y = rdr.read_num(FLOAT) * rdr.mdl_data.model_scale
                z = rdr.read_num(FLOAT) * rdr.mdl_data.model_scale
                rdr.read_num(BYTE)  # First packed normal component
                rdr.read_num(BYTE)  # Second packed normal component
                weight = rdr.read_num(FLOAT)
                if weight > 0.0:
                    current_vertex.bones.append(bone_index)
                    current_vertex.bone_offsets[bone_index] = [x,y,z]
                    current_vertex.bone_weights[bone_index] = weight
            rdr.mdl_data.vertices.append(current_vertex)
    # Skeleton info
    bone_count = rdr.read_num(UINT32)
    for i in range(bone_count):
        bone = Bone_Data()
        bone.name = rdr.read_str()
        bone.parent = rdr.read_num(SINT32)
        transform = mathutils.Matrix.Identity(3)
        x = rdr.read_num(FLOAT) * rdr.mdl_data.model_scale
        y = rdr.read_num(FLOAT) * rdr.mdl_data.model_scale
        z = rdr.read_num(FLOAT) * rdr.mdl_data.model_scale
        position = mathutils.Vector( (x,y,z) )
        
        transform[0][0] = rdr.read_num(SINT16) / 32767.0
        transform[0][1] = rdr.read_num(SINT16) / 32767.0
        transform[0][2] = rdr.read_num(SINT16) / 32767.0
        
        transform[1][0] = rdr.read_num(SINT16) / 32767.0
        transform[1][1] = rdr.read_num(SINT16) / 32767.0
        transform[1][2] = rdr.read_num(SINT16) / 32767.0
        
        transform[2][0] = rdr.read_num(SINT16) / 32767.0
        transform[2][1] = rdr.read_num(SINT16) / 32767.0
        transform[2][2] = rdr.read_num(SINT16) / 32767.0
        
        transform = transform.transposed()
        bone.pos = position
        bone.transform = transform
        bone.local_transform = transform.to_4x4()
        bone.local_transform.translation = position
        rdr.mdl_data.bones.append(bone)

    for vertex_index, vertex in enumerate(rdr.mdl_data.vertices):
        if any(bone_index >= bone_count for bone_index in vertex.bones):
            raise ValueError(f"SMS vertex {vertex_index + 1} references a missing bone.")
