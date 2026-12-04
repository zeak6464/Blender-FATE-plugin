from .util import BYTE, FLOAT, SINT16, UINT16, compress_normal
from .write_material import prepare_material_textures


def write_basic_info(wtr):
    active_object = wtr.context.active_object
    if active_object is None or active_object.type != "MESH":
        raise ValueError("Select a mesh object before exporting MDL.")
    if active_object.mode != "OBJECT":
        raise ValueError("Switch to Object Mode before exporting MDL.")

    mesh = active_object.data
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        raise ValueError("The selected mesh has no faces to export.")

    data = wtr.mdl_data
    data.active_mesh = mesh
    slots = active_object.material_slots
    material_ids = {}
    for triangle in mesh.loop_triangles:
        slot = triangle.material_index
        material = slots[slot].material if slot < len(slots) else None
        if material not in material_ids:
            material_ids[material] = len(data.materials)
            data.materials.append(material)
        data.triangle_material_ids.append(material_ids[material])
    if len(data.materials) > 32768:
        raise ValueError("MDL supports up to 32768 materials per mesh.")
    prepare_material_textures(wtr)

    wtr.write_num(1.0, FLOAT)  # Model scale
    wtr.write_num(1)  # Object count
    wtr.write_num(0)  # Light count
    wtr.write_num(0)  # Point count
    wtr.write_num(0)  # Path count
    wtr.write_num(len(data.materials))
    wtr.write_num(len(data.textures))


def _write_normals(wtr, mesh):
    corner_normals = getattr(mesh, "corner_normals", None)
    if corner_normals is None:
        mesh.calc_normals_split()
        normals = (loop.normal for loop in mesh.loops)
    else:
        normals = (normal.vector for normal in corner_normals)

    wtr.write_num(1, UINT16)  # Has normals
    normal_ids = {}
    for x, y, z in normals:
        # MDL stores the Blender Y and Z normal components in reverse order.
        encoded = compress_normal(x, z, y)
        if encoded not in normal_ids:
            normal_ids[encoded] = len(normal_ids)
        wtr.write_num(normal_ids[encoded])

    wtr.write_num(len(normal_ids))
    for polar_angle, azimuth in normal_ids:
        wtr.write_num(polar_angle, BYTE)
        wtr.write_num(azimuth, BYTE)


def write_mesh_section(wtr):
    data = wtr.mdl_data
    mesh = data.active_mesh
    for _ in range(3):
        wtr.write_num(0.0, FLOAT)  # Pivot coordinates

    wtr.write_num(len(mesh.loops))
    for loop in mesh.loops:
        wtr.write_num(loop.vertex_index)

    wtr.write_num(len(mesh.vertices))
    for vertex in mesh.vertices:
        for coordinate in vertex.co:
            wtr.write_num(coordinate, FLOAT)

    uv_layer = mesh.uv_layers.active
    wtr.write_num(int(uv_layer is not None), UINT16)
    if uv_layer is not None:
        for loop in mesh.loops:
            wtr.write_num(loop.index)
        wtr.write_num(len(uv_layer.data))
        for uv in uv_layer.data:
            for coordinate in uv.uv:
                wtr.write_num(coordinate, FLOAT)

    _write_normals(wtr, mesh)
    wtr.write_num(0)  # Vertex color count

    triangles_by_material = [[] for material in data.materials]
    for triangle, material_id in zip(mesh.loop_triangles, data.triangle_material_ids):
        triangles_by_material[material_id].append(triangle.loops[:])
    wtr.write_num(len(mesh.loop_triangles))
    wtr.write_num(len(triangles_by_material))
    for material_id, triangles in enumerate(triangles_by_material):
        wtr.write_num(material_id, SINT16)
        wtr.write_num(len(triangles))
        for loops in triangles:
            for loop_index in loops:
                wtr.write_num(loop_index)
