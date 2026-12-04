from .util import BYTE, FLOAT, SINT16, SINT32, UINT16, UINT32, decompress_normal


def read_basic_info(rdr):
    rdr.mdl_data.model_scale = rdr.read_num(FLOAT)
    rdr.mdl_data.object_count = rdr.read_num(UINT32)
    rdr.mdl_data.lights_count = rdr.read_num(UINT32)
    rdr.mdl_data.points_count = rdr.read_num(UINT32)
    rdr.mdl_data.paths_count = rdr.read_num(UINT32)
    rdr.mdl_data.material_count = rdr.read_num(UINT32)
    rdr.mdl_data.texture_count = rdr.read_num(UINT32)


def _read_count(rdr, name):
    count = rdr.read_num(SINT32)
    if count < 0:
        raise ValueError(f"MDL {name} count cannot be negative ({count}).")
    return count


def _offset_references(references, count, offset, name):
    for reference in references:
        if reference >= count:
            raise ValueError(f"MDL {name} reference {reference} is outside its object table ({count} entries).")
        yield offset + reference


def _read_uvs(rdr, reference_count):
    model = rdr.mdl_data
    uv_offset = len(model.uvs)
    if rdr.read_num(SINT16):
        references = [rdr.read_num(UINT32) for _ in range(reference_count)]
        uv_count = _read_count(rdr, "UV")
        model.uv_references.extend(_offset_references(references, uv_count, uv_offset, "UV"))
        for _ in range(uv_count):
            model.uvs.append((rdr.read_num(FLOAT), rdr.read_num(FLOAT)))
    else:
        model.uv_references.extend(uv_offset for _ in range(reference_count))
        model.uvs.append((0.0, 0.0))


def _read_normals(rdr, reference_count):
    model = rdr.mdl_data
    normal_offset = len(model.normals)
    if rdr.read_num(SINT16) > 0:
        references = [rdr.read_num(UINT32) for _ in range(reference_count)]
        normal_count = rdr.read_num(UINT32)
        model.normal_references.extend(_offset_references(references, normal_count, normal_offset, "normal"))
        for _ in range(normal_count):
            polar_byte = rdr.read_num(BYTE)
            azimuth_byte = rdr.read_num(BYTE)
            x, y, z = decompress_normal(polar_byte, azimuth_byte)
            model.normals.append((x, z, y))
    else:
        model.normal_references.extend(normal_offset for _ in range(reference_count))
        # Zero leaves Blender's normal in place when setting custom split normals.
        model.normals.append((0.0, 0.0, 0.0))


def read_mesh_section(rdr):
    model = rdr.mdl_data
    for _ in range(model.object_count):
        vertex_offset = len(model.vertices)
        reference_offset = len(model.vertex_references)
        pivot = tuple(rdr.read_num(FLOAT) for _ in range(3))

        reference_count = _read_count(rdr, "vertex reference")
        references = [rdr.read_num(UINT32) for _ in range(reference_count)]
        vertex_count = _read_count(rdr, "vertex")
        model.vertex_references.extend(_offset_references(references, vertex_count, vertex_offset, "vertex"))
        model.total_vertex_count += reference_count
        for _ in range(vertex_count):
            model.vertices.append(tuple((axis + rdr.read_num(FLOAT)) * model.model_scale for axis in pivot))

        _read_uvs(rdr, reference_count)
        _read_normals(rdr, reference_count)

        color_count = _read_count(rdr, "vertex color")
        for index in range(color_count):
            color = tuple(rdr.read_num(UINT16) for _ in range(3))
            if index < reference_count:
                model.vertex_colors.append(color)
        model.vertex_colors.extend((1, 1, 1) for _ in range(reference_count - color_count))

        rdr.read_num(UINT32)  # Total triangle count across all material groups.
        submesh_count = rdr.read_num(UINT32)
        for _ in range(submesh_count):
            material_id = rdr.read_num(SINT16)
            triangle_count = rdr.read_num(UINT32)
            for _ in range(triangle_count):
                indices = [rdr.read_num(UINT32) for _ in range(3)]
                corners = tuple(_offset_references(indices, reference_count, reference_offset, "triangle corner"))
                model.triangle_references.append(corners)
                model.triangles.append(tuple(model.vertex_references[corner] for corner in corners))
                model.triangle_material_ids.append(material_id)
            model.total_face_count += triangle_count
