from .util import FLOAT, SINT16, SINT32


def _principled_shader(material):
    if material is None or material.node_tree is None:
        return None
    return next(
        (node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"),
        None,
    )


def _image_filename(node):
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node.image.filepath.replace("\\", "/").rsplit("/", 1)[-1]
    return ""


def _diffuse_texture(material):
    if material is None or material.node_tree is None:
        return None

    shader = _principled_shader(material)
    if shader is not None:
        for link in shader.inputs["Base Color"].links:
            if _image_filename(link.from_node):
                return link.from_node

    # Support materials set up with a standalone image node for FATE export.
    return next(
        (
            node
            for node in material.node_tree.nodes
            if _image_filename(node) and not any(socket.is_linked for socket in node.outputs)
        ),
        None,
    )


def prepare_material_textures(wtr):
    data = wtr.mdl_data
    data.textures = []
    data.diffuse_texture_ids = []
    texture_ids = {}
    for material in data.materials:
        texture = _diffuse_texture(material)
        if texture is None:
            data.diffuse_texture_ids.append(-1)
            continue

        filename = _image_filename(texture)
        if filename not in texture_ids:
            texture_ids[filename] = len(data.textures)
            data.textures.append(texture)
        data.diffuse_texture_ids.append(texture_ids[filename])


def _diffuse_color(material):
    if material is None:
        return 150, 150, 150
    shader = _principled_shader(material)
    color = material.diffuse_color if shader is None else shader.inputs["Base Color"].default_value
    return tuple(round(min(1.0, max(0.0, channel)) * 255) for channel in color[:3])


def write_material_section(wtr):
    data = wtr.mdl_data
    for texture_id, texture in enumerate(data.textures):
        wtr.write_str(_image_filename(texture))
        wtr.write_num(texture_id)

    for material_id, material in enumerate(data.materials):
        wtr.write_str(material.name if material is not None else "Default")
        wtr.write_num(material_id)
        wtr.write_num(int(material is not None and not material.use_backface_culling))
        wtr.write_num(1)  # Collidable
        wtr.write_num(1)  # Visible
        wtr.write_num(0)  # User data ID
        wtr.write_num(0)  # Color key enabled
        wtr.write_num(0)  # First layer shifting enabled
        wtr.write_num(0)  # First layer flipbook enabled
        wtr.write_num(0)  # Second layer shifting enabled
        wtr.write_num(0)  # Second layer flipbook enabled
        wtr.write_num(0)  # Render last
        wtr.write_num(0)  # Render first

        for channel in _diffuse_color(material):
            wtr.write_num(channel, SINT16)
        for channel in (150, 150, 150):  # Ambient RGB
            wtr.write_num(channel, SINT16)
        for channel in (229, 229, 229):  # Specular RGB
            wtr.write_num(channel, SINT16)
        for channel in (0, 0, 0):  # Emissive RGB
            wtr.write_num(channel, SINT16)

        wtr.write_num(0.1, FLOAT)  # Shininess
        wtr.write_num(0.0, FLOAT)  # Shininess strength
        wtr.write_num(data.diffuse_texture_ids[material_id], SINT32)
        for _ in range(6):  # Opacity, reflection, illumination, bump, sphere, and multiply maps
            wtr.write_num(-1, SINT32)
