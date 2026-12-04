"""Run with Blender --background --factory-startup --python-exit-code 1 --python tests/blender_mdl_export.py."""

import importlib.util
import pathlib
import sys
import tempfile

import bpy


def load_addon():
    repository = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "fate_test_addon",
        repository / "__init__.py",
        submodule_search_locations=[str(repository)],
    )
    addon = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = addon
    spec.loader.exec_module(addon)
    return addon


def make_mesh(name, coords, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return mesh


def make_material(name, rgb, filename):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1.0)
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.new(name, 1, 1)
    texture.image.filepath = filename
    material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    return material


def export_and_read(addon, path):
    assert bpy.ops.export_mdl.mdl_data(filepath=str(path)) == {"FINISHED"}
    reader = addon.util.Reader(path.read_bytes())
    reader.show_logs = False
    addon.read_mesh.read_basic_info(reader)
    addon.read_material.read_material_section(reader)
    addon.read_mesh.read_mesh_section(reader)
    assert reader.file_position == path.stat().st_size
    return reader.mdl_data


def test_textured_mesh(addon, path):
    mesh = make_mesh(
        "Textured mesh",
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (2, 1, 0)],
        [(0, 1, 2, 3), (1, 4, 2)],
    )
    red = make_material("Red", (1, 0, 0), r"C:\Textures\Red.DDS")
    red.use_backface_culling = True
    blue = make_material("Blue", (0, 0, 1), "//Blue.DDS")
    mesh.materials.append(red)
    mesh.materials.append(blue)
    mesh.polygons[1].material_index = 1
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for index, uv in enumerate(uv_layer.data):
        uv.uv = (index / 8, 1 - index / 8)

    data = export_and_read(addon, path)
    assert data.total_face_count == 3  # The quad becomes two triangles.
    assert data.triangle_material_ids == [0, 0, 1]
    assert [name.rstrip("\0") for name in data.texture_names.values()] == ["Red.DDS", "Blue.DDS"]
    assert data.material_defs[0]["diffuse_map_id"] == 0
    assert data.material_defs[1]["diffuse_map_id"] == 1
    assert data.material_defs[0]["double_sided"] == 0
    assert data.material_defs[1]["double_sided"] == 1
    assert data.material_defs[0]["diffuse_color"] == (1, 0, 0)
    assert data.material_defs[1]["diffuse_color"] == (0, 0, 1)
    assert data.uvs[data.uv_references[1]] == (0.125, 0.875)
    assert data.uvs[data.uv_references[4]] == (0.5, 0.5)
    assert data.vertex_references[1] == data.vertex_references[4]
    assert data.normal_references[1] != data.normal_references[4]
    assert data.normals[data.normal_references[1]][1] < -0.99, data.normals
    assert data.normals[data.normal_references[4]][0] > 0.69, data.normals
    assert data.normals[data.normal_references[4]][1] < -0.69, data.normals


def test_untextured_mesh(addon, path):
    make_mesh("Untextured mesh", [(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(0, 1, 2)])
    data = export_and_read(addon, path)
    assert data.total_face_count == 1
    assert data.texture_count == 0
    assert data.triangle_material_ids == [0]
    assert data.material_defs[0]["diffuse_map_id"] == -1
    assert data.uvs == [(0, 0)]
    assert data.normals == [(0, 0, 1)]


def run_test():
    addon = load_addon()
    addon.register()
    try:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            test_textured_mesh(addon, root / "textured.mdl")
            test_untextured_mesh(addon, root / "untextured.mdl")
    finally:
        addon.unregister()


if __name__ == "__main__":
    run_test()
    print("FATE MDL export regression passed.")
