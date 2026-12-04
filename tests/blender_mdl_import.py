"""Run with Blender --background --factory-startup --python-exit-code 1 --python tests/blender_mdl_import.py."""

import importlib.util
import pathlib
import struct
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


def material_record(name, material_id, texture_id):
    return b"".join((
        name.encode("ascii") + b"\0",
        struct.pack("<12i", material_id, 1, 1, 1, *([0] * 8)),
        struct.pack("<12h", 255, 255, 255, *([0] * 9)),
        struct.pack("<2f7i", 0.0, 0.0, texture_id, *([-1] * 6)),
    ))


def write_fixture(path):
    # Position 0 is unused. The two triangles share corner 0 at C and use
    # different corners at A (corners 4 and 1), creating a UV seam there.
    path.write_bytes(b"".join((
        struct.pack("<f6I", 2.0, 1, 0, 0, 0, 2, 1),
        b"Textures\\SeamTest.png\0" + struct.pack("<i", 19),
        material_record("Seam texture", 14, 19),
        material_record("Solid side", 3, -1),
        struct.pack("<3f", 2.0, 3.0, 4.0),
        struct.pack("<i5Ii", 5, 3, 1, 2, 4, 1, 5),
        struct.pack("<15f", 20, 20, 20, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0),
        struct.pack("<h5Ii", 1, 1, 2, 3, 0, 4, 5),
        struct.pack("<10f", 0, 1, 1, 1, 0.25, 0.125, 1, 0, 0, 0),
        struct.pack("<hi2I", 0, 0, 2, 2),  # No normals or colors. Two triangles in two material groups.
        struct.pack("<h4I", 14, 1, 4, 2, 0),
        struct.pack("<h4I", 3, 1, 1, 0, 3),
    )))


def write_texture(path):
    path.parent.mkdir()
    image = bpy.data.images.new("Test texture", width=2, height=2)
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def run_test():
    addon = load_addon()
    addon.register()
    try:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            model_path = root / "seam.mdl"
            texture_path = root / "Textures" / "SeamTest.png"
            write_fixture(model_path)
            write_texture(texture_path)

            assert bpy.ops.import_mdl.mdl_data(filepath=str(model_path)) == {"FINISHED"}
            mesh = bpy.context.active_object.data
            uv_data = mesh.uv_layers.active.data
            actual = {}
            for polygon in mesh.polygons:
                material = mesh.materials[polygon.material_index]
                actual[material.name] = {
                    tuple(mesh.vertices[mesh.loops[loop].vertex_index].co): tuple(uv_data[loop].uv)
                    for loop in polygon.loop_indices
                }
            assert len(mesh.polygons) == 2
            assert actual == {
                "Seam texture": {(4, 6, 8): (0, 0), (6, 6, 8): (1, 0), (6, 8, 8): (1, 1)},
                "Solid side": {(4, 6, 8): (0.25, 0.125), (6, 8, 8): (1, 1), (4, 8, 8): (0, 1)},
            }, actual

            material = mesh.materials["Seam texture"]
            texture_node = next(node for node in material.node_tree.nodes if node.type == "TEX_IMAGE")
            assert pathlib.Path(bpy.path.abspath(texture_node.image.filepath)).resolve() == texture_path.resolve()
            assert tuple(texture_node.image.size) == (2, 2)
    finally:
        addon.unregister()


if __name__ == "__main__":
    run_test()
    print("FATE MDL import regression passed.")
