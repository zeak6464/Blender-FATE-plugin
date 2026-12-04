# Blender FATE add-on

Import and export models and animations from WildTangent's FATE games in Blender.

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/H2H25J8LM)

## Installation

1. Download this repository using **Code → Download ZIP**.
2. In Blender, open **Edit → Preferences → Add-ons**. Choose **Install from Disk…** from the menu in the top right. In older Blender versions, use **Install…**.
3. Select the ZIP and enable **FATE Model and Animation Tools**.

If you already have an older FATE add-on enabled, disable it before enabling this build.

The model workflows were tested in Blender 5.1.2. The add-on declares Blender 2.90 as its minimum version.

## File formats

| Format | Workflow |
| --- | --- |
| `.mdl` | Import and export static meshes with UVs, split normals, and diffuse materials. Export uses the active mesh in Object Mode and writes its object-local coordinates. Apply any modifiers you want to include before exporting. |
| `.sms` | Experimental skeletal mesh import and export. Export requires a triangulated mesh in Object Mode, an active UV map, and an armature. Assign weights to the mesh vertices. |
| `.sma` | Import and export animation clips. Select the target armature or a mesh bound to it. |
| `animation.dat` | Import the manifest and its referenced `.sma` clips onto the selected armature. |

The tools are under **File → Import** and **File → Export**. For model imports, keep the textures at the paths referenced by the model file. Relative paths are resolved from the model directory and its parent.

## Regression tests

Run these commands from the repository directory with Blender on your PATH.

```sh
blender --background --factory-startup --python-exit-code 1 --python tests/blender_mdl_import.py
blender --background --factory-startup --python-exit-code 1 --python tests/blender_mdl_export.py
```
