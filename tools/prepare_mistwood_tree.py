"""Bake a compact CC0 Tree Small 02 GLB from the official 2K glTF with Blender and Pillow."""
import argparse
import copy
import io
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def reduce_meshes(source, scratch):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    obj, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH":
            continue
        material = obj.data.materials[0].name
        mod = obj.modifiers.new("Preserve foliage outline", "DECIMATE")
        target = 90000 if "leaves" in material else 14000
        mod.ratio = min(1, target / len(obj.data.polygons))
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.loop_triangles.foreach_get("loops", faces.ravel())
            loops = np.empty(len(mesh.loops), np.int32)
            mesh.loops.foreach_get("vertex_index", loops)
            positions = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", positions.ravel())
            normals = np.empty((len(mesh.loops), 3), np.float32)
            mesh.corner_normals.foreach_get("vector", normals.ravel())
            uvs = np.empty((len(mesh.loops), 2), np.float32)
            uv_index = 1 if "branches" in material else 0
            mesh.uv_layers[uv_index].data.foreach_get("uv", uvs.ravel())
            # Convert Blender Z-up and bottom-left UVs back to glTF coordinates.
            def basis(x):
                return np.stack((x[:, 0], x[:, 2], -x[:, 1]), axis=1)

            uvs[:, 1] = 1 - uvs[:, 1]
            attrs = np.column_stack((basis(positions[loops]), basis(normals), uvs))
            attrs, indices = np.unique(attrs[faces.ravel()], axis=0, return_inverse=True)
            np.savez(scratch / (material + ".npz"), vertices=attrs, indices=indices.astype("<u4"))
        finally:
            evaluated.to_mesh_clear()


def pack(source, scratch, output):
    from PIL import Image
    original = json.loads(source.read_text())
    doc = dict(asset={"version": "2.0", "generator": "render_lab Mistwood scan derivative"},
               buffers=[], bufferViews=[], accessors=[], meshes=[], materials=[], images=[],
               textures=[], scenes=[{"nodes": [0]}], scene=0, nodes=[{"mesh": 0}])
    data = bytearray()

    def view(block):
        data.extend(bytes((-len(data)) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(block)))
        data.extend(block)
        return len(doc["bufferViews"]) - 1

    def accessor(array, kind, component):
        a = dict(bufferView=view(array.tobytes()), componentType=component,
                 count=len(array), type=kind)
        if kind == "VEC3":
            a.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        doc["accessors"].append(a)
        return len(doc["accessors"]) - 1

    for image in original["images"]:
        with Image.open(source.parent / image["uri"]) as im:
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            jpeg = io.BytesIO()
            im.convert("RGB").save(jpeg, format="JPEG", quality=88)
        doc["images"].append(dict(bufferView=view(jpeg.getvalue()), mimeType="image/jpeg"))
    doc["textures"] = [{"source": t["source"]} for t in original["textures"]]
    prims = []
    for i, m in enumerate(original["materials"]):
        g = np.load(scratch / (m["name"] + ".npz"))
        v = g["vertices"]
        mat = copy.deepcopy(m)
        pbr = mat["pbrMetallicRoughness"]
        for t in [pbr["baseColorTexture"], pbr["metallicRoughnessTexture"], mat["normalTexture"]]:
            t.pop("texCoord", None)
            t.pop("extensions", None)
        tr = m["pbrMetallicRoughness"]["baseColorTexture"].get("extensions", {}).get("KHR_texture_transform", {})
        v[:, 6:8] = v[:, 6:8] * tr.get("scale", [1, 1]) + tr.get("offset", [0, 0])
        # The official leaf glTF binds an RGB JPEG with effective alpha 1.
        mat["alphaMode"] = "OPAQUE"
        doc["materials"].append(mat)
        prims.append(dict(attributes=dict(POSITION=accessor(v[:, :3], "VEC3", 5126),
                                          NORMAL=accessor(v[:, 3:6], "VEC3", 5126),
                                          TEXCOORD_0=accessor(v[:, 6:8], "VEC2", 5126)),
                          indices=accessor(g["indices"].ravel(), "SCALAR", 5125), material=i))
        print(m["name"], len(g["indices"]) // 3, "triangles")
    doc["meshes"].append(dict(name="Tree Small 02", primitives=prims))
    data.extend(bytes((-len(data)) % 4))
    doc["buffers"] = [{"byteLength": len(data)}]
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 4)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(struct.pack("<4sII", b"glTF", 2, 28+len(header)+len(data))
                       + struct.pack("<I4s", len(header), b"JSON") + header
                       + struct.pack("<I4s", len(data), b"BIN\x00") + data)


if __name__ == "__main__":
    if "--" in sys.argv:
        src, tmp = sys.argv[sys.argv.index("--") + 1:]
        reduce_meshes(Path(src), Path(tmp))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("source", type=Path)
        parser.add_argument("--blender", default="blender")
        parser.add_argument("--output", type=Path, default=Path("assets/environments/mistwood/tree-small-02.glb"))
        args = parser.parse_args()
        with tempfile.TemporaryDirectory() as scratch:
            subprocess.run([args.blender, "-b", "--factory-startup", "--disable-autoexec",
                            "--python-exit-code", "1", "--python", str(Path(__file__).resolve()),
                            "--", str(args.source.resolve()), scratch], check=True)
            pack(args.source, Path(scratch), args.output)
