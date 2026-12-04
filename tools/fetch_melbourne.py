"""Prepare a complete, non-overlapping source LOD of Melbourne's 2020 CBD survey.

City of Melbourne, CC BY 4.0. Downloads are offline inputs to the native cluster cooker.
Requires numpy and requests.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import requests

LAYER = ("https://tiles.arcgis.com/tiles/KGdHCCUjGBpOPPac/arcgis/rest/services/"
         "CBD_WGS84/SceneServer/layers/0")
SOURCE = "https://data.melbourne.vic.gov.au/explore/dataset/city-of-melbourne-3d-textured-mesh-photomesh-2020/"


def fetch(url):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(12, 45))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def frontier(depth):
    layer = json.loads(fetch(LAYER + "?f=json"))
    if layer["spatialReference"]["wkid"] != 4326 or layer["store"]["normalReferenceFrame"] != "east-north-up":
        raise ValueError("unsupported source coordinate system")
    nodes = {}
    def node(index):
        if index not in nodes:
            page = index // layer["nodePages"]["nodesPerPage"]
            nodes.update((v["index"], v) for v in json.loads(fetch(f"{LAYER}/nodepages/{page}?f=json"))["nodes"])
        return nodes[index]
    current = [node(0)]
    for _ in range(depth):
        current = [node(i) for n in current for i in (n.get("children") or [n["index"]])]
    if any("mesh" not in n for n in current):
        raise ValueError("selected LOD contains a non-renderable node")
    return current, node(0)["obb"]["center"]


def prepare(root, node, origin, scale):
    mesh = node["mesh"]
    id_ = node["index"]
    directory = root / str(id_)
    directory.mkdir(exist_ok=True)
    marker = directory / "tile.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    geometry = mesh["geometry"]
    data = fetch(f"{LAYER}/nodes/{geometry['resource']}/geometries/0")
    count, features = struct.unpack_from("<II", data)
    if count != geometry["vertexCount"] or count % 3 or len(data) != 8 + 36 * count + 16 * features:
        raise ValueError(f"unexpected uncompressed geometry layout for node {id_}")
    v = np.frombuffer(data, "<f4", 3 * count, 8).reshape(-1, 3)
    n = np.frombuffer(data, "<f4", 3 * count, 8 + 12 * count).reshape(-1, 3)
    uv = np.frombuffer(data, "<f4", 2 * count, 8 + 24 * count).reshape(-1, 2)
    colors = np.frombuffer(data, "u1", 4 * count, 8 + 32 * count)
    if not np.all(colors == 255):
        raise ValueError(f"survey tile {id_} needs vertex colors as well as albedo")
    # East, north, up -> east, up, south. Preserve seams when indexing the triangle soup.
    vertices = np.column_stack((v[:, 0] * scale[0], v[:, 2], -v[:, 1] * scale[1],
                                n[:, 0], n[:, 2], -n[:, 1], uv)).astype("<f4")
    if not np.isfinite(vertices).all():
        raise ValueError(f"nonfinite geometry for node {id_}")
    vertices, index = np.unique(vertices, axis=0, return_inverse=True)
    indices = index.astype("<u4").tobytes()
    blob = vertices.tobytes() + indices
    lo, hi = vertices[:, :3].min(axis=0).tolist(), vertices[:, :3].max(axis=0).tolist()
    attrs = [{"bufferView": 0, "byteOffset": offset, "componentType": 5126,
              "count": len(vertices), "type": ty} for offset, ty in [(0,"VEC3"),(12,"VEC3"),(24,"VEC2")]]
    attrs[0].update(min=lo, max=hi)
    attrs.append({"bufferView":1, "componentType":5125, "count":count, "type":"SCALAR"})
    gltf = {"asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3}]}],
            "accessors":attrs, "buffers":[{"uri":"mesh.bin","byteLength":len(blob)}],
            "bufferViews":[{"buffer":0,"byteLength":vertices.nbytes,"byteStride":32},
                           {"buffer":0,"byteOffset":vertices.nbytes,"byteLength":len(indices)}]}
    texture = fetch(f"{LAYER}/nodes/{mesh['material']['resource']}/textures/0")
    if not texture.startswith(b"\xff\xd8"):
        raise ValueError(f"invalid albedo JPEG for node {id_}")
    lon, lat, height = node["obb"]["center"]
    row = {"id":id_, "origin":[(lon-origin[0])*scale[0], height, -(lat-origin[1])*scale[1]],
           "bounds":[lo[0],lo[2],hi[0],hi[2]], "triangles":count//3,
           "geometry_sha256":hashlib.sha256(blob).hexdigest(), "texture_sha256":hashlib.sha256(texture).hexdigest()}
    (directory / "mesh.gltf").write_text(json.dumps(gltf), encoding="utf8")
    (directory / "mesh.bin").write_bytes(blob)
    (directory / "albedo.jpg").write_bytes(texture)
    marker.write_text(json.dumps(row), encoding="utf8")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, choices=(7, 8, 9, 10), default=10)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    nodes, origin = frontier(args.depth)
    lat = math.radians(origin[1])
    e2 = 6.6943799901413165e-3
    f = 1 - e2 * math.sin(lat)**2
    scale = np.radians([6378137 * math.cos(lat) / math.sqrt(f),
                        6378137 * (1-e2) / f**1.5]).tolist()
    print(f"Preparing {len(nodes)} textured nodes at source depth {args.depth}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as workers:
        rows = list(workers.map(lambda n: prepare(args.output, n, origin, scale), nodes))
    manifest = {"attribution":"City of Melbourne, 2020 CBD photomesh, CC BY 4.0",
                "source":SOURCE, "layer":LAYER, "depth":args.depth, "origin":origin, "tiles":rows}
    path = args.output / "survey.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    temporary.replace(path)
    print(f"{len(rows)} nodes, {sum(r['triangles'] for r in rows):,} source triangles")


if __name__ == "__main__":
    main()
