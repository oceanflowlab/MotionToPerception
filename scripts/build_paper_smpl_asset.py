"""Build a fixed plain SMPL rig (optionally with procedural clothing).

The resulting shirt/trousers are close-fitting offset mesh shells with a fixed
texture atlas. This is an explicit rendering assumption, not the manuscript's
unavailable original appearance asset. The source SMPL license still applies.
"""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from PIL import Image


def as_array(value):
    if hasattr(value, "toarray"):
        value = value.toarray()
    if hasattr(value, "r"):
        value = value.r
    return np.asarray(value)


def enable_legacy_smpl_pickle_compat():
    """Process-local compatibility for the chumpy classes in old SMPL pickles.

    No installed NumPy/chumpy files are changed. Existing aliases are preserved.
    Python 3.11 also removed getargspec, which old chumpy imports still call.
    """
    import inspect
    from collections import namedtuple
    aliases = {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str,
               "nan": float("nan"), "inf": float("inf")}
    for name, value in aliases.items():
        np.__dict__.setdefault(name, value)
    if "getargspec" not in inspect.__dict__:
        arg_spec = namedtuple("ArgSpec", "args varargs keywords defaults")
        def getargspec(function):
            spec = inspect.getfullargspec(function)
            return arg_spec(spec.args, spec.varargs, spec.varkw, spec.defaults)
        inspect.__dict__.setdefault("getargspec", getargspec)


def build(source, output, clothed=False):
    source, output = Path(source), Path(output)
    enable_legacy_smpl_pickle_compat()
    with source.open("rb") as handle:
        smpl = pickle.load(handle, encoding="latin1")
    vertices = as_array(smpl["v_template"]).astype(np.float32)
    faces = as_array(smpl["f"]).astype(np.int64)
    weights = as_array(smpl["weights"]).astype(np.float32)
    rest_joints = as_array(smpl["J_regressor"]) @ vertices
    parents = as_array(smpl["kintree_table"])[0].astype(np.int64)
    parents[0] = -1
    if weights.shape[1] != 24 or len(rest_joints) != 24:
        raise ValueError("Expected a standard 24-joint SMPL model")
    # HumanML3D uses SMPL joints 0..21; merge the last hand weights into wrists.
    weights[:,20] += weights[:,22]
    weights[:,21] += weights[:,23]
    weights = weights[:,:22]
    dominant = weights.argmax(1)
    pelvis_y, neck_y = rest_joints[0,1], rest_joints[12,1]
    shirt = np.isin(dominant,[0,3,6,9,12,13,14,16,17]) & (vertices[:,1] > pelvis_y-.08) & (vertices[:,1] < neck_y+.01)
    pants = np.isin(dominant,[0,1,2,4,5,7,8]) & (vertices[:,1] < pelvis_y+.05)
    normals = np.zeros_like(vertices)
    tri = vertices[faces]
    face_normals = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for corner in range(3):
        np.add.at(normals,faces[:,corner],face_normals)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
    vertex_sets, weight_sets, face_sets = [vertices],[weights],[faces]
    face_material = [np.zeros(len(faces),np.int64)]
    for mask,thickness,material in ([(shirt,.009,1),(pants,.007,2)] if clothed else []):
        cloth_faces = faces[mask[faces].all(1)]
        if len(cloth_faces) == 0:
            raise ValueError("Cannot identify procedural clothing regions in this template")
        offset = sum(len(v) for v in vertex_sets)
        vertex_sets.append(vertices+thickness*normals)
        weight_sets.append(weights.copy())
        face_sets.append(cloth_faces+offset)
        face_material.append(np.full(len(cloth_faces),material,np.int64))
    all_faces = np.concatenate(face_sets)
    material = np.concatenate(face_material)
    # A small fixed atlas: skin, woven navy shirt, woven charcoal trousers.
    texture = np.empty((96,96,3),np.uint8)
    palette = np.array([[199,150,121],[33,73,120],[65,69,75]])
    for m in range(3):
        for y in range(96):
            for x in range(32):
                variation = 4 if (x+y)%4 == 0 else 0
                texture[y,m*32+x] = np.clip(palette[m]+variation,0,255)
    # Per-face coordinates avoid requiring proprietary SMPL UV assets.
    face_uv_values=[]
    for f,m in zip(all_faces,material):
        original = vertices[f % len(vertices)]
        u = (m+(original[:,0]*.5+.5).clip(.03,.97))/3
        v = (original[:,1]*.5+.5).clip(.03,.97)
        face_uv_values.extend(np.stack((u,v),axis=1))
    uv=np.asarray(face_uv_values,np.float32)
    output.parent.mkdir(parents=True,exist_ok=True)
    texture_path=output.with_suffix(".png")
    Image.fromarray(texture).save(texture_path)
    np.savez_compressed(output,vertices=np.concatenate(vertex_sets),faces=all_faces,
        uv=uv,face_uv=np.arange(len(all_faces)*3).reshape(-1,3),weights=np.concatenate(weight_sets),
        joints=rest_joints[:22],parents=parents[:22],texture_file=texture_path.name,clothed=np.array(clothed))
    metadata={"source_smpl":str(source),"appearance":"procedural close-fitting shirt and trousers" if clothed else "plain SMPL mesh (user-approved reproduction deviation)",
        "shirt_shell_m":.009,"trousers_shell_m":.007,"motion_binding":"HumanML3D22 global bone IK/LBS",
        "limitations":"No cloth simulation or recovered axial twist. Original paper appearance is unspecified."}
    output.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps({"asset":str(output),"vertices":sum(map(len,vertex_sets)),"faces":len(all_faces)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smpl",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--clothed",action="store_true",help="Optional procedural close-fitting clothes; default plain SMPL")
    args=parser.parse_args()
    build(args.smpl,args.output,args.clothed)
