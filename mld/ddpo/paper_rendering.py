"""Fixed SMPL surface rendering and video-domain landmarks.

Plain SMPL meshes and optional fixed clothed rigs share one asset schema.
Skeleton and point-cloud rendering are not supported.
"""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch


@lru_cache(maxsize=4)
def load_human_asset(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"SMPL rig asset missing: {path}. Build it with "
            "scripts/build_paper_smpl_asset.py --smpl <SMPL_NEUTRAL.pkl> --output <rig.npz>."
        )
    with np.load(path, allow_pickle=False) as data:
        required = {"vertices", "faces", "uv", "face_uv", "weights", "joints", "parents", "texture_file", "clothed"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Clothed rig missing fields: {sorted(missing)}")
        asset = {key: data[key].copy() for key in required}
    asset["is_clothed"] = bool(asset.pop("clothed").item())
    vertices, faces = asset["vertices"], asset["faces"].astype(np.int64)
    joints, parents, weights = asset["joints"], asset["parents"].astype(np.int64), asset["weights"]
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Expected vertices [V,3] and triangle faces [N,3]")
    if joints.shape != (22, 3) or parents.shape != (22,) or weights.shape != (len(vertices), 22):
        raise ValueError("Rig must use the HumanML3D 22-joint ordering and weights [V,22]")
    if parents[0] != -1 or any(not 0 <= parents[j] < j for j in range(1, 22)):
        raise ValueError("Rig parents must form an ordered tree with root parent -1")
    if faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Rig contains invalid vertices or face indices")
    if (weights < 0).any() or not np.allclose(weights.sum(1), 1, atol=1e-4):
        raise ValueError("Skin weights must be nonnegative and sum to one")
    uv, face_uv = asset["uv"], asset["face_uv"].astype(np.int64)
    if uv.ndim != 2 or uv.shape[1] != 2 or face_uv.shape != faces.shape:
        raise ValueError("Expected uv [U,2] and face_uv [N,3]")
    if face_uv.min() < 0 or face_uv.max() >= len(uv):
        raise ValueError("Invalid UV face indices")
    texture_path = path.parent / str(asset.pop("texture_file").item())
    if not texture_path.is_file():
        raise FileNotFoundError(f"Clothed rig texture missing: {texture_path}")
    asset.update(faces=faces, parents=parents, face_uv=face_uv,
                 texture=np.asarray(Image.open(texture_path).convert("RGB")),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return asset


def _rotation_between(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_norm, target_norm = np.linalg.norm(source), np.linalg.norm(target)
    if source_norm < 1e-12 or target_norm < 1e-12:
        raise ValueError("Cannot infer a rotation from a zero-length bone")
    source, target = source / source_norm, target / target_norm
    cross = np.cross(source, target)
    cosine = np.clip(np.dot(source, target), -1, 1)
    if cosine < -1 + 1e-7:
        axis = np.eye(3)[np.argmin(np.abs(source))]
        axis = np.cross(source, axis)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
    return np.eye(3) + skew + skew @ skew / max(1 + cosine, 1e-12)


def _infer_global_joint_rotations(rest, parents, target):
    """Infer hierarchy-consistent world rotations from joint positions.

    A single outgoing bone cannot reveal axial twist. Its minimum swing is
    therefore applied relative to the inherited parent orientation. Solving in
    the parent frame also makes the 180-degree fallback axis parent-relative.
    Branching joints use all outgoing rest/target vectors in a world Kabsch fit.
    """
    rest = np.asarray(rest, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rotations = []
    for j in range(len(rest)):
        children = np.flatnonzero(parents == j)
        parent_rotation = rotations[parents[j]] if parents[j] >= 0 else np.eye(3)
        if len(children) == 0:
            rotation = parent_rotation
        elif len(children) == 1:
            rest_direction = rest[children[0]] - rest[j]
            target_direction = target[children[0]] - target[j]
            local_swing = _rotation_between(rest_direction, parent_rotation.T @ target_direction)
            # Equivalent to swing(parent_rotation @ rest_direction,
            # target_direction) @ parent_rotation for non-antiparallel bones.
            # Unlike an independent world swing, this retains parent twist.
            rotation = parent_rotation @ local_swing
        else:
            source, dest = rest[children] - rest[j], target[children] - target[j]
            u, _, vt = np.linalg.svd(source.T @ dest)
            correction = np.eye(3)
            correction[-1, -1] = np.linalg.det(vt.T @ u.T)
            rotation = vt.T @ correction @ u.T
        rotations.append(rotation)
    return np.stack(rotations)


def _retarget_rig_transforms(asset, posed_joints):
    """Return fixed-bone FK anchors and hierarchy-consistent global rotations.

    Input joint positions determine orientation and the root trajectory, not
    body shape. Branch directions may require a Kabsch compromise. Independent
    axial twist is unobservable and inherits the parent orientation.
    """
    rest = np.asarray(asset["joints"], dtype=np.float64)
    parents = np.asarray(asset["parents"], dtype=np.int64)
    target = np.asarray(posed_joints, dtype=np.float64)
    if rest.shape != (22, 3) or not np.isfinite(rest).all():
        raise ValueError("Expected finite HumanML3D rest joints [22,3]")
    if target.shape != (22, 3) or not np.isfinite(target).all():
        raise ValueError("Expected finite HumanML3D joint positions [22,3]")
    if parents.shape != (22,) or parents[0] != -1 or any(not 0 <= parents[j] < j for j in range(1,22)):
        raise ValueError("Rig parents must form an ordered 22-joint tree with root parent -1")
    if (np.linalg.norm(rest[1:]-rest[parents[1:]],axis=1)<1e-12).any() or (
            np.linalg.norm(target[1:]-target[parents[1:]],axis=1)<1e-12).any():
        raise ValueError("Cannot infer a rotation from a zero-length bone")
    rotations = _infer_global_joint_rotations(rest, parents, target)
    anchors = np.empty_like(rest)
    anchors[0] = target[0]
    for j in range(1,len(rest)):
        parent = parents[j]
        anchors[j] = anchors[parent] + rotations[parent] @ (rest[j]-rest[parent])
    return anchors, rotations


def skin_human_rig(asset, posed_joints):
    """Retarget directions with inherited-swing IK, fixed-bone FK, then LBS.

    The template bone lengths and generated root trajectory are retained.
    Generated joint positions need not coincide with the fixed FK anchors.
    Independent axial twist inherits the parent frame; this is an IK
    approximation with no SMPL parameter fit or pose-corrective blend shapes.
    """
    anchors, rotations = _retarget_rig_transforms(asset, posed_joints)
    rest = np.asarray(asset["joints"], dtype=np.float64)
    posed = np.zeros_like(asset["vertices"], dtype=np.float64)
    for j, rotation in enumerate(rotations):
        transformed = (asset["vertices"] - rest[j]) @ rotation.T + anchors[j]
        posed += asset["weights"][:, j:j+1] * transformed
    return posed


def rasterize_textured_mesh(vertices, asset, image_size=256, pixels_per_meter=85.,
                             ground_y=0.9, camera_yaw_degrees=25., background=(238, 239, 241),
                             floor_color=(207, 207, 207), camera_x=0., backend="auto"):
    """Opaque textured triangle rasterization with a real per-pixel z buffer.

    Orthographic camera, world scale, ground location and lighting are constants.
    No per-frame camera tracking or recentering is performed.
    """
    theta = np.deg2rad(camera_yaw_degrees)
    rotation = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
    world = vertices @ rotation.T
    xy = np.stack((image_size / 2 + pixels_per_meter * (world[:, 0]-camera_x),
                   image_size * ground_y - pixels_per_meter * world[:, 1]), axis=1)
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError("Rasterizer backend must be auto, numpy or numba")
    if backend != "numpy":
        from .paper_rasterizer import rasterize_triangles
        if rasterize_triangles is not None:
            return rasterize_triangles(xy,world,asset["faces"],asset["face_uv"],
                asset["uv"],asset["texture"],int(image_size),float(ground_y),
                np.asarray(background,dtype=np.uint8),np.asarray(floor_color,dtype=np.uint8))
        if backend == "numba":
            raise ImportError("Numba is required for backend='numba'")
    image = np.empty((image_size, image_size, 3), np.uint8)
    image[:] = background
    image[int(np.clip(image_size * ground_y, 0, image_size)): ] = floor_color
    zbuffer = np.full((image_size, image_size), np.inf)
    texture = asset["texture"]
    uv = asset["uv"]
    light = np.array([0.3, 0.5, -1.])
    light /= np.linalg.norm(light)
    for face, fuv in zip(asset["faces"], asset["face_uv"]):
        points = xy[face]
        xmin, ymin = np.maximum(np.floor(points.min(0)).astype(int), 0)
        xmax, ymax = np.minimum(np.ceil(points.max(0)).astype(int), image_size - 1)
        if xmax < xmin or ymax < ymin:
            continue
        a, b, c = points
        denominator = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(denominator) < 1e-10:
            continue
        xx, yy = np.meshgrid(np.arange(xmin, xmax+1)+.5, np.arange(ymin, ymax+1)+.5)
        w0 = ((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/denominator
        w1 = ((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/denominator
        w2 = 1-w0-w1
        depth = w0*world[face[0],2]+w1*world[face[1],2]+w2*world[face[2],2]
        zslice = zbuffer[ymin:ymax+1, xmin:xmax+1]
        inside = (w0 >= 0)&(w1 >= 0)&(w2 >= 0)&(depth < zslice)
        if not inside.any():
            continue
        coords = w0[...,None]*uv[fuv[0]]+w1[...,None]*uv[fuv[1]]+w2[...,None]*uv[fuv[2]]
        tx = np.clip(np.round(coords[...,0]*(texture.shape[1]-1)).astype(int), 0, texture.shape[1]-1)
        ty = np.clip(np.round((1-coords[...,1])*(texture.shape[0]-1)).astype(int), 0, texture.shape[0]-1)
        normal = np.cross(world[face[1]]-world[face[0]], world[face[2]]-world[face[0]])
        normal /= max(np.linalg.norm(normal), 1e-12)
        shade = .65+.35*abs(float(normal@light))
        colors = np.clip(texture[ty,tx]*shade, 0, 255).astype(np.uint8)
        image[ymin:ymax+1, xmin:xmax+1][inside] = colors[inside]
        zslice[inside] = depth[inside]
    return image


def render_smpl_mesh_video(model, batch, sample, asset_path, image_size=256,
                              pixels_per_meter=85., ground_y=.9, camera_yaw_degrees=25.,
                              center_initial_root=True, camera_mode="sequence_fit", padding=.08,
                              backend="auto", render_workers=1, **kwargs):
    """Render every valid frame of a fixed SMPL human surface.

    Camera parameters and appearance are fixed. Optionally one initial x/z root
    translation is removed for the whole sequence, preserving subsequent travel.
    """
    if kwargs:
        raise TypeError(f"Unknown paper renderer parameters: {sorted(kwargs)}")
    if not isinstance(render_workers,int) or isinstance(render_workers,bool) or render_workers < 1:
        raise ValueError("render_workers must be a positive integer")
    from .renderers import _get_render_joints, _lengths_to_list
    asset = load_human_asset(str(asset_path))
    joints = _get_render_joints(model, batch, sample, prefer_eval_joints=False).detach().cpu().numpy()
    if joints.shape[2] != 22:
        raise ValueError("Clothed renderer currently requires HumanML3D's 22 joints")
    lengths = _lengths_to_list(sample.get("lengths", batch.get("length")), len(joints), joints.shape[1])
    videos = []
    cameras = []
    bone_reports = []
    if camera_mode not in ("sequence_fit","world_fixed"):
        raise ValueError("camera_mode must be sequence_fit or world_fixed")
    for motion, length in zip(joints, lengths):
        if not 1 <= length <= len(motion):
            raise ValueError("Invalid rendered sequence length")
        motion = motion[:length].copy()
        if center_initial_root:
            translation = motion[0,0].copy()
            translation[1] = 0
            motion -= translation
        parents=asset["parents"][1:]
        reference_lengths=np.linalg.norm(asset["joints"][1:]-asset["joints"][parents],axis=-1)
        motion_lengths=np.linalg.norm(motion[:,1:]-motion[:,parents],axis=-1)
        if not np.isfinite(motion_lengths).all() or (motion_lengths<1e-6).any():
            raise ValueError("Cannot render degenerate or non-finite bones")
        ratios=motion_lengths/np.maximum(reference_lengths,1e-8)
        bone_reports.append({"minimum_length_ratio":float(ratios.min()),
            "maximum_length_ratio":float(ratios.max()),
            "rms_relative_length_error":float(np.sqrt(np.square(ratios-1).mean()))})
        meshes=np.stack([skin_human_rig(asset,frame) for frame in motion])
        theta=np.deg2rad(camera_yaw_degrees)
        projected_x=meshes[...,0]*np.cos(theta)+meshes[...,2]*np.sin(theta)
        camera_x=0.
        scale=float(pixels_per_meter)
        floor_y=float(ground_y)
        if camera_mode == "sequence_fit":
            xmin,xmax=float(projected_x.min()),float(projected_x.max())
            ymin,ymax=float(meshes[...,1].min()),float(meshes[...,1].max())
            scale=min(scale,image_size*(1-2*padding)/max(xmax-xmin,1e-8),
                      image_size*(1-2*padding)/max(ymax-ymin,1e-8))
            camera_x=(xmin+xmax)/2
            # One sequence-level vertical transform, shared by all frames.
            floor_y=padding+scale*ymax/image_size
        screen_x=image_size/2+scale*(projected_x-camera_x)
        screen_y=image_size*floor_y-scale*meshes[...,1]
        outside=((screen_x<0)|(screen_x>=image_size)|(screen_y<0)|(screen_y>=image_size)).mean()
        cameras.append({"mode":camera_mode,"pixels_per_meter":float(scale),"ground_y":float(floor_y),
            "camera_x":float(camera_x),"yaw_degrees":float(camera_yaw_degrees),
            "outside_vertex_fraction":float(outside)})
        def _render_frame(mesh):
            # Shared asset/camera are read-only; each frame owns its image and
            # z-buffer. Numba releases the GIL without changing math/fastmath.
            return rasterize_textured_mesh(mesh, asset,
                   image_size=image_size, pixels_per_meter=scale,
                   ground_y=floor_y, camera_yaw_degrees=camera_yaw_degrees,
                   camera_x=camera_x,backend=backend)
        if render_workers == 1 or len(meshes) == 1:
            frames = [_render_frame(mesh) for mesh in meshes]
        else:
            from concurrent.futures import ThreadPoolExecutor
            # Compile/warm the optional JIT on this thread first. map retains
            # frame order regardless of individual frame completion order.
            frames = [_render_frame(meshes[0])]
            with ThreadPoolExecutor(max_workers=render_workers,thread_name_prefix="smpl_frame") as executor:
                frames.extend(executor.map(_render_frame,meshes[1:]))
        frames.extend([frames[-1]] * (joints.shape[1]-length))
        videos.append(np.stack(frames))
    sample["paper_render_metadata"] = {"asset_sha256":asset["sha256"], "ground_y":float(ground_y),
         "source":"textured_clothed_rig" if asset["is_clothed"] else "plain_smpl",
         "appearance_deviation":not asset["is_clothed"], "full_rate":True, "fixed_camera":True,
         "cameras":cameras,"bone_length_reports":bone_reports,"rasterizer_backend":backend,
         "bone_length_reports_kind":"input joint lengths relative to template; output FK bones are fixed",
         "retargeting":"hierarchical_swing_fixed_bone_fk", "root_translation_preserved":True,
         "render_workers":render_workers}
    rgb = np.stack(videos)
    # The floor is actually rasterized into RGB; body occlusion removes pixels
    # from this mask. Auxiliary rewards use distance to the observed floor.
    sample["paper_ground_mask"] = torch.from_numpy((rgb == np.array([207,207,207])).all(-1))
    return torch.from_numpy(rgb).permute(0,4,1,2,3).float().div_(255.)


class MediaPipeVideoLandmarks:
    """Frozen RGB-to-landmarks P, independently restarted for every sequence."""
    foot_indices = (27, 28, 29, 30, 31, 32)

    def __init__(self, model_complexity=1, min_detection_confidence=.5,
                 min_tracking_confidence=.5, min_visibility=.5):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError("Paper auxiliary rewards need MediaPipe Pose (mediapipe<0.10.21) or a fixed RGB landmark detector") from exc
        if not hasattr(mp, "solutions"):
            raise ImportError("Use mediapipe<0.10.21 with the solutions.pose API")
        self.pose_class = mp.solutions.pose.Pose
        self.kwargs = dict(static_image_mode=False, model_complexity=model_complexity,
            smooth_landmarks=False, enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence)
        self.min_visibility = float(min_visibility)

    def __call__(self, video):
        array = video.detach().float().cpu().permute(1,2,3,0).numpy()
        if array.shape[-1] != 3:
            raise ValueError("Landmark detector must consume RGB [3,T,H,W]")
        points = np.zeros((len(array),33,2), np.float32)
        confidence = np.zeros((len(array),33), np.float32)
        with self.pose_class(**self.kwargs) as pose:
            for i, frame in enumerate(array):
                result = pose.process(np.clip(frame*255,0,255).astype(np.uint8))
                if result.pose_landmarks:
                    for j, landmark in enumerate(result.pose_landmarks.landmark):
                        points[i,j] = (landmark.x, landmark.y)
                        confidence[i,j] = landmark.visibility if landmark.visibility >= self.min_visibility else 0
        return torch.from_numpy(points), torch.from_numpy(confidence)


class ExternalVideoLandmarks:
    """Persistent isolated MediaPipe worker; MLD's dependency stack stays intact."""
    foot_indices = MediaPipeVideoLandmarks.foot_indices

    def __init__(self, python, worker_script=None, model_complexity=1,
                 min_detection_confidence=.5, min_tracking_confidence=.5, min_visibility=.5):
        import atexit
        self.python = str(python)
        self.worker_script = str(worker_script or Path(__file__).resolve().parents[2] / "scripts/video_landmark_worker.py")
        self.options = {"model-complexity":model_complexity,
            "min-detection-confidence":min_detection_confidence,
            "min-tracking-confidence":min_tracking_confidence,"min-visibility":min_visibility}
        self.process = None
        self.tmpdir = None
        atexit.register(self.close)

    def _response(self):
        import json
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"RGB landmark worker exited (code={self.process.poll()})")
        response = json.loads(line)
        if response.get("status") == "error":
            raise RuntimeError(response["error"])
        return response

    def _start(self):
        import os
        import subprocess
        import tempfile
        if self.process is not None and self.process.poll() is None:
            return
        if not Path(self.python).is_file():
            raise FileNotFoundError(f"Landmark worker Python not found: {self.python}")
        self.tmpdir = tempfile.TemporaryDirectory(prefix="mld_rgb_landmarks_")
        command = [self.python,"-u",self.worker_script]
        for key,value in self.options.items():
            command.extend(["--"+key,str(value)])
        env = os.environ.copy()
        env.pop("PYTHONPATH",None)
        # Preserve the caller's PYTHONNOUSERSITE setting in the isolated runtime.
        self.process = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=None,text=True,bufsize=1,env=env)
        if self._response().get("status") != "ready":
            raise RuntimeError("Landmark worker did not initialize")

    def __call__(self, video):
        import json
        self._start()
        input_path = Path(self.tmpdir.name)/"rgb.npy"
        output_path = Path(self.tmpdir.name)/"landmarks.npz"
        np.save(input_path,video.detach().float().cpu().numpy(),allow_pickle=False)
        try:
            self.process.stdin.write(json.dumps({"command":"detect","input_path":str(input_path),
                                     "output_path":str(output_path)})+"\n")
            self.process.stdin.flush()
            if self._response().get("status") != "ok":
                raise RuntimeError("Landmark detection failed")
            with np.load(output_path,allow_pickle=False) as result:
                return torch.from_numpy(result["points"].copy()),torch.from_numpy(result["confidence"].copy())
        finally:
            for path in (input_path,output_path):
                if path.exists():
                    path.unlink()

    def close(self):
        import json
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.write(json.dumps({"command":"close"})+"\n")
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except Exception:
                self.process.terminate()
        self.process = None
        if self.tmpdir is not None:
            self.tmpdir.cleanup()
            self.tmpdir = None


load_clothed_asset = load_human_asset
skin_clothed_rig = skin_human_rig
render_clothed_mesh_video = render_smpl_mesh_video


def rgb_ground_distances(points,ground_mask):
    """Normalized distance from RGB-detected landmarks to visible RGB floor pixels."""
    from scipy.ndimage import distance_transform_edt
    points=np.asarray(points,dtype=np.float64)
    masks=np.asarray(ground_mask,dtype=bool)
    if points.ndim!=3 or points.shape[-1]!=2 or masks.ndim!=3 or len(points)!=len(masks):
        raise ValueError("Expected points [T,J,2] and rendered ground mask [T,H,W]")
    height,width=masks.shape[1:]
    valid=np.isfinite(points).all(-1)&((points>=0)&(points<=1)).all(-1)
    pixel=np.rint(np.nan_to_num(points)*np.array([width-1,height-1])).astype(np.int64)
    pixel[...,0]=np.clip(pixel[...,0],0,width-1)
    pixel[...,1]=np.clip(pixel[...,1],0,height-1)
    output=np.full(points.shape[:2],np.inf,dtype=np.float32)
    for t,(mask,xy) in enumerate(zip(masks,pixel)):
        if not mask.any():
            raise ValueError("The rendered ground must be visible in every frame")
        distances=distance_transform_edt(~mask)[xy[:,1],xy[:,0]]/height
        output[t,valid[t]]=distances[valid[t]]
    return output
