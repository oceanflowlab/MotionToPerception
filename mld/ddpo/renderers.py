from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw


SMPL_25_TREE = [
    [0, 3, 6, 9, 12, 15],
    [9, 13, 16, 18, 20],
    [9, 14, 17, 19, 21],
    [0, 1, 4, 7, 10],
    [0, 2, 5, 8, 11],
]

HUMANML3D_TREE = [
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
]

BODY_COLORS = [
    (30, 30, 30),
    (52, 112, 255),
    (232, 90, 84),
    (52, 160, 92),
    (245, 168, 64),
]


def _to_tensor(value, device=None) -> torch.Tensor:
    if torch.is_tensor(value):
        out = value
    else:
        out = torch.as_tensor(value)
    if device is not None:
        out = out.to(device)
    return out


def _lengths_to_list(lengths, batch_size: int, default_len: int) -> List[int]:
    if lengths is None:
        return [default_len] * batch_size
    if torch.is_tensor(lengths):
        lengths = lengths.detach().cpu().tolist()
    return [int(x) for x in lengths]


def _as_btjc(joints: torch.Tensor) -> torch.Tensor:
    """Convert common MLD layouts to [B, T, J, 3]."""
    if joints.ndim == 5 and joints.shape[0] == 1:
        joints = joints.squeeze(0)
    if joints.ndim == 4:
        if joints.shape[-1] == 3:
            return joints.float().contiguous()
        if joints.shape[2] == 3:
            return joints.permute(0, 3, 1, 2).float().contiguous()
    if joints.ndim == 3 and joints.shape[-1] == 3:
        return joints.unsqueeze(0).float().contiguous()
    raise ValueError(f"Unsupported joint/vertex tensor shape: {tuple(joints.shape)}")


def _sample_vertices_as_points(joints: torch.Tensor, max_points: int = 256) -> torch.Tensor:
    if joints.shape[2] <= max_points:
        return joints
    idx = torch.linspace(0, joints.shape[2] - 1, max_points, device=joints.device).long()
    return joints.index_select(2, idx)


def _get_render_joints(model, batch, sample, prefer_eval_joints: bool = True) -> torch.Tensor:
    features = sample.get("features")
    mask = batch.get("mask")
    if prefer_eval_joints and features is not None and hasattr(model, "feats2joints_eval") and mask is not None:
        with torch.no_grad():
            joints = model.feats2joints_eval(features, mask.to(features.device))
        return _as_btjc(joints)
    if sample.get("joints") is not None:
        return _as_btjc(sample["joints"])
    if features is not None and hasattr(model, "feats2joints"):
        with torch.no_grad():
            if mask is not None:
                joints = model.feats2joints(features, mask.to(features.device))
            else:
                joints = model.feats2joints(features)
        return _as_btjc(joints)
    raise ValueError("Renderer requires sample['joints'] or decoded sample['features']; do not use --no_decode.")


def _tree_edges(tree: Sequence[Sequence[int]], n_joints: int) -> List[Tuple[int, int, Tuple[int, int, int]]]:
    edges = []
    for color, chain in zip(BODY_COLORS, tree):
        for a, b in zip(chain[:-1], chain[1:]):
            if a < n_joints and b < n_joints:
                edges.append((a, b, color))
    return edges


def _project_sequence(joints: torch.Tensor, image_size: int, padding: float) -> np.ndarray:
    """Orthographic x/y projection to pixel coordinates [T, J, 2]."""
    xy = joints[..., [0, 1]].detach().cpu().numpy()
    finite = np.isfinite(xy)
    if not finite.all():
        xy = np.nan_to_num(xy)
    center = xy.reshape(-1, 2).mean(axis=0, keepdims=True)
    xy = xy - center
    scale = np.abs(xy).max()
    if scale < 1e-6:
        scale = 1.0
    xy = xy / (2.0 * scale)
    xy = xy * (image_size * (1.0 - 2.0 * padding)) + image_size * 0.5
    xy[..., 1] = image_size - xy[..., 1]
    return xy


def _draw_skeleton_frame(
    coords: np.ndarray,
    edges: Sequence[Tuple[int, int, Tuple[int, int, int]]],
    image_size: int,
    point_radius: int,
    line_width: int,
    draw_points: bool,
) -> np.ndarray:
    image = Image.new("RGB", (image_size, image_size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for a, b, color in edges:
        pa = tuple(coords[a].tolist())
        pb = tuple(coords[b].tolist())
        draw.line([pa, pb], fill=color, width=line_width)
    if draw_points:
        for x, y in coords:
            draw.ellipse(
                [x - point_radius, y - point_radius, x + point_radius, y + point_radius],
                fill=(20, 20, 20),
            )
    return np.asarray(image, dtype=np.uint8)


def render_skeleton_video(
    model,
    batch,
    sample,
    image_size: int = 128,
    max_frames: Optional[int] = None,
    max_points: int = 256,
    padding: float = 0.10,
    point_radius: int = 2,
    line_width: int = 3,
    draw_points: bool = True,
    tree: str = "smpl25",
    prefer_eval_joints: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Render generated motion to a video tensor [B, C, T, H, W].

    This renderer is intentionally lightweight and differentiability-free. It is
    meant for reward models that consume rendered videos during DDPO sampling.
    For action configs it prefers `model.feats2joints_eval(features, mask)` so
    the video is based on SMPL joints instead of dense vertices.
    """
    del kwargs
    joints = _get_render_joints(model, batch, sample, prefer_eval_joints=prefer_eval_joints)
    device = sample["latents"].device
    joints = joints.to(device)
    batch_size, total_frames = joints.shape[:2]
    lengths = _lengths_to_list(sample.get("lengths", batch.get("length")), batch_size, total_frames)
    if max_frames is not None:
        lengths = [min(length, int(max_frames)) for length in lengths]
        total_frames = min(total_frames, int(max_frames))
        joints = joints[:, :total_frames]

    if joints.shape[2] > 128:
        joints = _sample_vertices_as_points(joints, max_points=max_points)
        edges: Iterable[Tuple[int, int, Tuple[int, int, int]]] = []
        draw_points = True
    else:
        tree_def = HUMANML3D_TREE if tree.lower() == "humanml3d" else SMPL_25_TREE
        edges = _tree_edges(tree_def, joints.shape[2])

    videos = []
    for b in range(batch_size):
        valid_len = max(1, min(lengths[b], total_frames))
        coords = _project_sequence(joints[b, :valid_len], image_size=image_size, padding=padding)
        frames = [
            _draw_skeleton_frame(coords[t], edges, image_size, point_radius, line_width, draw_points)
            for t in range(valid_len)
        ]
        if valid_len < total_frames:
            frames.extend([frames[-1]] * (total_frames - valid_len))
        video = np.stack(frames, axis=0)
        videos.append(video)

    array = np.stack(videos, axis=0)  # [B, T, H, W, C]
    tensor = torch.from_numpy(array).to(device=device, dtype=torch.float32) / 255.0
    return tensor.permute(0, 4, 1, 2, 3).contiguous()


def _load_faces(faces_path: Optional[str] = None, model=None, device=None) -> Optional[torch.Tensor]:
    faces = None
    if faces_path:
        if faces_path.endswith(".npy"):
            faces = np.load(faces_path)
        else:
            import pickle
            with open(faces_path, "rb") as handle:
                obj = pickle.load(handle, encoding="latin1")
            if isinstance(obj, dict):
                faces = obj.get("f", obj.get("faces"))
            else:
                faces = obj
    if faces is None and model is not None:
        smpl_model = getattr(getattr(model, "rot2xyz", None), "smpl_model", None)
        if smpl_model is not None:
            if hasattr(smpl_model, "faces_tensor"):
                faces = smpl_model.faces_tensor
            elif hasattr(smpl_model, "faces"):
                faces = smpl_model.faces
    if faces is None:
        return None
    faces = _to_tensor(faces, device=device).long()
    if faces.ndim != 2 or faces.shape[1] != 3:
        faces = faces.reshape(-1, 3)
    return faces


def _get_render_vertices(model, batch, sample) -> torch.Tensor:
    if sample.get("vertices") is not None:
        return _as_btjc(sample["vertices"])
    features = sample.get("features")
    mask = batch.get("mask")
    if features is not None and hasattr(model, "feats2joints") and mask is not None:
        with torch.no_grad():
            vertices = model.feats2joints(features, mask.to(features.device))
        return _as_btjc(vertices)
    if sample.get("joints") is not None:
        joints = _as_btjc(sample["joints"])
        if joints.shape[2] > 128:
            return joints
    raise ValueError("Mesh renderer requires sample['vertices'] or decoded sample['features'] with model.feats2joints; do not use --no_decode.")


def _project_vertices(vertices: torch.Tensor, image_size: int, padding: float, yaw_degrees: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    verts = vertices.detach().cpu().float().numpy()
    if yaw_degrees:
        theta = np.deg2rad(yaw_degrees)
        rot = np.array([[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]], dtype=np.float32)
        verts = verts @ rot.T
    xy = verts[..., [0, 1]]
    depth = verts[..., 2]
    xy = np.nan_to_num(xy)
    depth = np.nan_to_num(depth)
    center = xy.reshape(-1, 2).mean(axis=0, keepdims=True)
    xy = xy - center
    scale = np.abs(xy).max()
    if scale < 1e-6:
        scale = 1.0
    xy = xy / (2.0 * scale)
    xy = xy * (image_size * (1.0 - 2.0 * padding)) + image_size * 0.5
    xy[..., 1] = image_size - xy[..., 1]
    return xy, depth


def _shade_color(depth_value: float, depth_min: float, depth_max: float, base=(86, 126, 186)) -> Tuple[int, int, int]:
    denom = max(depth_max - depth_min, 1e-6)
    shade = 0.55 + 0.45 * ((depth_value - depth_min) / denom)
    return tuple(int(np.clip(channel * shade, 0, 255)) for channel in base)


def _draw_mesh_frame(
    coords: np.ndarray,
    depth: np.ndarray,
    faces: Optional[np.ndarray],
    image_size: int,
    point_radius: int,
    max_faces: Optional[int],
    draw_wireframe: bool,
    draw_points: bool,
) -> np.ndarray:
    image = Image.new("RGB", (image_size, image_size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    if faces is not None and len(faces) > 0:
        faces_frame = faces
        if max_faces is not None and len(faces_frame) > max_faces:
            idx = np.linspace(0, len(faces_frame) - 1, int(max_faces)).astype(np.int64)
            faces_frame = faces_frame[idx]
        face_depth = depth[faces_frame].mean(axis=1)
        order = np.argsort(face_depth)
        dmin, dmax = float(face_depth.min()), float(face_depth.max())
        for face_idx in order:
            face = faces_frame[face_idx]
            polygon = [tuple(coords[v].tolist()) for v in face]
            color = _shade_color(float(face_depth[face_idx]), dmin, dmax)
            draw.polygon(polygon, fill=color)
            if draw_wireframe:
                draw.line([polygon[0], polygon[1], polygon[2], polygon[0]], fill=(35, 35, 35), width=1)
    if draw_points or faces is None:
        dmin, dmax = float(depth.min()), float(depth.max())
        for idx, (x, y) in enumerate(coords):
            color = _shade_color(float(depth[idx]), dmin, dmax, base=(50, 70, 100))
            draw.ellipse([x - point_radius, y - point_radius, x + point_radius, y + point_radius], fill=color)
    return np.asarray(image, dtype=np.uint8)


def render_mesh_video(
    model,
    batch,
    sample,
    image_size: int = 128,
    max_frames: Optional[int] = None,
    faces_path: Optional[str] = None,
    max_faces: Optional[int] = 3000,
    max_points: int = 768,
    padding: float = 0.10,
    point_radius: int = 1,
    draw_wireframe: bool = False,
    draw_points: bool = False,
    yaw_degrees: float = 0.0,
    **kwargs,
) -> torch.Tensor:
    """Render generated SMPL vertices to [B, C, T, H, W].

    This is a lightweight online mesh renderer for reward models. It performs an
    orthographic projection with simple depth sorting and PIL triangle rasterization.
    It is intentionally dependency-light and non-differentiable. If faces are not
    available, it falls back to a projected vertex point-cloud render.
    """
    del kwargs
    vertices = _get_render_vertices(model, batch, sample)
    device = sample["latents"].device
    vertices = vertices.to(device)
    batch_size, total_frames = vertices.shape[:2]
    lengths = _lengths_to_list(sample.get("lengths", batch.get("length")), batch_size, total_frames)
    if max_frames is not None:
        total_frames = min(total_frames, int(max_frames))
        lengths = [min(length, total_frames) for length in lengths]
        vertices = vertices[:, :total_frames]

    faces = _load_faces(faces_path=faces_path, model=model, device=device)
    if faces is not None:
        valid = (faces >= 0).all(dim=1) & (faces < vertices.shape[2]).all(dim=1)
        faces = faces[valid]
        faces_np = faces.detach().cpu().numpy()
    else:
        faces_np = None
        if vertices.shape[2] > max_points:
            idx = torch.linspace(0, vertices.shape[2] - 1, max_points, device=device).long()
            vertices = vertices.index_select(2, idx)

    videos = []
    for b in range(batch_size):
        valid_len = max(1, min(lengths[b], total_frames))
        coords, depth = _project_vertices(vertices[b, :valid_len], image_size=image_size, padding=padding, yaw_degrees=yaw_degrees)
        frames = [
            _draw_mesh_frame(
                coords[t],
                depth[t],
                faces_np,
                image_size=image_size,
                point_radius=point_radius,
                max_faces=max_faces,
                draw_wireframe=draw_wireframe,
                draw_points=draw_points,
            )
            for t in range(valid_len)
        ]
        if valid_len < total_frames:
            frames.extend([frames[-1]] * (total_frames - valid_len))
        videos.append(np.stack(frames, axis=0))

    array = np.stack(videos, axis=0)  # [B, T, H, W, C]
    tensor = torch.from_numpy(array).to(device=device, dtype=torch.float32) / 255.0
    return tensor.permute(0, 4, 1, 2, 3).contiguous()


def render_mesh_video_uint8(model, batch, sample, **kwargs) -> torch.Tensor:
    """Same as render_mesh_video, but returns [B, T, H, W, C] uint8."""
    video = render_mesh_video(model=model, batch=batch, sample=sample, **kwargs)
    return (video.permute(0, 2, 3, 4, 1).clamp(0, 1) * 255).round().to(torch.uint8)


def render_skeleton_video_uint8(model, batch, sample, **kwargs) -> torch.Tensor:
    """Same as render_skeleton_video, but returns [B, T, H, W, C] uint8."""
    video = render_skeleton_video(model=model, batch=batch, sample=sample, **kwargs)
    video = (video.permute(0, 2, 3, 4, 1).clamp(0, 1) * 255).round().to(torch.uint8)
    return video
