"""RGB-only spatial crops for a low-coverage landmark-detector retry.

No motion representation, camera update, temporal resampling, or fabricated
landmarks. Coordinates are mapped back using normalized image-edge coordinates:
original_xy = (crop_origin + crop_xy * crop_size) / original_image_size.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

BACKGROUND_RGB=(238,239,241)
FLOOR_RGB=(207,207,207)


def landmark_coverage(confidence):
    values=np.asarray(confidence)
    if values.ndim!=2 or not values.size:
        raise ValueError("Expected nonempty confidence [frames,landmarks]")
    return float(np.mean(values>0))


def foreground_boxes(rgb,tolerance=2):
    """Find visible body boxes solely by excluding the actual renderer colors.

    Boxes use [x0,y0,x1,y1), or None for a frame with no foreground. A two-level
    tolerance handles float-RGB-to-uint8 roundoff without interpreting motion.
    """
    rgb=np.asarray(rgb)
    if rgb.ndim!=4 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8 or not len(rgb):
        raise ValueError("Expected nonempty uint8 RGB [frames,height,width,3]")
    if not isinstance(tolerance,int) or tolerance<0:
        raise ValueError("Color tolerance must be a nonnegative integer")
    boxes=[];counts=[]
    for frame in rgb:
        signed=frame.astype(np.int16)
        background=np.all(np.abs(signed-np.asarray(BACKGROUND_RGB))<=tolerance,axis=-1)
        floor=np.all(np.abs(signed-np.asarray(FLOOR_RGB))<=tolerance,axis=-1)
        yy,xx=np.nonzero(~(background|floor))
        counts.append(int(len(xx)))
        boxes.append(None if not len(xx) else [int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1])
    return boxes,counts


def square_rois(boxes,height,width,padding=.25):
    """Fit padded square crops inside the unchanged original square frame."""
    if height!=width or height<2:
        raise ValueError("RGB crop fallback requires original square frames of size >=2")
    if not np.isfinite(padding) or padding<0:
        raise ValueError("Crop padding must be finite and nonnegative")
    output=[]
    for box in boxes:
        if box is None:
            output.append([0,0,width,height]);continue
        x0,y0,x1,y1=map(int,box)
        if not 0<=x0<x1<=width or not 0<=y0<y1<=height:
            raise ValueError("Foreground box is outside the RGB image")
        side=min(width,max(2,int(np.ceil(max(x1-x0,y1-y0)*(1+2*padding)))))
        left=int(np.floor((x0+x1-side)/2))
        top=int(np.floor((y0+y1-side)/2))
        left=min(max(0,left),width-side);top=min(max(0,top),height-side)
        output.append([left,top,left+side,top+side])
    return np.asarray(output,dtype=np.int64)


def _resize_bilinear(rgb,size):
    """Dependency-free RGB resize with center-aligned bilinear sampling."""
    height,width=rgb.shape[:2]
    if (height,width)==(size,size):
        return rgb.copy()
    yy=np.clip((np.arange(size,dtype=np.float64)+.5)*height/size-.5,0,height-1)
    xx=np.clip((np.arange(size,dtype=np.float64)+.5)*width/size-.5,0,width-1)
    y0=np.floor(yy).astype(int);x0=np.floor(xx).astype(int)
    y1=np.minimum(y0+1,height-1);x1=np.minimum(x0+1,width-1)
    wy=(yy-y0)[:,None,None];wx=(xx-x0)[None,:,None]
    top=rgb[y0[:,None],x0[None,:]].astype(np.float64)*(1-wx)+rgb[y0[:,None],x1[None,:]]*wx
    bottom=rgb[y1[:,None],x0[None,:]].astype(np.float64)*(1-wx)+rgb[y1[:,None],x1[None,:]]*wx
    return np.clip(np.rint(top*(1-wy)+bottom*wy),0,255).astype(np.uint8)


def crop_rgb_video(rgb,padding=.25,size=256):
    """Return resized actual RGB crops and audit information for every frame."""
    if not isinstance(size,int) or isinstance(size,bool) or size<2:
        raise ValueError("Crop size must be an integer >=2")
    rgb=np.asarray(rgb)
    boxes,counts=foreground_boxes(rgb)
    height,width=rgb.shape[1:3]
    rois=square_rois(boxes,height,width,padding)
    crops=np.stack([_resize_bilinear(frame[y0:y1,x0:x1],size)
        for frame,(x0,y0,x1,y1) in zip(rgb,rois)])
    return crops,rois,{"foreground_boxes_xyxy_exclusive":boxes,"foreground_pixel_counts":counts,
        "rois_xyxy_exclusive":rois.tolist(),"padding":float(padding),"crop_size":size,
        "excluded_background_rgb":list(BACKGROUND_RGB),"excluded_floor_rgb":list(FLOOR_RGB),
        "color_tolerance":2,"resize":"center_aligned_bilinear_rgb_uint8",
        "coordinate_mapping":"(roi_origin + crop_normalized_xy * roi_size) / original_size"}


def map_crop_landmarks(points,rois,height,width):
    """Inverse-map measured crop coordinates; never clamp/invent positions."""
    points=np.asarray(points)
    rois=np.asarray(rois)
    if points.ndim!=3 or points.shape[-1]!=2 or rois.shape!=(len(points),4):
        raise ValueError("Expected points [frames,landmarks,2] and ROIs [frames,4]")
    if height<2 or width<2:
        raise ValueError("Invalid original image size")
    mapped=points.astype(np.float64,copy=True)
    mapped[...,0]=(rois[:,0,None]+mapped[...,0]*(rois[:,2]-rois[:,0])[:,None])/width
    mapped[...,1]=(rois[:,1,None]+mapped[...,1]*(rois[:,3]-rois[:,1])[:,None])/height
    return mapped.astype(points.dtype if np.issubdtype(points.dtype,np.floating) else np.float32)


def rgb_sha256(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def append_crop_audit(path,record):
    """Append one actual retry record safely across independent worker processes."""
    import fcntl
    path=Path(path)
    if not path.is_absolute():
        raise ValueError("Crop audit log must be an absolute path")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf-8") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        handle.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
        handle.flush()
        fcntl.flock(handle,fcntl.LOCK_UN)
