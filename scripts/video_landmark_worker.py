"""Independent MediaPipe RGB landmark worker (no PyTorch dependency)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np


def emit(payload):
    print(json.dumps(payload),flush=True)


def parse_args(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-complexity",type=int,default=1)
    parser.add_argument("--min-detection-confidence",type=float,default=.5)
    parser.add_argument("--min-tracking-confidence",type=float,default=.5)
    parser.add_argument("--min-visibility",type=float,default=.5)
    parser.add_argument("--rgb-crop-fallback",action="store_true",default=os.environ.get("MLD_RGB_CROP_FALLBACK")=="1")
    parser.add_argument("--rgb-crop-trigger-fraction",type=float,default=os.environ.get("MLD_RGB_CROP_TRIGGER_FRACTION","0.1"))
    parser.add_argument("--rgb-crop-padding",type=float,default=os.environ.get("MLD_RGB_CROP_PADDING","0.25"))
    parser.add_argument("--rgb-crop-size",type=int,default=os.environ.get("MLD_RGB_CROP_SIZE","256"))
    parser.add_argument("--rgb-crop-audit-log",default=os.environ.get("MLD_RGB_CROP_AUDIT_LOG"))
    args=parser.parse_args(argv)
    if not 0<=args.rgb_crop_trigger_fraction<=1 or not np.isfinite(args.rgb_crop_padding) or args.rgb_crop_padding<0 or args.rgb_crop_size<2:
        parser.error("Invalid RGB crop threshold/padding/size")
    if args.rgb_crop_audit_log and not Path(args.rgb_crop_audit_log).is_absolute():
        parser.error("RGB crop audit log must use an absolute path")
    return args


def detect_frames(video,pose_class,args,uint8_input=False):
    points=np.zeros((len(video),33,2),np.float32)
    confidence=np.zeros((len(video),33),np.float32)
    # A new Pose graph per clip/pass. Built-in smoothing remains disabled.
    with pose_class(static_image_mode=False,model_complexity=args.model_complexity,
            smooth_landmarks=False,enable_segmentation=False,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence) as pose:
        for i,frame in enumerate(video):
            pixels=frame if uint8_input else np.clip(frame*255,0,255).astype(np.uint8)
            result=pose.process(pixels)
            if result.pose_landmarks:
                for j,lm in enumerate(result.pose_landmarks.landmark):
                    points[i,j]=(lm.x,lm.y)
                    confidence[i,j]=lm.visibility if lm.visibility>=args.min_visibility else 0
    return points,confidence


def process_video(video,pose_class,args):
    """Run the unchanged full-frame pass, then an explicitly enabled RGB retry."""
    if video.ndim!=4 or video.shape[0]!=3:
        raise ValueError("Expected RGB float video [3,T,H,W]")
    video=np.transpose(video,(1,2,3,0))
    points,confidence=detect_frames(video,pose_class,args)
    # Preserve successful clips and default behavior byte-for-byte, including
    # no crop imports, new detector pass, coordinate changes, or audit entries.
    coverage=float(np.mean(confidence>0))
    if not args.rgb_crop_fallback or coverage>=args.rgb_crop_trigger_fraction:
        return points,confidence,None
    root=str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0,root)
    from mld.ddpo.landmark_crops import crop_rgb_video,map_crop_landmarks,rgb_sha256,append_crop_audit
    rgb=np.clip(video*255,0,255).astype(np.uint8)
    crops,rois,roi_audit=crop_rgb_video(rgb,padding=args.rgb_crop_padding,size=args.rgb_crop_size)
    cropped_points,cropped_confidence=detect_frames(crops,pose_class,args,uint8_input=True)
    cropped_points=map_crop_landmarks(cropped_points,rois,video.shape[1],video.shape[2])
    cropped_coverage=float(np.mean(cropped_confidence>0))
    improved=cropped_coverage>coverage
    if improved:
        points,confidence=cropped_points,cropped_confidence
    metadata={"schema_version":1,"event":"low_coverage_rgb_crop_retry","source_kind":"rgb_detector",
        "worker_pid":os.getpid(),"time_unix":time.time(),"fallback_triggered":True,
        "input_rgb_sha256":rgb_sha256(rgb),"input_rgb_layout":"T,H,W,C uint8",
        "input_rgb_shape":list(rgb.shape),"full_frame_coverage":coverage,
        "crop_coverage":cropped_coverage,"selected_coverage":max(coverage,cropped_coverage),
        "trigger_fraction":args.rgb_crop_trigger_fraction,"selected_pass":"cropped" if improved else "full_frame",
        "coverage_improved":improved,"selected_still_below_trigger":max(coverage,cropped_coverage)<args.rgb_crop_trigger_fraction,
        "detector_reset_between_passes":True,"motion_joints_used":False,**roi_audit}
    # Audit only a real fallback attempt. Existing reward code still rejects
    # low coverage; no missing observations are filled with synthetic points.
    if args.rgb_crop_audit_log:
        append_crop_audit(args.rgb_crop_audit_log,metadata)
    return points,confidence,metadata


def main():
    args=parse_args()
    try:
        import mediapipe as mp
        pose_class=mp.solutions.pose.Pose
        emit({"status":"ready"})
    except Exception:
        emit({"status":"error","error":traceback.format_exc()})
        return 1
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if req["command"]=="close":
                return 0
            if req["command"]!="detect":
                raise ValueError("Expected detect command")
            video=np.load(req["input_path"],allow_pickle=False)
            points,confidence,metadata=process_video(video,pose_class,args)
            if metadata is None:
                np.savez(req["output_path"],points=points,confidence=confidence)
                emit({"status":"ok"})
            else:
                np.savez(req["output_path"],points=points,confidence=confidence,
                         crop_metadata_json=np.asarray(json.dumps(metadata,sort_keys=True,allow_nan=False)))
                emit({"status":"ok","metadata":metadata})
        except Exception:
            traceback.print_exc(file=sys.stderr)
            emit({"status":"error","error":traceback.format_exc()})
    return 0


if __name__=="__main__":
    raise SystemExit(main())
