"""Track all 601 smooth220 frames, evaluate both relative and frame-0-aligned poses, and visualize."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .dataset import DatasetError, check_dataset, load_experiment_config, prepare_video
from .evaluate import evaluate_files, write_metrics
from .evaluate_srf import evaluate as evaluate_srf
from .run_smooth220 import run_bundlesdf
from .tracking_config import write_run_configs
from .visualize_run import visualize
DEFAULT_DATASET=Path('/home/sun/Documents/Codex/2026-12-04/new-chat/JUICE_CW_Dataset_20261208_fov5p5_cpu4s/smooth220_rgbd_v1')
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,default=Path(__file__).resolve().parent/'configs'/'smooth220.yaml'); p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET); p.add_argument('--output',type=Path,required=True); a=p.parse_args(argv)
 dataset=Path(a.dataset); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
 # Refuse accidental reuse of any nonempty output. The shell wrapper chooses a timestamped path if needed.
 if any(x.name not in {'run.log','run.pid'} for x in out.iterdir()): print(f'Refusing nonempty output directory: {out}',file=sys.stderr); return 2
 config=load_experiment_config(a.config); config.update(dataset_root=str(dataset),output_dir=str(out),frame_start=0,frame_end=600,stride=1,use_gui=False,debug_level=2,start_nerf_keyframes=602)
 try:
  report=check_dataset(dataset,0,600,1); packed=prepare_video(config,dataset,out/'video'); written=write_run_configs(Path(config['bundlesdf_root']),out/'track',packed['zfar_tracker_units'],int(config.get('image_downscale',1)),int(config['debug_level']))
 except DatasetError as e: print(e,file=sys.stderr); return 1
 print(json.dumps({'contract':report},indent=2),flush=True); print(f"Packed {packed['frame_count']} frames; meters_per_unit={packed['meters_per_unit']:.8g}; zfar={packed['zfar_tracker_units']:.8g}; tracking only.",flush=True)
 run_bundlesdf(config,Path(packed['video_dir']),out/'track')
 pose_dir=out/'track'/'ob_in_cam'; ids=[f'{i:06d}' for i in range(601)]; missing=[i for i in ids if not (pose_dir/f'{i}.txt').is_file()]
 if missing: print(f'Tracker did not write poses: {missing[:12]}',file=sys.stderr); return 1
 rel=evaluate_files(dataset/'pose_labels.jsonl',pose_dir,packed['meters_per_unit'],ids); write_metrics(out/'metrics.json',rel)
 abs_metrics=evaluate_srf(out,dataset/'pose_labels.jsonl'); (out/'metrics_srf.json').write_text(json.dumps(abs_metrics,indent=2)+'\n',encoding='utf-8')
 print(f"Relative ER={rel['ER_rad']:.6g} rad ET={rel['ET']:.6g} EP={rel['EP']:.6g}; SRF-aligned metrics written.",flush=True)
 viz=visualize(out,dataset,'Tracking only; no SDF field or TRFE-Net run.'); print(f'Visualization: {viz / "index.html"}',flush=True); return 0
if __name__=='__main__': raise SystemExit(main())
