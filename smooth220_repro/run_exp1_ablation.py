"""Run configuration-only A0/A1/A3 ablations; never edits BundleSDF source."""
from __future__ import annotations
import argparse,csv,json,subprocess,sys,traceback
from pathlib import Path
import numpy as np,yaml,cv2
import smooth220_repro.dataset as dataset_module

def _fast_depth(path,png_meters):
 if Path(path).suffix.lower()==".png":
  im=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
  if im is None: raise FileNotFoundError(path)
  if im.ndim==3: im=im[...,0]
  d=im.astype(np.float64)*float(png_meters);d[(~np.isfinite(d))|(d<=0)|(d>=5000)]=0.0;return d
 return dataset_module._slow_read_depth_meters(path,png_meters)

def _fast_mask(path):
 im=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
 if im is None: raise FileNotFoundError(path)
 if im.ndim==2: fg=im>0
 else: fg=(im[:,:,-1]>0) if im.shape[2]==4 else (im.max(axis=2)>0)
 return np.where(fg,np.uint8(255),np.uint8(0))

def _fast_write(path,image):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 if not cv2.imwrite(str(path),np.asarray(image)): raise OSError(f"Could not write {path}")
 return Path(path)

dataset_module._slow_read_depth_meters=dataset_module.read_depth_meters
dataset_module.read_depth_meters=_fast_depth
dataset_module.read_mask=_fast_mask
dataset_module.write_png=_fast_write
from smooth220_repro.dataset import load_experiment_config,prepare_video
from smooth220_repro.tracking_config import write_run_configs
from smooth220_repro.run_smooth220 import run_bundlesdf
from smooth220_repro.evaluate import evaluate_files,write_metrics
from smooth220_repro.evaluate_srf import evaluate as eval_srf
from smooth220_repro.evaluate_matching import evaluate as eval_matching

ROOT=Path(__file__).resolve().parent
DATA=Path('/home/sun/Documents/Codex/2026-12-04/new-chat')/'JUICE_CW_Dataset_20261208_fov5p5_cpu4s'/'smooth220_rgbd_v1'
CFG=ROOT/'configs/smooth220.yaml';EXP=ROOT/'outputs/exp1_ablation';BUNDLE=Path('/home/sun/Desktop/wuyuhang/BundleSDF')
VARIANTS=['A0_wo_temporal','A1_wo_3d_match','A3_full_pt_nor']
KNOBS={
'A0_wo_temporal':{'bundle':{'window_size':1,'max_BA_frames':2}},
'A1_wo_3d_match':{'feature_corres':{'max_dist_neighbor':999.0,'max_normal_neighbor':180.0,'max_dist_no_neighbor':999.0,'max_normal_no_neighbor':180.0}},
'A3_full_pt_nor':{'nerf':{'n_step':2000,'trunc':0.03,'trunc_start':0.03,'mesh_resolution':0.005,'fs_weight':100.0,'trunc_weight':1500.0,'i_mesh':500,'save_octree_clouds':True}}
}
def merge(dst,src):
 for k,v in src.items():
  if isinstance(v,dict) and isinstance(dst.get(k),dict):merge(dst[k],v)
  else:dst[k]=v
def run_variant(name,frames,out,smoke=False):
 if out.exists() and any(out.iterdir()):raise RuntimeError(f'Refusing nonempty output: {out}')
 out.mkdir(parents=True,exist_ok=True)
 cfg=load_experiment_config(CFG);cfg.update(dataset_root=str(DATA),output_dir=str(out),frame_start=0,frame_end=frames-1,stride=1,use_gui=False,debug_level=2,start_nerf_keyframes=(5 if name=='A3_full_pt_nor' else frames+1))
 print(f"{name}: preparing {frames} frames with OpenCV depth IO",flush=True)
 packed=prepare_video(cfg,DATA,out/'video')
 write_run_configs(BUNDLE,out/'track',packed['zfar_tracker_units'],int(cfg.get('image_downscale',1)),int(cfg['debug_level']))
 tp=out/'track/config_bundletrack.yml';npconf=out/'track/config_nerf.yml';track=yaml.safe_load(tp.read_text());nerf=yaml.safe_load(npconf.read_text())
 mods=KNOBS[name];merge(track,{k:v for k,v in mods.items() if k!='nerf'});merge(nerf,mods.get('nerf',{}));tp.write_text(yaml.safe_dump(track,sort_keys=False));npconf.write_text(yaml.safe_dump(nerf,sort_keys=False))
 (out/'ablation_config.json').write_text(json.dumps({'variant':name,'frame_count':frames,'start_nerf_keyframes':cfg['start_nerf_keyframes'],'config_bundletrack':track,'config_nerf':nerf,'knobs':mods},indent=2)+'\n')
 print(f'{name}: launching {frames} frames; YAML written to {tp} and {npconf}',flush=True)
 run_bundlesdf(cfg,Path(packed['video_dir']),out/'track')
 ids=[f'{i:06d}' for i in range(frames)];pose=out/'track/ob_in_cam';missing=[x for x in ids if not (pose/f'{x}.txt').is_file()]
 if missing:raise RuntimeError(f'Missing {len(missing)} poses; first {missing[:5]}')
 rel=evaluate_files(DATA/'pose_labels.jsonl',pose,packed['meters_per_unit'],ids);write_metrics(out/'metrics.json',rel)
 sr=eval_srf(out,DATA/'pose_labels.jsonl')
 absdeg=np.asarray([x['abs_ER_deg'] for x in sr['per_frame']]);reldeg=np.asarray([x['rel_ER_deg'] for x in sr['relative_per_pair']])
 sr['tracking_loss_rate']={'abs_ER_gt_10deg':float(np.mean(absdeg>10)),'abs_ER_gt_15deg':float(np.mean(absdeg>15)),'abs_ER_gt_30deg':float(np.mean(absdeg>30)),'rel_ER_gt_10deg':float(np.mean(reldeg>10)) if len(reldeg) else None}
 (out/'metrics_srf.json').write_text(json.dumps(sr,indent=2)+'\n')
 mm=eval_matching(out,DATA);(out/'metrics_matching.json').write_text(json.dumps(mm,indent=2)+'\n')
 if name=='A3_full_pt_nor':
  # Mesh scoring is populated after the deterministic GT mesh export.
  gt=EXP/'gt_osiris.obj';meshes=list((out/'track').glob('**/mesh_real_world.obj'))
  if meshes and gt.exists():
   tool=ROOT/'evaluate_mesh_em.py';subprocess.run([sys.executable,str(tool),'--run-dir',str(out),'--gt-mesh',str(gt)],check=True)
  else:(out/'mesh_em.json').write_text(json.dumps({'status':'unavailable','reason':'A3 produced no mesh_real_world.obj or GT mesh export is absent','mesh_candidates':[str(p) for p in meshes]},indent=2)+'\n')
 print(f'{name}: completed; EP={rel["EP"]:.6g}',flush=True)
 return {'name':name,'frames':frames,'ER_rad':rel['ER_rad'],'ET':rel['ET'],'EP':rel['EP'],'matching':mm['summary']['BA']['all_frames'],'tracking_loss_rate':sr['tracking_loss_rate']}
def write_summary(rows):
 (EXP/'table3_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
 keys=['name','frames','ER_rad','ET','EP','correct_correspondence_rate','mismatch_rate','mean_inliers','hull_ratio','grid_ratio','collinearity_ratio']
 with (EXP/'table3_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rows:
   m=r.get('matching',{});w.writerow({'name':r.get('name'),'frames':r.get('frames'),'ER_rad':r.get('ER_rad'),'ET':r.get('ET'),'EP':r.get('EP'),'correct_correspondence_rate':m.get('correct_correspondence_rate'),'mismatch_rate':m.get('mismatch_rate'),'mean_inliers':(m.get('inlier_count') or {}).get('mean'),'hull_ratio':m.get('spatial_coverage_hull_ratio'),'grid_ratio':m.get('spatial_coverage_grid_ratio'),'collinearity_ratio':m.get('collinearity_ratio')})
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--smoke20',action='store_true');g.add_argument('--full601',action='store_true');a=p.parse_args();EXP.mkdir(parents=True,exist_ok=True)
 rows=[];frames=20 if a.smoke20 else 601;base=EXP/('smoke20' if a.smoke20 else 'runs_optimized')
 for name in VARIANTS:
  try:rows.append(run_variant(name,frames,base/name,a.smoke20))
  except Exception as e:
   (base/name).mkdir(parents=True,exist_ok=True);(base/name/'failure.json').write_text(json.dumps({'variant':name,'error':repr(e),'traceback':traceback.format_exc()},indent=2)+'\n');print(f'{name}: FAILURE {e}',file=sys.stderr,flush=True)
   if a.smoke20:write_summary(rows);raise
   raise
 # Existing full601 run is A2_wo_nerf and remains read-only.
 if a.full601:
  a2=ROOT/'outputs/full601';m=json.loads((a2/'metrics.json').read_text());mm=json.loads((a2/'metrics_matching.json').read_text());s=json.loads((a2/'metrics_srf.json').read_text())
  rows.append({'name':'A2_wo_nerf','frames':601,'ER_rad':m['ER_rad'],'ET':m['ET'],'EP':m['EP'],'matching':mm['summary']['BA']['all_frames'],'tracking_loss_rate':s['summary']['all_frames']})
 write_summary(rows);print(f'Wrote {EXP}/table3_summary.json and .csv',flush=True)
if __name__=='__main__':main()