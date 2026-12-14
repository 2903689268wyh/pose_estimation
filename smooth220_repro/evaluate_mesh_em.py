"""Compute 5 mm sampled bidirectional mesh Chamfer error in centimeters."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree

def pose(path):
 a=np.loadtxt(path);return a.reshape(4,4)
def apply(points,T):return points@T[:3,:3].T+T[:3,3]
def load_mesh(path):
 x=trimesh.load(path,force='scene',process=False)
 if isinstance(x,trimesh.Scene): x=x.to_geometry()
 if not isinstance(x,trimesh.Trimesh):raise ValueError(f'No mesh in {path}')
 if len(x.faces)==0:raise ValueError(f'Empty mesh: {path}')
 return x
def evaluate(run_dir,gt_path,mesh_path=None,spacing=.005,samples=200000):
 run=Path(run_dir);scale=json.loads((run/'video/scale.json').read_text());mpu=float(scale['meters_per_unit'])
 if mesh_path is None:
  choices=list((run/'track').glob('**/mesh_real_world.obj'))
  if not choices:raise FileNotFoundError(f'No mesh_real_world.obj under {run}/track')
  mesh_path=choices[-1]
 pred=load_mesh(Path(mesh_path));gt=load_mesh(Path(gt_path))
 # BundleSDF mesh is in tracker units; bring it to metric and align by the frame-0 camera pose only.
 pred.vertices*=mpu
 est=pose(run/'track/ob_in_cam/000000.txt').copy();est[:3,3]*=mpu
 labels=Path('/home/sun/Documents/Codex/2026-12-04/new-chat')/'JUICE_CW_Dataset_20261208_fov5p5_cpu4s'/'smooth220_rgbd_v1'/'pose_labels.jsonl'
 row=json.loads(labels.read_text().splitlines()[0]);gt0=np.asarray(row['target_to_camera_opencv'],float)
 align=gt0@np.linalg.inv(est)
 pred.vertices=apply(np.asarray(pred.vertices),align)
 gt.vertices=apply(np.asarray(gt.vertices),gt0)
 # Sample surface at approximately 5 mm spacing; cap work for large triangle meshes.
 area=min(float(pred.area),float(gt.area));n=max(1000,min(samples,int(area/(spacing*spacing))))
 ps,_=trimesh.sample.sample_surface(pred,n);gs,_=trimesh.sample.sample_surface(gt,n)
 dpg=cKDTree(gs).query(ps,k=1,workers=-1)[0];dgp=cKDTree(ps).query(gs,k=1,workers=-1)[0]
 return {'mesh_pred':str(mesh_path),'mesh_gt':str(gt_path),'meters_per_unit':mpu,'frame0_alignment':'T_gt0 @ inv(T_est0_metric); GT and prediction compared in frame-0 camera coordinates','sampling_spacing_m':spacing,'sample_count_each_direction':n,'chamfer_bidirectional_mean_cm':float((dpg.mean()+dgp.mean())*.5*100),'pred_to_gt_mean_cm':float(dpg.mean()*100),'gt_to_pred_mean_cm':float(dgp.mean()*100),'pred_to_gt_median_cm':float(np.median(dpg)*100),'gt_to_pred_median_cm':float(np.median(dgp)*100),'pred_to_gt_p95_cm':float(np.percentile(dpg,95)*100),'gt_to_pred_p95_cm':float(np.percentile(dgp,95)*100)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--gt-mesh',type=Path,required=True);p.add_argument('--mesh',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();r=evaluate(a.run_dir,a.gt_mesh,a.mesh);o=a.output or a.run_dir/'mesh_em.json';o.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()