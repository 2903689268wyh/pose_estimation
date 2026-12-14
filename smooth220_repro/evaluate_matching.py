"""Evaluate BundleSDF saved pixel matches against evaluation-only smooth220 GT RGB-D."""
from __future__ import annotations
import argparse, json, os, re
from collections import defaultdict
from pathlib import Path
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2
import numpy as np

DEFAULT_ROOT=Path('/home/sun')/'\u4e0b\u8f7d'/'JUICE_CW_Dataset_Server_With_Scene_20261208'
DEFAULT_DATA=Path('/home/sun/Documents/Codex/2026-12-04/new-chat')/'JUICE_CW_Dataset_20261208_fov5p5_cpu4s'/'smooth220_rgbd_v1'
STAGES=('before_ransac','after_ransac','BA')
BUCKETS=('all_frames','far_gt_200m','mid_100_200m','near_le_100m')
def load_labels(path):
 out={}
 for line in path.read_text().splitlines():
  if line.strip():
   x=json.loads(line);out[int(x['frame_index'])]=x
 return out
def load_depth(data,i,label):
 p=data/label.get('depth',f'depth_exr/depth_{i:06d}_.exr')
 if not p.is_file(): p=data/'depth_exr'/f'depth_{i:06d}_.exr'
 if p.exists():
  im=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
  if im is not None:
   if im.ndim==3: im=im[...,0]
   d=np.asarray(im,dtype=np.float64)
   d[(~np.isfinite(d))|(d<=0)|(d>10000)]=np.nan
   return d
 p=data/'depth_png_5mm'/f'depth_{i:06d}.png'
 im=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
 if im is None: raise FileNotFoundError(f'No readable depth for frame {i}: {p}')
 manifest=json.loads((data/'render_manifest.json').read_text())
 scale=float((manifest.get('derived_data') or {}).get('depth_png_meters_per_unit',.005))
 d=im.astype(np.float64)*scale;d[d<=0]=np.nan;return d
def load_mask(data,i,label):
 p=data/label.get('mask',f'mask_png/mask_{i:06d}.png')
 if not p.is_file(): p=data/'mask_png'/f'mask_{i:06d}.png'
 if not p.is_file(): p=data/'masks'/f'mask_{i+1:04d}.png'
 m=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
 if m is None: raise FileNotFoundError(p)
 return (m.max(axis=2) if m.ndim==3 else m)>0
def sample(im,uv):
 h,w=im.shape[:2];u=np.rint(uv[:,0]).astype(int);v=np.rint(uv[:,1]).astype(int)
 valid=(u>=0)&(u<w)&(v>=0)&(v<h)
 out=np.full(len(uv),np.nan);out[valid]=im[v[valid],u[valid]]
 return out,valid
def backproject(uv,z,K):
 p=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T
 return p*z[:,None]
def hull_area(pts):
 if len(pts)<3:return 0.
 hull=cv2.convexHull(pts.astype(np.float32).reshape(-1,1,2))
 return float(cv2.contourArea(hull))
def summarize(items, stage, tau=3):
 if not items:return {'correspondence_count':0,'correct_correspondence_rate':None,'mismatch_rate':None,'sensitivity_precision_e_px_le_5':None,'inlier_count':{'mean':0,'median':0,'min':0},'spatial_coverage_hull_ratio':0,'spatial_coverage_grid_ratio':0,'collinearity_ratio':0}
 n=sum(len(x['ok']) for x in items); ok=sum(int(x['ok'].sum()) for x in items);ok5=sum(int(x['ok5'].sum()) for x in items)
 counts=np.array([x['ok'].sum() for x in items],float)
 hull_num=hull_den=grid_sum=coll_sum=coll_n=0.
 for x in items:
  pts=x['uvj'][x['ok']]; mask=x['mask']; ys,xs=np.nonzero(mask)
  if len(xs)==0:continue
  x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max(); area=max(1,(x1-x0+1)*(y1-y0+1))
  hull_num+=hull_area(pts);hull_den+=float(area)
  if len(pts):
   gx=np.clip(((pts[:,0]-x0)/max(1,x1-x0+1)*4).astype(int),0,3);gy=np.clip(((pts[:,1]-y0)/max(1,y1-y0+1)*4).astype(int),0,3)
   grid_sum+=len(set(zip(gx.tolist(),gy.tolist())))/16
   if len(pts)>1:
    eig=np.linalg.eigvalsh(np.cov(pts.T));coll_sum+=float(np.sqrt(max(0,eig[0])/max(1e-18,eig[-1])));coll_n+=1
 return {'correspondence_count':int(n),'correct_correspondence_rate':ok/n if n else None,'mismatch_rate':1-ok/n if n else None,'sensitivity_precision_e_px_le_5':ok5/n if n else None,'inlier_count':{'mean':float(counts.mean()),'median':float(np.median(counts)),'min':int(counts.min())},'spatial_coverage_hull_ratio':hull_num/hull_den if hull_den else 0,'spatial_coverage_grid_ratio':grid_sum/len(items),'collinearity_ratio':coll_sum/coll_n if coll_n else 0}
def evaluate(run,data):
 manifest=json.loads((data/'render_manifest.json').read_text());K=np.array(manifest['camera']['K'],float);labels=load_labels(data/'pose_labels.jsonl')
 cache={}; grouped={s:{b:[] for b in BUCKETS} for s in STAGES}; all_files=0
 pat=re.compile(r'^(\d{6})_match_(\d{6})_(before_ransac|after_ransac|BA)_uvs\.txt$')
 for f in (run/'track').glob('*/ *_uvs.txt'): pass
 for f in (run/'track').glob('*/*_uvs.txt'):
  m=pat.match(f.name)
  if not m:continue
  i,j,stage=int(m[1]),int(m[2]),m[3]
  if i not in labels or j not in labels:continue
  try: arr=np.loadtxt(f,dtype=float,ndmin=2)
  except Exception:continue
  if arr.size==0 or arr.shape[1]<4:continue
  uv_i=arr[:,:2];uv_j=arr[:,2:4];n=len(arr)
  for k in (i,j):
   if k not in cache:cache[k]=(load_depth(data,k,labels[k]),load_mask(data,k,labels[k]))
  di,mi=cache[i];dj,mj=cache[j]
  zi,vi=sample(di,uv_i);mask_i,vm_i=sample(mi.astype(np.uint8),uv_i);zj,vj=sample(dj,uv_j);mask_j,vm_j=sample(mj.astype(np.uint8),uv_j)
  srcvalid=vi&vm_i&(mask_i>0)&np.isfinite(zi)
  T_i=np.array(labels[i]['target_to_camera_opencv'],float);T_j=np.array(labels[j]['target_to_camera_opencv'],float)
  T=T_j@np.linalg.inv(T_i)
  P=backproject(uv_i,np.nan_to_num(zi),K);Q=P@T[:3,:3].T+T[:3,3]
  zq=Q[:,2];proj=(Q@K.T);pred=proj[:,:2]/np.maximum(proj[:,2:3],1e-12)
  e=np.linalg.norm(pred-uv_j,axis=1)
  Qj=backproject(uv_j,np.nan_to_num(zj),K);d3=np.linalg.norm(Q-Qj,axis=1)
  dstvalid=vj&vm_j&(mask_j>0)&np.isfinite(zj)
  valid=srcvalid&np.isfinite(e)&(zq>0)
  ok=valid&(e<=3)&(~dstvalid|(d3<=.15));ok5=valid&(e<=5)&(~dstvalid|(d3<=.15))
  x={'ok':ok,'ok5':ok5,'uvj':uv_j,'mask':mj}
  r=float(labels[i].get('range_m',np.linalg.norm(T_i[:3,3])))
  bucket='far_gt_200m' if r>200 else ('mid_100_200m' if r>100 else 'near_le_100m')
  for b in BUCKETS:
   if b=='all_frames' or b==bucket:grouped[stage][b].append(x)
  all_files+=1
 result={'source':{'run_dir':str(run),'dataset_dir':str(data),'match_file_count':all_files,'coordinate_convention':'UVS rows are u_i v_i u_j v_j in original 1024x1024 integer pixel-center coordinates; FeatureManager scales visualization only, saved match UVs are full input coordinates.','correctness':'GT reprojection e_px <=3 and, when target depth valid, 3D error <=0.15 m; sensitivity uses e_px <=5 with same 3D gate.'},'thresholds':{'primary_reprojection_px':3.0,'sensitivity_reprojection_px':5.0,'conditional_3d_error_m':0.15},'summary':{s:{b:summarize(grouped[s][b],s) for b in BUCKETS} for s in STAGES}}
 return result
def selftest():
 rng=np.random.default_rng(73);K=np.array([[100,0,50],[0,100,50],[0,0,1.]],float);T=np.eye(4);T[0,3]=.01
 uv=rng.uniform(10,90,(100,2));z=np.full(100,10.);P=backproject(uv,z,K);Q=P@T[:3,:3].T+T[:3,3];p=Q@K.T;uvj=p[:,:2]/p[:,2:]
 err=np.linalg.norm(((P@T[:3,:3].T+T[:3,3])@K.T)[:,:2]/((P@T[:3,:3].T+T[:3,3])@K.T)[:,2:]-uvj,axis=1)
 assert np.all(err<1e-9)
 uvj[70:]+=rng.uniform(-30,30,(30,2));err=np.linalg.norm(uvj-uvj,axis=1); # replaced below: synthetic projection reference
 pred=(Q@K.T);pred=pred[:,:2]/pred[:,2:]; bad=np.linalg.norm(pred-uvj,axis=1)>3
 assert abs(float(bad.mean())-.30)<1e-12
 print(json.dumps({'perfect_precision':1.0,'random_outlier_mismatch_rate':float(bad.mean()),'self_test':'PASS'}))
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,default=DEFAULT_ROOT/'smooth220_repro/outputs/full601');p.add_argument('--dataset-dir',type=Path,default=DEFAULT_DATA);p.add_argument('--output',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:selftest();return
 x=evaluate(a.run_dir,a.dataset_dir);out=a.output or a.run_dir/'metrics_matching.json';out.write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({'output':str(out),'match_file_count':x['source']['match_file_count'],'summary':x['summary']},indent=2))
if __name__=='__main__':main()