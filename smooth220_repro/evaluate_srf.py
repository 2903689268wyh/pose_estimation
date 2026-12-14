"""Frame-0 SRF-aligned absolute pose metrics plus adjacent-frame relative metrics."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from .evaluate import as_pose, load_pose_txt, relative_errors

DEFAULT_LABELS = Path('/home/sun/Documents/Codex/2026-12-04/new-chat/JUICE_CW_Dataset_20261208_fov5p5_cpu4s/smooth220_rgbd_v1/pose_labels.jsonl')

def scale_pose(pose, meters_per_unit):
    p=as_pose(pose).copy(); p[:3,3]*=float(meters_per_unit); return p

def rotation_error(a,b):
    d=a[:3,:3].T @ b[:3,:3]
    c=float(np.clip((np.trace(d)-1.0)*0.5,-1.0,1.0))
    skew=np.array([d[2,1]-d[1,2],d[0,2]-d[2,0],d[1,0]-d[0,1]])
    s=0.5*float(np.linalg.norm(skew))
    return float(np.arctan2(s,c))

def summarize(values):
    a=np.asarray(values,dtype=np.float64)
    if not len(a): return {k:None for k in ('mean','median','p95','max')}
    return {'mean':float(np.mean(a)),'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'max':float(np.max(a))}

def srf_align(gt, est):
    """Map tracker-SRF object points into GT object coordinates using only frame 0."""
    return [p @ np.linalg.inv(est[0]) @ gt[0] for p in est]

def synthetic_unit_check():
    # A nontrivial constant gauge must cancel exactly; a later pose perturbation must remain visible.
    def rz(a):
        c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    gt=[]
    for i in range(3):
        p=np.eye(4); p[:3,:3]=rz(.07*i); p[:3,3]=[2.+.4*i,-1.+.2*i,8.+.1*i]; gt.append(p)
    gauge=np.eye(4); gauge[:3,:3]=rz(.31); gauge[:3,3]=[.7,-.2,1.1]
    est=[p @ gauge for p in gt]
    aligned=srf_align(gt,est)
    if max(np.max(np.abs(a-b)) for a,b in zip(aligned,gt)) > 1e-10: raise RuntimeError('Synthetic constant-gauge alignment failed')
    if rotation_error(aligned[0],gt[0]) > 1e-10 or np.linalg.norm(aligned[0][:3,3]-gt[0][:3,3])>1e-10: raise RuntimeError('Frame-0 identity check failed')
    est_bad=[p.copy() for p in est]; est_bad[2][:3,3]+=[.01,0,0]
    bad=srf_align(gt,est_bad)
    if np.linalg.norm(bad[2][:3,3]-gt[2][:3,3]) < 1e-4: raise RuntimeError('Synthetic perturbation was hidden by alignment')
    return {'constant_gauge_max_abs_matrix_delta':float(max(np.max(np.abs(a-b)) for a,b in zip(aligned,gt))), 'perturbed_translation_error_m':float(np.linalg.norm(bad[2][:3,3]-gt[2][:3,3]))}

def evaluate(run_dir: Path, labels_path: Path):
    run_dir=Path(run_dir); pose_dir=run_dir/'track'/'ob_in_cam'
    scale_path=run_dir/'video'/'scale.json'
    if not scale_path.is_file(): raise FileNotFoundError(f'Missing {scale_path}')
    scale=json.loads(scale_path.read_text(encoding='utf-8')); mpu=float(scale['meters_per_unit'])
    if not np.isfinite(mpu) or mpu<=0: raise ValueError('meters_per_unit must be finite and positive')
    rows=[json.loads(x) for x in Path(labels_path).read_text(encoding='utf-8').splitlines() if x.strip()]
    gt_by={int(r['frame_index']):as_pose(r['target_to_camera_opencv']) for r in rows}
    ids=sorted(p.stem for p in pose_dir.glob('*.txt'))
    if not ids: raise FileNotFoundError(f'No ob_in_cam poses in {pose_dir}')
    indices=[int(x) for x in ids]
    missing=[i for i in indices if i not in gt_by]
    if missing: raise KeyError(f'Labels missing frames {missing[:12]}')
    gt=[gt_by[i] for i in indices]
    est_raw=[load_pose_txt(pose_dir/f'{i:06d}.txt') for i in indices]
    est_metric=[scale_pose(p,mpu) for p in est_raw]
    aligned=srf_align(gt,est_metric)
    unit=synthetic_unit_check()
    frame_rows=[]
    for k,index in enumerate(indices):
        er=rotation_error(aligned[k],gt[k]); terr=float(np.linalg.norm(aligned[k][:3,3]-gt[k][:3,3])); gtn=float(np.linalg.norm(gt[k][:3,3]))
        if gtn<=1e-12: raise ValueError(f'GT position norm is zero at frame {index}; abs_ET undefined')
        et=terr/gtn
        frame_rows.append({'frame_index':index,'abs_ER_rad':er,'abs_ER_deg':float(np.degrees(er)),'abs_ET':et,'abs_EP':er+et,'abs_t_err_m':terr,'gt_range_m':gtn})
    # The original evaluator defines relative motion as T_j @ inv(T_i), with no SRF alignment needed.
    rel=[]
    for k in range(len(indices)-1):
        eret=relative_errors(gt[k],gt[k+1],est_raw[k],est_raw[k+1],mpu)
        rel.append({'from_frame':indices[k],'to_frame':indices[k+1],'rel_ER_rad':eret['ER'],'rel_ER_deg':float(np.degrees(eret['ER'])),'rel_ET':eret['ET'],'rel_EP':eret['ER']+eret['ET']})
    groups={'all_frames':list(range(len(frame_rows))), 'far_gt_100m':[i for i,r in enumerate(frame_rows) if r['gt_range_m']>100.0], 'near_le_100m':[i for i,r in enumerate(frame_rows) if r['gt_range_m']<=100.0]}
    summary={}
    for name,ixs in groups.items():
        fr=[frame_rows[i] for i in ixs]; pairs=[rel[i] for i in range(len(rel)) if (i in ixs and i+1 in ixs)]
        summary[name]={'frame_count':len(fr),'relative_pair_count':len(pairs),'abs_ER_deg':summarize([r['abs_ER_deg'] for r in fr]),'abs_ER_rad':{'mean':float(np.mean([r['abs_ER_rad'] for r in fr])) if fr else None},'abs_ET':summarize([r['abs_ET'] for r in fr]),'abs_EP':{'mean':float(np.mean([r['abs_EP'] for r in fr])) if fr else None},'abs_t_err_m':summarize([r['abs_t_err_m'] for r in fr]),'rel_ER_deg':summarize([r['rel_ER_deg'] for r in pairs]),'rel_ET':summarize([r['rel_ET'] for r in pairs]),'rel_EP':summarize([r['rel_EP'] for r in pairs])}
    first=frame_rows[0]
    if first['abs_ER_deg']>1e-7 or first['abs_t_err_m']>1e-8: raise RuntimeError(f'Frame-0 gauge alignment failed exact-zero verification: {first}')
    return {'conventions':{'pose':'ob_in_cam and target_to_camera_opencv both map object points into OpenCV camera coordinates','translation_units':'tracker ob_in_cam translations multiplied by meters_per_unit before gauge alignment','frame0_alignment':'T_est_metric[i] @ inv(T_est_metric[0]) @ T_gt[0]; gauge determined only from frame 0','gt_used_for_tracking':False},'meters_per_unit':mpu,'frame_count':len(frame_rows),'frame_indices':[indices[0],indices[-1]],'verification':{'frame0_abs_ER_deg':first['abs_ER_deg'],'frame0_abs_t_err_m':first['abs_t_err_m'],'synthetic_unit_check':unit},'summary':summary,'per_frame':frame_rows,'relative_per_pair':rel}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,required=True); p.add_argument('--labels',type=Path,default=DEFAULT_LABELS); p.add_argument('--output',type=Path); a=p.parse_args(argv)
    result=evaluate(a.run,a.labels); out=a.output or a.run/'metrics_srf.json'; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    s=result['summary']['all_frames']; print(f"frames={result['frame_count']} frame0=({result['verification']['frame0_abs_ER_deg']:.6g} deg,{result['verification']['frame0_abs_t_err_m']:.6g} m) abs_ER={s['abs_ER_deg']['mean']:.6g} deg abs_ET={s['abs_ET']['mean']:.6g} abs_EP={s['abs_EP']['mean']:.6g} rel_EP={s['rel_EP']['mean']:.6g}; wrote {out}"); return 0
if __name__=='__main__': raise SystemExit(main())
