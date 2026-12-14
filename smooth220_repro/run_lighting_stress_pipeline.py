"""Approved L1-L5 GPU renders and stock Han PT+online NOR only.

GT is read exclusively by post-tracking evaluators. Packed scale.json contains
no GT matrices. Baseline outputs and the BundleSDF source tree are read-only.
"""
from __future__ import annotations
import argparse, copy, csv, fcntl, hashlib, json, os, shutil, signal
import subprocess, sys, time, traceback
from pathlib import Path
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
os.environ['MPLBACKEND']='Agg'
import cv2
import numpy as np
import yaml
ROOT=Path('/home/sun/\u4e0b\u8f7d/JUICE_CW_Dataset_Server_With_Scene_20261208')
HERE=ROOT/'smooth220_repro'
sys.path.insert(0,str(ROOT))
from smooth220_repro import evaluate_srf as srf
from smooth220_repro.evaluate import as_pose, load_pose_txt, relative_errors
from smooth220_repro.evaluate_matching import evaluate as matching
DATA=Path('/home/sun/Documents/Codex/2026-12-04/new-chat/JUICE_CW_Dataset_20261208_fov5p5_cpu4s/smooth220_rgbd_v1')
BASE=HERE/'outputs/exp1_ablation/runs_optimized/A3_full_pt_nor'
BUNDLE=Path('/home/sun/Desktop/wuyuhang/BundleSDF')
RENDER=ROOT/'JUICE_CW_Dataset_Config_20261208/scripts/render_smooth220_lighting_stress.py'
OUT=HERE/'outputs/lighting_stress'
PROFILES=['L1_deep_space_contrast','L2_solar_overexposure','L3_orbital_sun_sweep','L4_extreme_glare_sweep','L5_eclipse_transition']
SPLITS=['all_frames','far_gt_200m','mid_100_200m','near_le_100m']
VERSION=1

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def tree_snapshot():
    result={}
    for p in sorted(BUNDLE.rglob('*')):
        if p.is_symlink(): result[str(p.relative_to(BUNDLE))]={'symlink':os.readlink(p)}
        elif p.is_file(): result[str(p.relative_to(BUNDLE))]={'size':p.stat().st_size,'sha256':sha(p)}
    return result

def verify_tree(before,where):
    after=tree_snapshot();changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    dump(where,{'unchanged':not changed,'changed_paths':changed,'file_count':len(after),'git_metadata_present':(BUNDLE/'.git').exists()})
    if changed:raise RuntimeError('BundleSDF tree changed: '+repr(changed[:20]))

def marker(path,artifacts,extra=None):
    dump(path,{'version':VERSION,'verified_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               'artifacts':{str(p):sha(p) for p in artifacts},**(extra or {})})

def verified(path):
    if not path.exists():return False
    x=read(path)
    return x.get('version')==VERSION and all(Path(p).is_file() and sha(p)==h for p,h in x['artifacts'].items())

def audit(folder,n):
    paths=sorted((folder/'frames').glob('*.png'))
    assert [p.name for p in paths]==[f'frame_{i:06d}.png' for i in range(n)],'RGB frame set mismatch'
    links={}
    for name in ['depth_exr','depth_png_5mm','mask_png','pose_labels.jsonl','render_manifest.json']:
        p=folder/name;source=DATA/name
        assert p.is_symlink() and p.resolve(strict=True)==source.resolve(strict=True),f'Invalid immutable link {p}'
        files=sorted(source.glob('*')) if source.is_dir() else [source]
        assert files and all(q.is_file() and q.stat().st_size>0 for q in files)
        links[name]={'target':str(p.resolve()),'same_inode':p.stat().st_ino==source.stat().st_ino,
                     'zero_byte_drift':True,'file_count':len(files)}
    rows=[]
    for i,p in enumerate(paths):
        im=cv2.imread(str(p));assert im is not None and im.shape==(1024,1024,3) and p.stat().st_size>0
        m=cv2.imread(str(folder/'mask_png'/f'mask_{i:06d}.png'),cv2.IMREAD_UNCHANGED)
        assert m is not None
        fg=(m.max(2) if m.ndim==3 else m)>0;pix=im[fg]
        assert len(pix)>0 and np.any(pix>0),f'All-zero foreground frame {i}'
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)[fg]
        h=sha(p);h0=sha(DATA/'frames'/p.name);assert h!=h0,f'RGB equals L0 frame {i}'
        rows.append({'frame_index':i,'foreground_mean_brightness':float(gray.mean()),
            'foreground_min_pixel':int(pix.min()),'foreground_max_pixel':int(pix.max()),
            'saturated_gt250_pixel_ratio':float(np.any(pix>250,axis=1).mean()),'sha256':h,'L0_sha256':h0})
    means=[r['foreground_mean_brightness'] for r in rows]
    result={'passed':True,'frame_count':n,'all_rgb_readable_nonempty':True,'all_rgb_sha256_differ_L0':True,
        'immutable_links':links,'brightness':{'mean':float(np.mean(means)),'min':min(means),'max':max(means),
        'min_frame':int(np.argmin(means)),'mean_saturated_gt250_pixel_ratio':float(np.mean([r['saturated_gt250_pixel_ratio'] for r in rows]))},'per_frame':rows}
    schedule=[json.loads(x) for x in (folder/'lighting_schedule.jsonl').read_text().splitlines()]
    assert len(schedule)==n and all(r['gpu'] in ['OPTIX','CUDA'] for r in schedule)
    result['gpu_devices']=sorted(set(r['gpu'] for r in schedule));dump(folder/'dataset_audit.json',result)
    return result

def archive_partial(path):
    if path.exists() and any(path.iterdir()):
        dest=path.with_name(path.name+'.partial_'+str(time.time_ns()))
        assert path.resolve().is_relative_to(OUT.resolve()) and dest.resolve().is_relative_to(OUT.resolve())
        path.rename(dest);print('Preserved partial stage at',dest,flush=True)

def render(folder,profile,n,stage):
    mk=stage/'render.complete.json'
    if verified(mk):
        audit(folder,n);print(profile,'verified render reused',flush=True);return
    archive_partial(folder);folder.mkdir(parents=True,exist_ok=True)
    blend=read(DATA/'render_manifest.json')['source_blend']
    cmd=['/snap/bin/blender','-b',blend,'--python',str(RENDER),'--','--profile',profile,'--output-dir',str(folder)]
    if n==20:cmd+=['--max-frames','20']
    start=time.time();print('RENDER START',profile,time.strftime('%FT%T'),flush=True)
    with (stage/'render.log').open('w') as f:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            f.write(line);f.flush()
            if profile+' frame ' in line or 'Cycles GPU device:' in line or 'Error' in line or 'Traceback' in line:
                print(line.rstrip(),flush=True)
        if proc.wait():raise subprocess.CalledProcessError(proc.returncode,cmd)
    a=audit(folder,n);elapsed=time.time()-start
    marker(mk,[folder/'dataset_audit.json',folder/'lighting_schedule.jsonl'],{'seconds':elapsed,'seconds_per_frame':elapsed/n,'frame_count':n,'gpu_devices':a['gpu_devices']})
    print('RENDER COMPLETE',profile,'seconds/frame',elapsed/n,flush=True)

def pack(run,data,n):
    run.mkdir(parents=True,exist_ok=True);video=run/'video';video.mkdir()
    for name in ['rgb','depth','masks']:(video/name).mkdir()
    scale=read(BASE/'video/scale.json')
    shutil.copy2(BASE/'video/cam_K.txt',video/'cam_K.txt')
    for i in range(n):
        stem=f'{i:06d}.png';source=data/'frames'/f'frame_{i:06d}.png';dest=video/'rgb'/stem
        im=cv2.imread(str(source));assert im is not None
        assert cv2.imwrite(str(dest),im) and np.array_equal(im,cv2.imread(str(dest)))
        for name in ['depth','masks']:
            src=BASE/'video'/name/stem;assert src.is_file()
            (video/name/stem).symlink_to(src)
    # Keep only scale/IDs. No ground-truth pose labels enter the tracker input.
    dump(video/'scale.json',{'meters_per_unit':scale['meters_per_unit'],'frame_count':n,
        'frame_ids':[f'{i:06d}' for i in range(n)],'gt_used_for_tracking':False,
        'depth_encoding':'uint16 millimeters in tracker units; exact baseline depth symlinks'})
    a=read(BASE/'ablation_config.json');assert a['variant']=='A3_full_pt_nor' and a['start_nerf_keyframes']==5
    cfg=copy.deepcopy(a);cfg['frame_count']=n
    track=run/'track';track.mkdir();nerfdir=track/'nerf_with_bundletrack_online';nerfdir.mkdir()
    cfg['config_bundletrack']['debug_dir']=str(track)+'/'
    for key in ['datadir','save_dir']:cfg['config_nerf'][key]=str(nerfdir)
    for name in ['bundletrack','nerf']:
        obj=cfg['config_'+name]
        (track/f'config_{name}.yml').write_text(yaml.safe_dump(obj,sort_keys=False))
        old=copy.deepcopy(a['config_'+name]);new=copy.deepcopy(obj)
        for key in (['debug_dir'] if name=='bundletrack' else ['datadir','save_dir']):old.pop(key);new.pop(key)
        assert old==new,'Algorithm configuration drift'
    dump(run/'ablation_config.json',cfg)
    dump(run/'configuration_verification.json',{'variant':'A3_full_pt_nor','exact_baseline_except_output_paths':True,
        'start_nerf_keyframes':5,'baseline_config_sha256':sha(BASE/'ablation_config.json'),
        'GT_in_tracker_input':False,'meters_per_unit':scale['meters_per_unit']})

def worker(run):
    from smooth220_repro.run_smooth220 import run_bundlesdf
    run_bundlesdf({'bundlesdf_root':str(BUNDLE),'start_nerf_keyframes':5,'use_gui':False},run/'video',run/'track')

def track(run,data,n,stage):
    mk=stage/'tracking.complete.json'
    if verified(mk):print('Verified tracking attempt reused',run.name,flush=True);return read(run/'tracker_exit.json')
    archive_partial(run);pack(run,data,n)
    cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',str(run)]
    start=time.time();print('TRACK START',run.name,flush=True)
    with (run/'tracker.stdout.log').open('w') as out,(run/'tracker.stderr.log').open('w') as err:
        proc=subprocess.Popen(cmd,stdout=out,stderr=err,cwd=str(run),start_new_session=True)
        dump(run/'tracker_process.json',{'pid':proc.pid,'command':cmd,'started':time.time()})
        code=proc.wait()
        # A crashing parent must not leave its NOR child consuming the GPU.
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    result={'exit_code':code,'seconds':time.time()-start,'expected_frames':n,
            'available_pose_files':len(list((run/'track/ob_in_cam').glob('*.txt'))),
            'stderr_log':str(run/'tracker.stderr.log'),'evaluation_continues_after_failure':True}
    dump(run/'tracker_exit.json',result)
    poses=list((run/'track/ob_in_cam').glob('*.txt'))
    marker(mk,[run/'tracker_exit.json',run/'ablation_config.json',*poses],{'attempt_finished':True,'exit_code':code})
    print('TRACK FINISHED',run.name,result,flush=True);return result

def bucket(distance):return 'far_gt_200m' if distance>200 else ('mid_100_200m' if distance>100 else 'near_le_100m')
def stats(values):return srf.summarize([v for v in values if v is not None and np.isfinite(v)])

def stress_evaluate(run,n,labels_path=DATA/'pose_labels.jsonl'):
    labels={int(r['frame_index']):r for r in [json.loads(x) for x in labels_path.read_text().splitlines() if x.strip()]}
    gt={i:as_pose(labels[i]['target_to_camera_opencv']) for i in range(n)}
    mpu=float(read(run/'video/scale.json')['meters_per_unit']);est={};invalid={}
    for i in range(n):
        try:
            p=load_pose_txt(run/'track/ob_in_cam'/f'{i:06d}.txt')
            if not np.allclose(p[3],[0,0,0,1],atol=1e-4) or abs(np.linalg.det(p[:3,:3]))<1e-6:raise ValueError('degenerate pose')
            est[i]=srf.scale_pose(p,mpu)
        except (OSError,ValueError,np.linalg.LinAlgError) as e:invalid[i]=str(e)
    # Never substitute a later frame for the first-frame alignment anchor.
    gauge=np.linalg.inv(est[0])@gt[0] if 0 in est else None
    frames=[]
    for i in range(n):
        distance=float(np.linalg.norm(gt[i][:3,3]));valid=i in est and gauge is not None
        er=terr=et=ep=None
        if valid:
            aligned=est[i]@gauge;er=srf.rotation_error(aligned,gt[i]);terr=float(np.linalg.norm(aligned[:3,3]-gt[i][:3,3]));et=terr/distance;ep=er+et
        frames.append({'frame_index':i,'gt_range_m':distance,'split':bucket(distance),'valid_pose':i in est,
            'valid_absolute_alignment':valid,'abs_ER_rad':er,'abs_ER_deg':float(np.degrees(er)) if er is not None else None,
            'abs_t_err_m':terr,'abs_ET':et,'abs_EP':ep,'invalid_reason':invalid.get(i)})
    pairs=[]
    for i in range(n-1):
        er=None
        if i in est and i+1 in est:
            d=(est[i+1]@np.linalg.inv(est[i]))[:3,:3].T@(gt[i+1]@np.linalg.inv(gt[i]))[:3,:3]
            p=np.eye(4);p[:3,:3]=d;er=float(np.degrees(srf.rotation_error(p,np.eye(4))))
        pairs.append({'from_frame':i,'to_frame':i+1,'rel_ER_deg':er})
    def losses(fr,pr):
        lost=[r for r in fr if r['abs_ER_deg'] is None or r['abs_ER_deg']>15]
        result={f'loss_abs_gt_{v}deg_pct':100*sum(r['abs_ER_deg'] is None or r['abs_ER_deg']>v for r in fr)/len(fr) if fr else None for v in [10,15,30]}
        result.update(loss_rel_gt_10deg_pct=100*sum(r['rel_ER_deg'] is None or r['rel_ER_deg']>10 for r in pr)/len(pr) if pr else None,
            first_loss_frame_15deg=lost[0]['frame_index'] if lost else None,first_loss_range_m_15deg=lost[0]['gt_range_m'] if lost else None)
        return result
    summary={}
    for split in SPLITS:
        fr=[r for r in frames if split=='all_frames' or r['split']==split];ids={r['frame_index'] for r in fr}
        pr=[r for r in pairs if r['from_frame'] in ids and r['to_frame'] in ids]
        summary[split]={'frame_count':len(fr),'valid_pose_count':sum(r['valid_pose'] for r in fr),
            'valid_absolute_pose_count':sum(r['valid_absolute_alignment'] for r in fr),'relative_pair_count':len(pr),
            **{k:stats([r[k] for r in fr]) for k in ['abs_ER_deg','abs_ER_rad','abs_t_err_m','abs_ET','abs_EP']},
            'rel_ER_deg':stats([r['rel_ER_deg'] for r in pr]),'tracking_loss_rate':losses(fr,pr)}
    return {'conventions':{'alignment':'T_est_metric[i] @ inv(T_est_metric[0]) @ T_gt[0]; Han Eq 17-19',
        'abs_ET':'norm(t_aligned-t_gt) / norm(t_gt)','abs_EP':'abs_ER_rad + abs_ET','gt_used_for_tracking':False,
        'missing_pose_policy':'null continuous errors; missing/NaN/invalid frames count as loss in complete expected-frame denominator',
        'missing_frame0_policy':'all absolute metrics unavailable and all frames counted as absolute loss; no later-anchor substitution',
        'continuous_metric_denominator':'valid aligned poses only; counts provided for every split',
        'relative_pairs':'consecutive expected frame IDs only; no bridging missing frames'},
        'meters_per_unit':mpu,'frame_count':n,'summary':summary,'per_frame':frames,'relative_per_pair':pairs,
        'tracking_loss_rate':summary['all_frames']['tracking_loss_rate'],'verification':{'synthetic_unit_check':srf.synthetic_unit_check(),'frame0_aligned':gauge is not None}}

def evaluate(run,data,n,stage):
    mk=stage/'evaluation.complete.json'
    if verified(mk):return
    print('EVALUATE',run.name,flush=True)
    # Call the original evaluator, preserving its report or its failure reason.
    try:dump(run/'metrics_srf_original.json',srf.evaluate(run,data/'pose_labels.jsonl'))
    except Exception as e:dump(run/'metrics_srf_original.json',{'status':'partial_or_invalid_poses','error':repr(e)})
    dump(run/'metrics_srf.json',stress_evaluate(run,n,data/'pose_labels.jsonl'))
    dump(run/'metrics_matching.json',matching(run,data))
    marker(mk,[run/'metrics_srf.json',run/'metrics_matching.json'])

def aggregate(base,n,completed):
    # L0 is recomputed read-only from the exact verified baseline, with new splits.
    l0=stress_evaluate(BASE,n);old=read(BASE/'metrics_srf.json')['summary']['all_frames']
    if n==601:
        for key in ['abs_ER_deg','abs_ET','abs_EP']:
            assert np.isclose(l0['summary']['all_frames'][key]['mean'],old[key]['mean'],rtol=1e-9,atol=1e-10)
    if n==601:lm=read(BASE/'metrics_matching.json')
    else:
        # Limit read-only L0 matching to the same first 20 frames.
        view=base/'L0_smoke_evaluation_view';(view/'track').mkdir(parents=True,exist_ok=True)
        for i in range(n):
            src=BASE/'track'/f'{i:06d}';dest=view/'track'/f'{i:06d}'
            if src.is_dir() and not dest.exists():dest.symlink_to(src,target_is_directory=True)
        lm=matching(view,DATA)
    dump(base/'L0_baseline_metrics_srf.json',l0);dump(base/'L0_baseline_metrics_matching.json',lm)
    rows=[{'profile':'L0_baseline','variant':'A3_full_pt_nor','frame_count':n,'pose':l0['summary'],'matching':lm['summary'],'tracking_exit_code':0}]
    perframes={'L0_baseline':l0['per_frame']}
    for p in completed:
        run=base/'runs'/p;s=read(run/'metrics_srf.json');m=read(run/'metrics_matching.json')
        rows.append({'profile':p,'variant':'A3_full_pt_nor','frame_count':n,'pose':s['summary'],'matching':m['summary'],
            'tracking_exit_code':read(run/'tracker_exit.json')['exit_code']});perframes[p]=s['per_frame']
    dump(base/'summary_matrix.json',{'primary_pose_alignment':'first-frame SRF absolute; Han Eq 17-19','rows':rows})
    flat=[]
    for r in rows:
        for split in SPLITS:
            s=r['pose'][split];row={'profile':r['profile'],'split':split,'variant':r['variant'],'tracking_exit_code':r['tracking_exit_code']}
            for k,v in s.items():
                if isinstance(v,dict):row.update({f'{k}_{a}':b for a,b in v.items()})
                else:row[k]=v
            for stage in ['before_ransac','after_ransac','BA']:
                for k,v in r['matching'][stage][split].items():
                    if isinstance(v,dict):row.update({f'{stage}_{k}_{a}':b for a,b in v.items()})
                    else:row[f'{stage}_{k}']=v
            flat.append(row)
    csvtmp=base/'summary_matrix.csv.tmp'
    with csvtmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    csvtmp.replace(base/'summary_matrix.csv')
    plot(base,rows,perframes)

def plot(base,rows,perframes):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(17,11),constrained_layout=True);x=np.arange(len(rows));names=[r['profile'].split('_')[0] for r in rows]
    def getmatch(stage,key):return [r['matching'][stage]['all_frames'][key] for r in rows]
    for stage,style in [('after_ransac','-o'),('BA','--s')]:
        for key,label in [('correct_correspondence_rate','Precision'),('mismatch_rate','Mismatch')]:
            ax[0,0].plot(x,[100*v if v is not None else np.nan for v in getmatch(stage,key)],style,label=f'{stage} {label}')
    ax[0,0].set(title='A  Matching precision and mismatch',ylabel='Percent');ax[0,0].legend(fontsize=8)
    b=ax[0,1];b2=b.twinx()
    for stage,style in [('after_ransac','-o'),('BA','--s')]:
        b.plot(x,[v['mean'] for v in getmatch(stage,'inlier_count')],style,label=f'{stage} inliers')
        for key,label in [('spatial_coverage_hull_ratio','Hull'),('spatial_coverage_grid_ratio','4x4 Grid')]:
            b2.plot(x,[100*v for v in getmatch(stage,key)],style,label=f'{stage} {label}',alpha=.65)
    b.set(title='B  Inlier count and spatial coverage',ylabel='Mean correct inliers');b2.set_ylabel('Coverage (%)')
    handles,labels=b.get_legend_handles_labels();h2,l2=b2.get_legend_handles_labels();b.legend(handles+h2,labels+l2,fontsize=7)
    c=ax[1,0];c2=c.twinx()
    for split,color in zip(SPLITS,['black','tab:blue','tab:orange','tab:green']):
        vals=lambda k:[r['pose'][split][k]['mean'] for r in rows]
        c.plot(x,vals('abs_ER_deg'),'-o',color=color,label=f'{split} abs ER')
        c2.plot(x,vals('abs_EP'),'--x',color=color,label=f'{split} abs EP',alpha=.6)
    c.set(title='C  First-frame SRF absolute pose',ylabel='abs ER (degrees)');c2.set_ylabel('abs EP (radians + normalized translation)')
    handles,labels=c.get_legend_handles_labels();h2,l2=c2.get_legend_handles_labels();c.legend(handles+h2,labels+l2,fontsize=7)
    d=ax[1,1]
    for r in rows:
        fr=perframes[r['profile']];loss=r['pose']['all_frames']['tracking_loss_rate']['loss_abs_gt_15deg_pct']
        line=d.plot([v['frame_index'] for v in fr],[v['abs_ER_deg'] if v['abs_ER_deg'] is not None else np.nan for v in fr],label=f"{r['profile'].split('_')[0]} loss15={loss:.1f}%")[0]
        missing=[v['frame_index'] for v in fr if v['abs_ER_deg'] is None]
        if missing:d.scatter(missing,[16]*len(missing),marker='x',s=9,color=line.get_color())
    d.axhline(15,color='red',ls='--',label='15 degree loss threshold');d.set(title='D  Per-frame absolute rotation and tracking loss',xlabel='Frame index (approach from ~297 m to ~78 m)',ylabel='abs ER (degrees)');d.legend(fontsize=7)
    ranges=[v['gt_range_m'] for v in perframes['L0_baseline']];ticks=np.linspace(0,len(ranges)-1,min(5,len(ranges))).astype(int)
    top=d.secondary_xaxis('top');top.set_xticks(ticks,[f'{ranges[i]:.1f} m' for i in ticks]);top.set_xlabel('Ground-truth range')
    for a in [ax[0,0],b,c]:a.set_xticks(x,names);a.set_xlabel('Lighting level');a.grid(alpha=.25)
    d.grid(alpha=.25);fig.suptitle('Han et al. full baseline (PT + online NOR), identical A3 configuration')
    dest=base/'degradation_curves.png';fig.savefig(dest,dpi=240);plt.close(fig);assert dest.stat().st_size>10000

def main():
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--smoke20',action='store_true');g.add_argument('--full601',action='store_true');g.add_argument('--worker',type=Path)
    a=parser.parse_args()
    if a.worker:worker(a.worker);return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        n=20 if a.smoke20 else 601;base=OUT/'smoke20' if a.smoke20 else OUT;base.mkdir(parents=True,exist_ok=True)
        assert shutil.disk_usage('/').free>30*1024**3,'Need >30 GB free'
        before=tree_snapshot();dump(base/'bundlesdf_tree_before.json',before)
        done=[];profiles=PROFILES[:1] if a.smoke20 else PROFILES
        try:
            aggregate(base,n,done)
            for profile in profiles:
                stage=base/'stages'/profile;stage.mkdir(parents=True,exist_ok=True)
                data=base/'datasets'/profile;run=base/'runs'/profile
                try:
                    render(data,profile,n,stage);result=track(run,data,n,stage);evaluate(run,data,n,stage)
                    done.append(profile);aggregate(base,n,done)
                    marker(stage/'profile.complete.json',[run/'metrics_srf.json',run/'metrics_matching.json',data/'dataset_audit.json'])
                    verify_tree(before,base/'bundlesdf_tree_verification.json')
                    if a.smoke20:
                        sr=read(run/'metrics_srf.json');mm=read(run/'metrics_matching.json');s=sr['summary']['all_frames']
                        assert result['exit_code']==0 and s['valid_pose_count']==20
                        assert s['abs_ET']['mean']<.01 and all(mm['summary'][k]['all_frames']['correspondence_count']>0 for k in ['before_ransac','after_ransac','BA'])
                        dump(base/'smoke_verification.json',{'passed':True,'pose':s,'matching':mm['summary'],'plot_bytes':(base/'degradation_curves.png').stat().st_size})
                except Exception as e:
                    dump(stage/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
                    if a.smoke20:raise
                    # Rendering/IO failures are recorded; tracking failures already
                    # produce evaluated rows and never interrupt the next profile.
            dump(base/'pipeline_finished.json',{'completed_profiles':done,'expected_profiles':profiles,'all_completed':done==profiles})
        finally:verify_tree(before,base/'bundlesdf_tree_verification.json')

if __name__=='__main__':main()
