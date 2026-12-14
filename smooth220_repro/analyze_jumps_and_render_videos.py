"""Read-only audit of source data; all generated artifacts stay in videos/."""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
from pathlib import Path
import argparse,hashlib,itertools,json,re,subprocess,time
import cv2,numpy as np,OpenEXR
from scipy.signal import savgol_filter

ROOT=Path('/home/sun/\u4e0b\u8f7d/JUICE_CW_Dataset_Server_With_Scene_20261208')
PROJECT=ROOT/'smooth220_repro'; OUTPUT=PROJECT/'outputs'; OUT=OUTPUT/'lighting_stress/videos'
BASE=Path('/home/sun/Documents/Codex/2026-12-04/new-chat/JUICE_CW_Dataset_20261208_fov5p5_cpu4s/smooth220_rgbd_v1')
NAMES=['L0_baseline','L1_deep_space_contrast','L2_solar_overexposure','L3_orbital_sun_sweep','L4_extreme_glare_sweep','L5_eclipse_transition']
TITLES=['L0 BASELINE','L1 DEEP SPACE CONTRAST','L2 SOLAR OVEREXPOSURE','L3 ORBITAL SUN SWEEP','L4 EXTREME GLARE SWEEP','L5 ECLIPSE TRANSITION']
BIN=Path('/home/sun/.local/share/smooth220-repro/bin')
GREEN=(0,255,0); RED=(30,60,255); WHITE=(235,240,248); YELLOW=(0,220,255); BLUE=(255,185,65); MUTED=(155,168,186)
EDGES=[(i,j) for i in range(8) for j in range(i+1,8) if bin(i^j).count('1')==1]
cv2.setNumThreads(2)

def load_json(p):return json.loads(p.read_text())
def load_lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def image(p,gray=False):
 a=cv2.imread(str(p),0 if gray else 1)
 if a is None:raise FileNotFoundError(str(p))
 return a
def project(points,T,K):
 c=np.asarray(points)@T[:3,:3].T+T[:3,3]
 assert np.all(c[:,2]>0)
 q=c@K.T
 return q[:,:2]/q[:,2,None]
def mask_points(d,i):
 y,x=np.where(image(d/'mask_png'/f'mask_{i:06d}.png',True)>0)
 return x,y
def stats(v):return dict(zip(['mean','median','p95','max'],map(float,[np.mean(v),np.median(v),np.percentile(v,95),np.max(v)])))

def geometry(levels):
 d=levels[0];points=[];samples=[]
 for i in [0,100,200,300,400,500,600]:
  x,y=mask_points(BASE,i);ch=OpenEXR.File(str(BASE/d['labels'][i]['depth'])).channels()
  key=next((k for k in ch if 'depth' in k.lower() or k.lower()=='z'),next(iter(ch)))
  z=ch[key].pixels
  if z.ndim==3:z=z[:,:,0]
  z=z[y,x];valid=np.isfinite(z)&(z>0)&(z<1000);x=x[valid];y=y[valid];z=z[valid];K=d['K']
  c=np.stack([(x-K[0,2])/K[0,0]*z,(y-K[1,2])/K[1,1]*z,z,np.ones(len(z))],1)
  q=(c@np.linalg.inv(d['gt'][i]).T)[:,:3];points.append(q);samples.append({'frame':i,'valid_foreground_points':len(q),'exr_channel':key})
 p=np.concatenate(points);robust=np.percentile(p,[.2,99.8],axis=0);raw=np.array([p.min(0),p.max(0)])
 obj=OUTPUT/'exp1_ablation/gt_osiris.obj'
 v=np.array([[float(x) for x in s.split()[1:4]] for s in obj.open() if s.startswith('v ')])
 obj_bounds=np.array([v.min(0),v.max(0)])
 # export_osiris_gt_mesh.py uses Blender's OBJ defaults: -Z forward, Y up.
 # OBJ (x,y,z) = target (x,z,-y); invert before computing target-frame AABB.
 v=v[:,[0,2,1]]*np.array([1,-1,1])
 mesh_bounds=np.array([v.min(0),v.max(0)])
 # Mesh is accepted only if dimensions, center and backprojected surface support agree.
 ratio=np.ptp(v,axis=0)/(raw[1]-raw[0]);center_delta=np.abs(mesh_bounds.mean(0)-raw.mean(0))
 mesh_applicable=bool(np.all((ratio>.75)&(ratio<1.35)) and np.all(center_delta<.25))
 bounds=mesh_bounds if mesh_applicable else robust
 corners=np.array(list(itertools.product(*zip(bounds[0],bounds[1]))))
 checks=[]
 for level in levels:
  for i in [0,150,300,450,600]:
   uv=project(corners,level['gt'][i],level['K']);lo=uv.min(0);hi=uv.max(0);x,y=mask_points(level['dataset'],i)
   coverage=float(np.mean((x>=lo[0])&(x<=hi[0])&(y>=lo[1])&(y<=hi[1])))
   ratios=(hi-lo)/np.array([x.max()-x.min(),y.max()-y.min()])
   check={'level':level['name'],'frame':i,'mask_coverage':coverage,'width_ratio':float(ratios[0]),'height_ratio':float(ratios[1]),'projected_envelope_px':[lo.tolist(),hi.tolist()]}
   assert coverage>=.95,check
   assert np.all((ratios>=1)&(ratios<=1.6)),check
   if i==0:
    delta=float(np.max(np.abs(uv-project(corners,level['aligned'][i],level['K']))));check['frame0_max_abs_projection_delta_px']=delta;assert delta<1e-4,check
   checks.append(check)
 return corners,{'target_frame':'Osiris_Target_Frame; target_to_camera_opencv maps target meters to OpenCV camera meters','backprojection_frames':samples,'raw_depth_bounds_m':raw.tolist(),'robust_0p2_99p8_bounds_m':robust.tolist(),'gt_obj_path':str(obj),'gt_obj_export_bounds_m':obj_bounds.tolist(),'obj_to_target_transform':'target_xyz = (obj_x, -obj_z, obj_y); Blender default OBJ export axis conversion, confirmed by export_osiris_gt_mesh.py and metric depth extents','gt_obj_target_bounds_m':mesh_bounds.tolist(),'mesh_to_depth_dimension_ratio':ratio.tolist(),'mesh_center_delta_m':center_delta.tolist(),'mesh_applicable':mesh_applicable,'selected_method':'Exact target-frame mesh vertex min/max validated against metric EXR backprojection' if mesh_applicable else '0.2-99.8 percentile metric EXR backprojection','bounds_m':bounds.tolist(),'dimensions_m':(bounds[1]-bounds[0]).tolist(),'checks':checks}

def keyframe_audit(run,er):
 track=run/'track';first_seen={};snapshots=[];nerf=[]
 for i in range(601):
  p=track/f'{i:06d}'/'keyframes.yml'
  if p.exists():
   ids=[int(x) for x in re.findall(r'^keyframe_(\d+):',p.read_text(),re.M)]
   for k in ids:first_seen.setdefault(k,i)
   if 300<=i<=380:snapshots.append({'snapshot_frame':i,'keyframes_300_380':[k for k in ids if 300<=k<=380]})
  p=track/f'{i:06d}'/'nerf_frames.txt'
  if p.exists():
   ids=[int(x) for x in re.findall(r'^\s*(\d+)\s*$',p.read_text(),re.M)]
   nerf.append({'snapshot_frame':i,'frames':ids,'path':str(p)})
 promoted=[{'frame':k,'first_seen_snapshot':first_seen[k],'abs_ER_deg':float(er[k]),'first_nerf_snapshot':next((r['snapshot_frame'] for r in nerf if k in r['frames']),None)} for k in sorted(first_seen) if 300<=k<=380]
 return {'all_keyframes':sorted(first_seen),'promoted_300_380':promoted,'snapshots_300_380':snapshots,'nerf_snapshots':[r for r in nerf if 300<=r['snapshot_frame']<=430],'interpretation':'Keyframe YAML proves pool membership; nerf_frames.txt proves listed input to online NeRF, not causal proof of drift amplification.'}

def prepare():
 levels=[]
 for n,title in zip(NAMES,TITLES):
  d=BASE if n==NAMES[0] else OUTPUT/'lighting_stress/datasets'/n
  run=OUTPUT/'exp1_ablation/runs_optimized/A3_full_pt_nor' if n==NAMES[0] else OUTPUT/'lighting_stress/runs'/n
  labels=load_lines(d/'pose_labels.jsonl');assert [x['frame_index'] for x in labels]==list(range(601))
  gt=np.array([x['target_to_camera_opencv'] for x in labels]);K=np.array(load_json(d/'render_manifest.json')['camera']['K'])
  metric=load_json(run/'metrics_srf.json');fr=metric['per_frame'];assert [x['frame_index'] for x in fr]==list(range(601))
  er=np.array([x['abs_ER_deg'] for x in fr]);rel=np.zeros(601)
  for r in metric['relative_per_pair']:assert r['to_frame']==r['from_frame']+1;rel[r['to_frame']]=r['rel_ER_deg']
  scale=float(load_json(run/'video/scale.json')['meters_per_unit']);est=np.array([np.loadtxt(run/'track/ob_in_cam'/f'{i:06d}.txt') for i in range(601)]);est[:,:3,3]*=scale
  aligned=est@np.linalg.inv(est[0])@gt[0]
  # Independently check the pose used for drawing against the published metric series.
  dd=np.einsum('nji,njk->nik',aligned[:,:3,:3],gt[:,:3,:3]);sk=np.stack([dd[:,2,1]-dd[:,1,2],dd[:,0,2]-dd[:,2,0],dd[:,1,0]-dd[:,0,1]],1)
  calc=np.degrees(np.arctan2(np.linalg.norm(sk,axis=1)/2,np.clip((np.trace(dd,axis1=1,axis2=2)-1)/2,-1,1)))
  assert np.max(np.abs(calc-er))<1e-6,(n,np.max(np.abs(calc-er)))
  schedule=load_lines(d/'lighting_schedule.jsonl') if (d/'lighting_schedule.jsonl').exists() else None
  kf=keyframe_audit(run,er)
  levels.append(dict(name=n,title=title,dataset=d,run=run,labels=labels,gt=gt,K=K,aligned=aligned,er=er,rel=rel,terr=np.array([x['abs_t_err_m'] for x in fr])*100,ranges=np.array([x['gt_range_m'] for x in fr]),schedule=schedule,keyframes=kf))
 return levels

def analyze(level):
 er=level['er'];rel=level['rel'];delta=np.abs(np.diff(er));trigger=np.where((rel[1:]>=2)|(delta>=1.5))[0]+1;groups=[]
 for x in trigger:
  if not groups or x-groups[-1][-1]>5:groups.append([int(x)])
  else:groups[-1].append(int(x))
 events=[]
 for g in groups:
  s,e=g[0],g[-1];before=float(np.mean(er[max(0,s-3):s]));after=float(er[min(600,e+15)])
  events.append(dict(frame_start=s,frame_end=e,trigger_frames=g,range_m_start=float(level['ranges'][s]),abs_ER_before=before,abs_ER_peak=float(np.max(er[s:e+1])),max_rel_ER=float(np.max(rel[s:e+1])),abs_ER_after_5=float(er[min(600,e+5)]),abs_ER_after_15=after,abs_ER_after_50=float(er[min(600,e+50)]),abs_ER_final_600=float(er[600]),status='RECOVERED' if after<=before+1 else 'PERMANENT_STEP_BIAS',nearby_keyframe_promotions=[r for r in level['keyframes']['promoted_300_380'] if s-5<=r['frame']<=e+50]))
 return {'source_metrics':str(level['run']/'metrics_srf.json'),'rel_ER_deg':stats(rel[1:]),'adjacent_abs_ER_change_fraction':{'lt_0p5_deg':float(np.mean(delta<.5)),'ge_1p5_deg':float(np.mean(delta>=1.5)),'ge_3p0_deg':float(np.mean(delta>=3))},'events':events,'keyframe_audit':level['keyframes']}

def text(a,s,xy,scale=.5,color=WHITE,thick=1):cv2.putText(a,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)
def panel(a,x0,y0,x1,y1,opacity=.85):
 roi=a[y0:y1,x0:x1];roi[:]=np.round(roi*(1-opacity)+np.array([20,16,12])*opacity).astype(np.uint8)
def dashed(a,p,q,color,thick=1,dash=7):
 p=np.array(p,float);q=np.array(q,float);length=np.linalg.norm(q-p)
 if length<1:return
 for s in np.arange(0,length,dash*2):cv2.line(a,tuple(np.rint(p+(q-p)*s/length).astype(int)),tuple(np.rint(p+(q-p)*min(s+dash,length)/length).astype(int)),color,thick,cv2.LINE_AA)

def overlay(a,level,i,M,corners):
 def uv(pts,T):return project(pts,T,level['K'])@M[:,:2].T+M[:,2]
 # Draw estimate first, GT second: exact frame-zero overlap stays visibly green.
 for T,color,isgt in [(level['aligned'][i],RED,False),(level['gt'][i],GREEN,True)]:
  q=uv(corners,T);q=np.rint(np.clip(q,-10000,10000)).astype(int)
  for j,k in EDGES:cv2.line(a,tuple(q[j]),tuple(q[k]),color,2,cv2.LINE_AA)
  for p in q:cv2.circle(a,tuple(p),2,color,-1,cv2.LINE_AA)
  triad=uv(np.vstack([np.zeros(3),np.eye(3)*.55]),T)
  for k in range(1,4):
   p0,p1=triad[0],triad[k]
   if isgt:dashed(a,p0,p1,[GREEN,BLUE,YELLOW][k-1],1,4)
   else:cv2.line(a,tuple(np.rint(p0).astype(int)),tuple(np.rint(p1).astype(int)),RED,2,cv2.LINE_AA)
   if not isgt:text(a,'XYZ'[k-1],tuple((p1+3).astype(int)),.32,RED)

def plot(a,level,i,rect,detail=False):
 x0,y0,w,h=rect;panel(a,x0,y0,x0+w,y0+h,.9)
 l=x0+(48 if detail else 35);r=x0+w-18;top=y0+(40 if detail else 23);bottom=y0+h-(32 if detail else 18);ymax=14.
 def xy(xs,ys):return np.stack([l+(r-l)*np.asarray(xs)/600,bottom-(bottom-top)*np.clip(ys,0,ymax)/ymax],1).round().astype(np.int32)
 for y in ([0,5,10,14] if detail else [0,10,14]):
  pos=int(round(bottom-(bottom-top)*y/ymax));dashed(a,(l,pos),(r,pos),(65,75,90) if y!=10 else (50,150,205),1,5);text(a,str(y),(x0+8,pos+4),.37,MUTED)
 cv2.line(a,(l,top),(l,bottom),MUTED,1);cv2.line(a,(l,bottom),(r,bottom),MUTED,1)
 if detail:
  text(a,'ABS ER (deg)',(x0+18,y0+23),.48,RED);text(a,'REL ER',(x0+205,y0+23),.48,BLUE);text(a,'| keyframe',(x0+350,y0+23),.43,GREEN)
  cv2.polylines(a,[xy(np.arange(601),level['er'])],False,RED,2,cv2.LINE_AA)
  cv2.polylines(a,[xy(np.arange(601),level['rel'])],False,BLUE,1,cv2.LINE_AA)
  for k in level['keyframes']['all_keyframes']:
   x=int(l+(r-l)*k/600);cv2.line(a,(x,bottom+2),(x,bottom+9),GREEN,1)
  for k in [0,150,300,450,600]:text(a,str(k),(int(l+(r-l)*k/600)-10,bottom+25),.38,MUTED)
 else:text(a,'ABS ER  |  0-600 frames',(x0+52,y0+16),.36,WHITE);cv2.polylines(a,[xy(np.arange(i+1),level['er'][:i+1])],False,RED,2,cv2.LINE_AA)
 x=int(l+(r-l)*i/600);cv2.line(a,(x,top),(x,bottom),WHITE,1,cv2.LINE_AA);p=tuple(xy([i],[level['er'][i]])[0]);cv2.circle(a,p,3,WHITE,-1,cv2.LINE_AA)

def tile(level,i,source,corners,mini=True):
 cx,cy,h=level['crops'][i];s=640/(2*h);M=np.array([[s,0,320-s*cx],[0,s,320-s*cy]])
 a=cv2.warpAffine(source,M,(640,640),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 overlay(a,level,i,M,corners);panel(a,0,0,640,95,.88)
 text(a,level['title'],(15,23),.59,WHITE,1)
 er=level['er'][i];color=WHITE if er<5 else YELLOW if er<10 else RED
 text(a,f"F{i:03d} | {level['ranges'][i]:.1f}m | ER:{er:.2f} deg",(15,49),.52,color)
 text(a,f"dER:{level['rel'][i]:.2f} deg | t:{level['terr'][i]:.2f}cm",(15,74),.5,WHITE)
 if level['rel'][i]>=2:
  cv2.rectangle(a,(535,30),(630,57),RED,-1);text(a,'[JUMP]',(541,50),.5,(255,255,255),1)
 panel(a,9,100,323,130,.84);text(a,'GT (Green)',(17,121),.48,GREEN);text(a,'vs Est (Red)',(151,121),.48,RED)
 if mini:plot(a,level,i,(0,544,640,96))
 else:
  panel(a,0,610,640,640,.85);text(a,'Target-frame AABB | frame-0 SRF aligned',(15,631),.46,MUTED)
 return a

def context(level,i,source,corners):
 a=np.zeros((360,640,3),np.uint8);s=360/1024;M=np.array([[s,0,140],[0,s,0]])
 a=cv2.warpAffine(source,M,(640,360),flags=cv2.INTER_AREA);overlay(a,level,i,M,corners)
 panel(a,0,0,640,61,.87);text(a,'FULL FRAME CONTEXT',(14,23),.52,WHITE)
 if level['schedule']:
  row=level['schedule'][i];s=f"Sun: {row['sun_energy']:.3f} | fill: {row['fill_energy']:.4f}"
 else:s='Original audited L0 lighting'
 text(a,s,(14,48),.45,YELLOW)
 if level['schedule']:
  v=level['schedule'][i].get('sun_direction_lvlh');panel(a,0,331,640,360,.85)
  if v:text(a,'Sun LVLH: '+', '.join(f'{x:+.2f}' for x in v),(14,351),.43,MUTED)
 return a

class Encoder:
 def __init__(self,path,w,h):
  self.path=path;self.log=path.with_suffix('.ffmpeg.log').open('w')
  self.proc=subprocess.Popen([str(BIN/'ffmpeg'),'-y','-hide_banner','-loglevel','warning','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','20','-i','pipe:0','-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','20','-preset','medium','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=self.log)
 def write(self,a):self.proc.stdin.write(np.ascontiguousarray(a).tobytes())
 def close(self):
  self.proc.stdin.close();code=self.proc.wait();self.log.close();assert code==0,(self.path,code)

def verify():
 result=[]
 for name in ['all_levels_2x3_bbox_overlay']+[n+'_bbox' for n in NAMES]:
  p=OUT/(name+'.mp4');r=json.loads(subprocess.check_output([str(BIN/'ffprobe'),'-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,width,height,nb_frames,nb_read_frames,r_frame_rate,duration:format=duration','-of','json',str(p)]));s=r['streams'][0]
  assert s['codec_name']=='h264' and s['pix_fmt']=='yuv420p' and int(s['nb_read_frames'])==601 and int(s['nb_frames'])==601 and abs(float(s['duration'])-30.05)<.01 and s['r_frame_rate']=='20/1',r
  expected=(1920,1280) if name.startswith('all_levels') else (1280,640);assert (s['width'],s['height'])==expected
  result.append({'filename':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'ffprobe':r})
 (OUT/'video_verification.json').write_text(json.dumps(result,indent=2)+'\n');return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--audit-only',action='store_true');ap.add_argument('--verify-only',action='store_true');args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 if args.verify_only:print(json.dumps(verify(),indent=2));return
 start=time.time();levels=prepare();corners,geom=geometry(levels)
 audit={'definitions':{'jump_trigger':'relative ER >=2 deg OR absolute adjacent absolute-ER change >=1.5 deg; destination frame indices','event_merge':'trigger frames separated by <=5 frame indices belong to one event','abs_ER_before':'mean frames start-3 through start-1','abs_ER_peak':'maximum within inclusive event start/end','after_offsets':'single samples at event_end + 5/15/50, capped at 600','status':'RECOVERED iff after_15 <= before+1 deg; PERMANENT_STEP_BIAS is the requested operational label, not proof of indefinite persistence','range_m_start':'norm of GT target-to-camera translation, consistent with metrics_srf','relative_frame_0':'no prior pair; HUD displays zero'},'geometry':geom,'levels':{l['name']:analyze(l) for l in levels}}
 (OUT/'jump_recovery_analysis.json').write_text(json.dumps(audit,indent=2)+'\n')
 print('GEOMETRY',json.dumps(geom),flush=True)
 for l in levels:print('EVENTS',l['name'],json.dumps(audit['levels'][l['name']]['events']),flush=True)
 for l in levels:
  q=np.array([project(corners,T,l['K']) for T in l['gt']]);lo=q.min(1);hi=q.max(1);c=(lo+hi)/2;h=np.clip(1.25*np.max(hi-lo,axis=1),110,512);l['crops']=savgol_filter(np.column_stack([c,h]),15,2,axis=0,mode='interp');l['crops'][:,2]=np.clip(l['crops'][:,2],110,512)
 sheet=np.vstack([np.hstack([tile(levels[k],i,image(levels[k]['dataset']/levels[k]['labels'][i]['image']),corners) for i in [0,150,330,360,600]]) for k in [0,4]])
 assert cv2.imwrite(str(OUT/'bbox_verify_keyframes.png'),sheet)
 if args.audit_only:return
 enc=[Encoder(OUT/'all_levels_2x3_bbox_overlay.mp4',1920,1280)]+[Encoder(OUT/(l['name']+'_bbox.mp4'),1280,640) for l in levels]
 try:
  for i in range(601):
   tiles=[]
   for k,l in enumerate(levels):
    src=image(l['dataset']/l['labels'][i]['image']);t=tile(l,i,src,corners);tiles.append(t)
    left=tile(l,i,src,corners,False);right=np.zeros((640,640,3),np.uint8);right[:360]=context(l,i,src,corners);plot(right,l,i,(0,360,640,280),True)
    enc[k+1].write(np.hstack([left,right]))
   enc[0].write(np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]))
   if i%20==0:print(f'RENDER {i}/600 elapsed={time.time()-start:.1f}s',flush=True)
 finally:
  for e in enc:e.close()
 result=verify();print('VERIFIED',json.dumps([{k:r[k] for k in ['filename','bytes','sha256']} for r in result]),flush=True)
if __name__=='__main__':main()
