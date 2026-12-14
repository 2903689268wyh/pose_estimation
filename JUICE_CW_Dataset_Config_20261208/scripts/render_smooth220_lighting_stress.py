"""Render the approved dynamic lighting stress profiles on the smooth220 camera path.
Run on Ubuntu: blender -b <source blend> --python this_file -- --preview-only
"""
from __future__ import annotations
import argparse,csv,json,math,os,subprocess,sys
from pathlib import Path
import numpy as np

ROOT=Path('/home/sun')/'\u4e0b\u8f7d'/'JUICE_CW_Dataset_Server_With_Scene_20261208'
DATA=Path('/home/sun/Documents/Codex/2026-12-04/new-chat')/'JUICE_CW_Dataset_20261208_fov5p5_cpu4s'/'smooth220_rgbd_v1'
SCRIPT_DIR=ROOT/'JUICE_CW_Dataset_Config_20261208'/'scripts'
AUX_DIR=Path('/home/sun/Documents/Codex/2026-12-04/new-chat')/'JUICE_CW_Dataset_20261208_fov5p5_cpu4s'/'scripts'
OUT=ROOT/'smooth220_repro'/'outputs'/'lighting_stress'
PREVIEW=ROOT/'smooth220_repro'/'outputs'/'lighting_preview'
FRAMES=[0,150,300,450,600]
PROFILES=('L1_deep_space_contrast','L2_solar_overexposure','L3_orbital_sun_sweep','L4_extreme_glare_sweep','L5_eclipse_transition')
SUN0=None
def args():
 raw=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
 p=argparse.ArgumentParser();p.add_argument('--preview-only',action='store_true');p.add_argument('--profile',choices=PROFILES);p.add_argument('--output-dir',type=Path);p.add_argument('--compose-only',action='store_true');p.add_argument('--max-frames',type=int);return p.parse_args(raw)
def params(level,s,frame):
 angle=0.;
 if level==1: sun=3+3*s;fill=1.25*(1-s)+.05*s
 elif level==2: sun=3+15*s**1.5;fill=.05
 elif level==3: sun=4+8*s;fill=.08;angle=math.radians(120*s)
 elif level==4: sun=5+25*s**1.5;fill=.02;angle=math.radians(90*s)
 else:
  angle=math.radians(2*math.sin(frame/600*math.pi))
  if frame<200:sun=10.;fill=.05
  elif frame<220:
   q=(frame-200)/20;q=q*q*(3-2*q);sun=10*(1-q)+.85*q;fill=.05*(1-q)+.25*q
  elif frame<330:sun=.85;fill=.25
  elif frame<350:
   q=(frame-330)/20;q=q*q*(3-2*q);sun=.85*(1-q)+22*q;fill=.25*(1-q)+.05*q
  else:sun=22.;fill=.05
 direction=Quaternion(Vector((0,0,1)),angle)@SUN0
 return float(sun),float(fill),direction

def set_level(level,s,frame):
 sun,fill,direction=params(level,s,frame)
 key=bpy.data.objects.get('Sunlight_Key');earth=bpy.data.objects.get('Earthshine_Fill_Assumption')
 if key is None or earth is None: raise RuntimeError('Expected Sunlight_Key and Earthshine_Fill_Assumption from exact smooth220 scene setup')
 key.data.energy=sun;earth.data.energy=fill
 key.rotation_mode='QUATERNION';key.rotation_quaternion=(-direction).to_track_quat('-Z','Y')
 earth.rotation_mode='QUATERNION';earth.rotation_quaternion=direction.to_track_quat('-Z','Y')
 return sun,fill,tuple(float(x) for x in direction)
def setup_device(scene):
 scene.render.engine='CYCLES';scene.cycles.samples=16;scene.cycles.use_denoising=True
 prefs=bpy.context.preferences.addons['cycles'].preferences
 for device in ('OPTIX','CUDA'):
  try:
   prefs.compute_device_type=device;prefs.refresh_devices()
   found=[d for d in prefs.devices if d.type==device]
   if found:
    for d in prefs.devices:d.use=d in found
    scene.cycles.device='GPU';return device
  except Exception as e: print(f'GPU {device} unavailable: {e}',flush=True)
 raise RuntimeError('Cycles found neither OptiX nor CUDA GPU; refusing CPU render')
def run_render(preview, profile, outdir, max_frames=None):
 global bpy,Quaternion,Vector,aux,SUN0
 import bpy
 from mathutils import Quaternion,Vector
 SUN0=Vector((0.57,-0.62,0.54)).normalized()
 sys.path.insert(0,str(AUX_DIR));import render_cw_dataset_aux as aux
 manifest=json.loads((DATA/'render_manifest.json').read_text())
 blend=Path(manifest['source_blend'])
 if bpy.data.filepath and Path(bpy.data.filepath).resolve()!=blend.resolve():print('Using loaded Blender source',bpy.data.filepath)
 csvpath=Path(manifest['trajectory_csv']);rows=aux.read_trajectory(csvpath)
 scene=bpy.context.scene
 observer,target,camera,inverse_bisector,midpoint=aux.prepare_models(scene)
 cfg=type('Args',(),{'engine':'cycles','device':'cpu','samples':16})()
 aux.configure_render(scene,camera,int(manifest['camera']['resolution_px'][0]),float(manifest['camera']['full_fov_deg']),cfg)
 device=setup_device(scene);print('Cycles GPU device:',device,flush=True)
 all_levels=([PROFILES.index(profile)+1] if profile else range(1,6)) if preview else [PROFILES.index(profile)+1]
 for level in all_levels:
  name=PROFILES[level-1];folder=PREVIEW/name if preview else outdir
  (folder/'frames').mkdir(parents=True,exist_ok=True)
  inds=FRAMES if preview else list(range(len(rows) if max_frames is None else min(len(rows),max_frames)))
  schedule=[]
  for index in inds:
   time_s,observer_xyz=rows[index]
   aux.position_models(observer,target,observer_xyz,time_s,float(manifest['target_motion']['along_track_acceleration_m_s2']),float(manifest['target_motion']['spin_rate_deg_s']),inverse_bisector,midpoint)
   label=json.loads((DATA/'pose_labels.jsonl').read_text().splitlines()[index]);distance=float(label['range_m']);s=max(0.,min(1.,(300.-distance)/(300.-77.)))
   en,fill,dirvec=set_level(level,s,index)
   scene.frame_set(index+1);bpy.context.view_layer.update()
   path=folder/'frames'/f'frame_{index:06d}.png';scene.render.filepath=str(path);scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8'
   bpy.ops.render.render(write_still=True)
   schedule.append({'frame_index':index,'range_m':distance,'approach_progress_s':s,'sun_energy':en,'fill_energy':fill,'sun_direction_lvlh':dirvec,'gpu':device})
   print(f'{name} frame {index}/600 range={distance:.3f} sun={en:.3f}',flush=True)
  schedfile=folder/'lighting_schedule.jsonl';schedfile.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in schedule))
  if not preview:
   # Link immutable audited RGB-D metadata and auxiliary directories.
   for entry in ('depth_exr','depth_png_5mm','mask_png','masks','pose_labels.jsonl','render_manifest.json'):
    target_path=folder/entry
    if target_path.exists() or target_path.is_symlink():raise FileExistsError(target_path)
    target_path.symlink_to(DATA/entry,target_is_directory=(DATA/entry).is_dir())
  print('Completed profile',name,flush=True)
 if preview:
  py='/home/sun/.local/share/smooth220-repro/bin/python'
  subprocess.run([py,str(Path(__file__).resolve()),'--compose-only'],check=True)

def compose():
 import cv2
 hcell,wcell=390,420;grid=np.zeros((6*hcell,5*wcell,3),np.uint8);statistics={}
 labels=json.loads((DATA/'render_manifest.json').read_text());pose={}
 for line in (DATA/'pose_labels.jsonl').read_text().splitlines():
  x=json.loads(line);pose[int(x['frame_index'])]=x
 names=['L0_baseline',*PROFILES]
 for row,name in enumerate(names):
  for col,idx in enumerate(FRAMES):
   if row==0:img=cv2.imread(str(DATA/'frames'/f'frame_{idx:06d}.png'))
   else:img=cv2.imread(str(PREVIEW/name/'frames'/f'frame_{idx:06d}.png'))
   if img is None:raise FileNotFoundError(f'{name} frame {idx}')
   img=cv2.resize(img,(wcell,hcell-40),interpolation=cv2.INTER_AREA)
   y=row*hcell;x=col*wcell;grid[y:y+hcell-40,x:x+wcell]=img
   d=float(pose[idx]['range_m']);sun=3.0 if row==0 else json.loads((PREVIEW/name/'lighting_schedule.jsonl').read_text().splitlines()[col])['sun_energy']
   cv2.putText(grid,f'{name} | frame {idx}',(x+6,y+hcell-24),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1,cv2.LINE_AA)
   cv2.putText(grid,f'{d:.1f} m | sun {sun:.2f}',(x+6,y+hcell-7),cv2.FONT_HERSHEY_SIMPLEX,.42,(200,220,255),1,cv2.LINE_AA)
   if row not in statistics:statistics[row]={'level':name,'foreground_brightness_mean':[],'foreground_saturated_pixel_ratio_gt250':[]}
   mask=cv2.imread(str(DATA/'mask_png'/f'mask_{idx:06d}.png'),cv2.IMREAD_UNCHANGED);mask=(mask.max(2) if mask.ndim==3 else mask)>0
   original=cv2.imread(str(DATA/'frames'/f'frame_{idx:06d}.png')) if row==0 else cv2.imread(str(PREVIEW/name/'frames'/f'frame_{idx:06d}.png'))
   pix=original[mask];gray=cv2.cvtColor(pix.reshape(-1,1,3),cv2.COLOR_BGR2GRAY).ravel()
   statistics[row]['foreground_brightness_mean'].append(float(gray.mean()) if len(gray) else 0.)
   statistics[row]['foreground_saturated_pixel_ratio_gt250'].append(float(np.any(pix>250,axis=1).mean()) if len(pix) else 0.)
 PREVIEW.mkdir(parents=True,exist_ok=True);dest=PREVIEW/'lighting_preview_grid.png'
 cv2.imwrite(str(dest),grid)
 stats={v['level']:{'mean_foreground_brightness':float(np.mean(v['foreground_brightness_mean'])),'mean_foreground_saturated_pixel_ratio_gt250':float(np.mean(v['foreground_saturated_pixel_ratio_gt250'])),'per_preview_brightness':v['foreground_brightness_mean'],'per_preview_saturated_ratio':v['foreground_saturated_pixel_ratio_gt250']} for v in statistics.values()}
 (PREVIEW/'lighting_preview_stats.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps({'grid':str(dest),'stats':stats},indent=2))
def main():
 a=args()
 if a.compose_only:compose();return
 if a.output_dir:out=a.output_dir
 elif a.profile:out=OUT/a.profile
 else:out=None
 if not a.preview_only and not a.profile:raise SystemExit('Use --preview-only or --profile PROFILE --output-dir DIR')
 run_render(a.preview_only,a.profile,out,a.max_frames)
if __name__=='__main__':main()