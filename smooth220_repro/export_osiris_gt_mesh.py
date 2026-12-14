"""Export Osiris target hierarchy from the exact packed Blender source scene."""
import argparse,sys
from pathlib import Path
import bpy
raw=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args(raw)
t=bpy.data.objects.get('Osiris_Target_Frame')
if t is None:raise RuntimeError('Osiris_Target_Frame missing from source blend')
objs=[o for o in t.children_recursive if o.type=='MESH']+([t] if t.type=='MESH' else [])
if not objs:raise RuntimeError('No mesh descendants under Osiris_Target_Frame')
for o in bpy.context.selected_objects:o.select_set(False)
for o in objs:o.select_set(True)
bpy.context.view_layer.objects.active=objs[0]
a.output.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.obj_export(filepath=str(a.output),export_selected_objects=True,export_materials=False,apply_modifiers=True)
print(f'Exported {len(objs)} target mesh objects to {a.output}',flush=True)