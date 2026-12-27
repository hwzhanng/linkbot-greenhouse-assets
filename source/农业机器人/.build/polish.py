from base import *
def finish_surfaces():
    for m in bpy.data.materials:
        if not m.use_nodes:continue
        if m.name.startswith('Pericarp'):
            b=m.node_tree.nodes.get('Principled BSDF');uv=next(n for n in m.node_tree.nodes if n.type=='TEX_COORD').outputs['Generated']
            color=b.inputs['Base Color'].links[0].from_socket
            # Small epidermal flecks are sparse and merge into the base colour at normal viewing distance.
            vor=node(m,'ShaderNodeTexVoronoi');vor.inputs['Scale'].default_value=123;link(m,uv,vor.inputs[0])
            pin=ramp(m,vor.outputs['Distance'],[(.046,(.55,.55,.55)),(.16,(0,0,0))])
            gate=ramp(m,noise(m,uv,21,2),[(.44,(.09,.09,.09)),(.59,(1,1,1))])
            mx=node(m,'ShaderNodeMixRGB');link(m,calc(m,'MULTIPLY',pin,gate),mx.inputs[0]);link(m,color,mx.inputs[1])
            green=any(w in m.name for w in ['green','Immature'])
            mx.inputs[2].default_value=rgba((.44,.46,.17) if green else (.61,.215,.073))
            coarse=noise(m,uv,8.7,3);tone=ramp(m,coarse,[(.27,(.65,.65,.65)),(.65,(1,1,1))])
            mod=node(m,'ShaderNodeMixRGB');mod.blend_type='MULTIPLY';mod.inputs[0].default_value=.82;link(m,mx.outputs[0],mod.inputs[1]);link(m,tone,mod.inputs[2]);link(m,mod.outputs[0],b.inputs['Base Color'])
            b.inputs['Coat Weight'].default_value=.22;b.inputs['Coat Roughness'].default_value=.19
        if m.name.startswith('Leaflet '):
            b=m.node_tree.nodes.get('Principled BSDF')
            info=node(m,'ShaderNodeObjectInfo')
            rr=ramp(m,info.outputs['Random'],[(.10,(.73,.82,.70)),(.91,(1.06,1.03,.92))])
            col=b.inputs['Base Color'].links[0].from_socket
            mult=node(m,'ShaderNodeMixRGB');mult.blend_type='MULTIPLY';mult.inputs[0].default_value=.81;link(m,col,mult.inputs[1]);link(m,rr,mult.inputs[2]);link(m,mult.outputs[0],b.inputs['Base Color'])
            ts=next(n for n in m.node_tree.nodes if n.type=='BSDF_TRANSLUCENT')
            link(m,mult.outputs[0],ts.inputs[0])
            mp=next(n for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and 'relief' in n.image.name)
            rough=ramp(m,mp.outputs[0],[(.27,(.45,.45,.45)),(.71,(.75,.75,.75))]);link(m,rough,b.inputs['Roughness'])
def house_light():
    s=bpy.context.scene;s.view_settings.exposure=.55;s.view_settings.look='AgX - Medium High Contrast'
    sun=bpy.data.objects['Sun | through the east curtain'];sun.location=(3.7,-3.4,5.5);point(sun,(-.2,-.38,0));sun.data.energy=3.75;sun.data.angle=math.radians(3.4);sun.data.color=(1,.881,.712)
    # A long bounce from the aisle lifts the front of the target without adding hard shadows.
    photo=bpy.data.collections.get('05 • Cameras and daylight')
    area('Aisle reflector | picking station',(.53,-4.87,1.84),(-.75,-4.05,.95),48,.51,(1,.97,.90),photo,'RECTANGLE',1.36)
    # Keep foreground relief visible under the diffuse roof.
    base_world=s.world.node_tree.nodes.get('Background');base_world.inputs[1].default_value=.49
def cam_pose(o,src,aim,focus,lens=56,stop=7):
    hero=next(a for a in bpy.data.objects if a.name.startswith('R03-P04 |'))
    f=lambda p:hero.matrix_world@V(p)
    o.location=f(src);point(o,f(aim));o.data.lens=lens;o.data.dof.use_dof=True;o.data.dof.focus_distance=(f(focus)-o.location).length;o.data.dof.aperture_fstop=stop
def wide_pose(o):
    o.location=(1.66,-6.98,2.52);point(o,(-.44,1.36,1.42));o.data.lens=21

