"""チェイス→ワイヤー戦闘の描画。 blender -b --factory-startup --python wire/render_wire.py -- --frames 0-23 --out out --samples 16 --res 960x540 --motions DIR
動きの正本: plan/story.py(2人の足元・向き・ポーズ・ワイヤー)、plan/world.py(車・トラック)。カット: plan/cuts.json。
高架・車・街は chase/render.py と chase/city.py(高速チェイスの流用)。人はマネキン(wire/mdl_mannequin.py)+Mixamoの動き(回転だけ移す)。
コマ番号 n(0始まり)= 画面の時刻 n/24。カットの中では話の時刻 = カットの t0 + (画面の時刻 - カットの開始)。"""
import bpy, sys, os, json, math, time, glob
import numpy as np
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in ('chase', 'plan', 'wire'):
    sys.path.insert(0, os.path.join(ROOT, d))
import render as CR        # noqa: E402  chase/render.py
import story as ST         # noqa: E402
import world as WD         # noqa: E402
import mdl_mannequin as MQ # noqa: E402
import cg_retarget as RT   # noqa: E402

FPS = 24
CUTS = json.load(open(os.path.join(ROOT, 'plan', 'cuts.json'), encoding='utf-8'))
NFR = int(round(CUTS['total'] * FPS))
BONES = dict(pelvis="Hips", spine="Spine1", neck="Neck", head="Head")
for s, side in (("L", "Left"), ("R", "Right")):
    for a, b in dict(upper_arm="Arm", forearm="ForeArm", hand="Hand", thigh="UpLeg", shin="Leg", foot="Foot").items():
        BONES[f"{a}.{s}"] = side + b
COLOR = dict(A=(0.78, 0.79, 0.80), B=(0.10, 0.10, 0.11))     # A=明るい灰、B=黒に近い灰(赤×青の組み合わせは避ける)

# ポーズ -> (Mixamoの動き(ファイル名の小文字), 再生のしかた)。 loop / once / ('fix', 割合)
P2C = {
    'kneel': ('kneeling', 'loop'), 'stand': ('mma idle', 'loop'), 'guard': ('mma idle', 'loop'),
    'crouch': ('mid-air falling to a hard landing', ('fix', 0.62)), 'punch': ('punch combo', 'once'),
    'kick': ('mma kick', 'once'), 'fall': ('stumble backwards', 'once'), 'lie': ('falling flat on face', ('fix', 1.0)),
    'aim': ('shooting pistol', ('fix', 0.35)), 'hang': ('hanging idle', 'loop'), 'fly': ('mid-air falling idle', 'loop'),
}


def screen_to_story(n):
    ts = n / FPS
    for c in CUTS['cuts']:
        if c['start'] - 1e-9 <= ts < c['start'] + c['dur'] - 1e-9:
            return c, c['t0'] + (ts - c['start'])
    c = CUTS['cuts'][-1]; return c, c['t0'] + (ts - c['start'])


def state(who, t):
    s = (ST.A if who == 'A' else ST.B)(t)
    air = s.get('hand') is not None or s['pose'] in ('fly', 'hang') or (s['pose'] in ('fall', 'kick') and t > ST.A_JUMP2_T - 0.9 and t < 27.7)
    if who == 'A' and ST.A_JUMP_T <= t < ST.A_LAND_T: air = True
    key = s['pose']
    if air and key == 'kick': clip = ('flying kick', ('fix', 0.45))
    elif air and key in ('fall', 'punch'): clip = ('mid-air falling idle', 'loop')
    elif who == 'B' and key in ('fall', 'lie') and t > 33.0: clip = ('falling flat on face', 'once')
    else: clip = P2C[key]
    return s, air, clip


def runs(who):
    """同じ動きが続く区間の始まり(話の時刻)。 [(t開始, clip名)]"""
    out = []; prev = None
    for k in range(int(CUTS['cuts'][-1]['t0'] * 48 + CUTS['cuts'][-1]['dur'] * 48) + 2):
        t = k / 48.0
        _, _, c = state(who, t)
        if c[0] != prev: out.append((t, c[0])); prev = c[0]
    return out


def camera_world(c, t):
    def obj(name):
        if name == 'truck': return WD.truck(t)
        return (ST.A if name == 'A' else ST.B)(t)['feet']
    p = np.array(c['cam'][1], float) + (obj(c['cam'][0]) if c['cam'][0] != 'world' else 0)
    q = np.array(c['look'][1], float) + (obj(c['look'][0]) if c['look'][0] != 'world' else 0)
    return Vector(p), Vector(q)


# ------------------------------------------------------------------------------------------------
def load_clips(folder):
    clips = {}
    need = {v[0] for v in P2C.values()} | {'flying kick'}
    for p in sorted(glob.glob(os.path.join(folder, '**', '*.fbx'), recursive=True)):
        n = os.path.basename(p)[:-4].lower()
        if n in need and n not in clips:
            clips[n] = RT.load_clip(p, flip=True); print('CLIP %-36s %.2fs' % (n, clips[n].dur))
    miss = need - set(clips)
    assert not miss, 'missing clips: %s' % miss
    return clips


def build_actor(name):
    objs, arm = MQ.build()
    arm.name = 'rig_' + name
    for o in objs:
        o.name = name + '_' + o.name
        for i, m in enumerate(o.data.materials):
            if not m: continue
            m2 = m.copy(); m2.name = name + '_' + m.name
            bs = next(nd for nd in m2.node_tree.nodes if nd.type == 'BSDF_PRINCIPLED')
            src = bs.inputs['Base Color']
            mx = m2.node_tree.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs[0].default_value = 1.0
            mx.inputs[7].default_value = (*COLOR[name], 1)
            if src.links: m2.node_tree.links.new(src.links[0].from_socket, mx.inputs[6])
            else: mx.inputs[6].default_value = src.default_value
            m2.node_tree.links.new(mx.outputs[2], src)
            o.data.materials[i] = m2
    return objs, arm


def make_wire(name):
    me = bpy.data.meshes.new(name)
    n = 6; r = 0.009; vs = []; fs = []
    for k in range(n):
        a = 2 * math.pi * k / n; vs += [(r * math.cos(a), r * math.sin(a), 0), (r * math.cos(a), r * math.sin(a), 1)]
    for k in range(n):
        a, b = 2 * k, 2 * ((k + 1) % n); fs.append((a, b, b + 1, a + 1))
    me.from_pydata(vs, [], fs)
    m = bpy.data.materials.new(name); m.use_nodes = True
    bs = m.node_tree.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (0.55, 0.57, 0.6, 1)
    bs.inputs['Metallic'].default_value = 1.0; bs.inputs['Roughness'].default_value = 0.35
    me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.hide_render = True
    return o


def set_wire(o, a, b):
    a, b = Vector(a), Vector(b); d = b - a
    if d.length < 0.05: o.hide_render = True; return
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    o.matrix_world = Matrix.Translation(a) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((1, 1, d.length, 1))
    o.hide_render = False


def pose_actor(who, t, A, clips, RUN):
    rig, arm, wire, wire2 = A
    s, air, (cn, mode) = state(who, t)
    t0 = max([r[0] for r in RUN if r[0] <= t + 1e-9] or [0.0])
    c = clips[cn]; lt = t - t0
    if mode == 'loop': f = c.at(lt, loop=True)
    elif mode == 'once': f = c.at(min(lt, c.dur))
    else: f = c.at(c.dur * mode[1])
    f = dict(f); h = f['hips'].copy(); h.x = 0.0; h.y = 0.0; f['hips'] = h        # 位置は story が決める(その場で動く)
    W, hips, P = rig.pose(c, f)
    rig.apply(W, hips)
    MQ.curl(arm, 'L', 80, thumb=30); MQ.curl(arm, 'R', 80, thumb=30)
    yaw = -s['yaw']
    feet = Vector(s['feet'])
    if s.get('hand') is not None and s.get('anchor') is not None:       # ぶら下がり: 右手を story の手の位置に、体をワイヤーの向きに
        up = (Vector(s['anchor']) - Vector(s['hand'])).normalized()
        grip = P['hand.R'] + (P['hand.R'] - P['forearm.R']).normalized() * 0.08
        Rm = Vector((0, 0, 1)).rotation_difference(up).to_matrix().to_4x4() @ Matrix.Rotation(yaw, 4, 'Z')
        arm.matrix_world = Matrix.Translation(Vector(s['hand'])) @ Rm @ Matrix.Translation(-grip)
    else:
        arm.matrix_world = Matrix.Translation(feet) @ Matrix.Rotation(yaw, 4, 'Z')
    bpy.context.view_layer.update()
    hw = arm.matrix_world @ arm.pose.bones['hand.R'].tail
    if s.get('anchor') is not None: set_wire(wire, hw, s['anchor'])
    else: wire.hide_render = True
    if s.get('wire_to') is not None: set_wire(wire2, hw, s['wire_to'])
    else: wire2.hide_render = True
    return s


def clear_box(lo, hi):
    """屋上で戦う範囲(箱)の中に全部の点がある面を消す(塔屋・冷却塔などが人を隠すため)。 屋上面そのものは z が lo より下なので残る"""
    import bmesh
    lo = Vector(lo); hi = Vector(hi); n = 0
    for o in list(bpy.data.objects):
        if o.type != 'MESH': continue
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        if any(max(c[k] for c in bb) < lo[k] or min(c[k] for c in bb) > hi[k] for k in range(3)): continue
        if o.data.users > 1: o.data = o.data.copy()
        bm = bmesh.new(); bm.from_mesh(o.data); M = o.matrix_world
        inside = lambda v: all(lo[k] <= (M @ v.co)[k] <= hi[k] for k in range(3))
        kill = [f for f in bm.faces if all(inside(v) for v in f.verts)]
        if kill:
            bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(o.data); n += len(kill)
        bm.free()
    print('CLEAR faces', n)


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    a = {'frames': '36', 'out': 'out', 'samples': '16', 'res': '960x540', 'params': '{}', 'motions': 'motions'}
    for i in range(0, len(argv) - 1, 2): a[argv[i].lstrip('-')] = argv[i + 1]
    CR.P.update(dict(city_kit=1, kit_hour=19.0, motion_blur=0))
    CR.P.update(json.loads(a['params'] or '{}'))
    frames = CR.parse_frames(a['frames']); w, h = (int(v) for v in a['res'].split('x'))
    os.makedirs(a['out'], exist_ok=True); T0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    CR.setup_render(int(a['samples']), w, h)
    sc = bpy.context.scene
    im = sc.render.image_settings; im.file_format = 'PNG'; im.color_mode = 'RGB'; im.color_depth = '8'
    try: sc.view_settings.view_transform = 'AgX'
    except Exception as e: print('view:', e)
    CR.build_world(); CR.build_road()

    def cam_pts(ns):
        out = []
        for n in ns:
            c, t = screen_to_story(n); p, q = camera_world(c, t); d = q - p; d.z = 0
            out.append((p.x, p.y, p.z))
            if d.length > 1e-3: e = p + d.normalized() * min(40.0, d.length); out.append((e.x, e.y, p.z))
        return out
    CR.P['_cam_pts'] = cam_pts(frames); CR.P['_cam_pts_all'] = cam_pts(range(0, NFR, 3))
    import city
    city.build(CR)
    R = WD.ROOF; clear_box((R['x0'] + 0.5, R['y0'] + 0.5, R['z'] + 0.15), (R['x1'] - 0.5, R['y1'] - 0.5, R['z'] + 12))
    # 車
    protos = {n: CR.build_proto(n) for n in ('veh_sedan', 'veh_suv', 'veh_hatch', 'veh_truck')}
    cars = [CR.instance(protos[c['kind']], 'Car%d' % i, color=CR.SUV_VARS[i % len(CR.SUV_VARS)]) for i, c in enumerate(WD.CARS)]
    truck = CR.instance(protos['veh_truck'], 'Hero')
    # 人
    clips = load_clips(a['motions'])
    actors = {}
    for who in 'AB':
        objs, arm = build_actor(who)
        actors[who] = (RT.Rig(arm, BONES), arm, make_wire('wire' + who), make_wire('wire2' + who))
    RUN = {who: runs(who) for who in 'AB'}
    camd = bpy.data.cameras.new('Cam'); camd.sensor_fit = 'HORIZONTAL'; camd.sensor_width = 36.0; camd.clip_start = 0.05; camd.clip_end = 9000
    cam = bpy.data.objects.new('Cam', camd); sc.collection.objects.link(cam); sc.camera = cam
    build_s = time.time() - T0; print('BUILD %.1fs objects %d' % (build_s, len(bpy.data.objects)), flush=True)
    log = []
    for n in frames:
        t1 = time.time()
        c, t = screen_to_story(n)
        for i, (inst, cc) in enumerate(zip(cars, WD.CARS)):
            inst['root'].location = Vector(WD.car(i, t))
            for wo, r in inst['wheels']: wo.rotation_euler = (-(cc['y0'] + cc['v'] * t) / r, 0, 0)
        truck['root'].location = Vector(WD.truck(t))
        for wo, r in truck['wheels']: wo.rotation_euler = (-(WD.TRUCK_V * t) / r, 0, 0)
        st = {who: pose_actor(who, t, actors[who], clips, RUN[who]) for who in 'AB'}
        p, q = camera_world(c, t)
        cam.matrix_world = Matrix.Translation(p) @ (q - p).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
        camd.lens = 18.0 / math.tan(math.radians(c['fov']) / 2)
        if CR.P.get('dbg_top'):                        # 確認用: 谷間を真上から
            camd.type = 'ORTHO'; camd.ortho_scale = 130; cam.matrix_world = Matrix.Translation((80, 668, 150))
        sc.render.filepath = os.path.join(os.path.abspath(a['out']), 'f%04d' % n)
        t2 = time.time(); bpy.ops.render.render(write_still=True); dt = time.time() - t2
        hw = {who: list(actors[who][1].matrix_world @ actors[who][1].pose.bones['pelvis'].head) for who in 'AB'}
        log.append(dict(frame=n, cut=c['id'], t=round(t, 3), render_s=round(dt, 1), pelvis={k: [round(x, 2) for x in v] for k, v in hw.items()},
                        pose={k: st[k]['pose'] for k in 'AB'}))
        print('FRAME %d %s t=%.3f setup %.2fs render %.1fs' % (n, c['id'], t, t2 - t1, dt), flush=True)
    json.dump(dict(build_s=round(build_s, 1), frames=log), open(os.path.join(a['out'], 'log_%04d.json' % frames[0]), 'w'), indent=1)
    print('TOTAL %.1fs' % (time.time() - T0))


if __name__ == '__main__':
    main()
