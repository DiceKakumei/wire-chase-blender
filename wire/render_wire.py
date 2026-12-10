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
COLOR = dict(A=(0.80, 0.81, 0.83), B=(0.035, 0.035, 0.04))     # A=明るい灰、B=黒に近い灰(赤×青の組み合わせは避ける)

# ポーズ -> (Mixamoの動き(ファイル名の小文字), 再生のしかた)。 loop / once / ('fix', 割合)
P2C = {
    'kneel': ('kneeling', 'loop'), 'stand': ('mma idle', 'loop'), 'guard': ('mma idle', 'loop'),
    'crouch': ('mid-air falling to a hard landing', ('fix', 0.75)), 'punch': ('punch combo', 'once'),
    'kick': ('mma kick', 'once'), 'fall': ('stumble backwards', 'once'), 'lie': ('falling flat on face', ('fix', 1.0)),
    'aim': ('disarmed', ('fix', 0.5)), 'jump': ('standing jump running', ('fix', 0.45)),
    'look': ('nervously looking around left to right -  loop', 'loop'), 'hit': ('standing react large from front', 'once'),
    'upper': ('uppercut', 'once'), 'duck': ('standing to a crouched cover position', ('fix', 0.9)), 'dodge': ('dodging right in place', ('fix', 0.5)), 'hang': ('hanging idle', 'loop'), 'fly': ('mid-air falling idle', 'loop'),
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
    elif who == 'B' and air and abs(t - ST.CUT_T) < 0.12: clip = ('flying knee punch combo', ('fix', 0.55))   # 空中の手刀
    elif who == 'A' and air and key == 'fall' and ST.CUT_T <= t < 26.75: clip = ('flying back death', ('fix', 0.25))   # 切られて背中から落ちる
    elif air and key in ('fall', 'punch'): clip = ('mid-air falling idle', 'loop')
    elif who == 'B' and key in ('fall', 'lie') and t > 35.9: clip = ('falling flat on face', ('fix', 1.0))   # 最後は手足を伸ばしてうつ伏せ
    elif who == 'B' and key in ('fall', 'lie') and t > 33.0: clip = ('flying back death', 'once')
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
    p, q = ST.cam_pq(c, t)
    return Vector(p), Vector(q)


# ------------------------------------------------------------------------------------------------
def load_clips(folder):
    clips = {}
    need = {v[0] for v in P2C.values()} | {'flying kick', 'flying back death', 'flying knee punch combo'}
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
            mx = m2.node_tree.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'
            mx.blend_type = 'MULTIPLY' if name == 'B' else 'MIX'; mx.inputs[0].default_value = 1.0
            mx.inputs[7].default_value = (*COLOR[name], 1)
            if src.links: m2.node_tree.links.new(src.links[0].from_socket, mx.inputs[6])
            else: mx.inputs[6].default_value = src.default_value
            m2.node_tree.links.new(mx.outputs[2], src)
            if name == 'B' and not bs.inputs['Roughness'].links: bs.inputs['Roughness'].default_value = 0.45
            o.data.materials[i] = m2
    add_launcher(arm, name)
    return objs, arm


def add_launcher(arm, who):
    for nm, dims, col, em in (('box', (0.06, 0.09, 0.05), (0.05, 0.05, 0.06), 0.0), ('ring', (0.08, 0.02, 0.07), (1.0, 0.55, 0.2), 4.0)):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        o = bpy.context.active_object; o.name = '%s_launcher_%s' % (who, nm); o.scale = dims
        m = bpy.data.materials.new(o.name); m.use_nodes = True; bs = m.node_tree.nodes['Principled BSDF']
        bs.inputs['Base Color'].default_value = (*col, 1); bs.inputs['Metallic'].default_value = 0.8; bs.inputs['Roughness'].default_value = 0.3
        if em: bs.inputs['Emission Color'].default_value = (*col, 1); bs.inputs['Emission Strength'].default_value = em
        o.data.materials.append(m)
        o.parent = arm; o.parent_type = 'BONE'; o.parent_bone = 'forearm.R'
        o.location = (0, -0.07 if nm == 'box' else -0.01, 0.0)           # ボーンの先(手首)から少し肘側


def make_wire(name):
    me = bpy.data.meshes.new(name)
    n = 8; r = 0.0065; vs = []; fs = []
    for k in range(n):
        a = 2 * math.pi * k / n; vs += [(r * math.cos(a), r * math.sin(a), 0), (r * math.cos(a), r * math.sin(a), 1)]
    for k in range(n):
        a, b = 2 * k, 2 * ((k + 1) % n); fs.append((a, b, b + 1, a + 1))
    me.from_pydata(vs, [], fs)
    m = bpy.data.materials.new(name); m.use_nodes = True
    bs = m.node_tree.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (0.55, 0.57, 0.6, 1)
    bs.inputs['Metallic'].default_value = 1.0; bs.inputs['Roughness'].default_value = 0.25
    bs.inputs['Emission Color'].default_value = (0.85, 0.92, 1.0, 1); bs.inputs['Emission Strength'].default_value = 0.5
    me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.hide_render = True
    o['claw'] = glow_ball(name + '_claw', 0.07, (1.0, 0.7, 0.35), 6.0).name     # 先端の固定具(刺さった所)
    return o


def glow_ball(name, r, col, strength):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=r)
    o = bpy.context.active_object; o.name = name
    m = bpy.data.materials.new(name); m.use_nodes = True; bs = m.node_tree.nodes['Principled BSDF']
    bs.inputs['Base Color'].default_value = (*col, 1); bs.inputs['Emission Color'].default_value = (*col, 1); bs.inputs['Emission Strength'].default_value = strength
    o.data.materials.append(m); o.hide_render = True
    return o


def set_wire(o, a, b, claw=True):
    a, b = Vector(a), Vector(b); d = b - a
    cl = bpy.data.objects[o['claw']]; cl.hide_render = True
    if d.length < 0.05: o.hide_render = True; return
    if claw: cl.location = b; cl.hide_render = False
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
    elif s.get('hdir') is not None:                                      # ワイヤーが切れた直後: ぶら下がりの向きのまま
        grip = P['hand.R'] + (P['hand.R'] - P['forearm.R']).normalized() * 0.08
        Rm = Vector((0, 0, 1)).rotation_difference(Vector(s['hdir']).normalized()).to_matrix().to_4x4() @ Matrix.Rotation(yaw, 4, 'Z')
        arm.matrix_world = Matrix.Translation(Vector(s['hand'])) @ Rm @ Matrix.Translation(-grip)
    elif s.get('up') is not None:                                        # 壁に横向きに立つ: 体の軸=壁の法線
        Rm = Vector((0, 0, 1)).rotation_difference(Vector(s['up']).normalized()).to_matrix().to_4x4() @ Matrix.Rotation(yaw, 4, 'Z')
        arm.matrix_world = Matrix.Translation(feet) @ Rm
    else:
        arm.matrix_world = Matrix.Translation(feet) @ Matrix.Rotation(yaw, 4, 'Z')
    bpy.context.view_layer.update()
    return s


def hand_w(arm):
    return arm.matrix_world @ arm.pose.bones['hand.R'].tail


def set_wires(t, st, actors, extra):
    """ワイヤーを張る(2人の姿勢が決まってから)。 extra = 切れたワイヤーの端2本と火花"""
    cutA, cutB, spark = extra
    cutA.hide_render = cutB.hide_render = True; spark.hide_render = True
    for ring in [o for o in bpy.data.objects if o.name.startswith('B_launcher_ring')]:
        ring.hide_render = abs(t - ST.CUT_T) < 0.35                 # 手刀の手が顔の前に来るので、射出器の光で顔が光らないように
    if abs(t - ST.CUT_T) < 0.35:                                        # 手刀の前後はBの手をAのワイヤー上へ寄せる(切る点を手に合わせる)
        armB = actors['B'][1]; bh = hand_w(armB); w = 0.5 + 0.5 * math.cos(math.pi * (t - ST.CUT_T) / 0.35)
        armB.matrix_world = Matrix.Translation((cut_point(bh) - bh) * w) @ armB.matrix_world; bpy.context.view_layer.update()
    for who in 'AB':
        rig, arm, wire, wire2 = actors[who]; s = st[who]; hw = hand_w(arm)
        if s.get('anchor') is not None: set_wire(wire, hw, s['anchor'])
        else: set_wire(wire, hw, hw)
        wt = s.get('wire_to')
        if wt is not None and who == 'A' and t >= 32.9:                # Bの右足首に掛ける
            ob = actors['B'][1]; wt = ob.matrix_world @ ob.pose.bones['foot.R'].head
        if wt is not None: set_wire(wire2, hw, wt, claw=not (who == 'A' and t >= 32.9))   # 足首に巻くので先の玉は出さない
        else: set_wire(wire2, hw, hw)
    sA = st['A']
    if sA.get('cut') is not None and t - ST.CUT_T < 0.6:              # Bの手刀で切れたワイヤー: 手側と支点側の2本が垂れる
        h0, anc = Vector(sA['cut'][0]), Vector(sA['cut'][1]); k = (t - ST.CUT_T) / 0.6
        hw = hand_w(actors['A'][1]); c = hand_w(actors['B'][1])   # 切れ目=Bの手刀の位置
        if k < 0.6: set_wire(cutA, hw, hw + ((c - h0).normalized() * 0.25 + Vector((0, 0, -0.15 - 0.3 * k))), claw=False)   # 手首に残る短い切れ端(長さ一定、0.36秒で外れて消える)
        kb = min(1.0, (t - ST.CUT_T) / 0.12)                            # 支点側は素早く跳ね戻って垂れる
        set_wire(cutB, anc, c + (anc - c) * 0.5 * kb + Vector((0, 0, -3.0 * kb)), claw=False)
    if abs(t - ST.CUT_T) < 0.05:                                        # 切れる瞬間の火花はBの手に
        spark.location = hand_w(actors['B'][1]); spark.scale = (0.22, 0.22, 0.22); spark.hide_render = False


def cut_point(bh):
    """Aのワイヤーが切れる点: 切れた瞬間のワイヤー上で、Bの手に一番近い点"""
    s = ST.A(ST.CUT_T + 0.001); h0, anc = Vector(s['cut'][0]), Vector(s['cut'][1])
    u = anc - h0; L = u.length; u.normalize()
    return h0 + u * min(max((bh - h0).dot(u), 0.3), L)


def night_world(sc):
    """19時の夜: 写る空は全カット同じ濃紺のグラデーション。照らす光は元の夕空を青く暗くしたもの"""
    nt = sc.world.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_WORLD'); bg = next(n for n in nt.nodes if n.type == 'BACKGROUND')
    bg.inputs['Strength'].default_value = CR.P['world'] * CR.P.get('night_light', 0.35)
    mul = nt.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs[0].default_value = 1.0
    src = bg.inputs['Color'].links[0].from_socket
    nt.links.new(src, mul.inputs[6]); mul.inputs[7].default_value = (0.45, 0.55, 0.95, 1); nt.links.new(mul.outputs[2], bg.inputs['Color'])
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    ramp = nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(sep.outputs['Z'], ramp.inputs[0])
    e = ramp.color_ramp.elements; e[0].position = 0.0; e[0].color = (0.10, 0.09, 0.16, 1); e[1].position = 0.45; e[1].color = (0.010, 0.014, 0.040, 1)
    cam_bg = nt.nodes.new('ShaderNodeBackground'); nt.links.new(ramp.outputs[0], cam_bg.inputs['Color']); cam_bg.inputs['Strength'].default_value = 1.0
    lp = nt.nodes.new('ShaderNodeLightPath'); mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0]); nt.links.new(bg.outputs[0], mix.inputs[1]); nt.links.new(cam_bg.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])


def roof_props(R):
    """屋上が平らな床だけに見えないよう、縁の手すり壁と室外機を置く(戦う所 x93〜99, y674〜678 は空ける)"""
    m = bpy.data.materials.new('roofprop'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (0.32, 0.32, 0.33, 1); b.inputs['Roughness'].default_value = 0.85
    z = R['z']; e = 0.6
    boxes = [((R['x0'] + R['x1']) / 2, R['y0'] + e, z + 0.5, R['x1'] - R['x0'] - 2 * e, 0.25, 1.0),
             ((R['x0'] + R['x1']) / 2, R['y1'] - e, z + 0.5, R['x1'] - R['x0'] - 2 * e, 0.25, 1.0),
             (R['x0'] + e, (R['y0'] + R['y1']) / 2, z + 0.5, 0.25, R['y1'] - R['y0'] - 2 * e, 1.0),
             (R['x1'] - e, (R['y0'] + R['y1']) / 2, z + 0.5, 0.25, R['y1'] - R['y0'] - 2 * e, 1.0),
             (101.5, 682.0, z + 0.55, 1.3, 0.8, 1.1), (103.2, 682.0, z + 0.55, 1.3, 0.8, 1.1),
             (89.0, 684.0, z + 0.55, 1.3, 0.8, 1.1), (102.5, 690.0, z + 1.5, 3.0, 3.0, 3.0)]
    for i, (x, y, cz, sx, sy, sz) in enumerate(boxes):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, cz)); o = bpy.context.active_object
        o.name = 'roofprop%d' % i; o.scale = (sx, sy, sz); o.data.materials.append(m)


def make_spark():
    """切れる瞬間の火花: 中心から放射状に伸びる細い光の粒(1つのメッシュ)"""
    import random
    rnd = random.Random(3); vs = []; fs = []
    for k in range(26):
        d = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-0.4, 1))).normalized()
        a = d * rnd.uniform(0.03, 0.1); b = d * rnd.uniform(0.25, 0.6); side = d.orthogonal().normalized() * 0.0025
        i = len(vs); vs += [a - side, a + side, b + side, b - side]; fs.append((i, i + 1, i + 2, i + 3))
    me = bpy.data.meshes.new('spark'); me.from_pydata([tuple(v) for v in vs], [], fs)
    m = bpy.data.materials.new('spark'); m.use_nodes = True; bs = m.node_tree.nodes['Principled BSDF']
    bs.inputs['Base Color'].default_value = (1, 0.8, 0.45, 1); bs.inputs['Emission Color'].default_value = (1, 0.7, 0.3, 1); bs.inputs['Emission Strength'].default_value = 25.0
    me.materials.append(m)
    o = bpy.data.objects.new('spark', me); bpy.context.scene.collection.objects.link(o); o.hide_render = True
    return o


def make_light(name, kind, col, size=0.5):
    ld = bpy.data.lights.new(name, kind); ld.color = col
    if kind == 'SPOT': ld.spot_size = math.radians(40); ld.spot_blend = 1.0; ld.use_shadow = False   # 影は屋上の灯りだけが落とす(向きをそろえる)
    if hasattr(ld, 'shadow_soft_size'): ld.shadow_soft_size = size
    o = bpy.data.objects.new(name, ld); bpy.context.scene.collection.objects.link(o)
    return o


def aim_at(o, p, q):
    o.matrix_world = Matrix.Translation(p) @ (q - p).to_track_quat('-Z', 'Y').to_matrix().to_4x4()


def place_lights(cam_p, actors, rims, fill):
    """縁光: 人の後ろ上(カメラの反対側)から。補助光: カメラの少し上から、2人の中ほどへ(距離で強さを合わせる)"""
    pts = []
    for who in 'AB':
        arm = actors[who][1]; pc = arm.matrix_world @ arm.pose.bones['spine'].head; pts.append(pc)
        d = pc - cam_p; d.z = 0
        if d.length < 1e-3: d = Vector((0, 1, 0))
        lp = pc + d.normalized() * 2.6 + Vector((0, 0, 1.8))
        aim_at(rims[who], lp, pc); rims[who].data.energy = CR.P.get('rim_w', 220.0) * (3.0 if who == 'B' else 1.0)   # 黒いBは縁光を強く
    mid = (pts[0] + pts[1]) / 2; lp = cam_p + Vector((0, 0, 1.2)); dist = max((mid - lp).length, 1.0)
    aim_at(fill, lp, mid); fill.data.energy = CR.P.get('fill_w', 16.0) * dist * dist


def clear_box(lo, hi):
    """屋上で戦う範囲(箱)の中に全部の点がある面を消す(塔屋・冷却塔などが人を隠すため)。 屋上面そのものは z が lo より下なので残る"""
    import bmesh
    lo = Vector(lo); hi = Vector(hi); n = 0
    bpy.context.view_layer.update()                     # 親子付けしたばかりの物は、更新しないと matrix_world が単位行列のまま
    for o in list(bpy.data.objects):
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        if any(max(c[k] for c in bb) < lo[k] or min(c[k] for c in bb) > hi[k] for k in range(3)): continue
        if o.type != 'MESH': continue
        if o.data.users > 1: o.data = o.data.copy()
        bm = bmesh.new(); bm.from_mesh(o.data); M = o.matrix_world
        inside = lambda v: all(lo[k] <= (M @ v.co)[k] <= hi[k] for k in range(3))
        kill = [f for f in bm.faces if all(lo[k] <= (M @ f.calc_center_median())[k] <= hi[k] for k in range(3)) and max((M @ v.co).z for v in f.verts) > lo.z + 0.2]   # 屋上面(平ら)は残す
        if kill:
            bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(o.data); n += len(kill)
        bm.free()
    print('CLEAR faces', n)


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    a = {'frames': '36', 'out': 'out', 'samples': '16', 'res': '960x540', 'params': '{}', 'motions': 'motions'}
    for i in range(0, len(argv) - 1, 2): a[argv[i].lstrip('-')] = argv[i + 1]
    CR.P.update(dict(city_kit=1, kit_hour=19.0, motion_blur=1, shutter=0.15))
    CR.P.update(json.loads(a['params'] or '{}'))
    if CR.P.get('aim_clip'): P2C['aim'] = (CR.P['aim_clip'], ('fix', CR.P.get('aim_fix', 0.5)))   # 狙う姿勢の試し描き用
    frames = CR.parse_frames(a['frames']); w, h = (int(v) for v in a['res'].split('x'))
    os.makedirs(a['out'], exist_ok=True); T0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    CR.setup_render(int(a['samples']), w, h)
    sc = bpy.context.scene
    im = sc.render.image_settings; im.file_format = 'PNG'; im.color_mode = 'RGB'; im.color_depth = '8'
    try: sc.view_settings.view_transform = 'AgX'
    except Exception as e: print('view:', e)
    CR.build_world(); night_world(sc); CR.build_road()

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
    R = WD.ROOF; clear_box((R['x0'] + 0.5, R['y0'] + 0.5, R['z'] - 0.1), (R['x1'] - 0.5, R['y1'] - 0.5, R['z'] + 12))
    roof_props(R)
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
    extra = (make_wire('cutA'), make_wire('cutB'), make_spark())
    rims = {'A': make_light('rimA', 'SPOT', (0.75, 0.85, 1.0)), 'B': make_light('rimB', 'SPOT', (0.95, 0.93, 0.9))}
    for r in rims.values(): r.data.spot_size = math.radians(22)   # 床に光だまりを作らない
    fill = make_light('fill', 'SPOT', (0.85, 0.88, 1.0), 1.5); fill.data.spot_size = math.radians(45); fill.data.spot_blend = 1.0; fill.data.use_shadow = False   # 影の向きは屋上の灯り1つにそろえる
    roof_lamp = make_light('roof_lamp', 'AREA', (1.0, 0.95, 0.88)); roof_lamp.data.size = 1.2; roof_lamp.data.energy = CR.P.get('roof_w', 1300.0)
    aim_at(roof_lamp, Vector((101.5, 682.0, 24.0)), Vector((95.5, 675.5, 19.0)))      # 屋上の塔屋の灯り(戦う所を斜め上から)
    camd = bpy.data.cameras.new('Cam'); camd.sensor_fit = 'HORIZONTAL'; camd.sensor_width = 36.0; camd.clip_start = 0.05; camd.clip_end = 9000
    cam = bpy.data.objects.new('Cam', camd); sc.collection.objects.link(cam); sc.camera = cam
    build_s = time.time() - T0; print('BUILD %.1fs objects %d' % (build_s, len(bpy.data.objects)), flush=True)
    log = []
    for n in frames:
        t1 = time.time()
        c, t = screen_to_story(n)
        def place(tt):
            for i, (inst, cc) in enumerate(zip(cars, WD.CARS)):
                inst['root'].location = Vector(WD.car(i, tt))
                for wo, r in inst['wheels']: wo.rotation_euler = (-(cc['y0'] + cc['v'] * tt) / r, 0, 0)
            truck['root'].location = Vector(WD.truck(tt))
            for wo, r in truck['wheels']: wo.rotation_euler = (-(WD.TRUCK_V * tt) / r, 0, 0)
            p, q = camera_world(c, tt)
            cam.matrix_world = Matrix.Translation(p) @ (q - p).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
            return p
        movers = [x['root'] for x in cars + [truck]] + [wo for x in cars + [truck] for wo, _ in x['wheels']]
        for fr, dt_ in ((0, -1.0), (2, 1.0), (1, 0.0)):                 # コマ1=今。0と2=前後のコマ(ブラー用)
            p = place(t + dt_ / FPS)
            for o in movers: o.keyframe_insert('location', frame=fr); o.keyframe_insert('rotation_euler', frame=fr)
            cam.keyframe_insert('location', frame=fr); cam.keyframe_insert('rotation_euler', frame=fr)
        # 人物・ワイヤーも前後のコマの位置にキーを打つ(カメラと一緒に動く。打たないとブラーで流れて消える)
        wires = [x for who in 'AB' for x in actors[who][2:4]] + list(extra[:2])
        dyn = [actors[w][1] for w in 'AB'] + wires + [bpy.data.objects[x['claw']] for x in wires] + [extra[2]]
        for o in dyn: o.animation_data_clear(); o.rotation_mode = 'QUATERNION'
        qprev = {}
        for fr, dt_ in ((0, -1.0), (2, 1.0), (1, 0.0)):
            tt = t + dt_ / FPS
            st = {who: pose_actor(who, tt, actors[who], clips, RUN[who]) for who in 'AB'}
            set_wires(tt, st, actors, extra)
            for o in dyn:
                if o.name in qprev and o.rotation_quaternion.dot(qprev[o.name]) < 0: o.rotation_quaternion = -o.rotation_quaternion
                qprev.setdefault(o.name, o.rotation_quaternion.copy())
                for k in ('location', 'rotation_quaternion', 'scale', 'hide_render'): o.keyframe_insert(k, frame=fr)
        sc.frame_set(1)
        place_lights(p, actors, rims, fill)
        camd.lens = 18.0 / math.tan(math.radians(c['fov']) / 2)
        if CR.P.get('dbg_top'):                        # 確認用: 谷間を真上から
            camd.type = 'ORTHO'; camd.ortho_scale = 130; cam.animation_data_clear(); cam.matrix_world = Matrix.Translation((80, 668, 150))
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
