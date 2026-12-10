"""
マネキン(関節が球のデッサン人形型・等身大1.75m)。部品ごとに別オブジェクト(原点=回転の支点)、
各部品を1本のボーンに重み100%で付ける。手は指5本×3節(f_<指>_<1-3>.<L/R>、ローカルX+回転で握る)(剛体スキン。曲げてもメッシュが伸びない・崩れない)。
寸法: Drillis & Contini (1966) の身長比率。根拠は リサーチ/2026-12-07_マネキンの寸法_人体比率.md
向き: 前=+Y、上=+Z、足の裏=z0。右(.R)=+X。
接触の変形: やわらかい部品(頭・胸・腰・上腕・太もも・すね)は、mnq_colliders の物が食い込むと、へこんで周りがふくらむ(soft_setup)。左右の太ももは互いに押し合う(mutual_setup)。
実行: gh workflow run model.yml -f script=mdl_mannequin -f tag=mannequin-v1
"""
import bpy, bmesh, sys, os, json, math
sys.path.append(os.path.dirname(__file__))
import mdl_lib as L
from mathutils import Vector, Matrix, Quaternion

H = 1.75
SEGS = 16
SH_Z, HIP_Z, KNEE_Z, ANK_Z = 0.818 * H, 0.530 * H, 0.285 * H, 0.039 * H
UA, FA, HD = 0.186 * H, 0.146 * H, 0.108 * H
SH_X, HIP_X = 0.19, 0.09
ABD = math.radians(12)  # 腕を体から少し離す(リグを付けやすい)


def basis(z):
    z = Vector(z).normalized()
    ref = Vector((0, 1, 0)) if abs(z.y) < 0.9 else Vector((0, 0, 1))
    x = ref.cross(z).normalized(); y = z.cross(x)
    return Matrix((x, y, z)).transposed()  # 列=ローカルのx,y,z


def part(name, prof, a, d, pivot, sx=1.0, sy=1.0, mat=0, floor=False):
    """prof=[(r, z)] を軸の始点 a・向き d に沿った回転体にし、x/y方向に sx/sy 倍。原点=pivot"""
    bm = bmesh.new()
    rings = L.lathe(bm, prof, segs=SEGS)
    L.cap(bm, rings[0], z=prof[0][1]); L.cap(bm, rings[-1], z=prof[-1][1])
    R = basis(d); a = Vector(a); pv = Vector(pivot)
    for v in bm.verts:
        w = a + R @ Vector((v.co.x * sx, v.co.y * sy, v.co.z))
        if floor: w.z = max(w.z, 0.0)  # 足の裏を平らに
        v.co = w - pv
    o = L.obj_from_bm(name, bm, MATS)
    for p in o.data.polygons: p.material_index = mat
    o.location = pv
    return o


def ball(name, c, r, sy=1.0):
    n = 8
    prof = [(r * math.sin(math.pi * (i + 0.5) / n), -r * math.cos(math.pi * (i + 0.5) / n)) for i in range(n)]
    return part(name, prof, c, (0, 0, 1), c, sy=sy, mat=1)


def joints():
    J = {"root": (0, 0, 0), "pelvis": (0, 0, 0.95), "waist": (0, 0, 1.13), "neck": (0, 0, 1.45), "head": (0, 0, 1.56), "top": (0, 0, H)}
    for s, x in (("L", -1), ("R", 1)):
        d = Vector((math.sin(ABD) * x, 0, -math.cos(ABD)))
        S = Vector((SH_X * x, 0, SH_Z)); E = S + d * UA + Vector((0, -0.012, 0)); W = E + d * FA + Vector((0, 0.012, 0))
        J.update({f"sh.{s}": S, f"el.{s}": E, f"wr.{s}": W, f"tip.{s}": W + d * HD,
                  f"hip.{s}": (HIP_X * x, 0, HIP_Z), f"kn.{s}": (HIP_X * x, 0.012, KNEE_Z), f"an.{s}": (HIP_X * x, 0, ANK_Z),
                  f"toe.{s}": (HIP_X * x * 1.05, 0.15, 0.02)})
    return {k: Vector(v) for k, v in J.items()}


def taper(L_, rs):
    """長さL_の部品の輪郭。rs=[(r, 位置の割合)]。両端は小さく閉じる"""
    return [(rs[0][0] * 0.45, -0.012)] + [(r, t * L_) for r, t in rs] + [(rs[-1][0] * 0.5, L_ + 0.004)]


BONES = [  # 名前, 頭, 尻尾, 親
    ("root", "root", None, None), ("pelvis", "pelvis", "waist", "root"), ("spine", "waist", "neck", "pelvis"),
    ("neck", "neck", "head", "spine"), ("head", "head", "top", "neck")]
for s in "LR":
    BONES += [(f"upper_arm.{s}", f"sh.{s}", f"el.{s}", "spine"), (f"forearm.{s}", f"el.{s}", f"wr.{s}", f"upper_arm.{s}"),
              (f"hand.{s}", f"wr.{s}", f"tip.{s}", f"forearm.{s}"), (f"thigh.{s}", f"hip.{s}", f"kn.{s}", "pelvis"),
              (f"shin.{s}", f"kn.{s}", f"an.{s}", f"thigh.{s}"), (f"foot.{s}", f"an.{s}", f"toe.{s}", f"shin.{s}")]


BODY = (0.45, 0.45, 0.44)   # 白飛びしない明るさのグレー(トレス元として輪郭と陰影を読みやすく)
INK = (0.03, 0.03, 0.035)
# 向きの目印(トレス用)。部品のローカル座標(原点=支点、回転なし)で (軸, 値)。前後とも一周する。前後は鼻で見分ける
MARKS = {"mnq_head": [("X", 0.0), ("Z", 0.073)],    # 正中線(顔〜頭頂〜後頭部)・目の高さの線
         "mnq_chest": [("X", 0.0), ("Z", 0.20)],    # 正中線(胸・背中)・胸の高さの線
         "mnq_pelvis": [("X", 0.0)]}                # 正中線(前・後ろ)


GRID = 0.03          # 格子の間隔(m)。部品のローカル座標で x・y・z とも同じ間隔=正方形のマス
GRID_HW = 0.0015     # 格子の線の半幅(太さ3mm)
MARK_HW = 0.005      # 目印の線の半幅(太さ10mm。v3の倍)
GRID_INK = (0.16, 0.16, 0.17)


def body_mat(name, lines=(), axes="XYZ"):
    """本体の材質。静止姿勢の座標(属性 rest)で、正方形の格子と、向きの目印(lines)を描く。
    rest を使うので、ポーズを付けても線は体についていく"""
    m, b = L.principled(name, BODY, rough=1.0, coat=0.0)   # 反射なし(形を取りやすく)
    L.add_bump(m, b, 900, 0.04)
    nt = m.node_tree; N = nt.nodes.new; K = nt.links.new
    at = N("ShaderNodeAttribute"); at.attribute_name = "rest"
    sep = N("ShaderNodeSeparateXYZ"); K(at.outputs["Vector"], sep.inputs[0])
    def op(o, a, b=None):
        n = N("ShaderNodeMath"); n.operation = o
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: K(v, n.inputs[i])
        return n.outputs[0]
    def color(mask, col, base):
        mix = N("ShaderNodeMix"); mix.data_type = "RGBA"; mix.inputs[7].default_value = (*col, 1)
        if isinstance(base, tuple): mix.inputs[6].default_value = (*base, 1)
        else: K(base, mix.inputs[6])
        K(mask, mix.inputs["Factor"]); return mix.outputs[2]
    grid = None
    for ax in axes:  # 一番近い格子面までの距離 < 半幅
        d = op("MULTIPLY", op("ABSOLUTE", op("SUBTRACT", op("FRACT", op("ADD", op("DIVIDE", sep.outputs[ax], GRID), 0.5)), 0.5)), GRID)
        g = op("LESS_THAN", d, GRID_HW); grid = g if grid is None else op("MAXIMUM", grid, g)
    out = color(grid, GRID_INK, BODY)
    mask = None
    for ax, v in lines:
        line = op("LESS_THAN", op("ABSOLUTE", op("SUBTRACT", sep.outputs[ax], v)), MARK_HW)
        mask = line if mask is None else op("MAXIMUM", mask, line)
    if mask is not None: out = color(mask, INK, out)
    K(out, b.inputs["Base Color"])
    return m


FB = []   # 指のボーン: (名前, 頭, 尻尾, 親, 手のひらの向き)。Z軸=手のひらの向き → ローカルX軸まわりの+回転で指が曲がる
FINGERS = [  # 名前, 付け根の幅方向の位置, 付け根の長さ方向の位置, 開き, 3節の長さ, 太さ(半径)
    ("index", 0.027, 0.094, 0.07, (0.040, 0.024, 0.020), 0.0085),
    ("middle", 0.009, 0.100, 0.0, (0.045, 0.028, 0.022), 0.0088),
    ("ring", -0.009, 0.096, -0.06, (0.042, 0.026, 0.021), 0.0083),
    ("pinky", -0.026, 0.088, -0.13, (0.032, 0.020, 0.018), 0.0072)]


def phalanx(L_, r, tip=False):
    """指の1節。両端は丸く(隣の節と重ねて、曲げても隙間が出ない)"""
    e = 0.9 if tip else 0.75
    return [(r * 0.3, -r * 0.75), (r * 0.8, -r * 0.45), (r, 0.0), (r * 0.96, L_ * 0.5), (r * 0.92, L_), (r * 0.65, L_ + r * 0.55 * e), (r * 0.22, L_ + r * 0.85 * e)]


def hand(s, W, d, parts):
    d = d.normalized(); xs = 1 if s == "R" else -1
    n = Vector((-xs, 0, 0)); n = (n - d * n.dot(d)).normalized()       # 手のひらの向き(体の側)
    f = d.cross(n) * (1 if d.cross(n).y > 0 else -1)                     # 幅方向(前=+Y、親指の側)
    hb = f"hand.{s}"
    # 手のひら: 幅8.4cm・厚さ3cm、指の付け根で丸く閉じる
    parts.append((part(f"mnq_hand.{s}", [(0.018, -0.004), (0.03, 0.014), (0.04, 0.045), (0.042, 0.08), (0.036, 0.098), (0.016, 0.108)],
                       W, d, W, sx=0.36), hb))
    for nm, off, at, spr, lens, r in FINGERS:
        dr = (d + f * spr).normalized(); p = W + d * at + f * off; par = hb
        for i, ln in enumerate(lens):
            bn = f"f_{nm}_{i + 1}.{s}"
            parts.append((part(f"mnq_{nm}_{i + 1}.{s}", phalanx(ln, r * (1 - 0.08 * i), i == 2), p, dr, p, sx=0.88), bn))
            FB.append((bn, p.copy(), p + dr * ln, par, n)); par = bn; p = p + dr * ln
    # 親指: 手首寄りの前側から、前と手のひら側へ斜めに出る(3節)
    dr = (d * 0.72 + f * 0.6 + n * 0.3).normalized(); p = W + d * 0.028 + f * 0.022 + n * 0.006; par = hb
    for i, (ln, r) in enumerate(((0.040, 0.0125), (0.032, 0.0108), (0.027, 0.0095))):
        bn = f"f_thumb_{i + 1}.{s}"
        parts.append((part(f"mnq_thumb_{i + 1}.{s}", phalanx(ln, r, i == 2), p, dr, p, sx=0.85), bn))
        FB.append((bn, p.copy(), p + dr * ln, par, n)); par = bn; p = p + dr * ln
        if i == 0: dr = (dr + n * 0.15).normalized()


def curl(arm, s, deg, thumb=None):
    """指を曲げる。deg=各節の曲げ角(数値1つ or 指ごとのdict)。thumb=親指の各節"""
    for nm in ("index", "middle", "ring", "pinky", "thumb"):
        a = thumb if nm == "thumb" and thumb is not None else deg
        a = a.get(nm, 0) if isinstance(a, dict) else a
        for i in (1, 2, 3):
            pb = arm.pose.bones[f"f_{nm}_{i}.{s}"]; pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1, 0, 0), math.radians(a * (0.8 if i == 1 else 1.0)))

EXTRA = lambda J: []   # 追加の部品 [(obj, bone)] を返す関数(女性版の胸など)


def build():
    global MATS
    skin = body_mat("mannequin_white")
    jnt, b2 = L.principled("mannequin_joint", (0.07, 0.07, 0.08), rough=1.0, coat=0.0)
    L.add_bump(jnt, b2, 900, 0.03)
    MATS = [skin, jnt]
    J = joints(); parts = []  # (obj, bone)
    up = (0, 0, 1)
    parts.append((part("mnq_pelvis", [(0.04, 0.84), (0.115, 0.865), (0.162, 0.92), (0.167, 0.99), (0.145, 1.07), (0.12, 1.13), (0.055, 1.145)],
                       (0, 0, 0), up, J["pelvis"], sy=0.68), "pelvis"))
    parts.append((ball("mnq_waist_joint", J["waist"], 0.108, sy=0.66), "spine"))
    parts.append((part("mnq_chest", [(0.05, 1.12), (0.112, 1.135), (0.132, 1.2), (0.152, 1.3), (0.163, 1.38), (0.152, 1.43), (0.105, 1.462), (0.045, 1.475)],
                       (0, 0, 0), up, J["waist"], sy=0.62), "spine"))
    parts.append((ball("mnq_neck_joint", J["neck"], 0.05), "neck"))
    parts.append((part("mnq_neck", [(0.03, 1.45), (0.047, 1.46), (0.045, 1.52), (0.043, 1.575), (0.025, 1.585)], (0, 0, 0), up, J["neck"]), "neck"))
    parts.append((part("mnq_head", [(0.02, 1.515), (0.05, 1.528), (0.074, 1.565), (0.087, 1.625), (0.09, 1.67), (0.08, 1.712), (0.055, 1.738), (0.02, 1.75)],
                       (0, 0.012, 0), up, J["head"], sy=1.2), "head"))
    # 鼻(前後の見分け用)。目の線(z=1.633)の下、顔の前面から少し下向きに出す
    parts.append((part("mnq_nose", [(0.007, 0.0), (0.013, 0.012), (0.013, 0.026), (0.008, 0.036), (0.003, 0.04)],
                       (0, 0.098, 1.612), (0, 1, -0.35), J["head"], sx=1.0, sy=1.35), "head"))
    for s in "LR":
        g = lambda k: J[f"{k}.{s}"]
        for nm, a, b_, rs, sx, sy in (("upper_arm", "sh", "el", [(0.05, 0.03), (0.051, 0.12), (0.045, 0.6), (0.039, 0.92)], 1.0, 1.0),
                                      ("forearm", "el", "wr", [(0.041, 0.12), (0.043, 0.3), (0.034, 0.75), (0.027, 0.95)], 0.9, 1.0),
                                      ("thigh", "hip", "kn", [(0.082, 0.05), (0.084, 0.18), (0.07, 0.62), (0.054, 0.93)], 1.0, 1.05),
                                      ("shin", "kn", "an", [(0.05, 0.08), (0.056, 0.28), (0.042, 0.62), (0.031, 0.93)], 1.0, 1.05)):
            ln = (g(b_) - g(a)).length
            parts.append((part(f"mnq_{nm}.{s}", taper(ln, rs), g(a), g(b_) - g(a), g(a), sx, sy), nm + f".{s}"))
        # 手: 手のひら+指5本(各指3節、節ごとに別部品・別ボーン)。手のひらは体の側を向き、親指が前
        hand(s, g("wr"), g("tip") - g("wr"), parts)
        # 足: かかと→つま先の回転体、裏は平ら
        x = g("an").x
        parts.append((part(f"mnq_foot.{s}", [(0.015, 0.0), (0.033, 0.012), (0.043, 0.06), (0.048, 0.15), (0.045, 0.21), (0.028, 0.252), (0.01, 0.26)],
                           (x, -0.06, 0.036), (0.04 * (1 if x > 0 else -1), 1, 0), g("an"), sx=1.0, sy=0.85, floor=True), f"foot.{s}"))
        for nm, k, r, bone in (("shoulder", "sh", 0.056, "upper_arm"), ("elbow", "el", 0.04, "forearm"), ("wrist", "wr", 0.029, "hand"),
                               ("hip", "hip", 0.074, "thigh"), ("knee", "kn", 0.053, "shin"), ("ankle", "an", 0.034, "foot")):
            parts.append((ball(f"mnq_{nm}_joint.{s}", g(k), r), f"{bone}.{s}"))

    parts += EXTRA(J)

    # ---------- リグ ----------
    ad = bpy.data.armatures.new("mannequin_rig"); arm = bpy.data.objects.new("mannequin_rig", ad)
    L.sc().collection.objects.link(arm); bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n, h, t, p in BONES:
        eb = ad.edit_bones.new(n); eb.head = J[h]; eb.tail = J[t] if t else J[h] + Vector((0, 0, 0.2))
        if p: eb.parent = ad.edit_bones[p]; eb.use_connect = False
    for n, h, t, p, z in FB:
        eb = ad.edit_bones.new(n); eb.head = h; eb.tail = t; eb.align_roll(z)
        eb.parent = ad.edit_bones[p]; eb.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    ad.display_type = "STICK"; arm.show_in_front = True
    for o, bone in parts:
        assert bone in ad.bones, bone
        vg = o.vertex_groups.new(name=bone); vg.add(range(len(o.data.vertices)), 1.0, "REPLACE")
        m = o.modifiers.new("rig", "ARMATURE"); m.object = arm
        o.modifiers.move(len(o.modifiers) - 1, 0)
        mw = o.matrix_world.copy(); o.parent = arm; o.matrix_world = mw
    print("BONES", len(ad.bones), "PARTS", len(parts))
    for o, _ in parts:
        a = o.data.attributes.new("rest", "FLOAT_VECTOR", "POINT")  # 静止姿勢の座標(線をポーズに追従させる)
        a.data.foreach_set("vector", [c for v in o.data.vertices for c in v.co])
        if o.name in MARKS: o.data.materials[0] = body_mat(o.name + "_marks", MARKS[o.name])
    return [o for o, _ in parts], arm


def rot(arm, n, axis, deg):
    """ボーン n を、静止姿勢の世界の軸 axis まわりに deg 度(親の動きの上に重ねる)"""
    R = arm.data.bones[n].matrix_local.to_3x3()
    q = (R.inverted() @ Quaternion(axis, math.radians(deg)).to_matrix() @ R).to_quaternion()
    pb = arm.pose.bones[n]; pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = q


POSE = [("upper_arm.R", (1, 0, 0), 75), ("forearm.R", (1, 0, 0), 55), ("hand.R", (0, 1, 0), 20),
        ("upper_arm.L", (0, 1, 0), 50), ("forearm.L", (0, 1, 0), 35),
        ("thigh.L", (1, 0, 0), 55), ("shin.L", (1, 0, 0), -85), ("foot.L", (1, 0, 0), 25),
        ("spine", (0, 0, 1), 15), ("neck", (0, 1, 0), 15), ("head", (0, 0, 1), -30)]


def pose_shots(objs, arm, outdir, samples, width):
    for n, ax, dg in POSE: rot(arm, n, ax, dg)
    curl(arm, "R", 80, thumb=35); curl(arm, "L", {"index": 5, "middle": 25, "ring": 45, "pinky": 60}, thumb=10)   # 右=握り、左=ゆるく開く
    bpy.context.view_layer.update()
    s = L.sc(); lo, hi = L.studio(objs, face=(0.6, 0.8, 0.3)); c = (lo + hi) / 2; size = max(hi - lo)
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.view_settings.view_transform = "Standard"
    for nm, d in (("extra_pose_34", (0.6, 0.8, 0.25)), ("extra_pose_side", (1, 0.05, 0.1)), ("extra_pose_back", (-0.6, -0.8, 0.3))):
        L.aim_lights(c, d); cam = L.camera(nm, c + Vector(d).normalized() * size * 4.2, c, lens=85)
        L.shoot(cam, f"{outdir}/{nm}.png", (width, width))
        bpy.data.objects.remove(cam)
    for sd in "RL":
        hb = arm.pose.bones[f"hand.{sd}"]; hc = arm.matrix_world @ ((hb.head + hb.tail) / 2)
        for k, d in enumerate(((0.5, 0.8, 0.3), (-0.8, 0.3, 0.2) if sd == "R" else (0.8, 0.3, 0.2))):
            nm = f"extra_hand_{sd}{k}"; L.aim_lights(hc, d); cam = L.camera(nm, hc + Vector(d).normalized() * 0.55, hc, lens=85)
            L.shoot(cam, f"{outdir}/{nm}.png", (width // 2, width // 2)); bpy.data.objects.remove(cam)
    for n in ("backdrop", "key", "fill", "rim"): bpy.data.objects.remove(s.objects[n])
    for pb in arm.pose.bones: pb.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()


# ---------- 接触の変形(肉のつぶれ・ふくらみ) ----------
# 物理シミュレーション(フレームを進める Soft Body)ではなく、ポーズを付けた瞬間に決まる「接触の変形」。
# やわらかい部品に、コレクション mnq_colliders の物(マネキンの手・椅子など)が食い込むと、
# 食い込んだ点を相手の表面まで押し戻し(へこみ=相手の形)、押しのけた分をまわりに盛り上げる(ふくらみ)。
SOFT = {"mnq_head": 6, "mnq_chest": 6, "mnq_pelvis": 9, "mnq_upper_arm.L": 8, "mnq_upper_arm.R": 8,
        "mnq_thigh.L": 11, "mnq_thigh.R": 11, "mnq_shin.L": 8, "mnq_shin.R": 8}   # 部品名: ふくらみの強さ(太ももは断面積がほぼ保たれる値)
HARD = ("mnq_hand.", "mnq_thumb_", "mnq_index_", "mnq_middle_", "mnq_ring_", "mnq_pinky_")  # 押す側(マネキンの手)


def soft_tree():
    t = bpy.data.node_groups.new("mnq_soft_contact", "GeometryNodeTree")
    io = t.interface
    for n, st, io_ in (("Geometry", "NodeSocketGeometry", "INPUT"), ("Colliders", "NodeSocketCollection", "INPUT"),
                       ("Bulge", "NodeSocketFloat", "INPUT"), ("Spread", "NodeSocketInt", "INPUT"),
                       ("Smooth", "NodeSocketInt", "INPUT"), ("Max Depth", "NodeSocketFloat", "INPUT"), ("Share", "NodeSocketFloat", "INPUT"),
                       ("Geometry", "NodeSocketGeometry", "OUTPUT")):
        io.new_socket(n, in_out=io_, socket_type=st)
    N = t.nodes.new; K = t.links.new
    gi = N("NodeGroupInput"); go = N("NodeGroupOutput")

    def vm(op, a, b=None, sc=None):
        n = N("ShaderNodeVectorMath"); n.operation = op; K(a, n.inputs[0])
        if b is not None: K(b, n.inputs[1])
        if sc is not None:
            if isinstance(sc, (int, float)): n.inputs[3].default_value = sc
            else: K(sc, n.inputs[3])
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else n.outputs["Vector"]

    def m(op, a, b=None):
        n = N("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: K(v, n.inputs[i])
        return n.outputs[0]

    ci = N("GeometryNodeCollectionInfo"); ci.transform_space = "RELATIVE"; K(gi.outputs["Colliders"], ci.inputs["Collection"])
    rz = N("GeometryNodeRealizeInstances"); K(ci.outputs[0], rz.inputs[0])
    P = N("GeometryNodeInputPosition").outputs[0]; Nn = N("GeometryNodeInputNormal").outputs[0]
    # 体の内側(法線の逆)へ光線を飛ばし、相手の中から出る面(法線が光線と同じ向き)に当たれば「食い込んでいる」
    dirn = vm("SCALE", Nn, sc=-1.0)
    rc = N("GeometryNodeRaycast"); K(rz.outputs[0], rc.inputs["Target Geometry"]); K(P, rc.inputs["Source Position"])
    K(dirn, rc.inputs["Ray Direction"]); K(gi.outputs["Max Depth"], rc.inputs["Ray Length"])
    C = rc.outputs["Hit Position"]; dist = rc.outputs["Hit Distance"]
    inside = m("MULTIPLY", rc.outputs["Is Hit"], m("GREATER_THAN", vm("DOT_PRODUCT", rc.outputs["Hit Normal"], dirn), 0.0))
    NC = dirn
    depth = m("MULTIPLY", inside, dist)
    push = vm("SCALE", vm("ADD", vm("SUBTRACT", C, P), vm("SCALE", NC, sc=0.0005)), sc=m("MULTIPLY", inside, gi.outputs["Share"]))   # 相手の表面の少し外まで(体の内側へ)。Share=受け持つ割合(押し合う相手もへこむときは0.5)
    bl = N("GeometryNodeBlurAttribute"); bl.data_type = "FLOAT_VECTOR"; K(push, bl.inputs["Value"]); K(gi.outputs["Smooth"], bl.inputs["Iterations"])
    # ふくらみ: 押し戻しの向きと量を広くぼかし、押された向きに直角な成分だけ外へ出す(上から押せば横へ逃げる)
    bd = N("GeometryNodeBlurAttribute"); bd.data_type = "FLOAT_VECTOR"; K(push, bd.inputs["Value"]); K(gi.outputs["Spread"], bd.inputs["Iterations"])
    mag = vm("LENGTH", bd.outputs[0]); u = vm("NORMALIZE", bd.outputs[0])
    perp = vm("SUBTRACT", Nn, vm("SCALE", u, sc=vm("DOT_PRODUCT", Nn, u)))
    bulge = m("MULTIPLY", m("MULTIPLY", mag, gi.outputs["Bulge"]), m("SUBTRACT", 1.0, inside))
    outside = vm("ADD", bl.outputs[0], vm("SCALE", perp, sc=bulge))     # へこみの縁はなめらかに
    sw = N("GeometryNodeSwitch"); sw.input_type = "VECTOR"
    K(m("GREATER_THAN", inside, 0.5), sw.inputs["Switch"]); K(outside, sw.inputs["False"]); K(push, sw.inputs["True"])
    sp = N("GeometryNodeSetPosition"); K(gi.outputs["Geometry"], sp.inputs["Geometry"]); K(sw.outputs[0], sp.inputs["Offset"])
    K(sp.outputs[0], go.inputs[0])
    return t


def soft_setup(objs):
    """やわらかい部品に接触の変形を付ける。押す側はコレクション mnq_colliders(椅子などの小道具はここに入れる)"""
    col = bpy.data.collections.new("mnq_colliders"); L.sc().collection.children.link(col)
    for o in objs:
        if o.name.startswith(HARD): col.objects.link(o)
    t = soft_tree(); ids = {it.name: it.identifier for it in t.interface.items_tree if getattr(it, "in_out", "") == "INPUT"}
    for o in objs:
        if o.name not in SOFT: continue
        o.modifiers["subd"].levels = o.modifiers["subd"].render_levels = 3   # へこみに相手の形が出るよう細かく(広がりの回数が表示と描画で同じになるよう両方3)
        md = o.modifiers.new("soft_contact", "NODES"); md.node_group = t
        md[ids["Colliders"]] = col; md[ids["Bulge"]] = SOFT[o.name]; md[ids["Spread"]] = 300
        md[ids["Smooth"]] = 2; md[ids["Max Depth"]] = 0.05; md[ids["Share"]] = 1.0
    mutual_setup(objs, t, ids)
    return col


# 体の部品どうしの押し合い。相手は「リグで曲げただけの形(へこむ前)」の写し(プロキシ)にする。
# お互いのへこんだ後の形を参照し合うと依存のループになるため。両方がへこむので、それぞれ食い込みの半分(Share 0.5)を受け持つ。
# 関節でつながる部品どうし(太ももと腰など)はわざと重ねてあるので、組にしない。
MUTUAL = [("mnq_thigh.L", "mnq_thigh.R")]


def mutual_setup(objs, t, ids):
    by = {o.name: o for o in objs}
    for a, b in MUTUAL:
        for me, other in ((by[a], by[b]), (by[b], by[a])):
            px = other.copy(); px.name = other.name + "_proxy"   # メッシュは共有。シーンには置かない(描画されない)
            for m_ in [m_ for m_ in px.modifiers if m_.type == "NODES"]: px.modifiers.remove(m_)
            px.modifiers["subd"].levels = px.modifiers["subd"].render_levels = 2
            pc = bpy.data.collections.new("mnq_mutual_" + me.name.replace("mnq_", "")); pc.objects.link(px)
            md = me.modifiers.new("soft_mutual", "NODES"); md.node_group = t
            md[ids["Colliders"]] = pc; md[ids["Bulge"]] = SOFT[me.name]; md[ids["Spread"]] = 300
            md[ids["Smooth"]] = 2; md[ids["Max Depth"]] = 0.05; md[ids["Share"]] = 0.5


def soft_on(objs, on):
    for o in objs:
        for n in ("soft_contact", "soft_mutual"):
            if n in o.modifiers: o.modifiers[n].show_viewport = on; o.modifiers[n].show_render = on


def aim(arm, n, d, roll_from=None):
    """ボーン n を(アーマチュア空間で)向き d に向ける。静止姿勢からの最小回転"""
    b = arm.data.bones[n]; pb = arm.pose.bones[n]; bpy.context.view_layer.update()
    R = b.matrix_local.to_3x3(); q = R.col[1].rotation_difference(Vector(d).normalized())
    M = (q.to_matrix() @ R).to_4x4(); M.translation = pb.head.copy(); pb.matrix = M
    bpy.context.view_layer.update()


def world_pts(objs):
    dg = bpy.context.evaluated_depsgraph_get(); pts = []
    for o in objs:
        ev = o.evaluated_get(dg); me = ev.to_mesh(); mw = o.matrix_world
        pts += [mw @ v.co for v in me.vertices]; ev.to_mesh_clear()
    return pts


def bvh_world(o):
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); ev = o.evaluated_get(dg); me = ev.to_mesh(); mw = o.matrix_world
    t = BVHTree.FromPolygons([mw @ v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons]); ev.to_mesh_clear()
    return t


def max_pen(pts, tree):
    worst = 0.0
    for p in pts:
        c, n, i, d = tree.find_nearest(p)
        if c is not None and (p - c).dot(n) < 0: worst = max(worst, d)
    return worst


def contact_shots(objs, arm, outdir, samples, width, col):
    """確認用の場面: 椅子に座り(太もも・お尻)、右肘を右膝について頬杖(頬)。接触の変形あり/なしを撮り比べる"""
    by = {o.name: o for o in objs}; ab = lambda p: p - arm.location   # 世界→アーマチュア空間(移動だけ)
    soft_on(objs, False)
    # 座る: 太ももを前へ水平、すねを下へ。足首が元の高さに来るまで全体を下げる
    for s in "LR": rot(arm, f"thigh.{s}", (1, 0, 0), 90); rot(arm, f"shin.{s}", (1, 0, 0), -90)
    bpy.context.view_layer.update()
    an = arm.matrix_world @ arm.pose.bones["shin.L"].tail; arm.location.z += ANK_Z - an.z; bpy.context.view_layer.update()
    thighs = [by["mnq_thigh.L"], by["mnq_thigh.R"], by["mnq_pelvis"]]
    zmin = min(p.z for p in world_pts(thighs)); kn = arm.matrix_world @ arm.pose.bones["thigh.L"].tail
    top = zmin + 0.03   # 座面が3cm食い込む高さ
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); seat = L.obj_from_bm("chair_seat", bm, subsurf=0)
    seat.scale = (0.5, kn.y - 0.06 + 0.25, 0.05); seat.location = (0, (kn.y - 0.06 - 0.25) / 2, top - 0.025)
    seat.data.materials.append(L.principled("chair_wood", (0.25, 0.16, 0.09), rough=0.5)[0])
    bv = seat.modifiers.new("bevel", "BEVEL"); bv.width = 0.008; bv.segments = 3
    col.objects.link(seat)
    # 頬杖: 前かがみになり、右肘を右膝の上につき、握った右手のこぶしに右の頬をのせる
    curl(arm, "R", 95, thumb=45)
    knee = ab(arm.matrix_world @ arm.pose.bones["thigh.R"].tail)
    E = knee + Vector((0.01, -0.02, 0.053 + 0.035)) * (H / 1.75)     # 肘の球(半径4cm)が膝の球(半径5.3cm)の上に乗る位置
    fist = [o for o in objs if o.name.endswith(".R") and o.name.startswith(HARD)]
    head = by["mnq_head"]; hb = arm.data.bones["head"]; hp = arm.pose.bones["head"]

    def lean(a_):   # 腰から前へ a_ 度倒す(腕の付け根から肘までが上腕の長さになる角度を探す)
        arm.pose.bones["spine"].rotation_quaternion = (1, 0, 0, 0); rot(arm, "spine", (1, 0, 0), -a_)
        bpy.context.view_layer.update(); return (ab(arm.matrix_world @ arm.pose.bones["upper_arm.R"].head) - E).length
    lo_, hi_ = 0.0, 80.0
    for _ in range(18):
        mid = (lo_ + hi_) / 2
        if lean(mid) > UA: lo_ = mid
        else: hi_ = mid
    lean(lo_); S = ab(arm.matrix_world @ arm.pose.bones["upper_arm.R"].head); aim(arm, "upper_arm.R", E - S)
    # 左腕は下へ垂らす
    for n in ("upper_arm.L", "forearm.L", "hand.L"): aim(arm, n, Vector((-0.2, 0.1, -1)))

    def cheek():
        bpy.context.view_layer.update(); tree = bvh_world(head)
        Rm = (arm.matrix_world @ hp.matrix @ hb.matrix_local.inverted()).to_3x3()
        hc = arm.matrix_world @ hp.matrix @ hb.matrix_local.inverted() @ Vector((0, 0.012, 1.63 * H / 1.75))
        d = (Rm @ Vector((0.75, 0.35, -0.55))).normalized()   # 右の頬(横・前・下寄り)
        C_, *_ = tree.ray_cast(hc + d * 0.4, -d); return C_, tree

    def place(b_):   # 首を前へ b_ 度、頭を右へ12度かしげ、前腕を頬へ向ける
        for n in ("neck", "head"): arm.pose.bones[n].rotation_quaternion = (1, 0, 0, 0)
        rot(arm, "neck", (1, 0, 0), -b_); rot(arm, "head", (0, 1, 0), 12)
        C_, tree = cheek(); aim(arm, "forearm.R", ab(C_) - E); aim(arm, "hand.R", ab(C_) - E)
        return max_pen(world_pts(fist), tree), C_
    lo_, hi_ = -30.0, 60.0
    for _ in range(18):
        mid = (lo_ + hi_) / 2
        if place(mid)[0] > 0.02: hi_ = mid
        else: lo_ = mid
    pen, C = place(lo_)
    print("CHEEK pen", round(pen, 4), "neck", round(lo_, 1), "SEAT top", round(top, 3))
    # 撮影
    s = L.sc(); allo = objs + [seat]; lo, hi = L.studio(allo, face=(0.6, 0.8, 0.3)); size = max(hi - lo); cen = (lo + hi) / 2
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.view_settings.view_transform = "Standard"
    thy = (arm.matrix_world @ arm.pose.bones["thigh.L"].head).y * 0.45 + kn.y * 0.55
    for on in (False, True):
        soft_on(objs, on); tag = "on" if on else "off"
        L.aim_lights(cen, (0.6, 0.8, 0.25)); cam = L.camera("c", cen + Vector((0.6, 0.8, 0.25)).normalized() * size * 3.2, cen, lens=85)
        L.shoot(cam, f"{outdir}/extra_sit_{tag}.png", (width, width)); bpy.data.objects.remove(cam)
        # 太ももの断面(前から見て、太ももの途中で切る)
        cz = top + 0.04; cam = L.camera("c", Vector((0, 1.5, cz)), Vector((0, 0, cz)), ortho=0.55)
        cam.data.clip_start = 1.5 - thy; L.aim_lights(Vector((0, thy, cz)), (0.2, 1, 0.3))
        L.shoot(cam, f"{outdir}/extra_thigh_cut_{tag}.png", (width // 2, width // 2)); bpy.data.objects.remove(cam)
        L.aim_lights(cen, (1, 0.1, 0.15)); cam = L.camera("c", cen + Vector((1, 0.1, 0.15)).normalized() * size * 3.2, cen, lens=85)
        L.shoot(cam, f"{outdir}/extra_sit_side_{tag}.png", (width, width)); bpy.data.objects.remove(cam)
        # 頬の寄りと、頬の位置で前後に切った断面(前から)
        L.aim_lights(C, (0.8, 0.5, -0.1)); cam = L.camera("c", C + Vector((0.8, 0.5, -0.1)).normalized() * 0.45, C, lens=85)
        L.shoot(cam, f"{outdir}/extra_cheek_{tag}.png", (width // 2, width // 2)); bpy.data.objects.remove(cam)
        cam = L.camera("c", C + Vector((0, 1.0, 0)), C, ortho=0.3); cam.data.clip_start = 1.0; L.aim_lights(C, (0.3, 1, 0.3))
        L.shoot(cam, f"{outdir}/extra_cheek_cut_{tag}.png", (width // 2, width // 2)); bpy.data.objects.remove(cam)
    soft_on(objs, True)
    for n in ("backdrop", "key", "fill", "rim"): bpy.data.objects.remove(s.objects[n])
    bpy.data.objects.remove(seat); arm.location = (0, 0, 0)
    for pb in arm.pose.bones: pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0); pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


def mutual_shots(objs, arm, outdir, samples, width, col):
    """確認用の場面: 椅子に座って脚を組む(右の太ももを左の太ももに乗せる)。左右の太ももの押し合いを、あり/なしで撮り比べる"""
    by = {o.name: o for o in objs}; ab = lambda p: p - arm.location
    soft_on(objs, False)
    for s in "LR": rot(arm, f"thigh.{s}", (1, 0, 0), 90); rot(arm, f"shin.{s}", (1, 0, 0), -90)
    bpy.context.view_layer.update()
    an = arm.matrix_world @ arm.pose.bones["shin.L"].tail; arm.location.z += ANK_Z - an.z; bpy.context.view_layer.update()
    zmin = min(p.z for p in world_pts([by["mnq_thigh.L"], by["mnq_pelvis"]])); kn = arm.matrix_world @ arm.pose.bones["thigh.L"].tail
    top = zmin + 0.03
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); seat = L.obj_from_bm("chair_seat", bm, subsurf=0)
    seat.scale = (0.5, kn.y - 0.06 + 0.25, 0.05); seat.location = (0, (kn.y - 0.06 - 0.25) / 2, top - 0.025)
    seat.data.materials.append(L.principled("chair_wood", (0.25, 0.16, 0.09), rough=0.5)[0])
    bv = seat.modifiers.new("bevel", "BEVEL"); bv.width = 0.008; bv.segments = 3
    col.objects.link(seat)
    # 右の太ももを、左の膝の少し手前の上へ向け、すねは左のすねの外へ垂らす。高さは、食い込みが2cmになる所を探す
    KL = ab(arm.matrix_world @ arm.pose.bones["thigh.L"].tail); HR = ab(arm.matrix_world @ arm.pose.bones["thigh.R"].head)
    tl = bvh_world(by["mnq_thigh.L"])

    def cross(h):
        aim(arm, "thigh.R", KL + Vector((0.02, -0.05, h)) - HR); aim(arm, "shin.R", Vector((-0.15, 0.3, -1)))
        pts = world_pts([by["mnq_thigh.R"]]); best = (0.0, None)
        for p in pts:
            c, n, i, d = tl.find_nearest(p)
            if c is not None and (p - c).dot(n) < 0 and d > best[0]: best = (d, p)
        return best
    lo_, hi_ = 0.0, 0.3
    for _ in range(16):
        mid = (lo_ + hi_) / 2
        if cross(mid)[0] > 0.02: lo_ = mid
        else: hi_ = mid
    pen, Cp = cross(hi_)
    print("CROSS pen", round(pen, 4), "h", round(hi_, 3), "at", [round(v, 3) for v in Cp])
    s = L.sc(); allo = objs + [seat]; lo, hi = L.studio(allo, face=(0.6, 0.8, 0.3))
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.view_settings.view_transform = "Standard"
    cen = Cp + Vector((0, 0, -0.02))
    for on in (False, True):
        soft_on(objs, on); tag = "on" if on else "off"
        d = Vector((0.55, 0.75, 0.45)); L.aim_lights(cen, d); cam = L.camera("c", cen + d.normalized() * 1.3, cen, lens=85)
        L.shoot(cam, f"{outdir}/extra_cross_{tag}.png", (width // 2, width // 2)); bpy.data.objects.remove(cam)
        # 断面: 前から、食い込みの一番深い所の奥行きで切る(左の太ももは輪切り、右の太ももは斜めに切れる)
        cam = L.camera("c", Vector((Cp.x, Cp.y + 1.0, Cp.z)), Cp, ortho=0.4); cam.data.clip_start = 1.0
        L.aim_lights(Cp, (0.2, 1, 0.3)); L.shoot(cam, f"{outdir}/extra_cross_cut_{tag}.png", (width // 2, width // 2)); bpy.data.objects.remove(cam)
    soft_on(objs, True)
    for n in ("backdrop", "key", "fill", "rim"): bpy.data.objects.remove(s.objects[n])
    bpy.data.objects.remove(seat); arm.location = (0, 0, 0)
    for pb in arm.pose.bones: pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0); pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


# ---------- アウトライン(Freestyleなし。モディファイアの裏返しの殻 = インバーテッドハル) ----------
# 各部品の最後に Solidify(Offset +1・法線反転)を付け、少し外へ裏返しの殻を作る。殻の材質は「裏から見た面だけ黒」。
# 手前の殻は透け、体の外にはみ出した縁(輪郭)だけが黒く見える。ポーズ・接触の変形のあとに付くので、輪郭も追従する。
OUTLINE_W = 0.004     # 線の太さ(m)。手と指は半分
OUTLINE_COL = (0.02, 0.02, 0.025)


def outline_mat():
    m = bpy.data.materials.new("mannequin_outline"); m.use_nodes = True; m.use_backface_culling = True
    nt = m.node_tree; nt.nodes.clear(); N = nt.nodes.new; K = nt.links.new
    out = N("ShaderNodeOutputMaterial"); em = N("ShaderNodeEmission"); em.inputs["Color"].default_value = (*OUTLINE_COL, 1)
    tr = N("ShaderNodeBsdfTransparent"); geo = N("ShaderNodeNewGeometry"); lp = N("ShaderNodeLightPath"); mix = N("ShaderNodeMixShader")
    inv = N("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0; K(lp.outputs["Is Camera Ray"], inv.inputs[1])
    mx = N("ShaderNodeMath"); mx.operation = "MAXIMUM"; K(geo.outputs["Backfacing"], mx.inputs[0]); K(inv.outputs[0], mx.inputs[1])
    # 黒くするのは「カメラから見て表向き(=殻の奥側)」だけ。影・照明の光は通す(通さないと中の体が影で真っ黒になる。Cycles)
    K(mx.outputs[0], mix.inputs[0]); K(em.outputs[0], mix.inputs[1]); K(tr.outputs[0], mix.inputs[2])
    K(mix.outputs[0], out.inputs["Surface"])
    return m


def outline_setup(objs):
    om = outline_mat()
    for o in objs:
        n = len(o.data.materials)
        for _ in range(n): o.data.materials.append(om)   # 元の材質番号+n が全部アウトラインになる
        md = o.modifiers.new("outline", "SOLIDIFY")
        md.thickness = OUTLINE_W * (0.5 if o.name.startswith(HARD) else 1.0); md.offset = 1.0
        md.use_flip_normals = True; md.use_rim = False; md.material_offset = n   # Offset +1 では、反転すると材質を替えた殻が外側・内向きになる(球で確認 2026-12-09)


def main(outline=False):
    outdir, samples, width = L.args(); os.makedirs(outdir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs, arm = build()
    col = soft_setup(objs)
    if outline: outline_setup(objs)
    reports = [L.topo_report(o) for o in objs]
    for r in reports: print("TOPO", json.dumps(r, ensure_ascii=False))
    L.save(objs + [arm], outdir, reports)
    w = min(width, 1000)
    L.render_six(objs, outdir, samples, w, aspect=1.0)
    pose_shots(objs, arm, outdir, samples, w)
    if not outline:
        contact_shots(objs, arm, outdir, samples, w, col)
        mutual_shots(objs, arm, outdir, samples, w, col)
    L.render_review(objs, outdir, samples, width, [("hero", (0.62, 0.78, 0.25)), ("side", (0.95, 0.25, 0.12))])
    bad = [r for r in reports if r["FAIL"]]
    if bad: print("TOPO FAIL", [(r["name"], r["FAIL"]) for r in bad]); sys.exit(1)


if __name__ == "__main__":
    main()
