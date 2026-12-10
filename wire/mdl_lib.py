"""
Claudeが手で組むモデリング(mdl_*.py)の共通部品。単位はm。
・形: lathe(回転体)・sweep(断面を道に沿わせる)・cap(穴を四角形の格子で塞ぐ)。どれも四角形だけのケージを作り、Subdivisionで滑らかにする
・検査: topo_report(三角形・多角形・非多様体・極・法線の向き・浮いた点)。FAILが1つでもあればジョブを落とす
・確認: render_review(写実2枚+ケージの線画4方向)、save(.blend/.glb/topo.json)
エントリの書き方: build()でモデルのオブジェクトのリストを返し、mdl_lib.run(build) を呼ぶ。
"""
import bpy, bmesh, math, os, sys, json
from mathutils import Vector, Matrix

PI = math.pi


def args():
    """-- <outdir> [samples] [解像度の幅]"""
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return (a[0] if a else "out"), (int(a[1]) if len(a) > 1 else 64), (int(a[2]) if len(a) > 2 else 1280)


def sc():
    return bpy.context.scene


# ---------- メッシュの組み立て ----------
def obj_from_bm(name, bm, mats=(), subsurf=2, smooth=True):
    me = bpy.data.meshes.new(name)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); sc().collection.objects.link(o)
    for m in mats: me.materials.append(m)
    for p in me.polygons: p.use_smooth = smooth
    if subsurf:
        s = o.modifiers.new("subd", "SUBSURF"); s.levels = subsurf; s.render_levels = subsurf
    return o


def lathe(bm, profile, segs=32, mat_of_seg=None):
    """Z軸まわりの回転体。profile=[(r,z),...](r>0)。輪の帯ごとの材質番号 mat_of_seg[i]。
    返り値: 各profile点の輪(頂点リスト)"""
    rings = []
    for r, z in profile:
        rings.append([bm.verts.new((r * math.cos(2 * PI * k / segs), r * math.sin(2 * PI * k / segs), z)) for k in range(segs)])
    for i in range(len(rings) - 1):
        a, b = rings[i], rings[i + 1]
        for k in range(segs):
            f = bm.faces.new((a[k], a[(k + 1) % segs], b[(k + 1) % segs], b[k]))
            if mat_of_seg: f.material_index = mat_of_seg[i]
    return rings


def cap(bm, ring, mat=0, z=None):
    """閉じた輪(頂点数4k)を、四角形の格子で塞ぐ(三角形の扇にしない=Subdivisionで尖らない)。
    輪を4辺に分け、Coonsパッチで内部の点を置く。"""
    n = len(ring); assert n % 4 == 0, "capの輪は4の倍数"
    k = n // 4
    # 4辺: 下 s0[0..k], 右 s1, 上 s2(逆向き), 左 s3(逆向き)
    side = [ring[i * k:(i + 1) * k + 1] if i < 3 else ring[3 * k:] + [ring[0]] for i in range(4)]
    bot, right, top, left = side[0], side[1], side[2][::-1], side[3][::-1]
    P = lambda v: v.co.copy()
    grid = [[None] * (k + 1) for _ in range(k + 1)]
    for i in range(k + 1):
        grid[0][i] = bot[i]; grid[k][i] = top[i]
        grid[i][0] = left[i]; grid[i][k] = right[i]
    c00, c10, c01, c11 = P(bot[0]), P(bot[k]), P(top[0]), P(top[k])
    for j in range(1, k):
        for i in range(1, k):
            u, v = i / k, j / k
            p = (P(bot[i]) * (1 - v) + P(top[i]) * v + P(left[j]) * (1 - u) + P(right[j]) * u
                 - (c00 * (1 - u) * (1 - v) + c10 * u * (1 - v) + c01 * (1 - u) * v + c11 * u * v))
            if z is not None: p.z = z
            grid[j][i] = bm.verts.new(p)
    for j in range(k):
        for i in range(k):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.material_index = mat
    return grid


def catmull(pts, n):
    """制御点を通る滑らかな曲線を n 点で返す(端は制御点そのもの)"""
    P = [Vector(p) for p in pts]; P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for s in range(n):
        t = s / (n - 1) * (len(P) - 3); i = min(int(t), len(P) - 4); u = t - i
        p0, p1, p2, p3 = P[i:i + 4]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return out


def sweep(bm, path, section, up=(0, 1, 0), scale=None, mat=0, caps=True):
    """断面section=[(u,v),...](閉じた輪・4の倍数)を path に沿って並べ、四角形でつなぐ。
    u は道に直交する面内の「upとの外積」方向、v は up 方向。scale(t)で断面の倍率(端を太らせる等)。"""
    up = Vector(up); rings = []; n = len(path)
    for i, p in enumerate(path):
        T = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        X = T.cross(up).normalized(); Y = X.cross(T).normalized()
        s = scale(i / (n - 1)) if scale else 1.0
        rings.append([bm.verts.new(p + (X * u + Y * v) * s) for u, v in section])
    m = len(section)
    for i in range(n - 1):
        a, b = rings[i], rings[i + 1]
        for k in range(m):
            bm.faces.new((a[k], a[(k + 1) % m], b[(k + 1) % m], b[k])).material_index = mat
    if caps:
        cap(bm, rings[0], mat); cap(bm, rings[-1], mat)
    return rings


def rounded_rect(w, h, r, per_corner=2):
    """角丸の長方形の断面(頂点数は4の倍数)。Subdivisionをかける前提なので点は少なくてよい"""
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for j in range(per_corner):
            a = math.radians(a0 + 90 * (j + 0.5) / per_corner)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


# ---------- 材質 ----------
def principled(name, color, rough=0.5, metal=0.0, coat=0.0, coat_rough=0.03):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat:
        b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = coat_rough
    m.diffuse_color = (*color, 1)
    return m, b


def add_noise(m, b, socket, scale, lo, hi, detail=4.0):
    """bの入力socketに、lo〜hiのノイズ(ムラ)をつなぐ"""
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale; nz.inputs["Detail"].default_value = detail
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = lo; mr.inputs["To Max"].default_value = hi
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"]); nt.links.new(mr.outputs["Result"], b.inputs[socket])
    return nz


def add_bump(m, b, scale, strength, detail=6.0):
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale; nz.inputs["Detail"].default_value = detail
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = strength; bp.inputs["Distance"].default_value = 0.001
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])


# ---------- 検査 ----------
def topo_report(o, allow_boundary=False, hard=False):
    """ケージ(モディファイア前)を検査。FAILは作り直す、WARNは理由を言えればよい。
    hard=True(ハードサーフェス: Bevel+Weighted Normal、Subdivisionなし)では、平らな多角形はWARN、平らでない多角形はFAIL"""
    bm = bmesh.new(); bm.from_mesh(o.data); bm.edges.ensure_lookup_table()
    sides = {}
    for f in bm.faces: sides[len(f.verts)] = sides.get(len(f.verts), 0) + 1
    nf = len(bm.faces)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    loose_v = sum(1 for v in bm.verts if not v.link_edges)
    loose_e = sum(1 for e in bm.edges if not e.link_faces)
    tiny = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    flip = 0  # 隣り合う面が同じ向きで辺をたどる=法線が裏返っている
    for e in bm.edges:
        if len(e.link_faces) == 2:
            d = []
            for f in e.link_faces:
                vs = list(f.verts); i = vs.index(e.verts[0])
                d.append(vs[(i + 1) % len(vs)] == e.verts[1])
            flip += d[0] == d[1]
    poles = sum(1 for v in bm.verts if len(v.link_edges) >= 6)
    size = max(o.dimensions) or 1.0
    warped = sum(1 for f in bm.faces if len(f.verts) > 4 and max(abs((v.co - f.verts[0].co).dot(f.normal)) for v in f.verts) > size * 2e-4)
    bm.free()
    quads = sides.get(4, 0); tris = sides.get(3, 0); ngons = nf - quads - tris
    dims = [round(x, 4) for x in o.dimensions]
    fails, warns = [], []
    if ngons and not hard: fails.append(f"5角形以上 {ngons}")
    if ngons and hard: warns.append(f"平らな多角形 {ngons - warped}")
    if warped: fails.append(f"平らでない多角形 {warped}")
    if nonman: fails.append(f"非多様体の辺 {nonman}")
    if flip: fails.append(f"法線の向きがばらばら {flip}")
    if loose_v or loose_e: fails.append(f"浮いた点・辺 {loose_v}/{loose_e}")
    if tiny: fails.append(f"面積0の面 {tiny}")
    if boundary and not allow_boundary: fails.append(f"開いた縁 {boundary}")
    if tris: warns.append(f"三角形 {tris}")
    if poles: warns.append(f"6本以上の極 {poles}")
    return {"name": o.name, "faces": nf, "quads": quads, "quad_ratio": round(quads / max(nf, 1), 4), "tris": tris,
            "ngons": ngons, "nonmanifold": nonman, "boundary": boundary, "flipped": flip, "poles6": poles, "warped": warped,
            "dims_m": dims, "FAIL": fails, "WARN": warns}


# ---------- 撮影 ----------
def bounds(objs):
    dg = bpy.context.evaluated_depsgraph_get(); lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
    for o in objs:
        ev = o.evaluated_get(dg)
        for c in ev.bound_box:
            w = o.matrix_world @ Vector(c); lo = Vector(map(min, lo, w)); hi = Vector(map(max, hi, w))
    return lo, hi


def studio(objs, hdri=None, face=None):
    """製品撮影の照明(銃の動画 gun_video.py で実績のある設定を、物の大きさに合わせて拡大縮小)。
    暗い環境・暗い広い台・面光源3灯(キー/フィル/リム)。face=カメラの向き(中心→カメラ)。灯りはその向きに回す(基準は+X側のカメラ)。
    明るい床やスタジオHDRIは使わない(黒い物に白く映り込んで、材質の判断を誤る。2026-11-29)"""
    lo, hi = bounds(objs); size = max(hi - lo); k = size / 0.2; c = (lo + hi) / 2
    w = sc().world or bpy.data.worlds.new("w"); sc().world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.040, 0.042, 0.047, 1); bg.inputs[1].default_value = 1.0
    bm = bmesh.new(); R = 70 * size
    vs = [bm.verts.new((c.x + x, c.y + y, lo.z)) for x, y in ((-R, -R), (R, -R), (R, R), (-R, R))]; bm.faces.new(vs)
    m, b = principled("backdrop", (0.055, 0.057, 0.062), rough=0.8)
    obj_from_bm("backdrop", bm, [m], subsurf=0)
    th = math.atan2(face[1], face[0]) if face is not None else 0.0; Rz = Matrix.Rotation(th, 3, "Z")
    for name, off, energy, s_, col in (("key", (0.75, 0.55, 0.85), 85, 0.5, (1.0, 0.96, 0.90)), ("fill", (-0.85, 0.20, 0.45), 22, 0.8, (0.85, 0.92, 1.0)),
                                       ("rim", (-0.15, -0.85, 0.65), 60, 0.35, (1.0, 1.0, 1.0))):
        L = bpy.data.lights.new(name, "AREA"); L.energy = energy * k * k; L.size = s_ * k; L.color = col
        ob = bpy.data.objects.new(name, L); sc().collection.objects.link(ob)
        ob.location = c + Rz @ (Vector(off) * k)
        ob.rotation_euler = (c - ob.location).to_track_quat("-Z", "Y").to_euler(); ob.visible_camera = False
        ob["off"] = list(Vector(off) * k)
    return lo, hi


def aim_lights(c, face):
    """3灯をカメラの向き face に合わせて回し直す(上下から撮るときは、横向き成分がなければ+Y側を基準に)"""
    th = math.atan2(face[1], face[0]) if abs(face[0]) + abs(face[1]) > 1e-6 else -PI / 2
    Rz = Matrix.Rotation(th, 3, "Z")
    for n in ("key", "fill", "rim"):
        ob = sc().objects[n]; off = Vector(ob["off"])
        if face[2] < -0.5: off.z = -off.z          # 下から撮るときは灯りも下へ
        ob.location = c + Rz @ off; ob.rotation_euler = (c - ob.location).to_track_quat("-Z", "Y").to_euler()


SIX = [("v_right", (1, 0, 0)), ("v_left", (-1, 0, 0)), ("v_front", (0, 1, 0)), ("v_back", (0, -1, 0)), ("v_top", (0, 0, 1)), ("v_bottom", (0, 0, -1))]


def render_six(objs, outdir, samples, width, flip=False, aspect=9 / 16, dist=4.0):
    """上下前後左右の6方向(写実・Cycles)。下から撮るときは台を消す。
    flip=True: 正面が-Y(人体など)。名前は物から見た向き(v_front=顔の側、v_right=キャラの右手の側)。aspect=高さ/幅、dist=大きさの何倍離れるか"""
    s = sc(); lo, hi = studio(objs); c = (lo + hi) / 2; size = max(hi - lo)
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.view_settings.view_transform = "Standard"
    for name, d in SIX:
        if flip: d = (-d[0], -d[1], d[2])
        s.objects["backdrop"].hide_render = d[2] != 0
        aim_lights(c, d)
        cam = camera(name, c + Vector(d) * size * dist, c, lens=85)
        if d == (0, 0, 1): cam.rotation_euler = (0, 0, 0 if flip else PI / 2)
        if d == (0, 0, -1): cam.rotation_euler = (PI, 0, 0 if flip else PI / 2)
        shoot(cam, f"{outdir}/{name}.png", (width, int(width * aspect)))
    for o in list(s.objects):
        if o.name in ("backdrop", "key", "fill", "rim") or o.name in [n for n, _ in SIX]:
            bpy.data.objects.remove(o)


def camera(name, loc, target, ortho=None, lens=85):
    cd = bpy.data.cameras.new(name); cd.lens = lens; cd.clip_start = 0.001; cd.clip_end = 100
    if ortho: cd.type = "ORTHO"; cd.ortho_scale = ortho
    co = bpy.data.objects.new(name, cd); sc().collection.objects.link(co)
    co.location = loc; co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return co


def shoot(cam, path, res):
    s = sc(); s.camera = cam; s.render.filepath = path
    s.render.resolution_x, s.render.resolution_y = res
    bpy.ops.render.render(write_still=True)


def render_review(objs, outdir, samples, width, views=None):
    """写実(Cycles)2枚と、ケージの線画(Workbench)4枚。views=[(名前,向き)]で写実の向きを変えられる"""
    views = views or [("hero", (-0.62, -0.78, 0.38)), ("side", (0.95, -0.25, 0.18))]
    s = sc(); lo, hi = studio(objs, face=views[0][1]); c = (lo + hi) / 2; size = max(hi - lo); h = int(width * 3 / 4)
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True
    s.view_settings.view_transform = "Standard"
    dist = size * 4.2
    views = views or [("hero", (-0.62, -0.78, 0.38)), ("side", (0.95, -0.25, 0.18))]
    for name, d in views:
        shoot(camera(name, c + Vector(d).normalized() * dist, c, lens=85), f"{outdir}/{name}.png", (width, h))
    # 線画: ケージ(Subdivision前)を線にして、滑らかな面の上に重ねる
    s.render.engine = "BLENDER_WORKBENCH"
    sh = s.display.shading; sh.light = "STUDIO"; sh.color_type = "MATERIAL"; sh.show_cavity = True
    s.view_settings.view_transform = "Standard"
    for o in s.objects:
        if o.name == "backdrop": o.hide_render = True
    clay = bpy.data.materials.new("clay"); clay.diffuse_color = (0.78, 0.78, 0.76, 1)
    ink = bpy.data.materials.new("ink"); ink.diffuse_color = (0.05, 0.08, 0.2, 1)
    for o in objs:
        if o.type != "MESH": continue
        w = o.copy(); w.data = o.data.copy(); s.collection.objects.link(w); w.modifiers.clear()
        wm = w.modifiers.new("wire", "WIREFRAME"); wm.thickness = size * 0.0025; wm.use_replace = True
        w.data.materials.clear(); w.data.materials.append(ink)
        o.data.materials.clear(); o.data.materials.append(clay)  # 書き出しは先に済ませる
    sq = (h, h)
    for name, d, ortho in (("w_front", (0, -1, 0), 1), ("w_side", (1, 0, 0), 1), ("w_top", (0, 0, 1), 1), ("w_34", (-0.62, -0.78, 0.38), 0)):
        cam = camera(name, c + Vector(d).normalized() * dist, c, ortho=size * 1.15 if ortho else None, lens=85)
        if d == (0, 0, 1): cam.rotation_euler = (0, 0, 0)
        shoot(cam, f"{outdir}/{name}.png", sq)


def save(objs, outdir, reports):
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(filepath=f"{outdir}/model.glb", use_selection=True, export_apply=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f"{outdir}/model.blend"))
    with open(f"{outdir}/topo.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=1)


def run(build, allow_boundary=(), views=None):
    outdir, samples, width = args(); os.makedirs(outdir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs = build()
    reports = [topo_report(o, o.name in allow_boundary) for o in objs if o.type == "MESH"]
    for r in reports: print("TOPO", json.dumps(r, ensure_ascii=False))
    save(objs, outdir, reports)
    render_review(objs, outdir, samples, width, views)
    bad = [r for r in reports if r["FAIL"]]
    if bad:
        print("TOPO FAIL", [(r["name"], r["FAIL"]) for r in bad]); sys.exit(1)
