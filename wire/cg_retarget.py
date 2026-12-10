"""MixamoのFBX(骨の回転)を、任意の人型リグへ移す共通部品。前提: 両方とも前=-Y、休止姿勢はTポーズ。
使い方: R = Rig(arm, BONES); c = load_clip(path); f = c.at(秒); W = R.pose(f); R.apply(W, 腰のずれ)"""
import bpy, math
from mathutils import Vector, Quaternion

FINGERS = {f"{a}{i}.{s}": f"{side}Hand{b}{i}" for s, side in (("L", "Left"), ("R", "Right")) for i in (1, 2, 3)
           for a, b in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky"), ("thumb", "Thumb"))}
# {移す先の骨: Mixamoの骨}。別のリグはこの表を差し替える
BONES = dict(hips="Hips", spine="Spine", chest="Spine2", neck="Neck", head="Head", **FINGERS)
for s, side in (("L", "Left"), ("R", "Right")):
    for a, b in dict(shoulder="Shoulder", upper_arm="Arm", forearm="ForeArm", hand="Hand",
                     thigh="UpLeg", shin="Leg", foot="Foot", toe="ToeBase").items():
        BONES[f"{a}.{s}"] = side + b


def next_joint(n):
    """休止姿勢の向きを合わせる骨だけ、次の関節の名前を返す(胴・肩・足は合わせない)"""
    a, _, s = n.partition(".")
    chain = dict(upper_arm="forearm", forearm="hand", hand="middle1", thigh="shin", shin="foot")
    if a in chain: return f"{chain[a]}.{s}"
    if a[-1:] in "12" and a[:-1] in ("index", "middle", "ring", "pinky", "thumb"): return f"{a[:-1]}{int(a[-1]) + 1}.{s}"
    return None


class Clip:
    def __init__(self, fps, frames, rest):
        self.fps, self.frames, self.rest = fps, frames, rest
        self.dur = (len(frames) - 1) / fps
        p = rest["pos"]
        self.leg = (p["LeftUpLeg"] - p["LeftLeg"]).length + (p["LeftLeg"] - p["LeftFoot"]).length

    def at(self, t, loop=False):
        """t秒の姿勢。q=休止からの世界回転、hips=腰のずれ(m)、ankle=足首の休止からの高さ"""
        laps = 0
        x = t * self.fps; n = len(self.frames) - 1
        if loop: laps, x = divmod(x, n)
        x = max(0.0, min(x, n - 1e-4)); i = int(x); u = x - i
        a, b = self.frames[i], self.frames[i + 1]
        travel = self.frames[-1]["hips"] - self.frames[0]["hips"]
        hips = a["hips"].lerp(b["hips"], u) + Vector((travel.x, travel.y, 0)) * laps
        return dict(q={k: a["q"][k].slerp(b["q"][k], u) for k in a["q"]}, hips=hips,
                    ankle={s: a["ankle"][s] + (b["ankle"][s] - a["ankle"][s]) * u for s in "LR"})


def load_clip(path, flip=False):
    """flip=True: 前=-Yの動きを前=+Yのリグ用に、Z軸まわり180度回す"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == "ARMATURE")
    short = lambda n: n.split(":")[-1]
    pb = {short(b.name): b for b in arm.pose.bones}
    sc = bpy.context.scene
    f0, f1 = (int(v) for v in arm.animation_data.action.frame_range)
    fps = sc.render.fps
    M = arm.matrix_world.copy()
    rest_q = {k: (M @ b.bone.matrix_local).to_quaternion() for k, b in pb.items()}
    rest_p = {k: M @ b.bone.head_local for k, b in pb.items()}
    frames = []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        W = arm.matrix_world
        frames.append(dict(
            q={k: (W @ b.matrix).to_quaternion() @ rest_q[k].inverted() for k, b in pb.items()},
            hips=W @ pb["Hips"].head - rest_p["Hips"],
            ankle={s: (W @ pb[side + "Foot"].head).z - rest_p[side + "Foot"].z for s, side in (("L", "Left"), ("R", "Right"))}))
    for o in new: bpy.data.objects.remove(o, do_unlink=True)
    if flip:
        from mathutils import Matrix
        Rz = Matrix.Rotation(math.pi, 3, "Z"); Rq = Rz.to_quaternion()
        for fr in frames:
            fr["q"] = {k: Rq @ q @ Rq.inverted() for k, q in fr["q"].items()}
            fr["hips"] = Rz @ fr["hips"]
        rest_p = {k: Rz @ v for k, v in rest_p.items()}
    return Clip(fps, frames, dict(pos=rest_p))


def mix(a, b, w):
    return dict(q={k: a["q"][k].slerp(b["q"].get(k, a["q"][k]), w) for k in a["q"]}, hips=a["hips"].lerp(b["hips"], w),
                ankle={s: a["ankle"][s] + (b["ankle"][s] - a["ankle"][s]) * w for s in "LR"})


class Rig:
    def __init__(self, arm, bones=BONES):
        self.arm = arm
        B = arm.data.bones
        self.map = {k: v for k, v in bones.items() if k in B}
        self.head = {b.name: b.head_local.copy() for b in B}
        self.L = {b.name: b.matrix_local.to_3x3() for b in B}
        self.order = sorted(self.map, key=lambda n: len(B[n].parent_recursive))
        self.parent = {n: next((p.name for p in B[n].parent_recursive if p.name in self.map), None) for n in self.map}
        self.leg = (self.head["thigh.L"] - self.head["shin.L"]).length + (self.head["shin.L"] - self.head["foot.L"]).length
        self.align = None
        self.prev = {}
        self.hip = next((k for k, v in bones.items() if v == "Hips"), "hips")   # 腰の骨(銀髪=hips、マネキン=pelvis)

    def _align(self, clip):
        A = {}
        for n in self.map:
            c = next_joint(n)
            if c in self.map:
                src = clip.rest["pos"][self.map[c]] - clip.rest["pos"][self.map[n]]
                A[n] = (self.head[c] - self.head[n]).rotation_difference(src)
        for n in self.order:   # 指先は1つ根元と同じ補正
            if n not in A:
                p = self.parent[n]
                A[n] = A[p] if p in A and (n[-3] == "3" or n.startswith("hand.")) else Quaternion()   # 手は前腕と同じ補正
        return A

    def pose(self, clip, f):
        """骨ごとの休止からの回転(リグ座標)と、腰のずれ。足首の高さは元の動きに合わせる"""
        A = self.align = self.align or self._align(clip)
        W = {n: (f["q"][self.map[n]] @ A[n]) for n in self.order}
        k = self.leg / clip.leg
        hips = f["hips"] * k
        P = {self.hip: self.head[self.hip] + hips}
        for n in self.order:
            if n != self.hip: P[n] = P[self.parent[n]] + W[self.parent[n]] @ (self.head[n] - self.head[self.parent[n]])
        low = min(P["foot." + s].z for s in "LR")
        want = min(self.head["foot." + s].z + f["ankle"][s] * k for s in "LR")
        hips.z += want - low
        for n in P: P[n].z += want - low
        return W, hips, P

    def adjust(self, W, P, calm, extra):
        """calm={骨:倍率}で親に対する曲がりを弱め、extra={骨:回転}を足す(子の骨も一緒に動く)"""
        N = {}
        for n in self.order:
            p = self.parent[n]
            if p is None: N[n] = W[n]; continue
            rel = W[p].inverted() @ W[n]
            if n in calm: rel = Quaternion().slerp(rel, calm[n])
            N[n] = extra.get(n, Quaternion()) @ N[p] @ rel
            P[n] = P[p] + N[p] @ (self.head[n] - self.head[p])
        return N, P

    def apply(self, W, hips, frame=None):
        pb = self.arm.pose.bones
        for n in self.order:
            p = self.parent[n]
            R = (W[p].inverted() @ W[n] if p else W[n]).to_matrix()
            q = (self.L[n].inverted() @ R @ self.L[n]).to_quaternion()
            if n in self.prev: q.make_compatible(self.prev[n])
            self.prev[n] = q
            pb[n].rotation_mode = "QUATERNION"
            pb[n].rotation_quaternion = q
            if frame: pb[n].keyframe_insert("rotation_quaternion", frame=frame, group=n)
        pb[self.hip].location = self.L[self.hip].inverted() @ hips
        if frame: pb[self.hip].keyframe_insert("location", frame=frame, group=self.hip)
