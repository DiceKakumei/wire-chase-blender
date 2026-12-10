"""話の時刻(t)ごとの A・B の状態。world.py の物理(ワイヤー振り子)と、物理で解けない所の手置きキーを合わせる。
状態: dict(feet=足元xyz, yaw=向き(ラジアン, +yが0), pose=ポーズ名, hand=ワイヤーの手xyz or None, anchor=支点 or None)
ポーズ: stand / crouch / kneel / guard / punch / kick / hang / fly / fall / lie / aim"""
import math, json, os
import numpy as np
from world import *

HERE = os.path.dirname(os.path.abspath(__file__))
def fl(a): return street_floor(a)

# ---------- A: SUV の屋根 → トラックの角へワイヤー → 荷台に着地 ----------
REAR = lambda t: on_roof(t, -3.40, dx=-1.06 + 0.05)
A1 = sim(car_roof_hand(0)(0), (0, CARS[0]['v'], 0), 0.0, 8.69,
         [(0.0, 'ride', car_roof_hand(0)), (A_JUMP_T, 'impulse', (0.5, 0, 2.8)),
          (A_JUMP_T + 0.1, 'grab', REAR, 5.0), (A_JUMP_T + 1.4, 'release')])
A_LAND_T = 8.69

# ---------- B: トラック → 谷間 (自動の振り子 + 折り返し) ----------
B_JUMP_T = 18.6
pB = on_roof(B_JUMP_T, 0.6) + np.array([0, 0, HAND_FEET]); vB = np.array([3.0, TRUCK_V, 3.0])
evB = auto_chain(pB, vB, B_JUMP_T, 24.4, x_stop=80)
evB = [e for e in evB if e[0] < 24.1] + [(24.1, 'release'), (24.22, 'grab', np.array([72.0, wall_y(WALLS[3], 72.0), 26.0]), 0.0)]
KICK_T = 25.35
evB += [(KICK_T, 'impulse', (4, -5, 3))]
SB = sim(pB, vB, B_JUMP_T, 26.0, evB, floor=fl, clamp=street_clamp)
_wy = lambda r: r[2] - wall_y(WALLS[3], r[1])
_k = next(i for i, r in enumerate(SB) if r[0] > KICK_T and _wy(r) < 0.62)   # 蹴られて壁(45mの集合住宅の北面)に着いた時刻
T_WALL = SB[_k, 0]; SB = SB[:_k + 1]
B_WALL = SB[-1, 1:4] - np.array([0, 0, HAND_FEET])

A_JUMP2_T = 19.5
pA = on_roof(A_JUMP2_T, -1.5) + np.array([0, 0, HAND_FEET]); vA = np.array([3.0, TRUCK_V, 3.2])
evA = auto_chain(pA, vA, A_JUMP2_T, 25.5, x_stop=80)
evA = [e for e in evA if e[0] < 23.2] + [(23.2, 'release'), (23.4, 'grab', np.array([82.0, wall_y(WALLS[3], 82.0), 22.0]), 4.0),
                                         (KICK_T, 'impulse', (-2.0, 0.5, -1.0))]
SA = sim(pA, vA, A_JUMP2_T, 26.2, evA, floor=fl, clamp=street_clamp)
CUT_T = 26.15                                                 # Bの手刀でAのワイヤーが切れる

ROOF_C = np.array([(ROOF['x0'] + ROOF['x1']) / 2, (ROOF['y0'] + ROOF['y1']) / 2, ROOF['z']])
B_ROOF = np.array([97.0, 676.0, ROOF['z']]); A_ROOF = np.array([95.2, 675.6, ROOF['z']])

def _row(S, t):
    i = int(round((t - S[0, 0]) / DT)); i = min(max(i, 0), len(S) - 1); return S[i]

def _hang(r, pose='hang'):
    h = r[1:4]; anc = r[7:10] if r[10] == 1 else None
    u = (h - anc) / np.linalg.norm(h - anc) if anc is not None else np.array([0, 0, -1.0])
    v = r[4:7]; yaw = math.atan2(v[0], v[1]) if np.hypot(v[0], v[1]) > 0.3 else 0.0
    return dict(feet=h + u * HAND_FEET, yaw=yaw, pose=pose if anc is not None else 'fly', hand=h, anchor=anc)

def _arc(p0, p1, t0, t1, t, h=3.0):
    s = min(max((t - t0) / (t1 - t0), 0), 1)
    return p0 + (p1 - p0) * s + np.array([0, 0, 4 * h * s * (1 - s)]), s

def _sm(a, b, t0, t1, t):
    s = min(max((t - t0) / (t1 - t0), 0), 1); s = s * s * (3 - 2 * s); return a + (b - a) * s

def _key(keys, t):
    """keys: [(t, dy, dx, pose, yaw)] 荷台の上の位置(トラック基準)"""
    k0 = keys[0]
    for k1 in keys[1:]:
        if t < k1[0]:
            dy = _sm(k0[1], k1[1], k0[0], k1[0], t); dx = _sm(k0[2], k1[2], k0[0], k1[0], t)
            return dy, dx, k0[3], k0[4]
        k0 = k1
    return k0[1], k0[2], k0[3], k0[4]

# 荷台の上(トラック基準 dy=前へ, dx=右へ)。B は前、A は後ろ。yaw: 0=前(+y), pi=後ろ
B_ROOFKEYS = [(0.0, 0.6, 0.0, 'look', math.pi), (5.3, 0.6, 0.0, 'look', math.pi), (5.6, 0.6, 0.0, 'guard', math.pi), (8.75, 0.6, 0.0, 'guard', math.pi), (9.0, 0.6, 0.0, 'guard', math.pi),
              (10.0, 0.4, 0.0, 'guard', math.pi), (12.6, 0.2, 0.0, 'guard', math.pi), (12.55, 0.25, 0.0, 'hit', math.pi), (13.0, 0.45, 0.0, 'guard', math.pi),
              (13.7, 0.1, 0.0, 'kick', math.pi), (14.1, 0.4, 0.0, 'guard', math.pi), (16.6, 0.6, 0.2, 'aim', math.pi / 2),
              (18.3, 0.6, 0.2, 'crouch', 0.3)]
A_ROOFKEYS = [(A_LAND_T, -2.74, 0.3, 'crouch', 0.0), (9.4, -2.5, 0.0, 'guard', 0.0), (12.2, -1.6, 0.0, 'guard', 0.0),
              (12.4, -0.5, 0.0, 'punch', 0.0), (13.0, -1.3, 0.0, 'guard', 0.0), (13.7, -1.5, 0.0, 'guard', 0.0),
              (13.9, -2.6, 0.5, 'fall', 0.0), (14.5, -2.9, 0.7, 'crouch', 0.0), (15.3, -2.4, 0.3, 'guard', 0.0),
              (18.6, -1.6, 0.0, 'guard', 0.3), (19.2, -1.5, 0.0, 'crouch', 0.3)]

def B(t):
    if t < B_JUMP_T:
        dy, dx, pose, yaw = _key(B_ROOFKEYS, t)
        return dict(feet=on_roof(t, dy, dx), yaw=yaw, pose=pose, hand=None, anchor=None)
    if t < T_WALL:
        return _hang(_row(SB, t))
    if t < T_WALL + 0.15:   # 壁に足を着けてしゃがむ
        return dict(feet=B_WALL, yaw=0.0, pose='crouch', hand=None, anchor=None, up=(0.0, 0.97, 0.25))   # 体の軸=壁の法線(横向きに壁に立つ)
    if t < 27.6:   # 壁を蹴る -> Aのワイヤーを手刀 -> 屋上へ
        mid = _row(SA, CUT_T)[1:4] + np.array([0.6, 0.6, 0.8])
        if t < CUT_T:
            p, _ = _arc(B_WALL, mid - np.array([0, 0, 1.2]), T_WALL + 0.15, CUT_T, t, 1.0); pose = 'fly'
        else:
            p, _ = _arc(mid - np.array([0, 0, 1.2]), B_ROOF, CUT_T, 27.6, t, 6.0); pose = 'fly'
        if abs(t - CUT_T) < 0.12: pose = 'fly'      # 腕を伸ばした手刀(punchだと手が顔の前に来て光る)
        return dict(feet=p, yaw=0.3, pose=pose, hand=None, anchor=None)
    return _rooftop('B', t)

def A(t):
    if A_JUMP_T <= t < A_LAND_T:   # 跳んで巻き取りに引かれ、放物線で荷台へ(振り子のままだと最下点で足が路面より下に入る)
        p0 = _row(A1, A_JUMP_T - 0.01)[1:4] - np.array([0, 0, HAND_FEET]); p1 = on_roof(A_LAND_T, A_ROOFKEYS[0][1], A_ROOFKEYS[0][2])
        p, sp = _arc(p0, p1, A_JUMP_T, A_LAND_T, t, 0.25)
        g = REAR(t) - p; gh = np.array([g[0], g[1], 0.0]); gh /= max(np.linalg.norm(gh), 1e-6)
        up = gh * 1.1 * (1 - sp) + np.array([0, 0, 1.0])          # ワイヤーに引かれてトラック側へ体が倒れる
        return dict(feet=p, yaw=math.atan2(gh[0], gh[1]) - 0.5, pose='aim', hand=None, anchor=None, up=up, wire_to=REAR(t) if sp < 0.85 else None)
    if t < A_LAND_T:
        r = _row(A1, t)
        if r[10] == 2:
            v = CARS[0]
            f = r[1:4] - np.array([0, 0, HAND_FEET]); g = REAR(t) - f
            return dict(feet=f, yaw=math.atan2(g[0], g[1]) - 0.2 if t >= 5.6 else 0.0,     # 狙うときはトラックの荷台の角へ向く
                        pose='guard' if t < 5.6 else ('aim' if t < A_JUMP_T else 'fly'), hand=None, anchor=None)
        return _hang(r)
    if t < A_JUMP2_T:
        dy, dx, pose, yaw = _key(A_ROOFKEYS, t)
        return dict(feet=on_roof(t, dy, dx), yaw=yaw, pose=pose, hand=None, anchor=None)
    if t < CUT_T:
        s = _hang(_row(SA, t));
        if abs(t - KICK_T) < 0.15: s['pose'] = 'kick'
        return s
    p0 = _row(SA, CUT_T); h0 = p0[1:4]; v0 = p0[4:7]
    if t < 26.75:   # 落ちる
        dt = t - CUT_T; h = h0 + v0 * dt + 0.5 * G * dt * dt
        u0 = _hang(p0)['feet'] - h0                                   # 切れた瞬間の体の向き(ワイヤー沿い)から、0.3秒で真下へ
        if t < CUT_T + 0.2:   # 切れてすぐは、ぶら下がりの姿勢のまま手から落ち始める(姿勢が1コマで飛ばないように)
            hs = _hang(p0); return dict(feet=h + u0, yaw=hs['yaw'], pose='hang', hand=h, anchor=None, hdir=-u0 / np.linalg.norm(u0), cut=(h0, p0[7:10]))
        u = _sm(u0, np.array([0, 0, -HAND_FEET]), CUT_T + 0.2, CUT_T + 0.5, t)
        return dict(feet=h + u, yaw=0.0, pose='fall', hand=None, anchor=None, cut=(h0, p0[7:10]))
    if t < 28.3:    # 別の壁へ撃って振り上がり、屋上へ
        dt = 26.75 - CUT_T; h1 = h0 + v0 * dt + 0.5 * G * dt * dt
        anc = np.array([88.0, wall_y(WALLS[1], 88.0), 18.4])
        p, s = _arc(h1 - np.array([0, 0, HAND_FEET]), A_ROOF, 26.75, 28.3, t, 2.0)
        return dict(feet=p, yaw=0.0, pose='hang' if s < 0.7 else 'fly', hand=p + np.array([0, 0, HAND_FEET]) if s < 0.7 else None,
                    anchor=anc if s < 0.7 else None)
    return _rooftop('A', t)

def _rooftop(who, t):
    """屋上: 着地 -> 連打 -> Bの大蹴り -> Aがかわしてワイヤーで足 -> 引いて倒す -> 縛る"""
    face = math.atan2(B_ROOF[0] - A_ROOF[0], B_ROOF[1] - A_ROOF[1])
    if who == 'A':
        pose = ('crouch' if t < 29.0 else 'guard' if t < 29.65 else 'upper' if 29.6 <= t < 30.25 else 'punch' if (int((t - 29.65) / 0.35) % 2 == 0 and t < 31.3) else
                'guard' if t < 32.0 else 'dodge' if t < 32.6 else 'aim' if t < 33.4 else 'duck' if t < 35.3 else 'look')
        back = _sm(np.zeros(3), np.array([-0.6, -0.3, 0]), 35.5, 36.0, t)   # 最後は倒れたBから半歩離れる
        p = A_ROOF + _sm(np.zeros(3), np.array([1.3, 0.39, 0]), 29.45, 29.8, t) - _sm(np.zeros(3), np.array([1.3, 0.39, 0]), 31.1, 31.45, t) + back
        return dict(feet=p, yaw=face, pose=pose, hand=None, anchor=None,
                    wire_to=(B(t)['feet'] + np.array([0, 0, 0.15]) if 32.9 <= t < 35.8 else None))
    pose = ('crouch' if t < 28.0 else 'hit' if 30.13 <= t < 30.85 else 'guard' if t < 31.9 else 'kick' if t < 32.6 else 'guard' if t < 33.6 else
            'fall' if t < 34.2 else 'lie')
    p = B_ROOF + _sm(np.zeros(3), (A_ROOF - B_ROOF) * 0.05, 31.9, 32.3, t)   # 蹴りながらAへ踏み込む
    away = (B_ROOF - A_ROOF) / np.linalg.norm(B_ROOF - A_ROOF)
    p = p + _sm(np.zeros(3), away * 0.5, 30.13, 30.5, t) - _sm(np.zeros(3), away * 0.5, 31.5, 31.9, t)   # アッパーで後ろへ飛ばされ、蹴りの前に戻る
    lean = math.sin(math.pi * min(max((t - 30.13) / 0.6, 0.0), 1.0)) * 0.75                              # 顎を打たれて上体がのけぞる
    if t >= 33.6: p = _sm(p, B_ROOF + np.array([-0.9, -0.3, 0]), 33.6, 34.0, t)
    return dict(feet=p, yaw=face + math.pi, pose=pose, hand=None, anchor=None, up=(away * lean + np.array([0, 0, 1.0])) if lean > 0.01 else None)


def cam_pq(c, t):
    """カット c の話の時刻 t でのカメラ位置 p と見る点 q。 基準: truck / A / B / mid(2人の足元の中点) / world。
    cam2・look2 があれば、カットの頭から終わりへ smoothstep で動かす(意図の分かる大きな引き)"""
    def at(spec):
        n, off = spec; off = np.array(off, float)
        if n == 'world': return off
        if n == 'truck': return truck(t) + off
        if n == 'mid': return (A(t)['feet'] + B(t)['feet']) / 2 + off
        return (A if n == 'A' else B)(t)['feet'] + off
    p, q = at(c['cam']), at(c['look'])
    if 'cam2' in c:
        s = min(max((t - c['t0']) / c['dur'], 0.0), 1.0); s = s * s * (3 - 2 * s)
        p = p + (at(c['cam2']) - p) * s; q = q + (at(c['look2']) - q) * s
    return p, q

if __name__ == '__main__':
    # 自己検査: 2人の足元の飛び(1コマ0.45m超は荷台・物理以外にないか)と、地面より下へ行かないか
    prev = {}
    for k in range(int(36.0 * FPS)):
        t = k / FPS
        for n, f in (('A', A), ('B', B)):
            s = f(t); p = s['feet']
            assert p[2] > GROUND_Z - 0.01, (n, t, p)
            if n in prev and np.linalg.norm(p - prev[n]) > 1.2:
                print('jump', n, round(t, 3), np.round(prev[n], 1), np.round(p, 1))
            prev[n] = p
    print('ok')
