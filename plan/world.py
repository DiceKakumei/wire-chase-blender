"""動きの正本(bpyなし)。座標は city.json と同じ: x=高架の右へ, y=高架の進行方向, z=上。高架の路面 z=0, 地面 z=-12。
トラック・車・A・B の「手(ワイヤーの端)」の位置を時刻 t[秒] で返す。ワイヤー移動は振り子の物理(重力+長さの拘束+巻き取り)を前から解く。
調査: リサーチ/2026-12-10_ワイヤー振り子移動の物理と着地.md
試算で分かったこと: 道路わきの照明柱(止まった支点)の振り子では、同じ速さで走るトラックに追いつけない(相対で後ろへ下がる)。
  -> 速さの元は「速い車線の車」。最後の乗り移りは、トラックの角(動く支点)へワイヤーを掛ける。"""
import math, os
import numpy as np

FPS = 24
G = np.array([0.0, 0.0, -9.81])
DT = 1.0 / 240
HAND_FEET = 1.9                 # ぶら下がり・立ちの「上げた手〜足」の高さの目安(m)

# ---- 高架(highway-chase-blender の chase/render.py と同じ寸法) ----
DECK_Z, GROUND_Z = 0.0, -12.0

# ---- トラック(アセット庫 veh_truck。荷台の箱は cab.py の BOX) ----
TRUCK_X, TRUCK_Y0, TRUCK_V = 5.4, 490.0, 8.33       # 渋滞ぎみの車線 30km/h
BOX = dict(x0=-1.062, x1=1.062, y0=-3.445, y1=1.95, z1=2.945)
def truck(t):
    return np.array([TRUCK_X, TRUCK_Y0 + TRUCK_V * t, DECK_Z])
def on_roof(t, dy, dx=0.0):
    return truck(t) + np.array([dx, dy, BOX['z1']])

# ---- 車(最初から最後まで同じ車線・同じ速さ。消さない) ----
SUV_DV = 3.0                    # Aが乗ってくるSUV: トラックより 3.0m/s 速い
A_JUMP_T, A_JUMP_REL = 6.6, -9.0
CARS = [dict(kind='veh_suv', x=1.8, v=TRUCK_V + SUV_DV, roof=1.70, L=4.6, y0=None),     # 0: Aが乗る(下で y0 を決める)
        dict(kind='veh_sedan', x=5.4, v=TRUCK_V, roof=1.45, L=4.7, y0=TRUCK_Y0 - 19.0),  # 1: トラックの後ろ
        dict(kind='veh_sedan', x=5.4, v=TRUCK_V, roof=1.45, L=4.7, y0=TRUCK_Y0 + 13.0),  # 2: トラックの前
        dict(kind='veh_hatch', x=1.8, v=TRUCK_V + SUV_DV, roof=1.50, L=4.0, y0=None),   # 3: SUVの前
        dict(kind='veh_sedan', x=-1.8, v=12.5, roof=1.45, L=4.7, y0=430.0),
        dict(kind='veh_truck', x=-1.8, v=12.5, roof=2.95, L=7.0, y0=505.0),
        dict(kind='veh_suv', x=-5.4, v=14.0, roof=1.70, L=4.6, y0=400.0),
        dict(kind='veh_hatch', x=-5.4, v=14.0, roof=1.50, L=4.0, y0=480.0)]
CARS[0]['y0'] = TRUCK_Y0 + TRUCK_V * A_JUMP_T + A_JUMP_REL - CARS[0]['v'] * A_JUMP_T
CARS[3]['y0'] = CARS[0]['y0'] + 14.0
def car(i, t):
    c = CARS[i]
    return np.array([c['x'], c['y0'] + c['v'] * t, DECK_Z])
def car_roof_hand(i, dy=0.0):
    return lambda t: car(i, t) + np.array([0.0, dy, CARS[i]['roof'] + HAND_FEET])


def sim(p, v, t0, t1, events, floor=None, clamp=None):
    """手の位置を前から解く。events: [(t, 種類, 値...)]
    grab(支点 or 関数, 巻き取り m/s) / release / impulse(速度の変化) / ride(関数 t->手の位置) / free
    floor: 関数(支点)->手が下がってよい最低の高さ。そこより下へは巻き取りで上げる(最大8m/s)
    戻り: 配列 [t, x,y,z, vx,vy,vz, ax,ay,az, 状態(0=空中,1=ワイヤー,2=乗っている)]"""
    p, v = np.array(p, float), np.array(v, float)
    ev = sorted(events, key=lambda e: e[0]); out = []
    anc = afn = ride = None; L = reel = 0.0
    n = int(round((t1 - t0) / DT))
    for i in range(n + 1):
        t = t0 + i * DT
        while ev and ev[0][0] <= t + 1e-9:
            e = ev.pop(0); k = e[1]
            if k == 'grab':
                afn = e[2] if callable(e[2]) else None
                anc = np.array(afn(t) if afn else e[2], float); L = float(np.linalg.norm(p - anc)); reel = e[3]; ride = None
            elif k == 'release':
                anc = afn = None
            elif k == 'impulse':
                v = v + np.array(e[2], float); ride = None
            elif k == 'ride':
                ride = e[2]; anc = afn = None
            elif k == 'free':
                ride = None
        if ride is not None:
            q = ride(t); v = (ride(t + DT) - q) / DT; p = q
            out.append((t, *p, *v, np.nan, np.nan, np.nan, 2)); continue
        out.append((t, *p, *v, *(anc if anc is not None else (np.nan,) * 3), 1 if anc is not None else 0))
        v = v + G * DT; p = p + v * DT
        if anc is not None:
            if afn is not None: anc = np.array(afn(t + DT), float)
            L = max(1.5, L - reel * DT)
            if floor is not None:
                Lmax = anc[2] - floor(anc)
                if L > Lmax: L = max(Lmax, L - 8.0 * DT)
            d = p - anc; r = float(np.linalg.norm(d))
            if r > L:
                u = d / r; p = anc + u * L
                vr = float(v @ u)
                if vr > 0: v = v - vr * u
        if clamp is not None: p, v = clamp(p, v)
    return np.array(out)


class Track:
    """sim の結果を時刻で引く"""
    def __init__(self, S):
        self.S = S; self.t0 = S[0, 0]
    def __call__(self, t):
        i = int(round((t - self.t0) / DT)); i = min(max(i, 0), len(self.S) - 1)
        r = self.S[i]
        return dict(hand=r[1:4], v=r[4:7], anchor=(r[7:10] if r[10] == 1 else None), state=int(r[10]))


# ---- 谷間(city.json の通り: 高架の右、y≈666 を東へ。北=61mの塔と30.8mの集合住宅、南=36mと45mの集合住宅) ----
STREET_Y = 666.0
WALLS = [(674.2, 49, 77.8, 49.0, +1, 675.6),     # 北: 塔(61m) の南面。 (x0でのy, x0, x1, 上端z, 向き, x1でのy) = city.json の多角形の辺
         (671.3, 83, 103.2, 18.8, +1, 668.3),   # 北: 集合住宅(30.8m) の南面 = 最後の屋上
         (663.3, 48, 58.2, 24.2, -1, 663.3),    # 南: 集合住宅(36.2m) の北面
         (656.5, 73.1, 99.4, 33.0, -1, 653.6)]  # 南: 集合住宅(45m) の北面(斜め)
def wall_y(w, x):
    y0, x0, x1, zt, s, y1 = w
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
ROOF = dict(x0=84.0, x1=107.0, y0=669.0, y1=696.0, z=18.8)   # 屋上(集合住宅 30.8m。縁から0.5〜1m内側)
def street_floor(anc):
    return GROUND_Z + HAND_FEET + 3.5     # 手がここより下へ行かないよう巻き取る(足が地面+3.5m)


def street_clamp(p, v, pad=0.6):
    """谷間の壁の中へ入らない(体の半径ぶん手前で止め、壁へ向かう速さを消す)"""
    for w in WALLS:
        wy0, x0, x1, zt, s, wy1 = w
        wy = wall_y(w, p[0])
        if x0 <= p[0] <= x1 and p[2] < zt:
            if s < 0 and p[1] < wy + pad: p = p.copy(); p[1] = wy + pad; v = v.copy(); v[1] = max(v[1], 0.0)
            if s > 0 and p[1] > wy - pad: p = p.copy(); p[1] = wy - pad; v = v.copy(); v[1] = min(v[1], 0.0)
    return p, v


def pick_anchor(p, side, ahead=13.0, walls=WALLS):
    best = None
    for w in walls:
        wy0, x0, x1, zt, s, wy1 = w
        if s != side: continue
        ax = min(max(p[0] + ahead, x0 + 1), x1 - 1); wy = wall_y(w, ax)
        if ax < p[0] + 5: continue
        az = min(zt - 1.0, p[2] + 18.0)
        if az < p[2] + 4: continue
        a = np.array([ax, wy, az])
        if best is None or abs(ax - p[0] - ahead) < abs(best[0] - p[0] - ahead): best = a
    return best


def auto_chain(p, v, t, t_end, first_side=-1, rel_deg=30.0, fly=0.25, x_stop=95.0, ahead=13.0):
    """通りに沿って左右の壁へ交互に掛ける。戻り: events(grab/release)。物理は sim と同じ(床=street_floor)"""
    p, v = np.array(p, float), np.array(v, float); anc = None; L = 0.0; side = first_side; t_free = t; ev = []
    while t < t_end:
        if anc is None and t - t_free >= fly and p[0] < x_stop:
            a = pick_anchor(p, side, ahead)
            if a is not None:
                anc = a; L = float(np.linalg.norm(p - a)); ev.append((round(t, 4), 'grab', a, 0.0)); side = -side
        if anc is not None:
            d = p - anc
            if math.degrees(math.atan2(d[0], -d[2])) > rel_deg and v[2] > 0:
                ev.append((round(t, 4), 'release')); anc = None; t_free = t
        v = v + G * DT; p = p + v * DT
        if anc is not None:
            Lmax = anc[2] - street_floor(anc)
            if L > Lmax: L = max(Lmax, L - 8.0 * DT)
            d = p - anc; r = float(np.linalg.norm(d))
            if r > L:
                u = d / r; p = anc + u * L; vr = float(v @ u)
                if vr > 0: v = v - vr * u
        p, v = street_clamp(p, v)
        t += DT
    if anc is not None: ev.append((round(t_end, 4), 'release'))
    return ev
