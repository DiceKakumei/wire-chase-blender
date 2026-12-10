"""ラフコンテ(決めコマの線画一覧)とビデオコンテ(低画質の線画動画)。
python conte.py rough  -> out/rough.png
python conte.py video  -> out/videoconte.mp4 (640x360, 12fps, 無音)
カメラと尺の正本は cuts.json(このファイルが書き出す)。"""
import sys, os, json, math, subprocess
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from story import *

plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
CITY = r'G:/マイドライブ/newCom/1_アプリ開発/AIの作業場/アセット庫/背景/city.json'

# ---- カット表(screen=画面の尺, t0=話の時刻の始まり, key=決めコマの話の時刻) ----
# cam: (追う物, 位置のずれ) / look: (見る物, ずれ)。物: truck / A / B / world
CUTS = [
 dict(id='C1', dur=3.0, t0=0.0, key=1.5, size='ロング', cam=('truck', (22, -6, 9)), look=('truck', (0, 2, 1.5)), fov=50,
      txt='高架を走る箱型トラック。荷台の前でBが片膝をつく', sfx='風・エンジン'),
 dict(id='C2', dur=2.0, t0=3.6, key=4.6, size='フル', cam=('A', (12, -4, 2.5)), look=('A', (0, 3, 1)), fov=45,
      txt='隣の車線、速いSUVの屋根にA。トラックへ追いつく', sfx='風切り'),
 dict(id='C3', dur=1.5, t0=5.4, key=6.4, size='ミドル', cam=('A', (7, -2, 2.2)), look=('A', (-1.5, 2.5, 1.6)), fov=50,
      txt='Aが立ち上がり、トラックの荷台の角へワイヤーを撃って跳ぶ', sfx='射出・刺さる'),
 dict(id='C4', dur=2.0, t0=6.9, key=7.6, size='フル', cam=('truck', (16, -5, 4)), look=('truck', (0, -3, 3)), fov=50,
      txt='巻き取りながら振られて、荷台の後ろに着地(膝を深く)', sfx='巻き取り・着地'),
 dict(id='C5', dur=1.5, t0=8.9, key=9.6, size='ミドル', cam=('B', (1.3, 2.4, 2.0)), look=('A', (0, 0, 1.2)), fov=45,
      txt='着地の音でBが振り向き、立ち上がる(Bの肩越し)', sfx='—'),
 dict(id='C6', dur=2.0, t0=10.4, key=11.4, size='フル', cam=('truck', (8, -1, 3.2)), look=('truck', (0, -1, 3.8)), fov=50,
      txt='荷台の上で向き合う。風で服がはためく', sfx='風'),
 dict(id='C7', dur=3.5, t0=12.0, key=13.8, size='ミドル', cam=('truck', (6, -1, 1.5)), look=('truck', (0, -1, 3.6)), fov=55,
      txt='Aのパンチ→Bが受けて蹴り返す→Aが荷台の端へよろける', sfx='打撃2'),
 dict(id='C8', dur=1.5, t0=16.8, key=17.6, size='アップ', cam=('B', (4.5, 1.8, 1.8)), look=('B', (0.3, 0, 1.2)), fov=35,
      txt='Bが右のビル街へ手首のランチャーを向ける', sfx='射出'),
 dict(id='C9', dur=3.0, t0=18.4, key=19.9, size='ロング', cam=('world', (40, 615, 6)), look=('world', (12, 650, 2)), fov=55,
      txt='Bが高架の外へ。少し遅れてAも跳ぶ(2本のワイヤー)', sfx='風切り'),
 dict(id='C10', dur=3.0, t0=21.4, key=22.6, size='ロング', cam=('world', (38, 666, -10.2)), look=('world', (70, 664, 6)), fov=70,
      txt='ビルの谷間を、左右の壁へ交互に掛けて進む(地上から見上げ)', sfx='風切り×2'),
 dict(id='C11', dur=2.0, t0=24.6, key=25.3, size='フル', cam=('world', (84, 667, 5)), look=('world', (97, 659, 4.5)), fov=55,
      txt='すれ違いざま、AがBを空中で蹴る→Bは向かいの壁へ', sfx='打撃・壁'),
 dict(id='C12', dur=2.0, t0=25.4, key=26.15, size='フル', cam=('world', (85, 667, 9)), look=('world', (97, 658, 11)), fov=55,
      txt='Bが壁を蹴って跳ね返り、手刀でAのワイヤーを切る', sfx='切れる音'),
 dict(id='C13', dur=2.0, t0=26.1, key=26.7, size='フル', cam=('A', (-6, 6, 1)), look=('A', (0, 0, 0)), fov=60,
      txt='Aが落ちる→地面の手前で別の壁へ撃って立て直す', sfx='風・射出'),
 dict(id='C14', dur=3.0, t0=27.4, key=29.6, size='ミドル', cam=('world', (94, 664, 22)), look=('world', (94, 676, 19.8)), fov=55,
      txt='屋上に2人が着地→パンチの連打', sfx='着地・打撃3'),
 dict(id='C15', dur=2.0, t0=31.4, key=32.95, size='ミドル', cam=('A', (-1.6, -2.4, 2.1)), look=('B', (0, 0, 1.0)), fov=45,
      txt='Bの大きな蹴り→Aがかわして、Bの足へワイヤーを撃つ', sfx='射出'),
 dict(id='C16', dur=2.5, t0=33.4, key=34.1, size='フル', cam=('world', (93, 670.5, 19.3)), look=('world', (95, 676, 19.4)), fov=60,
      txt='Aがワイヤーを引く→Bが倒れ、足を縛られる', sfx='倒れる音'),
 dict(id='C17', dur=3.5, t0=35.9, key=37.0, size='ロング', cam=('world', (122, 702, 31)), look=('world', (92, 674, 19)), fov=55,
      txt='立つAと倒れたB。奥に高架の光の流れ。最後の2秒にクレジット', sfx='街の環境音'),
]

def _obj(name, t):
    if name == 'truck': return truck(t)
    if name == 'A': return A(t)['feet']
    if name == 'B': return B(t)['feet']
    return np.zeros(3)

def camera(c, t):
    p = (_obj(c['cam'][0], t) + np.array(c['cam'][1], float)) if c['cam'][0] != 'world' else np.array(c['cam'][1], float)
    q = (_obj(c['look'][0], t) + np.array(c['look'][1], float)) if c['look'][0] != 'world' else np.array(c['look'][1], float)
    f = q - p; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return p, f, r, u, c['fov']

def project(P, cam, W, H):
    p, f, r, u, fov = cam
    d = np.asarray(P, float) - p
    z = d @ f; x = d @ r; y = d @ u
    k = (W / 2) / math.tan(math.radians(fov) / 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.stack([W / 2 + k * x / z, H / 2 - k * y / z], -1), z

# ---- 街(city.json の建物) ----
_city = json.load(open(CITY, encoding='utf-8'))['buildings']
BLD = [b for b in _city if all(-80 < q[0] < 240 and 380 < q[1] < 820 for q in b['p'])]

def seg(ax, cam, W, H, a, b, **kw):
    P, z = project(np.array([a, b]), cam, W, H)
    if (z < 0.3).any():
        if (z < 0.3).all(): return
        a, b = np.array(a, float), np.array(b, float)
        s = (0.3 - z[0]) / (z[1] - z[0]); m = a + (b - a) * s
        if z[0] < 0.3: a = m
        else: b = m
        P, z = project(np.array([a, b]), cam, W, H)
    ax.plot(P[:, 0], P[:, 1], **kw)

def box(ax, cam, W, H, c, sx, sy, z0, z1, **kw):
    x0, x1 = c[0] + sx[0], c[0] + sx[1]; y0, y1 = c[1] + sy[0], c[1] + sy[1]
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        seg(ax, cam, W, H, (*a, z0), (*b, z0), **kw); seg(ax, cam, W, H, (*a, z1), (*b, z1), **kw)
        seg(ax, cam, W, H, (*a, z0), (*a, z1), **kw)

# ---- 棒人間 ----
POSES = {   # 足元基準。x=右, y=前, z=上
 'stand': dict(hip=(0, 0, .95), nk=(0, 0, 1.45), hd=(0, 0, 1.65), lh=(-.25, 0, .85), rh=(.25, 0, .85), lf=(-.12, 0, 0), rf=(.12, 0, 0), lk=(-.12, .02, .5), rk=(.12, .02, .5)),
 'guard': dict(hip=(0, 0, .9), nk=(0, .05, 1.4), hd=(0, .08, 1.6), lh=(-.15, .35, 1.4), rh=(.15, .25, 1.35), lf=(-.15, .3, 0), rf=(.15, -.3, 0), lk=(-.15, .3, .48), rk=(.15, -.2, .46)),
 'punch': dict(hip=(0, .1, .9), nk=(0, .2, 1.4), hd=(0, .25, 1.6), lh=(-.1, .9, 1.4), rh=(.15, .25, 1.35), lf=(-.15, .5, 0), rf=(.15, -.3, 0), lk=(-.15, .5, .48), rk=(.15, -.2, .46)),
 'kick': dict(hip=(0, 0, .95), nk=(0, -.15, 1.43), hd=(0, -.2, 1.62), lh=(-.3, .1, 1.2), rh=(.3, -.1, 1.1), lf=(-.12, 0, 0), rf=(.12, 1.0, 1.05), lk=(-.12, .02, .5), rk=(.12, .5, .95)),
 'crouch': dict(hip=(0, -.1, .55), nk=(0, .15, 1.0), hd=(0, .2, 1.2), lh=(-.25, .3, .4), rh=(.25, .3, .4), lf=(-.18, .1, 0), rf=(.18, -.2, 0), lk=(-.18, .35, .45), rk=(.18, .15, .4)),
 'kneel': dict(hip=(0, -.1, .6), nk=(0, .05, 1.1), hd=(0, .08, 1.3), lh=(-.25, .3, .55), rh=(.25, .1, .5), lf=(-.15, .35, 0), rf=(.15, -.55, .05), lk=(-.15, .35, .5), rk=(.15, -.05, 0.05)),
 'aim': dict(hip=(0, 0, .95), nk=(0, 0, 1.45), hd=(0, .03, 1.65), lh=(-.25, 0, .85), rh=(.75, .1, 1.45), lf=(-.15, 0, 0), rf=(.15, 0, 0), lk=(-.15, .02, .5), rk=(.15, .02, .5)),
 'fall': dict(hip=(0, -.2, .8), nk=(0, -.5, 1.2), hd=(0, -.6, 1.35), lh=(-.5, -.2, 1.5), rh=(.5, -.2, 1.5), lf=(-.15, .3, .1), rf=(.15, .4, .3), lk=(-.15, .2, .5), rk=(.15, .3, .6)),
 'lie': dict(hip=(0, -.95, .15), nk=(0, -1.45, .15), hd=(0, -1.65, .15), lh=(-.4, -1.2, .1), rh=(.4, -1.2, .1), lf=(-.12, 0, .1), rf=(.12, 0, .1), lk=(-.12, -.45, .15), rk=(.12, -.45, .15)),
}
BONES = [('hip', 'nk'), ('nk', 'lh'), ('nk', 'rh'), ('hip', 'lk'), ('lk', 'lf'), ('hip', 'rk'), ('rk', 'rf')]

def figure(ax, cam, W, H, s, col, label):
    F = np.asarray(s['feet'], float); pose = s['pose']
    if s.get('hand') is not None and pose in ('hang', 'fly', 'kick') or pose == 'fly':
        h = s['hand'] if s.get('hand') is not None else F + np.array([0, 0, HAND_FEET])
        up = h - F; L = np.linalg.norm(up); up = up / L if L > 1e-6 else np.array([0, 0, 1.0])
        side = np.cross(up, [0, 0, 1.0]);
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-3 else np.array([1.0, 0, 0])
        J = dict(lf=F - side * .1, rf=F + side * .1, lk=F + up * .5 - side * .1, rk=F + up * .5 + side * .1,
                 hip=F + up * .95, nk=F + up * 1.45, hd=F + up * 1.62, lh=F + up * 1.9 - side * .05, rh=F + up * 1.9 + side * .05)
        if pose == 'kick': J['rf'] = F + up * .9 + np.cross(side, up) * -0.9; J['rk'] = F + up * .8 + np.cross(side, up) * -0.4
    else:
        P = POSES.get(pose, POSES['stand']); yw = s['yaw']
        fw = np.array([math.sin(yw), math.cos(yw), 0]); rt = np.array([math.cos(yw), -math.sin(yw), 0])
        J = {k: F + rt * v[0] + fw * v[1] + np.array([0, 0, v[2]]) for k, v in P.items()}
    for a, b in BONES: seg(ax, cam, W, H, J[a], J[b], color=col, lw=2.2, solid_capstyle='round')
    P2, z = project(np.array([J['hd']]), cam, W, H)
    if z[0] > 0.3:
        k = (W / 2) / math.tan(math.radians(cam[4]) / 2); r = max(2.0, 0.13 * k / z[0])
        ax.add_patch(plt.Circle(P2[0], r, color=col, fill=False, lw=2))
        ax.text(P2[0][0], P2[0][1] - r - 4, label, color=col, clip_on=True, ha='center', va='bottom', fontsize=8, fontweight='bold')
    if s.get('anchor') is not None and s.get('hand') is not None:
        seg(ax, cam, W, H, s['hand'], s['anchor'], color=col, lw=1, ls='-', alpha=.8)
    if s.get('wire_to') is not None:
        seg(ax, cam, W, H, J['rh'], s['wire_to'], color=col, lw=1, alpha=.8)

def draw(ax, c, t, W, H, caption=True):
    ax.clear(); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off'); ax.set_facecolor('white')
    cam = camera(c, t); lk = dict(color='#999', lw=.6)
    # 地面の格子
    p = cam[0]
    for g in range(-200, 201, 20):
        seg(ax, cam, W, H, (p[0] + g, p[1] - 200, GROUND_Z), (p[0] + g, p[1] + 200, GROUND_Z), color='#ddd', lw=.5)
        seg(ax, cam, W, H, (p[0] - 200, p[1] + g, GROUND_Z), (p[0] + 200, p[1] + g, GROUND_Z), color='#ddd', lw=.5)
    # 高架
    y0, y1 = p[1] - 300, p[1] + 300
    for x in (-22.4, -12.7, 9.6):
        seg(ax, cam, W, H, (x, y0, 0), (x, y1, 0), **lk); seg(ax, cam, W, H, (x, y0, -1.8), (x, y1, -1.8), color='#bbb', lw=.5)
    seg(ax, cam, W, H, (9.35, y0, 1), (9.35, y1, 1), **lk)
    for x in (-3.6, 0, 3.6): seg(ax, cam, W, H, (x, y0, 0), (x, y1, 0), color='#ccc', lw=.5, ls=(0, (4, 6)))
    for k in range(int((y0 + 280) // 45), int((y1 + 280) // 45) + 1):
        y = -280 + 45 * k; seg(ax, cam, W, H, (9.0, y, 0), (9.0, y, 10), **lk); seg(ax, cam, W, H, (9.0, y, 10), (7.0, y, 9.9), **lk)
    for y in range(int(y0 // 40) * 40, int(y1), 40): seg(ax, cam, W, H, (-5, y, -1.8), (-5, y, GROUND_Z), color='#bbb', lw=.6)
    # 建物
    for b in BLD:
        cx = np.mean([q[0] for q in b['p']]); cy = np.mean([q[1] for q in b['p']])
        if np.hypot(cx - p[0], cy - p[1]) > 260: continue
        top = b['h'] + GROUND_Z; q = b['p']
        for i in range(len(q)):
            a, bb = q[i], q[(i + 1) % len(q)]
            seg(ax, cam, W, H, (*a, top), (*bb, top), color='#9aa', lw=.6)
            seg(ax, cam, W, H, (*a, GROUND_Z), (*a, top), color='#bcc', lw=.5)
    # 車とトラック
    for i, cc in enumerate(CARS):
        box(ax, cam, W, H, car(i, t), (-0.9, 0.9), (-cc['L'] / 2, cc['L'] / 2), 0.3, cc['roof'], color='#777', lw=.8)
    T = truck(t)
    box(ax, cam, W, H, T, (BOX['x0'], BOX['x1']), (BOX['y0'], BOX['y1']), 0.9, BOX['z1'], color='#333', lw=1.2)
    box(ax, cam, W, H, T, (-1.0, 1.0), (2.0, 3.6), 0.5, 2.4, color='#333', lw=1.2)
    figure(ax, cam, W, H, A(t), '#1f5fbf', 'A'); figure(ax, cam, W, H, B(t), '#c0392b', 'B')
    if caption:
        ax.text(6, 6, f"{c['id']}  {c['size']}", fontsize=9 * W / 640, va='top', fontweight='bold')
        ax.text(6, H - 6, c['txt'], fontsize=7.5 * W / 640, va='bottom')

def write_cuts():
    s = 0.0; rows = []
    for c in CUTS:
        r = dict(c); r['start'] = round(s, 4); s += c['dur']; rows.append(r)
        assert abs(c['dur'] * FPS - round(c['dur'] * FPS)) < 1e-6, c['id']   # 1/24秒の格子
    json.dump(dict(fps=FPS, total=round(s, 3), cuts=rows), open(os.path.join(HERE, 'cuts.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    return s

def rough():
    W, H = 480, 270; n = len(CUTS); cols = 4; rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 4.8, rows * 3.0), dpi=100)
    for i, ax in enumerate(axs.flat):
        if i >= n: ax.axis('off'); continue
        c = CUTS[i]; draw(ax, c, c['key'], W, H)
        ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, lw=1, color='k'))
        ax.set_title(f"{c['dur']:.1f}秒  効果音: {c['sfx']}", fontsize=8, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rough.png')); print('rough.png')

def video(fps=12):
    W, H = 640, 360; fig = plt.figure(figsize=(W / 100, H / 100), dpi=100); ax = fig.add_axes([0, 0, 1, 1])
    path = os.path.join(OUT, 'videoconte.mp4')
    pr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{W}x{H}', '-r', str(fps),
                           '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', path], stdin=subprocess.PIPE)
    for c in CUTS:
        for k in range(int(round(c['dur'] * fps))):
            draw(ax, c, c['t0'] + k / fps, W, H); fig.canvas.draw()
            pr.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    pr.stdin.close(); pr.wait(); print(path)

if __name__ == '__main__':
    print('total', write_cuts())
    if 'rough' in sys.argv: rough()
    if 'video' in sys.argv: video()
