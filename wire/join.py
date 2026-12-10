"""描いたコマを一覧(sheet.jpg)にし、全コマがそろっていれば動画(film.mp4)にする。 python3 join.py <コマのフォルダ> <コマ指定>
最後の2秒にクレジット(地図データ・モデル)を入れる。"""
import sys, os, glob, json, subprocess
from PIL import Image, ImageDraw, ImageFont

d, spec = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(d, 'f*.png')))
logs = {}
for p in glob.glob(os.path.join(d, 'log_*.json')):
    for r in json.load(open(p))['frames']: logs[r['frame']] = r
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font = ImageFont.truetype(FONT, 22) if os.path.exists(FONT) else ImageFont.load_default()
# 一覧
pick = files if len(files) <= 64 else files[::max(1, len(files) // 64)][:64]
W, H = 480, 270; cols = 4; rows = (len(pick) + cols - 1) // cols
sh = Image.new('RGB', (cols * W, rows * H), 'black'); dr = ImageDraw.Draw(sh)
for i, p in enumerate(pick):
    im = Image.open(p).convert('RGB').resize((W, H)); x, y = i % cols * W, i // cols * H; sh.paste(im, (x, y))
    n = int(os.path.basename(p)[1:5]); r = logs.get(n, {})
    dr.text((x + 6, y + 4), '%d  %.2fs  %s  t=%s' % (n, n / 24, r.get('cut', ''), r.get('t', '')), fill='yellow', font=font)
sh.save('sheet.jpg', quality=85)
print('sheet', len(pick))
# 動画
nums = [int(os.path.basename(p)[1:5]) for p in files]
if nums and nums == list(range(nums[0], nums[0] + len(nums))) and len(nums) > 48:
    end = len(nums) / 24.0
    cred = '地図データ © OpenStreetMap contributors / Model created with Meshy – CC BY 4.0'
    open('cred.txt', 'w', encoding='utf-8').write(cred)
    vf = ("drawtext=fontfile=%s:textfile=cred.txt:fontsize=h/34:fontcolor=white:borderw=2:bordercolor=black@0.7:"
          "x=(w-tw)/2:y=h-th-h/22:enable='gte(t,%.3f)'" % (FONT, end - 2.0))
    subprocess.check_call(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '24', '-start_number', str(nums[0]), '-i', os.path.join(d, 'f%04d.png'),
                           '-vf', vf, '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', 'film.mp4'])
    print('film.mp4', len(nums))
