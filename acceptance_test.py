# -*- coding: utf-8 -*-
"""验收：以正式入口 run_server.py 在隔离的临时 USERPROFILE/数据目录中启动真实服务，
走完 首次引导→加相册根→扫描→选中→新建人物/角色→清理→人物库看图→导出→归档改名→
外部移动改名(旧绝对键)→删除→重启服务后持久化 的端到端 HTTP 流程。
不读写任何真实用户数据。"""
import os, sys, json, time, shutil, socket, tempfile, subprocess, urllib.request, urllib.error, urllib.parse
from pathlib import Path
from PIL import Image

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
base = Path(tempfile.mkdtemp(prefix='tg_accept_'))
home = base / 'home'; home.mkdir()
root = base / 'camera'; root.mkdir()
alb = root / '26.1.1验收相册'; alb.mkdir()

def make_jpg(path, dt):
    data = os.urandom(400 * 400 * 3)
    img = Image.frombytes('RGB', (400, 400), data)
    ex = img.getexif(); ex[36867] = dt
    img.save(path, format='JPEG', quality=90, exif=ex.tobytes())

for i in (1, 2, 3):
    make_jpg(alb / f'DSC{i:04d}.jpg', f'2024:01:01 10:00:0{i}')
for i in (1, 2):
    (alb / f'DSC{i:04d}.ARW').write_bytes(b'raw' + bytes([i]) * 200)

results = []
def check(name, cond, detail=''):
    results.append((name, bool(cond), str(detail)))
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else '  -- ' + str(detail)[:160]))

def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p

proc = None
logf = None
def start_server(port):
    global proc, logf
    env = os.environ.copy()
    env.update(USERPROFILE=str(home), HOME=str(home), PYTHONIOENCODING='utf-8')
    logf = open(base / f'server_{port}.log', 'w', encoding='utf-8', errors='replace')
    proc = subprocess.Popen([sys.executable, '-u', str(ROOT / 'run_server.py'), '', str(port)],
                            cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
    BASE = f'http://127.0.0.1:{port}'
    for _ in range(240):
        try:
            with urllib.request.urlopen(BASE + '/api/status', timeout=1) as r:
                if r.status == 200:
                    return BASE
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(0.25)
    raise RuntimeError('server did not start: ' + (base / f'server_{port}.log').read_text(encoding='utf-8', errors='replace')[-800:])

def stop_server():
    global proc, logf
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill(); proc.wait(timeout=5)
        proc = None
    if logf is not None:
        logf.close(); logf = None

BASE = ''
def raw(method, path, data=None):
    req = urllib.request.Request(BASE + path, method=method,
                                 data=(data.encode('utf-8') if isinstance(data, str) else data))
    if data is not None:
        req.add_header('Content-Type', 'application/json')
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers

def jget(path):
    st, b, _ = raw('GET', path)
    return st, json.loads(b.decode('utf-8'))

def post(path, obj):
    st, b, _ = raw('POST', path, json.dumps(obj))
    try:
        return st, json.loads(b.decode('utf-8'))
    except Exception:
        return st, {'_raw': b[:200].decode('utf-8', 'replace')}

try:
    port = free_port()
    BASE = start_server(port)
    st, html, _ = raw('GET', '/')
    html = html.decode('utf-8', 'replace')
    check('GET / 200 且引用静态资源', st == 200 and '/static/app.js' in html and '/static/app.css' in html, st)
    st, js, _ = raw('GET', '/static/app.js'); js = js.decode('utf-8', 'replace')
    check('GET /static/app.js 200 且含新前端逻辑', st == 200 and len(js) > 10000 and '新建人物：请先点' in js and '删除失败' in js, (st, len(js)))
    st, css, _ = raw('GET', '/static/app.css')
    check('GET /static/app.css 200', st == 200 and len(css) > 1000, (st, len(css)))
    st, d = jget('/api/data')
    check('首次启动引导页 setup', st == 200 and d.get('view') == 'setup', d.get('view'))
    st, d = post('/api/pregen', {'mode': 'off'})
    check('关闭自动预生成（避免后台解码干扰验收）', d.get('ok') and d.get('mode') == 'off', d)

    # 添加相册根 → 自动索引相册
    st, d = post('/api/albums', {'action': 'add', 'path': str(root)})
    check('添加相册根并索引到相册', st == 200 and d.get('ok') and len(d.get('roots', [])) == 1
          and [a['name'] for a in d.get('albums', [])] == [alb.name], d)
    check('roots.json 写在临时 HOME（未触碰真实配置）', (home / '.tgphoto' / 'roots.json').exists())
    st, d = jget('/api/data')
    check('首页相册列表视图', d.get('view') == 'albums', d.get('view'))

    # 扫描相册
    st, d = post('/api/scan', {'directory': str(alb)})
    photos = [p for g in d.get('groups', []) for p in g]
    ids = [p['id'] for p in photos]
    check('扫描相册：3 张照片 + ARW 标记', st == 200 and d.get('ok') and len(photos) == 3 and sum(1 for p in photos if p.get('has_raw')) == 2,
          [(p['name'], p.get('has_raw')) for p in photos])
    check('扫描载荷包含 persons/roles 字段', isinstance(d.get('persons'), list) and isinstance(d.get('roles'), list))
    st, d = post('/api/toggle', {'id': ids[0], 'keep': True})
    st, d = jget('/api/data')
    keep_flags = [p['keep'] for g in d['groups'] for p in g]
    check('标记保留 DSC0001', d['groups'] and keep_flags == [True, False, False], keep_flags)

    # 新建人物/角色（必须带所选照片）
    st, d = post('/api/reassign', {'action': 'create_person', 'name': '验收人物', 'ids': [ids[0], ids[1]]})
    pid = d.get('id')
    check('新建人物并指定 2 张', st == 200 and d.get('ok') and d.get('count') == 2 and pid == 1, d)
    st, d = post('/api/assign_role', {'action': 'create', 'name': '验收角色', 'ids': [ids[0]]})
    rid = d.get('id')
    check('新建角色并指定 1 张', st == 200 and d.get('ok') and d.get('count') == 1 and rid == 1, d)
    st, d = jget('/api/data')
    flat = [p for g in d['groups'] for p in g]
    pr = next((x for x in d.get('persons', []) if x['id'] == pid), {})
    rl = next((x for x in d.get('roles', []) if x['id'] == rid), {})
    check('分类栏反映新人物/角色及计数', pr.get('name') == '验收人物' and pr.get('count') == 2
          and rl.get('name') == '验收角色' and rl.get('count') == 1, (pr, rl))
    check('照片归属写入 person_id/role_id', [p['person_id'] for p in flat] == [1, 1, None]
          and [p['role_id'] for p in flat] == [1, None, None], ([p['person_id'] for p in flat], [p['role_id'] for p in flat]))
    st, d = jget('/api/cleanup')
    check('清理人物库不删已建人物', st == 200 and d.get('cleaned') == 0, d)
    st, d = jget('/api/persons')
    check('/api/persons 反映真实照片数', len(d.get('persons', [])) == 1 and d['persons'][0]['name'] == '验收人物' and d['persons'][0]['count'] == 2, d)
    st, d = jget(f'/api/person_photos?pid={pid}')
    check('人物库跨相册照片列表返回真实路径', d.get('count') == 2 and d.get('name') == '验收人物'
          and all(Path(x['path']).is_file() for x in d.get('photos', [])), d)
    if d.get('photos'):
        st, b, hdr = raw('GET', '/thumb?p=' + urllib.parse.quote(d['photos'][0]['path']))
        check('人物库照片缩略图可经 HTTP 获取 JPEG', st == 200 and b[:2] == b'\xff\xd8' and len(b) > 1000, (st, len(b)))
        st2, b2, _ = raw('GET', '/preview?p=' + urllib.parse.quote(d['photos'][0]['path']))
        check('人物库照片大图预览可经 HTTP 获取', st2 == 200 and b2[:2] == b'\xff\xd8' and len(b2) > 1000, (st2, len(b2)))

    # 畸形输入回归（已修复的点）
    st, d = post('/api/reassign', {'action': 'create_person', 'name': 'x', 'ids': '012'})
    check('ids 为字符串 → 400', st == 400 and d.get('ok') is False, d)
    st, d = post('/api/reassign', {'action': 'merge', 'id': pid, 'target_id': pid})
    check('自合并 → 400 且人物仍在', st == 400 and d.get('ok') is False and any(x['id'] == pid for x in jget('/api/persons')[1]['persons']), d)
    st, d = post('/api/reassign', {'action': 'merge', 'id': 1, 'target_id': 999})
    check('合并到不存在目标 → 400', st == 400 and d.get('ok') is False, d)
    st, d = post('/api/toggle', {'id': ids[0], 'keep': 'false'})
    st2, dd = jget('/api/data')
    flags = [p['keep'] for g in dd['groups'] for p in g]
    check('keep="false" 非布尔被拒绝(400)且不会把已选中照片取消选中', st == 400 and d.get('ok') is False and flags == [True, False, False], (st, d, flags))

    # 导出 ARW：非布尔确认只预览，布尔 true 才复制；增量再次预览 count=0
    st, d = post('/api/export', {'confirmed': 'false'})
    check('导出 confirmed="false" 只预览不复制', st == 200 and d.get('ready') is True and d.get('count') == 1 and not list(alb.glob('挑选_*')), d)
    st, d = post('/api/export', {'confirmed': True})
    exp_dirs = list(alb.glob('挑选_*'))
    check('导出 confirmed=true 复制选中 ARW', st == 200 and d.get('done') is True and d.get('count') == 1 and len(exp_dirs) == 1
          and (exp_dirs[0] / 'DSC0001.ARW').exists() and not (exp_dirs[0] / 'DSC0002.ARW').exists(), d)
    st, d = post('/api/export', {'confirmed': False})
    check('再次导出预览显示无新增（already_count=1）', d.get('count') == 0 and d.get('already_count') == 1, d)

    # 归档/整理改名 → 状态、人脸、选中都不丢
    st, d = post('/api/archive', {'path': str(alb), 'state': 'tidied'})
    alb_t = root / (alb.name + '_tidied')
    check('整理：文件夹加 _tidied 后缀', st == 200 and d.get('ok') and alb_t.is_dir() and not alb.exists(), d.get('error'))
    st, d = post('/api/scan', {'directory': str(alb_t)})
    flat = [p for g in d['groups'] for p in g]
    check('整理改名后重新扫描选中/人物/角色不丢', [p['keep'] for p in flat] == [True, False, False]
          and [p['person_id'] for p in flat] == [1, 1, None] and [p['role_id'] for p in flat] == [1, None, None],
          ([(p['keep'], p['person_id'], p['role_id']) for p in flat]))
    st, d = post('/api/archive', {'path': str(alb_t), 'state': 'archived'})
    alb_a = root / (alb.name + '_archive')
    check('归档：_tidied 改为 _archive（互斥）', st == 200 and d.get('ok') and alb_a.is_dir() and not alb_t.exists(), d.get('error'))
    st, d = post('/api/scan', {'directory': str(alb_a)})
    flat = [p for g in d['groups'] for p in g]
    check('归档改名后状态仍保留', [p['keep'] for p in flat] == [True, False, False]
          and [p['person_id'] for p in flat] == [1, 1, None], [(p['keep'], p['person_id']) for p in flat])
    st, d = post('/api/archive', {'path': str(alb_a), 'state': ''})
    check('清除归档标记：恢复原文件夹名', st == 200 and d.get('ok') and alb.is_dir() and not alb_a.exists(), d.get('error'))
    # 姓名/角色库名称在图片库视图仍可查
    st, d = jget('/api/persons')
    check('人物库计数/名称仍正确', d.get('persons') and d['persons'][0]['name'] == '验收人物' and d['persons'][0]['count'] == 2, d)

    # 模拟"相册被外部移动改名 + state.json 仍是旧绝对路径键"（用户历史问题场景）
    sp = alb / '_tg_cache' / 'state.json'
    raw_state = json.loads(sp.read_text(encoding='utf-8'))
    old_state = {'version': 1, 'photos': {r'E:\旧电脑\旧相册名' + '\\' + k: v for k, v in raw_state['photos'].items()}}
    sp.write_text(json.dumps(old_state, ensure_ascii=False), encoding='utf-8')
    alb_moved = root / '26.1.9验收改名_tidied'
    os.rename(alb, alb_moved)
    st, d = post('/api/scan', {'directory': str(alb_moved)})
    flat = [p for g in d.get('groups', []) for p in g]
    check('外部移动+改名+旧绝对路径 state：选中/人物/角色全部找回', st == 200 and d.get('ok')
          and [p['keep'] for p in flat] == [True, False, False]
          and [p['person_id'] for p in flat] == [1, 1, None] and [p['role_id'] for p in flat] == [1, None, None],
          [(p['keep'], p['person_id'], p['role_id']) for p in flat])
    st, d = post('/api/assign_role', {'action': 'rename', 'id': rid, 'name': '验收角色改名'})
    st2, dd = jget('/api/data')
    check('角色改名生效且保留归属', st == 200 and d.get('ok') and [p['role_id'] for g in dd['groups'] for p in g] == [1, None, None]
          and any(x['name'] == '验收角色改名' for x in dd.get('roles', [])), dd.get('roles'))

    # 删除：非布尔确认只预览；布尔 true 才真正移入回收站（仅未选中 JPG）
    st, d = post('/api/delete', {'confirmed': 'false', 'mode': 'unselected', 'types': ['JPG']})
    check('删除 confirmed="false" 只预览不动文件', st == 200 and d.get('ready') is True and d.get('to_delete_count') == 2
          and (alb_moved / 'DSC0002.jpg').exists(), d)
    st, d = post('/api/delete', {'confirmed': True, 'mode': 'unselected', 'types': ['JPG']})
    check('确认删除未选中 JPG（2 张）', st == 200 and d.get('done') is True and d.get('deleted') == 2, d)
    check('选中 DSC0001 与 ARW 保留、未选中的已移走', (alb_moved / 'DSC0001.jpg').exists() and (alb_moved / 'DSC0001.ARW').exists()
          and not (alb_moved / 'DSC0002.jpg').exists() and not (alb_moved / 'DSC0003.jpg').exists())
    trash = list(alb_moved.glob('_tg_trash/*/DSC000[23].jpg'))
    check('被删文件进入 _tg_trash 可找回', len(trash) == 2, trash)
    st, dd = jget('/api/data')
    flat = [p for g in dd['groups'] for p in g]
    check('删除后视图只剩选中的 1 张且归属保留', len(flat) == 1 and flat[0]['name'] == 'DSC0001.jpg' and flat[0]['person_id'] == 1 and flat[0]['role_id'] == 1,
          [(p['name'], p['person_id'], p['role_id']) for p in flat])
    st, html, _ = raw('GET', '/nope')
    check('未知路径返回 404', st == 404, st)

    # 真重启服务（新端口、同一临时 HOME/数据），验证磁盘持久化
    stop_server()
    port2 = free_port()
    BASE = start_server(port2)
    st, d = jget('/api/data')
    check('重启后默认相册首页', st == 200 and d.get('view') == 'albums', d.get('view'))
    st, d = post('/api/scan', {'directory': str(alb_moved)})
    flat = [p for g in d.get('groups', []) for p in g]
    check('重启后重新打开相册：选中/人物/角色从磁盘恢复', st == 200 and d.get('ok') and len(flat) == 1
          and flat[0].get('name') == 'DSC0001.jpg' and flat[0].get('person_id') == 1 and flat[0].get('role_id') == 1
          and any(x['name'] == '验收人物' for x in d.get('persons', []))
          and any(x['name'] == '验收角色改名' for x in d.get('roles', [])),
          ([(p.get('name'), p.get('person_id'), p.get('role_id')) for p in flat], d.get('persons'), d.get('roles')))
    st, d = jget('/api/persons')
    check('重启后人物库照片计数为 1（删除后真实引用）', d.get('persons') and d['persons'][0]['count'] == 1, d)
    st, d = jget('/api/status')
    check('重启后状态接口正常', st == 200 and d.get('scoring_busy') is False, d)

finally:
    stop_server()
    # 仅清理本次创建的临时目录；真实用户数据从未被传入
    try:
        shutil.rmtree(base, ignore_errors=True)
    except Exception:
        pass

fails = [r for r in results if not r[1]]
print()
print(f'ACCEPTANCE TOTAL {len(results)}, PASS {len(results) - len(fails)}, FAIL {len(fails)}')
for n, ok, det in fails:
    print('  FAIL:', n, '--', det[:200])
sys.exit(1 if fails else 0)
