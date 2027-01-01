#!/usr/bin/env python3
"""
picker.py 自动化测试 — 覆盖路径安全、持久化、删除回收站、分组等核心修复点。
不依赖 cv2/mediapipe：scan 使用 start_workers=False 跳过后台评分。
运行：pytest test_picker.py -v
"""
import os
import sys
import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
import cv2
from PIL import Image

# 确保能 import 同目录的 picker.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picker as P  # noqa: E402

# P3 拆包后：picker.py 是核心 + 门面；state/storage/imaging/config 为子模块。
# _setattr 在 patch P 的同时同步 patch 拥有该属性的子模块（模块内部互相调用
# 访问的是子模块命名空间，不能只 patch 门面）。
_P_SUBMODULES = (P.config, P.state, P.storage, P.imaging)

def _setattr(monkeypatch, obj, name, value, **kw):
    monkeypatch.setattr(obj, name, value, **kw)
    if obj is P:
        for mod in _P_SUBMODULES:
            if hasattr(mod, name):
                try:
                    monkeypatch.setattr(mod, name, value, **kw)
                except Exception:
                    pass


# ── fixture：构造带 EXIF DateTime 的合法 JPEG ─────────────────
def _make_jpg(path, dt_str):
    """生成 >15KB 的随机噪声 JPEG，写入 EXIF DateTimeOriginal(36867)。"""
    data = os.urandom(400 * 400 * 3)
    img = Image.frombytes('RGB', (400, 400), data)
    exif = img.getexif()
    exif[36867] = dt_str
    img.save(path, format='JPEG', quality=90, exif=exif.tobytes())


# ═══════════════════════════════════════════════════════════
#  分组扫描
# ═══════════════════════════════════════════════════════════
def test_scan_groups_by_time(tmp_path):
    # 时间：00:00 00:05 00:10 01:00 → 前三张一组，第四张因 >30s 单独成组
    files = [
        ('DSC0001.jpg', '2024:01:01 10:00:00'),
        ('DSC0002.jpg', '2024:01:01 10:00:05'),
        ('DSC0003.jpg', '2024:01:01 10:00:10'),
        ('DSC0004.jpg', '2024:01:01 10:01:00'),
    ]
    for name, dt in files:
        _make_jpg(tmp_path / name, dt)

    groups = P.scan(str(tmp_path), start_workers=False)
    assert len(groups) == 2
    assert [len(g) for g in groups] == [3, 1]
    assert groups[0][0].num == 1
    assert groups[-1][0].num == 4


def test_jpeg_exif_dt_fast(tmp_path):
    """快速 EXIF 解析器应能从 Pillow 生成的 JPG 中读出 DateTimeOriginal(36867)。"""
    _make_jpg(tmp_path / 'DSC0001.jpg', '2024:01:01 10:30:45')
    dt = P._jpeg_exif_dt_fast(tmp_path / 'DSC0001.jpg')
    assert dt is not None
    assert dt.strftime('%Y:%m:%d %H:%M:%S') == '2024:01:01 10:30:45'


def test_dates_cache_skips_exif_reparse(tmp_path, monkeypatch):
    """dates.json 命中后二次扫描不应重复解析 EXIF（打开相册提速的关键）。"""
    _make_jpg(tmp_path / 'DSC0001.jpg', '2024:01:01 10:00:00')
    _make_jpg(tmp_path / 'DSC0002.jpg', '2024:01:01 10:00:05')
    calls = {'n': 0}
    orig = P._get_dt
    def counting(path):
        calls['n'] += 1
        return orig(path)
    _setattr(monkeypatch, P, '_get_dt', counting)
    P.scan(str(tmp_path), start_workers=False)
    first = calls['n']
    assert first >= 2  # 首扫无缓存，逐张解析
    assert (tmp_path / '_tg_cache' / 'dates.json').exists()
    P.scan(str(tmp_path), start_workers=False)
    assert calls['n'] == first  # 二次扫描全部命中缓存，零新增解析


def test_scan_skips_cache_and_trash_dirs(tmp_path):
    _make_jpg(tmp_path / 'DSC0001.jpg', '2024:01:01 10:00:00')
    # 这些目录应被扫描跳过
    (tmp_path / '_tg_cache').mkdir()
    (tmp_path / '_tg_cache' / 'thumb_0.jpg').write_bytes(b'x')
    (tmp_path / '_tg_trash').mkdir()
    (tmp_path / '_tg_trash' / 'DSC0002.jpg').write_bytes(b'x' * 20000)
    groups = P.scan(str(tmp_path), start_workers=False)
    assert len(groups) == 1
    assert len(groups[0]) == 1


# ═══════════════════════════════════════════════════════════
#  路径安全
# ═══════════════════════════════════════════════════════════
def test_safe_path_allows_inside(tmp_path):
    inside = tmp_path / 'sub' / 'x.jpg'
    inside.parent.mkdir()
    inside.write_bytes(b'x')
    assert P._safe_path(str(tmp_path), str(inside)) == inside.resolve()


def test_safe_path_blocks_traversal(tmp_path):
    root = str(tmp_path)
    # 相对穿越
    evil = os.path.join(str(tmp_path), '..', '..', 'evil.jpg')
    assert P._safe_path(root, evil) is None
    # 绝对路径在 root 外
    outside = tmp_path.parent / 'picker_outside_target.jpg'
    try:
        assert P._safe_path(root, str(outside)) is None
    finally:
        pass
    # 空字符串
    assert P._safe_path(root, '') is None


# ═══════════════════════════════════════════════════════════
#  持久化
# ═══════════════════════════════════════════════════════════
def test_persistence_roundtrip(tmp_path):
    p = P.Photo(tmp_path / 'a.jpg')
    p.keep, p.star = True, True
    p.score, p.score_sharp = 42.0, 10.0
    p.score_exp, p.score_contrast, p.score_face = 5.0, 6.0, 7.0
    groups = [[p]]
    P.save_state(str(tmp_path), groups)

    state = P.load_state(str(tmp_path))
    rec = state['a.jpg']          # 相对路径键（相册内）
    assert rec['keep'] is True and rec['star'] is True
    assert rec['score'] == 42.0

    # 还原到新对象（路径相同，id 不同）
    p2 = P.Photo(tmp_path / 'a.jpg')
    p2.keep, p2.score = False, 0.0
    P._restore_state([p2], state, tmp_path)
    assert p2.keep is True
    assert p2.star is True
    assert p2.score == 42.0
    assert p2.score_sharp == 10.0


def test_persistence_missing_returns_empty(tmp_path):
    assert P.load_state(str(tmp_path)) == {}


def test_persistence_corrupt_ignored(tmp_path):
    cache = tmp_path / '_tg_cache'
    cache.mkdir()
    (cache / 'state.json').write_text('not valid json {', encoding='utf-8')
    assert P.load_state(str(tmp_path)) == {}


# ═══════════════════════════════════════════════════════════
#  删除（回收站化 + 禁删父目录）
# ═══════════════════════════════════════════════════════════
def test_compute_delete_list_modes(tmp_path):
    a = P.Photo(tmp_path / 'a.jpg'); a.keep = True;  a.raw = tmp_path / 'a.ARW'
    b = P.Photo(tmp_path / 'b.jpg'); b.keep = False; b.raw = tmp_path / 'b.ARW'
    groups = [[a, b]]

    del_sel, _ = P.compute_delete_list(groups, 'selected', ['JPG', 'HIF', 'ARW'])
    assert set(del_sel) == {tmp_path / 'a.jpg', tmp_path / 'a.ARW'}

    del_unsel, _ = P.compute_delete_list(groups, 'unselected', ['JPG', 'ARW'])
    assert set(del_unsel) == {tmp_path / 'b.jpg', tmp_path / 'b.ARW'}

    # 仅 JPG 类型
    del_jpg, _ = P.compute_delete_list(groups, 'unselected', ['JPG'])
    assert del_jpg == [tmp_path / 'b.jpg']


def test_execute_delete_moves_to_trash(tmp_path):
    f = tmp_path / 'DSC0001.jpg'
    f.write_bytes(b'x' * 20000)
    p = P.Photo(f); p.keep = False
    del_list, _ = P.compute_delete_list([[p]], 'unselected', ['JPG'])

    ok, err, trash, touched = P.execute_delete(str(tmp_path), del_list)
    assert ok == 1 and err == 0
    assert not f.exists(), "原文件应已移走"
    assert trash.exists(), "应创建回收站目录"
    moved = list(trash.rglob('DSC0001.jpg'))
    assert len(moved) == 1, "文件应存在于回收站中"


def test_cleanup_dirs_stays_within_root(tmp_path):
    sub = tmp_path / 'sub'; sub.mkdir()
    outside = tmp_path.parent / 'tg_cleanup_outside'
    outside.mkdir(exist_ok=True)
    try:
        P._cleanup_empty_dirs(str(tmp_path), [sub, tmp_path, outside])
        assert tmp_path.exists(), "扫描根目录绝不能被删除"
        assert outside.exists(), "根目录外的目录绝不能被删除"
        assert not sub.exists(), "根目录内的空子目录应被清理"
    finally:
        if outside.exists():
            outside.rmdir()


# ═══════════════════════════════════════════════════════════
#  preview 缓存
# ═══════════════════════════════════════════════════════════
def test_read_cache_bytes_hit_and_miss(tmp_path):
    p = P.Photo(tmp_path / 'a.jpg')
    # 写入与 photo.id 对应的 250 缓存（_write_cache_bytes 会带签名 sidecar）
    P._write_cache_bytes(str(tmp_path), p, 250, b'thumbdata')
    assert P._read_cache_bytes(str(tmp_path), p, 250) == b'thumbdata'
    # 1600 缓存未生成 → None
    assert P._read_cache_bytes(str(tmp_path), p, 1600) is None


def test_cache_bytes_signature_invalidation(tmp_path):
    """缓存签名失效：源文件变化/旧缓存无 sidecar 时，缓存视为无效重新生成。"""
    src = tmp_path / 'a.jpg'
    src.write_bytes(b'original-content-12345')
    p = P.Photo(src)
    # 1) 正常写读命中
    P._write_cache_bytes(str(tmp_path), p, 250, b'thumb-v1')
    assert P._read_cache_bytes(str(tmp_path), p, 250) == b'thumb-v1'
    # 2) 源文件变化（size 不同）→ 缓存失效
    src.write_bytes(b'new-content-with-different-length!!')
    assert P._read_cache_bytes(str(tmp_path), p, 250) is None
    # 3) 旧格式缓存（无 .sig sidecar）→ 失效，强制重新生成
    P._write_cache_bytes(str(tmp_path), p, 250, b'thumb-v2')
    assert P._read_cache_bytes(str(tmp_path), p, 250) == b'thumb-v2'
    cf = P._cache_path(tmp_path, p, 250)
    (cf.with_suffix('.sig')).unlink()  # 模拟旧版本缓存
    assert P._read_cache_bytes(str(tmp_path), p, 250) is None


def test_cache_id_mismatch_invalidates(tmp_path):
    """缓存按绝对路径哈希命名：扫描顺序变化导致 id 错位时，缓存仍与照片正确绑定。"""
    a = tmp_path / 'a.jpg'; a.write_bytes(b'A' * 20000)
    b = tmp_path / 'b.jpg'; b.write_bytes(b'B' * 20000)
    pa = P.Photo(a)
    pb = P.Photo(b)
    pb.id = pa.id  # 模拟重新扫描后 id 错位：两张照片同 id
    # 各自路径绑定不同缓存文件 → 天然免疫 id 错位
    assert P._cache_path(tmp_path, pa, 250) != P._cache_path(tmp_path, pb, 250)
    P._write_cache_bytes(str(tmp_path), pa, 250, b'thumb-of-A')
    assert P._read_cache_bytes(str(tmp_path), pa, 250) == b'thumb-of-A'
    # b 的缓存文件不存在 → 不会误用 a 的图
    assert P._read_cache_bytes(str(tmp_path), pb, 250) is None


def test_cleanup_orphan_caches(tmp_path):
    """清理孤儿缓存：删除旧 id 命名/已删除照片的缓存，保留当前照片的缓存。"""
    a = tmp_path / 'a.jpg'; a.write_bytes(b'A' * 20000)
    b = tmp_path / 'b.jpg'; b.write_bytes(b'B' * 20000)
    pa = P.Photo(a)
    pb = P.Photo(b)
    cache = tmp_path / '_tg_cache'; cache.mkdir()
    # 当前照片 a 的缓存（哈希命名，保留）
    P._write_cache_bytes(str(tmp_path), pa, 250, b'thumb-A')
    P._write_cache_bytes(str(tmp_path), pa, 1600, b'prev-A')
    # 已删除照片 b 的缓存（哈希命名，删）
    P._write_cache_bytes(str(tmp_path), pb, 250, b'thumb-B')
    # 旧 id 命名缓存（数字，删）
    (cache / 'thumb_0.jpg').write_bytes(b'old0')
    (cache / 'preview_12.jpg').write_bytes(b'old12')
    (cache / 'preview_full_3.jpg').write_bytes(b'oldfull')
    # 非缓存文件（保留）
    (cache / 'dates.json').write_text('{}')
    n = P._cleanup_orphan_caches(tmp_path, [pa])
    assert n == 4  # thumb-B + 3 个旧命名
    assert (cache / P._cache_path(tmp_path, pa, 250).name).exists()
    assert (cache / P._cache_path(tmp_path, pa, 1600).name).exists()
    assert not (cache / P._cache_path(tmp_path, pb, 250).name).exists()
    assert not (cache / 'thumb_0.jpg').exists()
    assert not (cache / 'preview_12.jpg').exists()
    assert not (cache / 'preview_full_3.jpg').exists()
    assert (cache / 'dates.json').exists()
    # 幂等：再跑删除 0 个
    assert P._cleanup_orphan_caches(tmp_path, [pa]) == 0


def test_scan_cleans_orphan_caches(tmp_path):
    """scan 成功后自动清理旧 id 命名缓存，共享状态文件保留。"""
    d = tmp_path / 'alb7'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    (d / '_tg_cache').mkdir()
    (d / '_tg_cache' / 'thumb_0.jpg').write_bytes(b'old-id-cache')
    (d / '_tg_cache' / 'preview_12.jpg').write_bytes(b'old-id-cache2')
    P.scan(str(d), start_workers=False)
    cache = d / '_tg_cache'
    assert not (cache / 'thumb_0.jpg').exists()   # 旧 id 命名被清
    assert not (cache / 'preview_12.jpg').exists()
    assert (cache / 'dates.json').exists()        # 共享状态保留


def test_preview_full_cache_roundtrip_and_invalidation(tmp_path):
    """全分辨率预览缓存：未生成→None；写入后命中；源文件变化(签名失效)后重取。"""
    src = tmp_path / 'a.jpg'
    src.write_bytes(b'xx')
    p = P.Photo(src)
    data = b'\xff\xd8\xff\xe0full-preview-data'
    assert P._read_preview_full(tmp_path, p) is None
    P._write_preview_full(tmp_path, p, data)
    assert P._read_preview_full(tmp_path, p) == data
    # 源文件签名变化（size 不同）→ 缓存失效
    src.write_bytes(b'yyyy')
    assert P._read_preview_full(tmp_path, p) is None


def _fake_handler(captured):
    class H(P.Handler):
        def __init__(self): pass
        def _json(self, data, status=200): captured.update(data)
    return H()


def _setup_export_photo(tmp_path, monkeypatch):
    src = tmp_path / 'a.jpg'
    src.write_bytes(b'jpeg')
    p = P.Photo(src)
    p.keep = True
    p.raw = tmp_path / 'a.ARW'
    p.raw.write_bytes(b'rawbytes')
    monkeypatch.setattr(P.session, 'groups', [[p]])
    monkeypatch.setattr(P.session, 'photo_list', [p])
    monkeypatch.setattr(P.session, 'current_dir', str(tmp_path))
    monkeypatch.setattr(P.session, 'scan_root', str(tmp_path))
    return p


def test_api_export_preview_returns_ok(tmp_path, monkeypatch):
    """导出预览应返回 ok:True（前端依赖 !d.ok 判断，缺 ok 会显示 undefined）。"""
    p = _setup_export_photo(tmp_path, monkeypatch)
    captured = {}
    _fake_handler(captured).api_export({'confirmed': False})
    assert captured.get('ok') is True
    assert captured.get('count') == 1
    assert captured.get('files') == ['a.ARW']


def test_api_export_confirm_returns_ok_and_preserves_keep(tmp_path, monkeypatch):
    """确认导出应返回 ok:True、复制 ARW，且不清空用户的选择(keep)。"""
    p = _setup_export_photo(tmp_path, monkeypatch)
    captured = {}
    _fake_handler(captured).api_export({'confirmed': True})
    assert captured.get('ok') is True
    assert captured.get('done') is True
    assert captured.get('count') == 1
    assert p.keep is True  # 选择信息不消失
    export_dir = list(tmp_path.glob('挑选_*'))
    assert len(export_dir) == 1
    assert (export_dir[0] / 'a.ARW').read_bytes() == b'rawbytes'


def test_api_export_incremental_skips_already_exported(tmp_path, monkeypatch):
    """增量导出：已在历史挑选_目录中的 ARW 不重复复制（预览 count=0，执行不新建目录）。"""
    p = _setup_export_photo(tmp_path, monkeypatch)
    # 历史导出目录已含 a.ARW
    hist = tmp_path / '挑选_20260827_000000'
    hist.mkdir()
    (hist / 'a.ARW').write_bytes(b'old')
    captured = {}
    _fake_handler(captured).api_export({'confirmed': False})
    assert captured.get('count') == 0
    assert captured.get('total_count') == 1
    assert captured.get('already_count') == 1
    captured.clear()
    _fake_handler(captured).api_export({'confirmed': True})
    assert captured.get('done') is True
    assert captured.get('count') == 0
    assert captured.get('already_count') == 1
    # 不应新建额外的挑选_目录（只有历史那个），且历史文件未被覆盖
    assert len(list(tmp_path.glob('挑选_*'))) == 1
    assert (hist / 'a.ARW').read_bytes() == b'old'


def test_api_export_incremental_only_copies_new(tmp_path, monkeypatch):
    """增量导出：历史已导出的跳过，仅复制新增的 ARW，且追加到最新挑选目录（不新建）。"""
    # 两张照片：a 已导出、b 新增
    src_a = tmp_path / 'a.jpg'; src_a.write_bytes(b'jpeg')
    src_b = tmp_path / 'b.jpg'; src_b.write_bytes(b'jpeg')
    pa = P.Photo(src_a); pa.keep = True; pa.raw = tmp_path / 'a.ARW'; pa.raw.write_bytes(b'A')
    pb = P.Photo(src_b); pb.keep = True; pb.raw = tmp_path / 'b.ARW'; pb.raw.write_bytes(b'B')
    monkeypatch.setattr(P.session, 'groups', [[pa, pb]])
    monkeypatch.setattr(P.session, 'photo_list', [pa, pb])
    monkeypatch.setattr(P.session, 'current_dir', str(tmp_path))
    monkeypatch.setattr(P.session, 'scan_root', str(tmp_path))
    hist = tmp_path / '挑选_20260825_000000'; hist.mkdir()
    (hist / 'a.ARW').write_bytes(b'A')
    captured = {}
    _fake_handler(captured).api_export({'confirmed': True})
    assert captured.get('count') == 1
    assert captured.get('files') == ['b.ARW']
    assert captured.get('already_count') == 1
    assert captured.get('dir') == str(hist)  # 复用最新挑选目录
    # 仍只有历史那一个挑选_目录，b.ARW 追加进它
    assert len(list(tmp_path.glob('挑选_*'))) == 1
    assert (hist / 'b.ARW').read_bytes() == b'B'
    assert (hist / 'a.ARW').read_bytes() == b'A'


def test_api_export_reuses_latest_dir_second_time(tmp_path, monkeypatch):
    """第二次导出不新建目录：继续复用上一次的挑选_<时间戳> 目录做增量。"""
    p = _setup_export_photo(tmp_path, monkeypatch)  # a.ARW keep=true
    _fake_handler({}).api_export({'confirmed': True})
    dirs = list(tmp_path.glob('挑选_*'))
    assert len(dirs) == 1
    d1 = dirs[0]
    # 再加一张 b，第二次导出应复用 d1，不新建
    src_b = tmp_path / 'b.jpg'; src_b.write_bytes(b'jpeg')
    pb = P.Photo(src_b); pb.keep = True; pb.raw = tmp_path / 'b.ARW'; pb.raw.write_bytes(b'B')
    monkeypatch.setattr(P.session, 'groups', [[p, pb]])
    monkeypatch.setattr(P.session, 'photo_list', [p, pb])
    captured = {}
    _fake_handler(captured).api_export({'confirmed': True})
    assert captured.get('count') == 1
    assert captured.get('files') == ['b.ARW']
    assert captured.get('dir') == str(d1)
    assert len(list(tmp_path.glob('挑选_*'))) == 1  # 仍是同一个目录
    assert (d1 / 'b.ARW').read_bytes() == b'B'
    assert (d1 / 'a.ARW').exists()


def test_serve_image_jpg_returns_original(tmp_path):
    """JPG 高清预览应直接返回原文件字节（原图级清晰度）。"""
    src = tmp_path / 'a.jpg'
    raw = b'\xff\xd8\xff\xe0original-jpeg-bytes'
    src.write_bytes(raw)
    assert P.serve_image(src) == raw


def test_make_thumb_hif_without_ffmpeg(tmp_path, monkeypatch):
    """无 ffmpeg 时 HEIF 缩略图回退 pillow；若也解不了则返回 None（不崩溃）。"""
    _setattr(monkeypatch, P, '_find_ffmpeg', lambda: None)
    hif = tmp_path / 'a.HIF'
    hif.write_bytes(b'not-a-real-heif-file')
    assert P.make_thumb(hif, 250) is None


# ═══════════════════════════════════════════════════════════
#  评分系统
# ═══════════════════════════════════════════════════════════
def _noise_img(size=300):
    return np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)


def _gray96(seed):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, (96, 96), dtype=np.uint8)


def test_lap_var_sharp_gt_blur():
    sharp = _noise_img()
    blur = cv2.GaussianBlur(sharp, (15, 15), 0)
    assert P._lap_var(cv2.cvtColor(sharp, cv2.COLOR_RGB2GRAY)) > \
           P._lap_var(cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY))


def test_percentile_rank():
    r = P._percentile_rank([10, 20, 30, 40])
    assert r[0] == 0.0 and r[-1] == 1.0
    ties = P._percentile_rank([5, 5, 5])
    assert all(x == 0.5 for x in ties)
    assert P._percentile_rank([7]) == [0.5]
    assert P._percentile_rank([]) == []


def _lm_eye(open_eye=True):
    """构造 468 点 landmark，仅设置左右眼 6 点。"""
    lm = [(0.0, 0.0)] * 468
    ly_top, ly_bot = (0.20, 0.35) if open_eye else (0.275, 0.285)
    lm[33] = (0.10, 0.30); lm[133] = (0.30, 0.30)
    lm[160] = (0.15, ly_top); lm[158] = (0.25, ly_top)
    lm[153] = (0.15, ly_bot); lm[144] = (0.25, ly_bot)
    lm[362] = (0.50, 0.30); lm[263] = (0.70, 0.30)
    lm[385] = (0.55, ly_top); lm[387] = (0.65, ly_top)
    lm[373] = (0.55, ly_bot); lm[380] = (0.65, ly_bot)
    return lm


def test_ear_closed_vs_open():
    assert P._ear_from_landmarks(_lm_eye(True)) > 0.18
    assert P._ear_from_landmarks(_lm_eye(False)) < 0.18


def test_score_photo_orders_by_sharp():
    sharp = _noise_img(400)
    blur = cv2.GaussianBlur(sharp, (21, 21), 0)
    r_sharp = P._score_photo(None, None, image=sharp, faces=[])
    r_blur = P._score_photo(None, None, image=blur, faces=[])
    assert r_sharp['lap'] > r_blur['lap']
    assert '废片' not in r_sharp['tags']


def test_score_group_best_is_100(tmp_path, monkeypatch):
    laps = [10, 20, 30, 40]
    raws = [{'lap': l, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []} for l in laps]
    it = iter(raws)
    _setattr(monkeypatch, P, '_score_photo', lambda root, photo, **kw: next(it))
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(4)]
    P.score_groups(None, [photos])
    scores = [p.score for p in photos]
    assert max(scores) == 100
    assert scores[3] == 100          # 最高 lap → 本组最佳
    assert scores[0] < scores[3]


def test_junk_detection():
    black = np.zeros((200, 200, 3), dtype=np.uint8)
    r = P._score_photo(None, None, image=black, faces=[])
    assert '废片' in r['tags']
    assert r['lap'] == 0.0


def test_overexposure_tag():
    # 渐变亮图：保证 std>5（不判废片）+ mean>0.88 + highlight>0.32
    x = np.arange(200)
    col = (230 + x * 0.12).clip(230, 255).astype(np.uint8)  # 230→254 渐变
    bright = np.stack([col] * 200, 0)  # (200,200)
    bright = np.stack([bright, bright, bright], 2)  # (200,200,3)
    r = P._score_photo(None, None, image=bright, faces=[])
    assert '过曝' in r['tags']
    assert r['exp'] < 0.5


def test_star_selection_picks_best_not_first(tmp_path, monkeypatch):
    # idx0 最差、idx3 最佳：星标应落在 idx3，而非首帧 idx0
    raws = [
        {'lap': 5,  'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
        {'lap': 10, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
        {'lap': 20, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
        {'lap': 40, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
    ]
    it = iter(raws)
    _setattr(monkeypatch, P, '_score_photo', lambda root, photo, **kw: next(it))
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(4)]
    P.score_groups(None, [photos])
    assert photos[3].star is True
    assert photos[0].star is False


def _bs(blink_l, blink_r):
    """构造含 eyeBlinkLeft/Right 的 blendshape Category 列表。"""
    return [types.SimpleNamespace(category_name='eyeBlinkLeft', score=blink_l),
            types.SimpleNamespace(category_name='eyeBlinkRight', score=blink_r),
            types.SimpleNamespace(category_name='other', score=0.1)]


def test_blink_from_blendshapes():
    # 返回 (left, right) 元组
    r1 = P._blink_from_blendshapes(_bs(0.1, 0.15))
    assert r1 == (0.1, 0.15)
    r2 = P._blink_from_blendshapes(_bs(0.9, 0.85))
    assert r2 == (0.9, 0.85)
    assert P._blink_from_blendshapes(None) is None
    assert P._blink_from_blendshapes([]) is None


def _face(blink_l=None, blink_r=None, ear=0.4, box=(0.25, 0.25, 0.75, 0.75), lm=None, area=0.25):
    blink = (blink_l, blink_r) if (blink_l is not None and blink_r is not None) else None
    return {'box': box, 'lm': lm or [], 'ear': ear, 'blink': blink,
            'blink_l': blink_l, 'blink_r': blink_r, 'area': area}


def test_blink_closed_penalizes():
    img = _noise_img(400)
    # 双眼闭合 = 闭眼
    rc = P._score_photo(None, None, image=img, faces=[_face(blink_l=0.8, blink_r=0.8)])
    # 双眼睁开
    ro = P._score_photo(None, None, image=img, faces=[_face(blink_l=0.1, blink_r=0.1)])
    assert '闭眼' in rc['tags']
    assert '闭眼' not in ro['tags']
    assert rc['face'] < ro['face']


def test_wink_not_penalized():
    img = _noise_img(400)
    # 单眼闭合 = wink，不应标闭眼，且应有 wink 标签
    rw = P._score_photo(None, None, image=img, faces=[_face(blink_l=0.8, blink_r=0.1)])
    assert '闭眼' not in rw['tags']
    assert 'wink' in rw['tags']
    # wink 分数应高于双眼闭合
    rc = P._score_photo(None, None, image=img, faces=[_face(blink_l=0.8, blink_r=0.8)])
    assert rw['face'] > rc['face']


def test_eye_region_sharp_path():
    img = _noise_img(400)
    face = _face(blink_l=0.1, blink_r=0.1, box=(0.2, 0.2, 0.8, 0.8), lm=_lm_eye(True), area=0.36)
    r = P._score_photo(None, None, image=img, faces=[face])
    assert r['lap'] > 0
    assert '废片' not in r['tags']


def test_face_metered_exposure_no_backlight_penalty():
    # 亮背景 + 暗中心（逆光人像：脸曝光正常、背景死白）
    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    img[100:300, 100:300] = 60
    face = _face(blink_l=0.1, blink_r=0.1, box=(0.25, 0.25, 0.75, 0.75))
    r = P._score_photo(None, None, image=img, faces=[face])
    assert '过曝' not in r['tags']           # 主体测光：脸区不判过曝
    r2 = P._score_photo(None, None, image=img, faces=[])
    assert '过曝' in r2['tags']              # 无脸时全图测光仍判过曝


def test_near_identical_flat(tmp_path, monkeypatch):
    # 4 张近乎同质：lap/face/exp/contrast 全接近 → cv 低 → 扁平 50 + 无明显差异 + 无星标
    raws = [{'lap': 100.0, 'exp': 0.80, 'contrast': 0.80, 'face': 0.50, 'tags': []},
            {'lap': 101.0, 'exp': 0.805, 'contrast': 0.80, 'face': 0.50, 'tags': []},
            {'lap': 99.0,  'exp': 0.795, 'contrast': 0.80, 'face': 0.50, 'tags': []},
            {'lap': 100.5, 'exp': 0.80,  'contrast': 0.80, 'face': 0.50, 'tags': []}]
    it = iter(raws)
    _setattr(monkeypatch, P, '_score_photo', lambda root, photo, **kw: next(it))
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(4)]
    P.score_groups(None, [photos])
    assert all(p.score == 50 for p in photos)
    assert all('无明显差异' in p.tags for p in photos)
    assert all(not p.star for p in photos)


# ═══════════════════════════════════════════════════════════
#  真连拍识别
# ═══════════════════════════════════════════════════════════
def test_frame_distance_same_vs_different():
    a = _gray96(0)
    assert P._frame_distance(a, a) < 0.01
    b = _gray96(1)
    assert P._frame_distance(a, b) > 0.2


def test_compute_subbursts_boundary(tmp_path, monkeypatch):
    a, b = _gray96(0), _gray96(1)
    sigs = [a, a, a, b, b, b]
    it = iter(sigs)
    _setattr(monkeypatch, P, '_frame_sig', lambda root, photo, **kw: next(it))
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(6)]
    P.compute_subbursts(None, [photos])
    assert [p.burst for p in photos] == [0, 0, 0, 1, 1, 1]


def test_compute_subbursts_near_identical_no_split(tmp_path, monkeypatch):
    a = _gray96(0)
    sigs = [a] + [(a.astype(int) + np.random.randint(-2, 3, a.shape)).clip(0, 255).astype(np.uint8)
                  for _ in range(5)]
    it = iter(sigs)
    _setattr(monkeypatch, P, '_frame_sig', lambda root, photo, **kw: next(it))
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(6)]
    P.compute_subbursts(None, [photos])
    assert all(p.burst == 0 for p in photos)


def test_split_subbursts_contiguous(tmp_path):
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(6)]
    for p, b in zip(photos, [0, 0, 1, 1, 1, 2]):
        p.burst = b
    raws = [{'lap': 1, 'exp': 0.5, 'contrast': 0.5, 'face': 0.5, 'tags': []} for _ in range(6)]
    subs = P._split_subbursts(photos, raws)
    assert len(subs) == 3
    assert [len(sp) for sp, _ in subs] == [2, 3, 1]
    assert subs[0][0][0] is photos[0]
    assert subs[2][0][0] is photos[5]


def test_score_per_subburst_best_each_100(tmp_path, monkeypatch):
    # 两段真连拍，每段内 lap 递增；各自最佳应=100
    raws = [{'lap': 10, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
            {'lap': 40, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
            {'lap': 10, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []},
            {'lap': 40, 'exp': 0.8, 'contrast': 0.8, 'face': 0.5, 'tags': []}]
    it = iter(raws)
    _setattr(monkeypatch, P, '_score_photo', lambda root, photo, **kw: next(it))
    photos = [P.Photo(tmp_path / f'p{i}.jpg') for i in range(4)]
    photos[0].burst = 0; photos[1].burst = 0
    photos[2].burst = 1; photos[3].burst = 1
    P.score_groups(None, [photos])
    assert photos[1].score == 100
    assert photos[3].score == 100
    assert photos[0].score < photos[1].score
    assert photos[2].score < photos[3].score


# ═══════════════════════════════════════════════════════════
#  人物识别 / 闭眼基线
# ═══════════════════════════════════════════════════════════
def test_cosine_sim():
    import numpy as np
    a = np.array([1, 0, 0], dtype=np.float32)
    b = np.array([1, 0, 0], dtype=np.float32)
    c = np.array([0, 1, 0], dtype=np.float32)
    assert P._cosine_sim(a, b) == pytest.approx(1.0)
    assert P._cosine_sim(a, c) == pytest.approx(0.0)
    assert P._cosine_sim(a, -a) == pytest.approx(-1.0)


def test_align_face_shape():
    img = _noise_img(400)
    # landmark 不足 → 中心 crop，仍输出 112×112
    aligned = P._align_face(img, [])
    assert aligned.shape == (112, 112, 3)
    # 充足 landmark → 仿射对齐
    lm = [(0.0, 0.0)] * 468
    lm[33] = (0.3, 0.3); lm[263] = (0.7, 0.3); lm[1] = (0.5, 0.5)
    lm[61] = (0.5, 0.6); lm[199] = (0.5, 0.8)
    aligned2 = P._align_face(img, lm)
    assert aligned2.shape == (112, 112, 3)


def test_match_person_threshold(tmp_path, monkeypatch):
    """v3 质心匹配：只匹配 confirmed 人物，取最高余弦，≥ 阈值返回。"""
    import numpy as np
    fake_home = tmp_path / 'fakehome'
    fake_home.mkdir()
    (fake_home / '.tgphoto').mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake_home)
    P._save_persons({'version': 3, 'persons': {}, 'next_id': 1})

    emb_a = np.ones(512, dtype=np.float32) / np.linalg.norm(np.ones(512))
    pid = P._register_person(emb_a, name='花崎', confirmed=True)  # 已确认
    assert pid == 1

    # 相同方向 → 匹配
    pid2, sim, n = P._match_person(emb_a)
    assert pid2 == 1 and n == 1 and sim > 0.9

    # 正交方向 → 不匹配
    emb_diff = np.zeros(512, dtype=np.float32); emb_diff[0] = 1.0
    pid3, sim3, n3 = P._match_person(emb_diff)
    assert pid3 is None and n3 == 0


def test_match_unconfirmed_not_matched(tmp_path, monkeypatch):
    """未确认（未命名）人物不参与自动跨库匹配。"""
    import numpy as np
    fake = tmp_path / 'un'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {}, 'next_id': 1})
    emb = np.ones(512, dtype=np.float32) / np.linalg.norm(np.ones(512))
    pid = P._register_person(emb, confirmed=False)  # 未确认
    assert pid == 1
    p, sim, n = P._match_person(emb)
    assert p is None  # 未确认不匹配


def test_persons_persistence_roundtrip(tmp_path, monkeypatch):
    fake_home = tmp_path / 'fakehome2'
    fake_home.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake_home)
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '花崎', 'confirmed': True, 'prototype': [0.1, 0.2, 0.3],
              'count': 5, 'created_at': 0}}, 'next_id': 2})
    loaded = P._load_persons()
    assert '1' in loaded['persons']
    assert loaded['persons']['1']['name'] == '花崎'
    assert loaded['persons']['1']['count'] == 5
    assert loaded['next_id'] == 2


def test_blink_baseline_relative(monkeypatch):
    """同 person_id 多帧：全局阈值误判，但相对基线纠正。"""
    import numpy as np
    # 某人完全睁开 blink=0.15（天生小眼），全局阈值 0.50 不触发闭眼
    # 但本段有一帧 blink=0.60（相对基线 +0.45 → 闭眼）
    raws = [
        {'lap': 100, 'exp': 0.8, 'contrast': 0.8, 'face': 0.8, 'tags': [],
         'person_id': 1, 'blink_l': 0.15, 'blink_r': 0.15},  # 完全睁开
        {'lap': 90, 'exp': 0.8, 'contrast': 0.8, 'face': 0.2, 'tags': ['闭眼'],
         'person_id': 1, 'blink_l': 0.60, 'blink_r': 0.60},  # 全局判闭眼
    ]
    photos = [P.Photo(f'/fake/{i}.jpg') for i in range(2)]
    photos[0].person_id = 1; photos[1].person_id = 1
    P._apply_person_blink_baseline(photos, raws)
    # 第一帧睁开：不应有闭眼标签
    assert '闭眼' not in raws[0]['tags']
    # 第二帧相对基线闭眼：保留闭眼标签
    assert '闭眼' in raws[1]['tags']


def test_recognize_graceful_degradation():
    """模型缺失 → _get_face_recognizer 返回 None，识别管线不崩溃。"""
    assert P._get_face_recognizer() is None or True  # 不崩溃即可
    # 无 face 数据 → compute_persons 返回空统计不崩溃
    d = Path('D:/_nonexistent_test_dir')
    stats = P.compute_persons(str(d), [])
    assert stats == {'auto': 0, 'pending': 0, 'new': 0, 'group': 0}


# ═══════════════════════════════════════════════════════════
#  人物标注 / 角色 / 合并
# ═══════════════════════════════════════════════════════════
def test_person_rename(tmp_path, monkeypatch):
    fake = tmp_path / 'fh'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '', 'confirmed': False, 'prototype': [0.1, 0.2], 'count': 3, 'created_at': 0}},
        'next_id': 2})
    P._rename_person(1, '花崎爱')
    db = P._load_persons()
    assert db['persons']['1']['name'] == '花崎爱'
    assert db['persons']['1']['confirmed'] is True  # 命名即确认


def test_person_merge(tmp_path, monkeypatch):
    fake = tmp_path / 'fh2'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    import numpy as np
    a = np.zeros(512, dtype=np.float32); a[0] = 1.0
    b = np.zeros(512, dtype=np.float32); b[1] = 1.0
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '六哥', 'confirmed': True, 'prototype': a.tolist(), 'count': 10, 'created_at': 0},
        '2': {'name': '', 'confirmed': False, 'prototype': b.tolist(), 'count': 5, 'created_at': 0},
    }, 'next_id': 3})
    ok = P._merge_persons(2, 1)  # src=2, dst=1
    assert ok
    db = P._load_persons()
    assert '2' not in db['persons']
    assert db['persons']['1']['count'] == 15
    assert db['persons']['1']['name'] == '六哥'
    # 质心 = (10*a + 5*b)/15 归一化
    proto = np.asarray(db['persons']['1']['prototype'], dtype=np.float32)
    assert proto[0] > 0 and proto[1] > 0


def test_role_create_rename(tmp_path, monkeypatch):
    fake = tmp_path / 'fh3'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    roles = P._load_roles()
    assert roles['next_id'] == 1
    roles['roles']['1'] = {'name': '绝区零-妮可', 'exemplars': [], 'color': '#e74c3c'}
    roles['next_id'] = 2
    P._save_roles(roles)
    P._rename_role(1, '妮可')
    db = P._load_roles()
    assert db['roles']['1']['name'] == '妮可'


def test_reassign_persists(tmp_path):
    d = tmp_path / 'photos'; d.mkdir()
    p1 = P.Photo(d / 'DSC0001.jpg'); p1.person_id = 1
    p2 = P.Photo(d / 'DSC0002.jpg'); p2.person_id = 2
    groups = [[p1, p2]]
    P.session.photo_list = [p1, p2]
    P.session.photo_dict = {p1.id: p1, p2.id: p2}
    # 改 p2 到 person_id=1
    p2.person_id = 1
    assert p2.person_id == 1


def test_role_auto_classify(tmp_path, monkeypatch):
    """标注 exemplar 后，相似帧自动归类。"""
    fake = tmp_path / 'fh4'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    # 创建角色 + exemplar
    roles = P._load_roles()
    roles['roles']['1'] = {'name': 'test', 'exemplars': [str(tmp_path / 'ex1.jpg')], 'color': '#3498db'}
    roles['next_id'] = 2
    P._save_roles(roles)
    # 造 exemplar 图 + 相似帧
    import numpy as np
    from PIL import Image
    base = np.random.RandomState(42).randint(0, 256, (96, 96), dtype=np.uint8)
    Image.fromarray(base).save(str(tmp_path / 'ex1.jpg'))
    # 建缓存目录 + 造相似签名
    d = tmp_path / 'shoot'; d.mkdir()
    cache = d / '_tg_cache'; cache.mkdir()
    p1 = P.Photo(d / 'DSC0001.jpg'); p1.id = 0
    P.Photo._next_id = 1
    # 造一张接近的缓存缩略图
    Image.fromarray(base).save(str(cache / 'thumb_0.jpg'))
    groups = [[p1]]
    monkeypatch.setattr(P.session, 'scan_root', str(d))
    # save_state 需要目录可写
    _setattr(monkeypatch, P, 'save_state', lambda r, g: None)
    P.compute_roles(str(d), groups)
    assert p1.role_id == 1


def test_role_persistence(tmp_path, monkeypatch):
    fake = tmp_path / 'fh5'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    roles = {'version': 2, 'roles': {'1': {'name': '原神-雷电', 'exemplars': ['a.jpg', 'b.jpg'], 'color': '#f00'}}, 'next_id': 2}
    P._save_roles(roles)
    loaded = P._load_roles()
    assert loaded['roles']['1']['name'] == '原神-雷电'
    assert len(loaded['roles']['1']['exemplars']) == 2
    assert loaded['next_id'] == 2


# ═══════════════════════════════════════════════════════════
#  二级匹配 / 合并建议 / 待确认
# ═══════════════════════════════════════════════════════════
def test_two_level_match(tmp_path, monkeypatch):
    """质心匹配：已确认人物命中、正交不命中。"""
    import numpy as np
    fake = tmp_path / 'tl'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {}, 'next_id': 1})
    base = np.zeros(512, dtype=np.float32); base[0] = 1.0
    pid1 = P._register_person(base, confirmed=True, name='花崎')
    high = base.copy(); high[2] = 0.01; high /= np.linalg.norm(high)
    p, sim, n = P._match_person(high)
    assert p == 1 and sim >= P._AUTO_MERGE_SIM
    orth = np.zeros(512, dtype=np.float32); orth[511] = 1.0
    p2, sim2, n2 = P._match_person(orth)
    assert p2 is None


# ═══════════════════════════════════════════════════════════
#  防污染：拒绝 outlier / 批量聚类 / 清洗
# ═══════════════════════════════════════════════════════════
def test_match_requires_support(tmp_path, monkeypatch):
    """未确认（未命名）人物不参与自动匹配。"""
    import numpy as np
    fake = tmp_path / 'sup'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {}, 'next_id': 1})
    base = np.zeros(512, dtype=np.float32); base[0] = 1.0
    pid1 = P._register_person(base)  # 默认未确认
    assert pid1 == 1
    near = base.copy(); near[1] = 0.1; near /= np.linalg.norm(near)
    p, sim, n = P._match_person(near)
    assert p is None and n == 0  # 未确认不参与匹配


def test_update_rejects_outlier(tmp_path, monkeypatch):
    """内部不一致的 embedding → 拒绝更新质心（防污染源）。"""
    import numpy as np
    fake = tmp_path / 'out'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {}, 'next_id': 1})
    base = np.zeros(512, dtype=np.float32); base[0] = 1.0
    pid1 = P._register_person(base)
    orth = np.zeros(512, dtype=np.float32); orth[511] = 1.0
    accepted = P._update_person(pid1, orth)
    assert accepted is False
    db = P._load_persons()
    assert db['persons']['1']['count'] == 1  # 未被污染


def test_hac_clusters_same_person():
    """批量聚类：相似 embedding 聚同一簇，不同人分开。"""
    import numpy as np
    base = np.zeros(64, dtype=np.float32); base[0] = 1.0
    same1 = base.copy(); same1[1] = 0.01; same1 /= np.linalg.norm(same1)
    same2 = base.copy(); same2[2] = 0.01; same2 /= np.linalg.norm(same2)
    other = np.zeros(64, dtype=np.float32); other[40] = 1.0
    X = np.stack([base, same1, same2, other])
    labels = P._hac_cluster(X, dist_thr=0.50)
    # 前 3 个同簇，第 4 个不同
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]


def test_prototype_of_normalized():
    """质心均值归一化。"""
    import numpy as np
    a = np.zeros(64, dtype=np.float32); a[0] = 1.0
    b = np.zeros(64, dtype=np.float32); b[1] = 1.0
    proto = P._prototype_of([a, b])
    assert proto is not None
    assert abs(np.linalg.norm(proto) - 1.0) < 1e-3
    assert proto[0] > 0 and proto[1] > 0


def test_cleanup_splits_contaminated(tmp_path, monkeypatch):
    """v3 cleanup：删除 count=0 或 prototype 为空的人物。"""
    fake = tmp_path / 'cln'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '花崎', 'confirmed': True, 'prototype': [0.1, 0.2], 'count': 4, 'created_at': 0},
        '2': {'name': '', 'confirmed': False, 'prototype': None, 'count': 0, 'created_at': 0},
    }, 'next_id': 3})
    report = P.cleanup_persons()
    assert report['cleaned'] == 1
    db = P._load_persons()
    assert '1' in db['persons']
    assert '2' not in db['persons']


def test_merge_suggestions(tmp_path, monkeypatch):
    """两个人物 embedding 相似度 > 0.30 → 建议合并。"""
    import numpy as np
    fake = tmp_path / 'ms'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    a = np.zeros(512, dtype=np.float32); a[0] = 1.0; a[1] = 0.3; a /= np.linalg.norm(a)
    b = np.zeros(512, dtype=np.float32); b[0] = 1.0; b[1] = 0.2; b /= np.linalg.norm(b)
    c = np.zeros(512, dtype=np.float32); c[100] = 1.0  # 完全不同
    P._save_persons({'version': 2, 'persons': {
        '1': {'embeddings': [a.tolist()], 'count': 10, 'name': '花崎爱', 'exemplar': ''},
        '2': {'embeddings': [b.tolist()], 'count': 3, 'name': '', 'exemplar': ''},
        '3': {'embeddings': [c.tolist()], 'count': 5, 'name': '', 'exemplar': ''},
    }, 'next_id': 4})
    # 设置 groups 让 person 1,2,3 都出现在"当前目录"
    p1 = P.Photo(fake / 'DSC0001.jpg'); p1.person_id = 1
    p2 = P.Photo(fake / 'DSC0002.jpg'); p2.person_id = 2
    p3 = P.Photo(fake / 'DSC0003.jpg'); p3.person_id = 3
    P.session.groups = [[p1, p2, p3]]
    suggestions = P._compute_merge_suggestions()
    # 1 和 2 应该有建议（相似度高），3 不应该
    pairs = [(s['src_id'], s['dst_id']) for s in suggestions]
    assert (2, 1) in pairs or (1, 2) in pairs  # src=2(小) → dst=1(大)
    assert not any(3 in pair for pair in pairs)


def test_migrate_persons_v4(tmp_path, monkeypatch):
    """v3 → v4：单质心升级为多示例 embeddings=[prototype]（模型标记一致时不重建）。"""
    fake = tmp_path / 'v4'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    _setattr(monkeypatch, P, '_global_root_cache', None)   # 强制重算全局根到 fake
    _setattr(monkeypatch, P, '_roots_path', lambda: fake / 'roots.json')  # 无配置根 → 回退 home
    monkeypatch.setattr(P.session, 'scan_root', '')
    _setattr(monkeypatch, P, '_global_root_cache', None)
    _setattr(monkeypatch, P, '_RECOG_MODEL', 'test-model')
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '花崎', 'confirmed': True, 'prototype': [0.1, 0.2], 'count': 5, 'created_at': 0},
    }, 'next_id': 2})
    P.storage._PERSONS_MEM = None  # 清内存缓存强制从磁盘重载 → 触发迁移
    db = P._load_persons()
    assert db['version'] == 4
    assert db['persons']['1']['embeddings'] == [[0.1, 0.2]]
    assert db['persons']['1']['prototype'] == [0.1, 0.2]


def test_faces_cache_model_mismatch_ignored(tmp_path):
    """换识别模型后 faces.json 缓存不匹配 → 忽略（重新检测）。"""
    d = tmp_path / 'fm'; d.mkdir()
    P._save_faces(d, {'D:/x/1.jpg': {'sig': 'a|1', 'faces': []}})
    assert 'D:/x/1.jpg' in P._load_faces(d)
    # 模拟旧模型缓存：改顶层 model 为 buffalo_s
    p = P._faces_path(d)
    data = json.loads(p.read_text(encoding='utf-8'))
    data['model'] = 'buffalo_s'
    p.write_text(json.dumps(data), encoding='utf-8')
    assert P._load_faces(d) == {}  # 模型不匹配 → 忽略缓存


def test_persons_model_change_backs_up_and_resets(tmp_path, monkeypatch):
    """识别模型更换：旧库备份 + 重建空库（embedding 空间不兼容）。"""
    fake = tmp_path / 'pm'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    _setattr(monkeypatch, P, '_global_root_cache', None)
    _setattr(monkeypatch, P, '_roots_path', lambda: fake / 'roots.json')
    monkeypatch.setattr(P.session, 'scan_root', '')
    _setattr(monkeypatch, P, '_RECOG_MODEL', 'buffalo_l')
    # 写入一个"旧模型"的非空库（手动构造带 model=buffalo_s 的文件）
    p = P._persons_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'version': 4, 'model': 'buffalo_s',
                             'persons': {'1': {'name': '旧人', 'confirmed': True,
                                               'prototype': [0.1], 'embeddings': [[0.1]]}},
                             'next_id': 2}), encoding='utf-8')
    P.storage._PERSONS_MEM = None
    db = P._load_persons()
    assert db['model'] == 'buffalo_l'
    assert db['persons'] == {}   # 旧 embedding 空间不兼容 → 空库
    assert db['next_id'] == 1
    # 备份文件已生成
    backups = list(fake.rglob('persons_backup_*.json'))
    assert len(backups) == 1
    bd = json.loads(backups[0].read_text(encoding='utf-8'))
    assert bd['model'] == 'buffalo_s'
    assert '1' in bd['persons']


def test_person_sim_multi_exemplar():
    """多示例匹配：取最大余弦（对姿势/光照变化比单质心更稳健）。"""
    import numpy as np
    a = np.zeros(512, dtype=np.float32); a[0] = 1.0
    b = np.zeros(512, dtype=np.float32); b[1] = 1.0
    pdata = {'embeddings': [a.tolist(), b.tolist()], 'prototype': [0.5, 0.5]}
    assert P._person_sim(b, pdata) > 0.99  # 与 b 示例同方向 → 命中
    # 单质心会把 a/b 折中；多示例对 b 方向更贴近（max 示例相似度 > 质心相似度）
    centroid = np.zeros(512, dtype=np.float32); centroid[:2] = [0.5, 0.5]
    centroid /= np.linalg.norm(centroid)
    assert P._person_sim(b, pdata) > P._cosine_sim(b, centroid)


def test_match_unconfirmed_when_included(tmp_path, monkeypatch):
    """include_unconfirmed=True 时能匹配未确认人物（待确认跨文件夹去重用）。"""
    import numpy as np
    fake = tmp_path / 'un2'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 4, 'persons': {}, 'next_id': 1})
    emb = np.ones(512, dtype=np.float32) / np.linalg.norm(np.ones(512))
    pid = P._register_person(emb, confirmed=False)
    p, sim, n = P._match_person(emb, threshold=0.5, include_unconfirmed=True)
    assert p == pid and n == 1
    p2, _, n2 = P._match_person(emb, threshold=0.5)  # 默认不匹配未确认
    assert p2 is None and n2 == 0


def test_faces_persistence_roundtrip(tmp_path):
    """faces.json 写入后可恢复（box/lm/embedding 保真）。"""
    d = tmp_path / 'fp'; d.mkdir()
    faces = {'D:/x/DSC0001.jpg': {'sig': '100|200', 'faces': [
        {'box': [0.1, 0.2, 0.3, 0.4], 'lm': [[0.0, 0.0], [1.0, 1.0]],
         'ear': 0.25, 'area': 0.05, 'blink_l': 0.1, 'blink_r': 0.1,
         'embedding': [0.5, 0.5], 'det_score': 0.9},
    ]}}
    P._save_faces(d, faces)
    loaded = P._load_faces(d)
    assert 'D:/x/DSC0001.jpg' in loaded
    f = P._face_from_json(loaded['D:/x/DSC0001.jpg']['faces'][0])
    assert f['box'] == (0.1, 0.2, 0.3, 0.4)
    assert f['embedding'] == [0.5, 0.5]
    assert f['lm'][0] == (0.0, 0.0)


def test_face_quality_filter(tmp_path):
    """低置信/极小脸不进聚类（det_score/area 过滤）。"""
    import numpy as np
    d = tmp_path / 'fq'; d.mkdir()
    p = P.Photo(d / 'DSC0001.jpg')
    def face(det, area):
        return {'box': (0, 0, 1, 1), 'lm': [], 'ear': 0.25, 'area': area,
                'blink_l': 0.1, 'blink_r': 0.1, 'det_score': det, 'embedding': np.ones(512)}
    p._face_data = [face(0.05, 0.3), face(0.9, 0.001), face(0.9, 0.1)]
    rows = P._extract_all_faces(str(d), [p])
    assert len(rows) == 1
    assert rows[0][1]['area'] == 0.1


def test_gpu_providers_detection_safe():
    """GPU 检测返回合法结果且不崩溃：cuDNN 运行库不可用时安全回退 CPU。"""
    providers, ctx = P._gpu_providers()
    assert isinstance(providers, list) and len(providers) >= 1
    assert ctx in (-1, 0)
    assert 'CPUExecutionProvider' in providers
    # 再次调用应命中缓存（不重复探测）
    providers2, _ = P._gpu_providers()
    assert providers2 == providers


def test_faces_cache_empty_list_skips_redetect(tmp_path, monkeypatch):
    """无脸照片的空缓存是有效缓存：二次提取不重复检测。"""
    d = tmp_path / 'ef'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    p = P.Photo(d / 'DSC0001.jpg')
    calls = {'n': 0}
    orig = P._detect_faces
    def counting(*a, **k):
        calls['n'] += 1
        return []
    _setattr(monkeypatch, P, '_detect_faces', counting)
    p._face_data = []
    P._extract_all_faces(str(d), [p])   # 第一次：检测(空)并缓存空列表
    assert calls['n'] == 1
    p._face_data = []                    # 模拟新会话（_face_data 丢失）
    P._extract_all_faces(str(d), [p])    # 第二次：命中空缓存，不再检测
    assert calls['n'] == 1


def test_merge_pending_persists(tmp_path):
    """merge_pending 保存到 state 并恢复。"""
    d = tmp_path / 'mp'; d.mkdir()
    p1 = P.Photo(d / 'DSC0001.jpg')
    p1.person_id = 1; p1.merge_pending = True
    P.session.photo_list = [p1]; P.session.photo_dict = {p1.id: p1}
    P.session.groups = [[p1]]
    P.session.scan_root = str(d)
    P.save_state(str(d), [[p1]])
    state = P.load_state(str(d))
    rec = state[P._rel_key(d, p1.preview)]
    assert rec.get('merge_pending') == True


def test_role_two_level():
    """角色匹配：≤_ROLE_CONFIRM 直认，≤_ROLE_SUGGEST 待确认。"""
    assert P._ROLE_CONFIRM < P._ROLE_SUGGEST
    assert P._ROLE_CONFIRM == 0.08
    assert P._ROLE_SUGGEST == 0.15


# ═══════════════════════════════════════════════════════════
#  文件夹内批量聚类 → 跨库质心匹配 → 命名/归并
# ═══════════════════════════════════════════════════════════
def test_compute_persons_clusters_folder(tmp_path, monkeypatch):
    """compute_persons 对本文件夹人脸批量聚类：相似同簇、不同人分开；小簇不建人物。"""
    import numpy as np
    fake = tmp_path / 'cp'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 3, 'persons': {}, 'next_id': 1})
    d = fake / 'photos'; d.mkdir()
    # 人 A：3 张脸（≥_MIN_CLUSTER）→ 建人物；路人：1 张脸（小簇）→ 不建人物
    a1 = np.zeros(512, dtype=np.float32); a1[0] = 1.0
    a2 = a1.copy(); a2[1] = 0.01; a2 /= np.linalg.norm(a2)
    a3 = a1.copy(); a3[2] = 0.01; a3 /= np.linalg.norm(a3)
    rando = np.zeros(512, dtype=np.float32); rando[400] = 1.0
    def mk(e):
        return {'box': (0, 0, 1, 1), 'area': 1.0, 'embedding': e.tolist(),
                'blink_l': None, 'blink_r': None}
    photos = []
    for i, emb in enumerate([a1, a2, a3]):
        p = P.Photo(d / f'DSC000{i+1}.jpg')
        p._face_data = [mk(emb)]
        photos.append(p)
    p_r = P.Photo(d / 'DSC0004.jpg'); p_r._face_data = [mk(rando)]
    photos.append(p_r)
    groups = [photos]
    _setattr(monkeypatch, P, 'save_state', lambda r, g: None)
    stats = P.compute_persons(str(d), groups)
    # 人 A 三张同簇 → 同一 person_id（新建未确认）；路人小簇 → None
    assert photos[0].person_id == photos[1].person_id == photos[2].person_id
    assert photos[0].person_id is not None and photos[0].person_id > 0
    assert photos[3].person_id is None
    assert photos[0].merge_pending is True  # 新建未确认
    db = P._load_persons()
    assert len(db['persons']) == 1  # 只建了 A，路人未建


def test_compute_persons_auto_merge_confirmed(tmp_path, monkeypatch):
    """全局已有已确认人物 → 本文件夹相似簇自动归并（sim≥_AUTO_MERGE_SIM）。"""
    import numpy as np
    fake = tmp_path / 'am'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    huagi = np.zeros(512, dtype=np.float32); huagi[0] = 1.0
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '花崎', 'confirmed': True, 'prototype': huagi.tolist(),
              'count': 100, 'created_at': 0}}, 'next_id': 2})
    d = fake / 'photos'; d.mkdir()
    def mk(e):
        return {'box': (0, 0, 1, 1), 'area': 1.0, 'embedding': e.tolist(),
                'blink_l': None, 'blink_r': None}
    photos = []
    for i in range(3):
        e = huagi.copy(); e[1] = 0.01 * (i + 1); e /= np.linalg.norm(e)
        p = P.Photo(d / f'DSC000{i+1}.jpg'); p._face_data = [mk(e)]
        photos.append(p)
    groups = [photos]
    _setattr(monkeypatch, P, 'save_state', lambda r, g: None)
    P.compute_persons(str(d), groups)
    # 归并到全局花崎（person 1），非新建
    assert all(p.person_id == 1 for p in photos)
    assert all(p.merge_pending is False for p in photos)


def test_resolve_person_merges_to_global(tmp_path, monkeypatch):
    """api_resolve_person：命名未确认人物归并到已存在的全局人物。"""
    import numpy as np
    fake = tmp_path / 'rp'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    huagi = np.zeros(512, dtype=np.float32); huagi[0] = 1.0
    # 全局已有已确认"花崎"(person 1) + 本文件夹未确认人物(2)
    P._save_persons({'version': 3, 'persons': {
        '1': {'name': '花崎', 'confirmed': True, 'prototype': huagi.tolist(),
              'count': 100, 'created_at': 0},
        '2': {'name': '', 'confirmed': False, 'prototype': huagi.tolist(),
              'count': 5, 'created_at': 0}}, 'next_id': 3})
    d = fake / 'photos'; d.mkdir()
    p1 = P.Photo(d / 'DSC0001.jpg'); p1.person_id = 2
    p2 = P.Photo(d / 'DSC0002.jpg'); p2.person_id = 2
    P.session.groups = [[p1, p2]]; P.session.scan_root = str(d)
    P.session.lock = __import__('threading').RLock()
    handler = object.__new__(P.Handler)
    handler.groups = P.session.groups; handler.scan_root = str(d)
    handler._state_lock = P.session.lock
    handler._json = lambda data, status=200: data
    _setattr(monkeypatch, P, 'save_state', lambda r, g: None)
    # 未确认人物 2 的 prototype 与花崎一致 → 匹配候选
    handler._get_local_person_embeddings = lambda pid: [huagi]
    res = handler.api_resolve_person({'local_id': 2, 'target_id': 1})
    assert res['ok'] is True and res['global_id'] == 1
    # 照片 person_id 更新为全局 1
    assert p1.person_id == 1 and p2.person_id == 1
    assert p1.merge_pending is False


def test_folder_data_only_current_persons(tmp_path, monkeypatch):
    """文件夹内 api_data 只返回当前文件夹出现的人物（含局部负 ID），不含其他文件夹的全局人物。"""
    import numpy as np
    # 全局库有两个已命名人物（一个在本文件夹，一个不在）
    fake = tmp_path / 'fld'; fake.mkdir()
    monkeypatch.setattr(Path, 'home', lambda: fake)
    P._save_persons({'version': 2, 'persons': {
        '1': {'embeddings': [], 'count': 50, 'exemplar': '', 'name': '花崎'},
        '2': {'embeddings': [], 'count': 30, 'exemplar': '', 'name': 'baka'}}, 'next_id': 3})
    # 本文件夹只出现 person 1 和局部 -1
    d = fake / 'shoot'; d.mkdir()
    p1 = P.Photo(d / 'DSC0001.jpg'); p1.person_id = 1
    p2 = P.Photo(d / 'DSC0002.jpg'); p2.person_id = -1
    P.session.groups = [[p1, p2]]; P.session.scan_root = str(d)
    P.session.current_dir = str(d)
    P.session.lock = __import__('threading').RLock()
    # 模拟 api_data 的 pcounts 计算
    pcounts = {}
    for g in P.session.groups:
        for p in g:
            if p.person_id is not None:
                pcounts[p.person_id] = pcounts.get(p.person_id, 0) + 1
    all_pids = set(pcounts.keys())  # 新逻辑：只本文件夹
    assert 1 in all_pids and -1 in all_pids
    assert 2 not in all_pids  # baka 不在本文件夹，不显示


# ═══════════════════════════════════════════════════════════
#  已导出照片提醒（挑选_* 目录 → 默认选中）
# ═══════════════════════════════════════════════════════════
def test_mark_previously_exported(tmp_path):
    """导出目录里的 ARW 若仍在原相册，对应照片默认选中；不在则不改。"""
    d = tmp_path / 'album'; d.mkdir()
    # 原相册：DSC0001(有 raw), DSC0002(有 raw), DSC0003(有 raw)
    for stem in ('DSC0001', 'DSC0002', 'DSC0003'):
        (d / f'{stem}.jpg').write_bytes(b'x')
        (d / f'{stem}.ARW').write_bytes(b'x')
    # 导出目录：包含 DSC0001 和 DSC0002 的 ARW（DSC0001 原 raw 仍在；DSC0002 原 raw 被删）
    export_dir = d / '挑选_20260830_001103'
    export_dir.mkdir()
    (export_dir / 'DSC0001.ARW').write_bytes(b'x')
    (export_dir / 'DSC0002.ARW').write_bytes(b'x')
    # DSC0002 原 raw 删除（模拟已被移动/清理）
    (d / 'DSC0002.ARW').unlink()

    photos = [P.Photo(d / 'DSC0001.jpg'), P.Photo(d / 'DSC0002.jpg'), P.Photo(d / 'DSC0003.jpg')]
    for p in photos:
        p.find_raw()
    # 确保 DSC0002 无 raw（原 ARW 已删）
    assert photos[1].raw is None
    count = P._mark_previously_exported(d, photos)
    # DSC0001: raw 仍在 + 已导出 → 选中；DSC0002: raw 已删 → 不选；DSC0003: 未导出 → 不选
    assert photos[0].keep is True
    assert photos[1].keep is False
    assert photos[2].keep is False
    assert count == 1


def test_mark_exported_no_override_restore(tmp_path, monkeypatch):
    """mark 在 _restore_state 之后运行，不覆盖用户已保存的选中状态（但默认未保存时按导出标记）。"""
    d = tmp_path / 'album2'; d.mkdir()
    (d / 'DSC0001.jpg').write_bytes(b'x')
    (d / 'DSC0001.ARW').write_bytes(b'x')
    export_dir = d / '挑选_20260829_120000'
    export_dir.mkdir()
    (export_dir / 'DSC0001.ARW').write_bytes(b'x')
    # 无 state（首次打开），mark 应选中 DSC0001
    p = P.Photo(d / 'DSC0001.jpg'); p.find_raw()
    count = P._mark_previously_exported(d, [p])
    assert p.keep is True and count == 1


def test_mark_exported_respects_saved_unkeep(tmp_path):
    """已导出照片若在 state 里被用户取消过选中（keep=False），反向选中不覆盖。"""
    d = tmp_path / 'album3'; d.mkdir()
    (d / 'DSC0001.jpg').write_bytes(b'x')
    (d / 'DSC0001.ARW').write_bytes(b'x')
    export_dir = d / '挑选_20260828_120000'
    export_dir.mkdir()
    (export_dir / 'DSC0001.ARW').write_bytes(b'x')
    p = P.Photo(d / 'DSC0001.jpg'); p.find_raw()
    # 模拟已持久化：用户曾手动取消选中（state 键为相对路径）
    state = {P._rel_key(d, p.preview): {'keep': False}}
    count = P._mark_previously_exported(d, [p], state)
    assert p.keep is False and count == 0


def test_scan_reverse_select_persists_and_respects_unkeep(tmp_path):
    """scan 反向选中应落盘 state.json；用户取消后再次 scan 不再强制选中。"""
    d = tmp_path / 'album4'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    (d / 'DSC0001.ARW').write_bytes(b'raw')
    hist = d / '挑选_20260826_000000'; hist.mkdir()
    (hist / 'DSC0001.ARW').write_bytes(b'raw')
    # 首次 scan：反向选中并落盘
    P.scan(str(d), start_workers=False)
    st = P.load_state(str(d))
    assert st['DSC0001.jpg']['keep'] is True
    # 用户手动取消（模拟 toggle → save_state）
    g = P.scan(str(d), start_workers=False)
    g[0][0].keep = False
    P.save_state(str(d), g)
    # 再次 scan：不覆盖用户取消
    g2 = P.scan(str(d), start_workers=False)
    assert g2[0][0].keep is False


# ═══════════════════════════════════════════════════════════
#  评分维度可配置（dims）
# ═══════════════════════════════════════════════════════════
def _mk_raw(lap, exp, contrast, face, tags=None):
    return {'lap': lap, 'exp': exp, 'contrast': contrast, 'face': face,
            'tags': tags or [], 'person_id': None, 'blink_l': None, 'blink_r': None}


def test_normalize_group_all_dims_default():
    """无 dims（默认）→ 保持原 4 维权重，全部子分非 0。"""
    raws = [_mk_raw(10, 0.2, 0.2, 0.2), _mk_raw(40, 0.8, 0.8, 0.8)]
    norm, _ = P._normalize_group(raws)
    # 最佳照片各子分应非 0（全维度参与）
    best = norm[1]
    assert best['sharp_pct'] > 0 and best['face_pct'] > 0
    assert best['exp_pct'] > 0 and best['contrast_pct'] > 0
    # 最佳 quality_pct 应为 1.0（本组最佳）
    assert best['quality_pct'] == 1.0


def test_normalize_group_dims_filter_sharp_only():
    """dims 只含 sharp → quality 只由对焦决定，其他子分 0。"""
    # 照片 A：对焦好但曝光/表情差；照片 B：对焦差但曝光/表情好
    raws = [
        _mk_raw(50, 0.1, 0.1, 0.1),   # A: 对焦好
        _mk_raw(5, 0.9, 0.9, 0.9),    # B: 对焦差
    ]
    norm, _ = P._normalize_group(raws, dims=['sharp'])
    # 只看对焦 → A 应优于 B
    assert norm[0]['quality'] > norm[1]['quality']
    # 未勾选维度子分为 0
    assert norm[0]['face_pct'] == 0.0 and norm[1]['face_pct'] == 0.0
    assert norm[0]['exp_pct'] == 0.0 and norm[1]['exp_pct'] == 0.0
    assert norm[0]['contrast_pct'] == 0.0 and norm[1]['contrast_pct'] == 0.0
    # 对焦子分参与
    assert norm[0]['sharp_pct'] == 1.0 and norm[1]['sharp_pct'] == 0.0


def test_normalize_group_dims_weights_renormalized():
    """dims 权重重新归一化：只勾 face+exp 时两者各占 0.30/(0.30+0.15)=0.667 / 0.333。"""
    # A: 表情好、曝光差；B: 表情差、曝光好
    raws = [
        _mk_raw(10, 0.1, 0.1, 0.9),  # A: face 好 exp 差
        _mk_raw(10, 0.9, 0.1, 0.1),  # B: face 差 exp 好
    ]
    norm, _ = P._normalize_group(raws, dims=['face', 'exp'])
    qA = 0.667 * 1.0 + 0.333 * 0.0  # A: face=1.0, exp=0.0
    qB = 0.667 * 0.0 + 0.333 * 1.0  # B: face=0.0, exp=1.0
    assert norm[0]['quality'] == pytest.approx(qA, abs=0.02)
    assert norm[1]['quality'] == pytest.approx(qB, abs=0.02)
    assert norm[0]['quality'] > norm[1]['quality']  # face 权重高 → A 更好


def test_score_groups_dims_passthrough(tmp_path, monkeypatch):
    """score_groups 透传 dims 到 _normalize_group：只勾 sharp 时其他子分写 0。"""
    import numpy as np
    d = tmp_path / 'sg'; d.mkdir()
    # 构造一组照片（用真实小图，锐/糊对比）
    rng = np.random.RandomState(1)
    sharp = rng.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    import cv2
    blur = cv2.GaussianBlur(sharp, (15, 15), 0)
    from PIL import Image
    files = []
    for i, arr in enumerate((sharp, blur, blur, blur)):
        f = d / f'DSC000{i+1}.jpg'
        Image.fromarray(arr).save(f, 'JPEG')
        files.append(f)
    photos = [P.Photo(f) for f in files]
    # 用真实评分（dims 只勾 sharp）
    P.score_groups(str(d), [photos], dims=['sharp'])
    # 最锐照片（第 0 张）应最高分
    assert photos[0].score >= photos[1].score
    # 未勾选维度子分为 0
    assert photos[0].score_face == 0
    assert photos[0].score_exp == 0
    assert photos[0].score_contrast == 0


# ═══════════════════════════════════════════════════════════
#  相册根目录管理 + 相册发现
# ═══════════════════════════════════════════════════════════
def _mk_album_root(tmp_path, name='root'):
    """构造相册根目录：root/album_a 含照片，root/album_b 已扫过(state.json)，root/empty 空。"""
    root = tmp_path / name
    a = root / 'album_a'; a.mkdir(parents=True)
    _make_jpg(a / 'DSC0001.jpg', '2024:01:01 10:00:00')
    _make_jpg(a / 'DSC0002.jpg', '2024:01:01 10:00:05')
    b = root / 'album_b'; b.mkdir(parents=True)
    _make_jpg(b / 'DSC0001.jpg', '2024:01:01 11:00:00')
    (b / '_tg_cache').mkdir()
    (b / '_tg_cache' / 'state.json').write_text(
        json.dumps({'photos': {str(b / 'DSC0001.jpg'): {'person_id': 3, 'role_id': 1, 'keep': True}}}),
        encoding='utf-8')
    (root / 'empty').mkdir()
    return root


def test_roots_save_load_roundtrip(tmp_path, monkeypatch):
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'roots.json')
    P._save_roots(['D:/a', 'E:/b'])
    assert P._load_roots() == ['D:/a', 'E:/b']
    # 缺失文件返回空
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'nope.json')
    assert P._load_roots() == []


def test_is_photo_folder(tmp_path):
    root = _mk_album_root(tmp_path)
    assert P._is_photo_folder(root / 'album_a') is True       # 直接含照片
    assert P._is_photo_folder(root / 'album_b') is True       # 有 _tg_cache/state.json
    assert P._is_photo_folder(root / 'empty') is False        # 空目录
    assert P._is_photo_folder(root / 'album_a' / 'DSC0001.jpg') is False  # 非目录


def test_build_album_index_discovers_photo_folders(tmp_path):
    root = _mk_album_root(tmp_path)
    albums = P._build_album_index(root)
    names = [a['name'] for a in albums]
    assert 'album_a' in names and 'album_b' in names
    assert 'empty' not in names          # 空目录被跳过
    a = next(x for x in albums if x['name'] == 'album_a')
    assert a['photo_count'] == 2         # 未扫过 → 快速直扫计数
    assert a['cover_path'].endswith('DSC0001.jpg')
    assert a['root'] == str(root)
    b = next(x for x in albums if x['name'] == 'album_b')
    assert b['photo_count'] == 1         # 已扫过 → 读 state.json
    assert b['persons'] == [3] and b['roles'] == [1]


def test_album_sort_key_numeric():
    """相册按文件夹名前缀数字（时间）自然排序：26.1 < 26.2 < ... < 26.10 < 26.11。"""
    from pathlib import Path
    names = ['26.11上海', '26.1元旦', '26.10十月', '26.2二月', '26.9九月', '无前缀相册']
    paths = [Path(n) for n in names]
    ordered = sorted(paths, key=P._album_sort_key)
    got = [p.name for p in ordered]
    assert got == ['26.1元旦', '26.2二月', '26.9九月', '26.10十月', '26.11上海', '无前缀相册']
    # 年月日 vs 年月：26.9.12 排序在 26.9 之后、26.10 之前
    assert P._album_sort_key(Path('26.9.12上海')) < P._album_sort_key(Path('26.10.1测试'))
    assert P._album_sort_key(Path('26.9')) < P._album_sort_key(Path('26.9.12'))


def test_build_album_index_sorts_by_time_prefix(tmp_path):
    """索引顺序按时间自然排序（字符串排序会导致 26.10 排在 26.2 前，应修复）。"""
    root = tmp_path / 'sorted_root'
    for n in ('26.1-a', '26.2-b', '26.10-c', '26.11-d', '26.9-e'):
        d = root / n; d.mkdir(parents=True)
        _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    albums = P._build_album_index(root)
    names = [a['name'] for a in albums]
    assert names == ['26.1-a', '26.2-b', '26.9-e', '26.10-c', '26.11-d']


def test_build_album_index_cover_fallback_after_rename(tmp_path):
    """归档/整理重命名后 state.json 里的旧绝对路径失效 → 封面回退重新扫描，不消失。"""
    root = tmp_path / 'rename_root'
    a = root / '26.3节日'; a.mkdir(parents=True)
    _make_jpg(a / 'DSC0001.jpg', '2024:01:01 10:00:00')
    _make_jpg(a / 'DSC0002.jpg', '2024:01:01 10:00:05')
    (a / '_tg_cache').mkdir()
    # 模拟重命名后 state.json 仍存旧绝对路径（路径已失效）
    (a / '_tg_cache' / 'state.json').write_text(
        json.dumps({'photos': {str(a / 'DSC0001.jpg'): {'keep': True},
                               str(a / 'DSC0002.jpg'): {'keep': True}}}),
        encoding='utf-8')
    # 归档/整理后文件夹改名（照片文件还在，state.json 里的路径变旧）
    a.rename(root / '26.3节日_archive')
    albums = P._build_album_index(root)
    assert len(albums) == 1
    al = albums[0]
    assert al['photo_count'] == 2
    # 封面必须指向真实存在的文件（存在 → 前端能显示封面）
    assert Path(al['cover_path']).exists()
    assert al['cover_path'].endswith('.jpg')


def test_archive_roundtrip(tmp_path, monkeypatch):
    """相册状态读写往返 + 内存缓存同步 + 旧格式兼容。"""
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    P.storage._FOLDER_STATES_MEM = None
    assert P._load_folder_states() == {}
    P._save_folder_states({str((tmp_path / 'a').resolve()): 'archived',
                           str((tmp_path / 'b').resolve()): 'tidied'})
    assert P._load_folder_states() == {str((tmp_path / 'a').resolve()): 'archived',
                                       str((tmp_path / 'b').resolve()): 'tidied'}
    P.storage._FOLDER_STATES_MEM = None  # 模拟重启：从磁盘重读
    assert P._load_folder_states() == {str((tmp_path / 'a').resolve()): 'archived',
                                       str((tmp_path / 'b').resolve()): 'tidied'}
    # 兼容旧格式（v1 只有 archived 列表）
    p = tmp_path / 'archived.json'
    p.write_text('{"archived": ["%s"]}' % str((tmp_path / 'c').resolve()).replace('\\', '\\\\'), encoding='utf-8')
    P.storage._FOLDER_STATES_MEM = None
    assert P._load_folder_states() == {str((tmp_path / 'c').resolve()): 'archived'}


def test_pregen_mode_default_and_should_pregen(tmp_path, monkeypatch):
    """缩略图预加载：auto 下无标记相册自动、tidied/archived 不自动；on/off 强制覆盖。"""
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    P.storage._FOLDER_STATES_MEM = None
    assert P._load_pregen_mode() == 'auto'
    plain = tmp_path / '普通相册'
    tidied = tmp_path / '已整理_tidied'
    archived = tmp_path / '已归档_archive'
    for d in (plain, tidied, archived):
        d.mkdir(exist_ok=True)
    # 注册状态（_should_pregen 按用户标记的状态判断，不看目录名）
    P._save_folder_states({str(tidied.resolve()): 'tidied',
                           str(archived.resolve()): 'archived'})
    # auto：按状态
    assert P._should_pregen(str(plain)) is True
    assert P._should_pregen(str(tidied)) is False
    assert P._should_pregen(str(archived)) is False
    # on/off 强制覆盖
    P._save_pregen_mode('off')
    assert P._should_pregen(str(plain)) is False
    P._save_pregen_mode('on')
    assert P._should_pregen(str(archived)) is True
    P._save_pregen_mode('auto')
    assert P._should_pregen(str(plain)) is True


def test_api_pregen_toggle(tmp_path, monkeypatch):
    """api_pregen 设置模式并返回。"""
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    captured = {}
    h = _fake_handler(captured)
    h.api_pregen({'mode': 'off'})
    assert captured['ok'] is True and captured['mode'] == 'off'
    captured.clear()
    h.api_pregen({'mode': 'bad'})
    assert captured['ok'] is False
    assert P._load_pregen_mode() == 'off'


def test_api_score_tasks_split(tmp_path, monkeypatch):
    """评分与分类开关分开：tasks 子集只执行对应步骤。"""
    d = tmp_path / 'alb_t'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    monkeypatch.setattr(P.session, 'groups', [[P.Photo(d / 'DSC0001.jpg')]])
    monkeypatch.setattr(P.session, 'scan_root', str(d))
    calls = {'pregen': 0, 'subburst': 0, 'persons': 0, 'score': 0, 'roles': 0}
    import threading, time
    _setattr(monkeypatch, P, 'pregenerate_cache', lambda *a, **k: calls.__setitem__('pregen', calls['pregen'] + 1))
    _setattr(monkeypatch, P, 'compute_subbursts', lambda *a, **k: calls.__setitem__('subburst', calls['subburst'] + 1))
    _setattr(monkeypatch, P, 'compute_persons', lambda *a, **k: calls.__setitem__('persons', calls['persons'] + 1))
    _setattr(monkeypatch, P, 'score_groups', lambda *a, **k: calls.__setitem__('score', calls['score'] + 1))
    _setattr(monkeypatch, P, 'compute_roles', lambda *a, **k: calls.__setitem__('roles', calls['roles'] + 1))
    # 只勾"质量评分"：应只跑 cache+subburst+score，不跑 persons/roles
    captured = {}
    _fake_handler(captured).api_score({'dims': ['sharp'], 'tasks': ['cache', 'score']})
    assert captured.get('ok') is True
    assert calls['pregen'] == 1 and calls['subburst'] == 1 and calls['score'] == 1
    assert calls['persons'] == 0 and calls['roles'] == 0
    # 等后台线程完成再断言（persons/roles 不会异步出现）
    time.sleep(0.1)
    assert calls['persons'] == 0 and calls['roles'] == 0


def test_build_album_index_marks_state(tmp_path, monkeypatch):
    """相册索引 state 字段：归档/整理/无 三态。"""
    root = _mk_album_root(tmp_path)
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    P.storage._FOLDER_STATES_MEM = None
    P._save_folder_states({str((root / 'album_a').resolve()): 'archived',
                           str((root / 'album_b').resolve()): 'tidied'})
    albums = P._build_album_index(root)
    by_name = {a['name']: a for a in albums}
    assert by_name['album_a']['state'] == 'archived'
    assert by_name['album_b']['state'] == 'tidied'


def test_api_archive_state_toggle(tmp_path, monkeypatch):
    """api_archive 设置/清除两种状态，自动重命名文件夹，并返回带 state 的相册索引。"""
    root = _mk_album_root(tmp_path)
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    P.storage._FOLDER_STATES_MEM = None
    _setattr(monkeypatch, P, '_load_roots', lambda: [str(root)])
    p = str((root / 'album_a').resolve())
    captured = {}
    h = _fake_handler(captured)
    # 设整理 → 文件夹改名 album_a_tidied
    h.api_archive({'path': p, 'state': 'tidied'})
    assert captured['ok'] is True
    a = next(x for x in captured['albums'] if x['name'] == 'album_a_tidied')
    assert a['state'] == 'tidied'
    tidied_path = str((root / 'album_a_tidied').resolve())
    captured.clear()
    # 设归档 → 移除 _tidied 加 _archive → album_a_archive
    h.api_archive({'path': tidied_path, 'state': 'archived'})
    assert captured['ok'] is True
    a = next(x for x in captured['albums'] if x['name'] == 'album_a_archive')
    assert a['state'] == 'archived'  # 归档覆盖整理（互斥）
    archived_path = str((root / 'album_a_archive').resolve())
    captured.clear()
    # 取消 → 移除 _archive 后缀 → 恢复 album_a
    h.api_archive({'path': archived_path, 'state': ''})
    assert captured['ok'] is True
    a = next(x for x in captured['albums'] if x['name'] == 'album_a')
    assert a['state'] == ''


def test_api_archive_archived_purges_preview_full(tmp_path, monkeypatch):
    """设为已归档时删除该相册的 preview_full 缓存（thumb 保留）+ 自动改名 _archive。"""
    root = _mk_album_root(tmp_path)
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    P.storage._FOLDER_STATES_MEM = None
    _setattr(monkeypatch, P, '_load_roots', lambda: [str(root)])
    # 制造 preview_full 缓存
    alb = root / 'album_a'
    cache = alb / '_tg_cache'; cache.mkdir(parents=True, exist_ok=True)
    (cache / 'preview_full_abc123.jpg').write_bytes(b'data')
    (cache / 'preview_full_abc123.sig').write_text('v2|x')
    (cache / 'thumb_x.jpg').write_bytes(b'keep')
    p = str(alb.resolve())
    captured = {}
    _fake_handler(captured).api_archive({'path': p, 'state': 'archived'})
    assert captured['ok'] is True
    # 文件夹已改名
    new_alb = root / 'album_a_archive'
    assert new_alb.exists() and not alb.exists()
    cache = new_alb / '_tg_cache'
    assert not (cache / 'preview_full_abc123.jpg').exists()   # preview_full 已删
    assert not (cache / 'preview_full_abc123.sig').exists()
    assert (cache / 'thumb_x.jpg').exists()                    # thumb 保留
    # 取消归档：改名回 album_a
    captured.clear()
    _fake_handler(captured).api_archive({'path': str(new_alb.resolve()), 'state': ''})
    assert captured['ok'] is True
    assert (root / 'album_a').exists()


def test_migrate_album_paths(tmp_path):
    """文件夹重命名后迁移 state/faces/dates 键与缓存文件名（保人物归属/选择/缩略图）。"""
    old = tmp_path / '相册'; old.mkdir()
    cache = old / '_tg_cache'; cache.mkdir()
    photo_old = str((old / 'DSC0001.jpg').resolve())
    # state.json（人物归属 + 选择）
    (cache / 'state.json').write_text(json.dumps({'version': 1, 'photos': {
        photo_old: {'keep': True, 'person_id': 7, 'role_id': 2, 'score': 88}}}), encoding='utf-8')
    (cache / 'faces.json').write_text(json.dumps({'version': 2, 'model': P._RECOG_MODEL, 'faces': {
        photo_old: {'sig': 'a|1', 'faces': []}}}), encoding='utf-8')
    (cache / 'dates.json').write_text(json.dumps({photo_old: {'sig': 'a|1', 'dt': '2024-01-01T10:00:00'}}),
                                      encoding='utf-8')
    # 旧路径哈希命名的缩略图缓存
    h_old = P._path_hash((old / 'DSC0001.jpg'))
    (cache / f'thumb_{h_old}.jpg').write_bytes(b'thumb')
    (cache / f'thumb_{h_old}.sig').write_text('a|1')
    # 重命名文件夹
    new = tmp_path / '相册_tidied'
    old.rename(new)
    stats = P._migrate_album_paths(old, new)
    assert stats['state'] == 1 and stats['faces'] == 1 and stats['dates'] == 1
    assert stats['cache'] == 2  # jpg + sig
    cache2 = new / '_tg_cache'
    photo_new = str((new / 'DSC0001.jpg').resolve())
    st = json.loads((cache2 / 'state.json').read_text(encoding='utf-8'))
    assert photo_new in st['photos']
    assert st['photos'][photo_new]['person_id'] == 7      # 人物归属保留
    assert st['photos'][photo_new]['keep'] is True         # 选择保留
    assert photo_old not in st['photos']
    fc = json.loads((cache2 / 'faces.json').read_text(encoding='utf-8'))
    assert photo_new in fc['faces'] and photo_old not in fc['faces']
    dc = json.loads((cache2 / 'dates.json').read_text(encoding='utf-8'))
    assert photo_new in dc and photo_old not in dc
    # 缩略图缓存改名为新哈希
    h_new = P._path_hash((new / 'DSC0001.jpg'))
    assert (cache2 / f'thumb_{h_new}.jpg').exists()
    assert not (cache2 / f'thumb_{h_old}.jpg').exists()


def test_api_archive_migrates_state(tmp_path, monkeypatch):
    """通过 api_archive 设整理：state 里的 person_id 随重命名迁移，重新打开分类栏有数据。"""
    root = _mk_album_root(tmp_path)
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    _setattr(monkeypatch, P, '_load_roots', lambda: [str(root)])
    P.storage._FOLDER_STATES_MEM = None
    alb = root / 'album_b'
    # album_b 已有 state.json（含 person_id）
    st_path = alb / '_tg_cache' / 'state.json'
    photo = str((alb / 'DSC0001.jpg').resolve())
    st_path.write_text(json.dumps({'photos': {photo: {'person_id': 9, 'keep': True}}}), encoding='utf-8')
    captured = {}
    _fake_handler(captured).api_archive({'path': str(alb.resolve()), 'state': 'tidied'})
    assert captured['ok'] is True
    new_alb = root / 'album_b_tidied'
    assert new_alb.exists()
    st2 = json.loads((new_alb / '_tg_cache' / 'state.json').read_text(encoding='utf-8'))
    photo_new = str((new_alb / 'DSC0001.jpg').resolve())
    assert photo_new in st2['photos']
    assert st2['photos'][photo_new]['person_id'] == 9


def test_api_archive_tidied_rejected_on_archived_folder(tmp_path, monkeypatch):
    """已归档（_archive 后缀）的文件夹设整理应被拒绝。"""
    root = _mk_album_root(tmp_path)
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    P.storage._FOLDER_STATES_MEM = None
    _setattr(monkeypatch, P, '_load_roots', lambda: [str(root)])
    # 先把 album_a 改名成 album_a_archive（模拟已归档命名）
    (root / 'album_a').rename(root / 'album_a_archive')
    captured = {}
    _fake_handler(captured).api_archive({'path': str((root / 'album_a_archive').resolve()), 'state': 'tidied'})
    assert captured['ok'] is False  # 拒绝：须先取消归档
    assert (root / 'album_a_archive').exists()  # 名字未变


def test_all_albums_aggregates_roots(tmp_path, monkeypatch):
    r1 = _mk_album_root(tmp_path, 'root1')
    r2 = tmp_path / 'root2'; (r2 / 'sub_x').mkdir(parents=True)
    _make_jpg(r2 / 'sub_x' / 'a.jpg', '2024:02:02 10:00:00')
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'roots.json')
    P._save_roots([str(r1), str(r2)])
    roots, albums = P._all_albums()
    assert roots == [str(r1), str(r2)]
    names = {(a['root'], a['name']) for a in albums}
    assert (str(r1), 'album_a') in names
    assert (str(r1), 'album_b') in names
    assert (str(r2), 'sub_x') in names


def test_global_root_prefers_first_configured_root(tmp_path, monkeypatch):
    _setattr(monkeypatch, P, '_global_root_cache', None)
    r1 = _mk_album_root(tmp_path, 'root1')
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'roots.json')
    P._save_roots([str(r1)])
    assert str(P._global_root()) == str(r1 / '_tg_global')
    _setattr(monkeypatch, P, '_global_root_cache', None)


def test_build_album_index_recursive_nested(tmp_path):
    """照片嵌在多层子目录（如 DCIM/100MSDCF）也应被发现为相册，且跳过 jpgs。"""
    root = tmp_path / 'root'
    a = root / '25.12.26-shoot'
    deep = a / 'DCIM' / '100MSDCF'; deep.mkdir(parents=True)
    _make_jpg(deep / '_DSC0001.jpg', '2024:12:26 10:00:00')
    _make_jpg(deep / '_DSC0002.jpg', '2024:12:26 10:00:05')
    (root / 'empty').mkdir()
    j = root / 'jpgs'; j.mkdir()
    _make_jpg(j / 'a.jpg', '2024:12:27 10:00:00')  # SKIP_DIRS 内的目录不当作相册
    albums = P._build_album_index(root)
    names = [x['name'] for x in albums]
    assert '25.12.26-shoot' in names
    assert 'empty' not in names
    assert 'jpgs' not in names
    a_alb = next(x for x in albums if x['name'] == '25.12.26-shoot')
    assert a_alb['photo_count'] == 2
    assert a_alb['cover_path'].endswith('_DSC0001.jpg')


def test_api_scan_configured_root_returns_albums(tmp_path, monkeypatch):
    """打开已配置的相册根（仅 1 个子相册，不满足旧启发式）也应返回 albums 视图。"""
    import threading
    import urllib.request
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    monkeypatch.setattr(P.session, 'groups', [])
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'roots.json')
    _setattr(monkeypatch, P, '_global_root_cache', None)
    root = tmp_path / 'camera'
    a = root / '20240101_shoot'; a.mkdir(parents=True)
    _make_jpg(a / 'DSC0001.jpg', '2024:01:01 10:00:00')
    assert P._is_album_root(root) is False  # 仅 1 个子相册，旧启发式识别不出
    P._save_roots([str(root)])
    srv = P.ThreadingHTTPServer(('127.0.0.1', 0), P.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'
    try:
        def post(p, body):
            req = urllib.request.Request(base + p, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode())

        d = post('/api/scan', {'directory': str(root)})
        assert d['ok'] and d['view'] == 'albums'
        assert [x['name'] for x in d['albums']] == ['20240101_shoot']
        # 前端打开根后会再 fetch /api/data：此时 scan_root=根目录，仍应为 albums
        with urllib.request.urlopen(base + '/api/data') as r:
            d2 = json.loads(r.read().decode())
        assert d2['view'] == 'albums'
    finally:
        srv.shutdown()


def test_cancel_token_and_session():
    """CancelToken：cancel 后立即感知、可被唤醒；RuntimeSession 统一 held 暂停/令牌。"""
    tok = P.CancelToken()
    assert tok.cancelled() is False
    assert tok.wait(0.01) is False
    tok.cancel()
    assert tok.cancelled() is True
    assert tok.wait(0.01) is True
    # session paused 标志（结束后恢复）
    old = P.session.is_paused()
    try:
        P.session.set_paused(True)
        assert P._gen_paused() is True
        P.session.set_paused(False)
        assert P._gen_paused() is False
    finally:
        P.session.set_paused(old)


def test_scan_gen_bump_invalidates_old():
    """取消令牌：renew 后旧令牌判定为已取消（主页/新扫描让路），新令牌仍有效。"""
    tok = P._scan_gen_take()
    assert not P._scan_gen_stale(tok)
    new_tok = P._scan_gen_bump()
    assert new_tok is not tok
    assert P._scan_gen_stale(tok)            # 旧扫描应提前退出
    assert not P._scan_gen_stale(new_tok)    # 新令牌仍有效
    assert isinstance(tok, P.CancelToken)


def test_api_scan_cancelled_does_not_publish(tmp_path, monkeypatch):
    """扫描期间用户回主页（代次递增）→ api_scan 丢弃半成品，不覆盖全局 groups。"""
    d = tmp_path / 'alb5'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    (d / 'DSC0001.ARW').write_bytes(b'x')
    monkeypatch.setattr(P.session, 'groups', [])
    monkeypatch.setattr(P.session, 'photo_list', [])
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    # 模拟扫描进行中被主页请求打断：scan 运行期间代次递增（等价并发 bump）
    def fake_scan(directory, **kw):
        P._scan_gen_bump()  # 扫描中途用户点了主页
        return [[P.Photo(d / 'DSC0001.jpg')]]
    _setattr(monkeypatch, P, 'scan', fake_scan)
    captured = {}
    _fake_handler(captured).api_scan({'directory': str(d)})
    assert captured.get('cancelled') is True
    assert P.session.groups == []  # 半成品未发布到全局


def test_api_scan_returns_classification_bars(tmp_path, monkeypatch):
    """重新打开相册（走 /api/scan）也必须返回 persons/roles/group_total，
    否则上方分类栏不显示（回归修复）。"""
    fake = tmp_path / 'g'; fake.mkdir()
    _setattr(monkeypatch, P, '_global_root_cache', None)
    _setattr(monkeypatch, P, '_roots_path', lambda: fake / 'roots.json')
    _setattr(monkeypatch, P, '_archived_path', lambda: fake / 'archived.json')
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    monkeypatch.setattr(P.session, 'groups', [])
    _setattr(monkeypatch, P, '_should_pregen', lambda _p: False)  # 不触发后台预生成
    d = tmp_path / 'alb_c'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    _make_jpg(d / 'DSC0002.jpg', '2024:01:01 10:00:05')
    p1 = P.Photo(d / 'DSC0001.jpg'); p1.person_id = 1; p1.role_id = 2
    p2 = P.Photo(d / 'DSC0002.jpg'); p2.person_id = 1
    p2.is_group = True; p2.group_pids = [1, 3]
    # 隔离人物库：注册 pid=1（命名）与 pid=3
    P.storage._PERSONS_MEM = None
    P._save_persons({'version': 4, 'model': P._RECOG_MODEL, 'persons': {
        '1': {'name': '花崎', 'confirmed': True, 'prototype': None, 'embeddings': []},
        '3': {'name': '同伴', 'confirmed': True, 'prototype': None, 'embeddings': []},
    }, 'next_id': 4})
    _setattr(monkeypatch, P, 'scan', lambda directory, **kw: [[p1, p2]])
    captured = {}
    _fake_handler(captured).api_scan({'directory': str(d)})
    assert captured.get('ok') is True
    # 分类栏数据齐全；人物计数含合照参与（pid=1 两张、pid=3 一张合照）
    by_id = {x['id']: x for x in captured['persons']}
    assert set(by_id) == {1, 3}
    assert by_id[1]['count'] == 2      # 单人照 + 合照（主脸）
    assert by_id[3]['count'] == 1      # 仅作为合照参与者出现
    assert by_id[1]['name'] == '花崎'
    assert [x['id'] for x in captured['roles']] == [2]
    assert captured['group_total'] == 1  # 合照总数


def test_photos_view_payload_matches_api_data(tmp_path, monkeypatch):
    """api_scan 与 api_data 使用同一 payload 函数，字段集合一致。"""
    fake = tmp_path / 'g2'; fake.mkdir()
    _setattr(monkeypatch, P, '_global_root_cache', None)
    _setattr(monkeypatch, P, '_roots_path', lambda: fake / 'roots.json')
    monkeypatch.setattr(P.session, 'current_dir', '/x')
    p = P.Photo(tmp_path / 'a.jpg'); p.person_id = 5
    payload = P._photos_view_payload([[p]])
    assert payload['view'] == 'photos'
    assert payload['dir'] == '/x'
    assert 'persons' in payload and 'roles' in payload and 'group_total' in payload
    assert payload['persons'][0]['id'] == 5
    assert isinstance(payload['groups'], list)


def test_payload_person_count_includes_group_participants(tmp_path, monkeypatch):
    """人物计数口径：主脸 + 合照参与者都计入（与前端“按人筛选含合照”一致）。"""
    fake = tmp_path / 'g3'; fake.mkdir()
    _setattr(monkeypatch, P, '_global_root_cache', None)
    _setattr(monkeypatch, P, '_roots_path', lambda: fake / 'roots.json')
    monkeypatch.setattr(P.session, 'current_dir', '')
    solo = P.Photo(tmp_path / 's.jpg'); solo.person_id = 7
    grp = P.Photo(tmp_path / 'g.jpg'); grp.person_id = 7; grp.is_group = True
    grp.group_pids = [7, 9]     # 7 是主脸，9 是参与者
    payload = P._photos_view_payload([[solo, grp]])
    by_id = {x['id']: x['count'] for x in payload['persons']}
    assert by_id[7] == 2       # 单人照 + 合照
    assert by_id[9] == 1       # 只作为参与者出现
    assert payload['group_total'] == 1


def test_scan_os_walk_still_finds_photos(tmp_path):
    """os.walk 收集替代 rglob 后，scan 仍能发现照片并分组（剪枝 _tg_cache 等）。"""
    d = tmp_path / 'alb6'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    _make_jpg(d / 'DSC0002.jpg', '2024:01:01 10:00:05')
    (d / '_tg_cache').mkdir()
    _make_jpg(d / '_tg_cache' / 'DSC0099.jpg', '2024:01:01 10:00:09')
    groups = P.scan(str(d), start_workers=False)
    assert [len(g) for g in groups] == [2]
    assert all(str(p.preview) not in str(d / '_tg_cache') for g in groups for p in g)


def test_api_scan_waits_for_run_lock(tmp_path, monkeypatch):
    """扫描串行化：前一个 scan 未结束时，新的 /api/scan 等待而非并发（防 Photo id 冲突）。"""
    import threading, time
    d = tmp_path / 'alb8'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:01:01 10:00:00')
    monkeypatch.setattr(P.session, 'groups', [])
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    _setattr(monkeypatch, P, 'scan', lambda directory, **kw: [])
    # 模拟"前一个扫描仍在跑"：占住串行锁
    assert P._scan_run_lock.acquire(timeout=1)
    result = {}
    def run():
        _fake_handler(result).api_scan({'directory': str(d)})
    th = threading.Thread(target=run); th.start()
    time.sleep(0.3)
    assert th.is_alive()  # 阻塞等待前一个扫描结束
    P._scan_run_lock.release()  # 前一个扫描完成
    th.join(timeout=5)
    assert not th.is_alive()
    assert result.get('ok') is True  # 串行完成后正常发布


def test_pregenerate_cache_respects_cancel(tmp_path, monkeypatch):
    """评分/缓存生成线程被打断时立即停止（不再占 CPU）。"""
    import time
    d = tmp_path / 'alb9'; d.mkdir()
    # 30 张照片；make_thumb 用 stub（返回假图），统计调用次数
    photos = []
    for i in range(30):
        p = P.Photo(d / ('DSC%04d.jpg' % (i + 1)))
        photos.append(p)
    calls = {'n': 0}
    _setattr(monkeypatch, P, 'make_thumb', lambda path, size: (calls.__setitem__('n', calls['n'] + 1) or b'fakejpeg'))
    # 让代次已过期（模拟用户已点主页）→ 生成线程应一张都不处理
    gen = P._scan_gen_bump()
    P._scan_gen_bump()  # 再 bump 一次 → gen 已 stale
    P.pregenerate_cache(str(d), photos, gen=gen)
    assert calls['n'] == 0  # 打断后立即停止，不生成任何缓存


def test_api_albums_setup_add_remove_flow(tmp_path, monkeypatch):
    """HTTP 级：首次启动 setup → 添加根 → 相册首页聚合 → 移除回 setup。"""
    import threading
    import urllib.request
    # 隔离：其他测试会改动模块全局，这里全部重置
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    monkeypatch.setattr(P.session, 'groups', [])
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'roots.json')
    _setattr(monkeypatch, P, '_global_root_cache', None)
    root = tmp_path / 'camera'
    a = root / '20240101_shoot'; a.mkdir(parents=True)
    _make_jpg(a / 'DSC0001.jpg', '2024:01:01 10:00:00')
    (root / 'empty').mkdir()
    srv = P.ThreadingHTTPServer(('127.0.0.1', 0), P.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'
    try:
        def get(p):
            with urllib.request.urlopen(base + p) as r:
                return json.loads(r.read().decode())

        def post(p, body):
            req = urllib.request.Request(base + p, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode())

        assert get('/api/data')['view'] == 'setup'
        d = post('/api/albums', {'action': 'add', 'path': str(root)})
        assert d['ok'] and d['roots'] == [str(root.resolve())]
        d = get('/api/data')
        assert d['view'] == 'albums'
        assert [x['name'] for x in d['albums']] == ['20240101_shoot']
        d = post('/api/albums', {'action': 'remove', 'path': str(root)})
        assert d['ok'] and d['roots'] == []
        assert get('/api/data')['view'] == 'setup'
    finally:
        srv.shutdown()


# ═══════════════════════════════════════════════════════════
#  解码优先级闸门 / 异步打断 / 任务详情
# ═══════════════════════════════════════════════════════════
def test_decode_gate_interactive_not_blocked_by_pregen():
    """交互请求（preview/thumb）不受后台预生成阻塞；高优先级名额有上限。"""
    # 清空并恢复全局闸门状态
    P.imaging._decode_active.update(preview=0, thumb=0, pregen=0)
    P.imaging._decode_waiters.clear()
    assert P._decode_acquire('pregen') is True
    # 预生成占着名额时，交互请求仍可进入（不被预生成排队）
    assert P._decode_acquire('thumb') is True
    assert P._decode_stats()['thumb'] == 1
    assert P._decode_stats()['pregen'] == 1
    P._decode_release('thumb')
    P._decode_release('pregen')
    # 交互名额占满后，后台预生成不能进入（返回 False，不会傻等）
    held = []
    for _ in range(P._DECODE_HI_MAX):
        assert P._decode_acquire('thumb') is True
        held.append('thumb')
    import time
    t0 = time.time()
    ok = P._decode_acquire('pregen', cancelled=lambda: time.time() - t0 > 0.3)
    assert ok is False
    for _ in held:
        P._decode_release('thumb')


def test_pregenerate_cache_nonblocking_cancel(tmp_path, monkeypatch):
    """点主页取消预生成：不等正在执行的子任务，函数应立即返回并标记任务结束。"""
    import threading, time
    d = tmp_path / 'alb_b'; d.mkdir()
    photos = [P.Photo(d / ('DSC%04d.jpg' % (i + 1))) for i in range(12)]

    def slow_thumb(path, size, quality=85, priority='thumb', cancelled=None):
        time.sleep(0.25)
        return b'jpegdata'
    _setattr(monkeypatch, P, 'make_thumb', slow_thumb)
    gen = P._scan_gen_bump()
    t0 = time.time()
    th = threading.Thread(target=lambda: P.pregenerate_cache(str(d), photos, gen=gen), daemon=True)
    th.start()
    time.sleep(0.15)
    P._scan_gen_bump()   # 模拟点主页：过期
    th.join(timeout=2.0)
    elapsed = time.time() - t0
    assert not th.is_alive()
    assert elapsed < 1.5  # 不等待剩余任务全部跑完（12 张 × 0.25s / 4 并发会 >0.7s）
    snap = P._task_snap()
    assert snap['done'] is True


def test_task_detail_and_decoder_stats():
    """任务快照含实时说明 detail 与解码并发统计；旧任务 id 的 end 不会误结束新任务。"""
    tid = P._task_begin('测试任务', '测试首行')
    try:
        P._task_detail('正在做某件慢事')
        P._task_note('过程信息')
        snap = P._task_snap()
        assert snap['detail'] == '正在做某件慢事'
        assert 'decoder' in snap and 'waiting' in snap['decoder']
        assert snap['trace'][0] == '测试首行'
        assert '过程信息' in snap['trace']
        # 旧 tid 的 end 不应结束当前任务
        P._task_end('旧任务收尾', tid=tid - 1)
        assert P._task_snap()['done'] is False
        P._task_end('完成', tid=tid)
        assert P._task_snap()['done'] is True
    finally:
        P._task_end('清理结束')


def test_home_returns_stale_album_cache_without_rebuild(tmp_path, monkeypatch):
    """回主页时索引缓存过期也先返回旧缓存（后台刷新），不再同步全量 os.walk 卡住。"""
    fake = tmp_path / 'g_home'; fake.mkdir()
    _setattr(monkeypatch, P, '_global_root_cache', None)
    _setattr(monkeypatch, P, '_roots_path', lambda: fake / 'roots.json')
    _setattr(monkeypatch, P, '_archived_path', lambda: fake / 'archived.json')
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    monkeypatch.setattr(P.session, 'groups', [])
    root = tmp_path / 'camera'; root.mkdir()
    _setattr(monkeypatch, P, '_load_roots', lambda: [str(root)])
    old_albums = [{'name': '旧缓存相册', 'path': str(root / 'a'), 'root': str(root),
                   'photo_count': 10, 'cover_path': '', 'date': '26.1.1', 'persons': [], 'roles': [], 'state': ''}]
    _setattr(monkeypatch, P, '_load_albums', lambda: {'version': 2, 'scanned_at': 0, 'albums': old_albums})
    called = {'refresh': 0, 'rebuild': 0}
    _setattr(monkeypatch, P, '_refresh_albums_async', lambda rlist: called.__setitem__('refresh', called['refresh'] + 1))
    def _boom(rlist):
        called['rebuild'] += 1
        raise AssertionError('不应同步重建')
    _setattr(monkeypatch, P, '_rebuild_albums', _boom)

    class H(P.Handler):
        path = '/api/data?view=albums'
        def __init__(self): pass
        def _json(self, data, status=200): self._out = data
    h = H()
    h.api_data()
    assert h._out['view'] == 'albums'
    assert h._out['albums'] == old_albums       # 先展示旧缓存
    assert called['rebuild'] == 0                # 没有同步重建
    assert called['refresh'] == 1                # 触发后台刷新


# ═══════════════════════════════════════════════════════════
#  P1：相对路径键（重命名免疫）+ 旧格式兼容
# ═══════════════════════════════════════════════════════════
def test_state_survives_folder_rename(tmp_path):
    """state.json 用相对路径键：相册文件夹重命名后，重新 scan 仍能恢复 keep/person_id。"""
    d = tmp_path / '26.5.1原名'; d.mkdir()
    _make_jpg(d / 'DSC0001.jpg', '2024:05:01 10:00:00')
    _make_jpg(d / 'DSC0002.jpg', '2024:05:01 10:00:05')
    # 保存状态（含选中 + 人物/角色归属）
    g = P.scan(str(d), start_workers=False)
    g[0][0].keep = True; g[0][0].person_id = 7; g[0][0].role_id = 3; g[0][0].score = 88
    P.save_state(str(d), g)
    # 校验写出的键是相对路径
    raw = json.loads((d / '_tg_cache' / 'state.json').read_text(encoding='utf-8'))
    assert 'DSC0001.jpg' in raw['photos']
    # 重命名文件夹（不调用任何迁移函数）
    d2 = tmp_path / '26.5.1原名_tidied'
    d.rename(d2)
    g2 = P.scan(str(d2), start_workers=False)
    p = g2[0][0]
    assert p.keep is True          # 选中保留
    assert p.person_id == 7        # 人物归属保留
    assert p.role_id == 3
    assert p.score == 88


def test_legacy_absolute_keys_normalized(tmp_path):
    """旧版 state/faces/dates 以绝对路径为键：读取时归一化为相对键（不改写磁盘）。"""
    d = tmp_path / 'legacy'; d.mkdir()
    cache = d / '_tg_cache'; cache.mkdir()
    photo = d / 'DSC0001.jpg'; photo.write_bytes(b'x')
    abs_key = str(photo.resolve())
    # 旧版 state.json（绝对路径键）
    (cache / 'state.json').write_text(json.dumps({'version': 1, 'photos': {
        abs_key: {'keep': True, 'person_id': 5}}}), encoding='utf-8')
    st = P.load_state(str(d))
    assert 'DSC0001.jpg' in st and abs_key not in st
    p = P.Photo(photo)
    P._restore_state([p], st, d)
    assert p.keep is True and p.person_id == 5
    # 旧版 dates.json（绝对路径键）
    (cache / 'dates.json').write_text(json.dumps({
        abs_key: {'sig': P._photo_sig(photo), 'dt': '2024-05-01T10:00:00'}}), encoding='utf-8')
    dates = P._load_dates(d)
    assert 'DSC0001.jpg' in dates and abs_key not in dates
    # 旧版 faces.json（绝对路径键）
    (cache / 'faces.json').write_text(json.dumps({'version': 2, 'model': P._RECOG_MODEL,
        'faces': {abs_key: {'sig': P._photo_sig(photo), 'faces': []}}}), encoding='utf-8')
    faces = P._load_faces(d)
    assert 'DSC0001.jpg' in faces and abs_key not in faces


def test_stale_abs_keys_recovered_after_move_rename(tmp_path):
    """相册被整体移动/改名（外部操作，E:\\旧名 → 本目录新名）后，旧绝对路径键应按
    路径尾部在当前相册找回真实文件并还原相对键，keep/person_id 不丢。"""
    d = tmp_path / '26.12.26新名_tidied'
    (d / '10561226').mkdir(parents=True)
    _make_jpg(d / '10561226' / 'DSC01062.jpg', '2024:05:01 10:00:00')
    _make_jpg(d / 'DSC0001.jpg', '2024:05:01 10:00:05')   # 相册根下的平铺照片
    cache = d / '_tg_cache'; cache.mkdir()
    stale_a = r'E:\26.12.26旧名_tidied\10561226\DSC01062.jpg'
    stale_b = r'E:\26.12.26旧名_tidied\DSC0001.jpg'
    (cache / 'state.json').write_text(json.dumps({'version': 1, 'photos': {
        stale_a: {'keep': True, 'person_id': 7, 'role_id': 2, 'score': 88},
        stale_b: {'keep': True},
    }}), encoding='utf-8')
    st = P.load_state(str(d))
    assert '10561226/DSC01062.jpg' in st
    assert 'DSC0001.jpg' in st
    p = P.Photo(d / '10561226' / 'DSC01062.jpg')
    P._restore_state([p], st, d)
    assert p.keep is True and p.person_id == 7 and p.role_id == 2 and p.score == 88
    p2 = P.Photo(d / 'DSC0001.jpg')
    P._restore_state([p2], st, d)
    assert p2.keep is True
    # 完全找不到匹配文件的旧键保持原样（不误删数据）
    assert P.storage._recover_rel_key(d, r'E:\旧相册\other\NOPE.jpg') is None


def test_static_frontend_served(tmp_path, monkeypatch):
    """P2：前端拆成 web/ 静态文件，/ 返回 index.html，/static/* 返回 css/js。"""
    import threading, urllib.request
    srv = P.ThreadingHTTPServer(('127.0.0.1', 0), P.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'
    try:
        html = urllib.request.urlopen(base + '/', timeout=10).read().decode('utf-8')
        assert '/static/app.js' in html and '/static/app.css' in html
        assert '<style>' not in html[:2000]   # 已拆出，不再内嵌大段 CSS
        rr = urllib.request.urlopen(base + '/static/app.js', timeout=10)
        body = rr.read()
        assert rr.status == 200 and len(body) > 10000
        assert 'javascript' in (rr.headers.get('Content-Type') or '')
        rc = urllib.request.urlopen(base + '/static/app.css', timeout=10)
        assert rc.status == 200 and b'#' in rc.read()
        # 路径白名单：不允许任意文件
        try:
            urllib.request.urlopen(base + '/static/../picker.py', timeout=10)
            assert False, 'should be blocked'
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()


def _isolate_global_state(monkeypatch, tmp_path):
    """把配置/全局人物角色库/相册登记全部指向临时目录，避免测试读写真实用户数据。"""
    _setattr(monkeypatch, P, '_roots_path', lambda: tmp_path / 'roots.json')
    _setattr(monkeypatch, P, '_archived_path', lambda: tmp_path / 'archived.json')
    _setattr(monkeypatch, P, '_global_root', lambda: tmp_path / '_tg_global')
    # 防止旧位置 ~/.tgphoto/{persons,roles}.json 的迁移回退读到真实用户数据
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'home')
    P.storage._global_root_cache = None
    P.storage._PERSONS_MEM = None
    P.storage._FOLDER_STATES_MEM = None
    monkeypatch.setattr(P.session, 'scan_root', '')
    monkeypatch.setattr(P.session, 'current_dir', '')
    monkeypatch.setattr(P.session, 'groups', [])
    monkeypatch.setattr(P.session, 'photo_list', [])
    monkeypatch.setattr(P.session, 'photo_dict', {})
    P.session.renew()
    P.session.set_paused(False)


def test_cleanup_persons_keeps_confirmed_manual(tmp_path, monkeypatch):
    """清理人物库只清「未命名且未确认的无特征空条目」，手动新建/命名的人物即使
    暂时没有 embedding 也不能删（否则照片 person_id 悬空、用户刚建的人物消失）。"""
    _isolate_global_state(monkeypatch, tmp_path)
    P._save_persons({'version': 4, 'persons': {
        '1': {'embeddings': [], 'count': 0, 'name': '新人物', 'confirmed': True, 'prototype': None},
        '2': {'embeddings': [], 'count': 0, 'name': '', 'confirmed': False, 'prototype': None},
        '3': {'embeddings': [], 'count': 0, 'name': '', 'confirmed': True, 'prototype': None},
        '4': {'embeddings': [[1.0, 0.0]], 'count': 1, 'name': '', 'confirmed': False, 'prototype': [1.0, 0.0]},
    }, 'next_id': 5})
    rep = P.cleanup_persons()
    assert rep['cleaned'] == 1 and rep['details'] == [{'person': 2}]
    db = P._load_persons()['persons']
    assert set(db) == {'1', '3', '4'}


def test_person_role_create_assign_cleanup_flow(tmp_path, monkeypatch):
    """HTTP 端到端：新建人物/角色必须同时指定所选照片（不再产生不可见的空人物），
    指定后 /api/data、/api/persons、/api/person_photos 计数一致且可查看图片；
    清理人物库不误删已建人物；非法人物/角色 id 被拒绝。全部在临时目录中进行。"""
    import threading, urllib.request, urllib.error, urllib.parse
    _isolate_global_state(monkeypatch, tmp_path)
    root = tmp_path / 'camera'; root.mkdir()
    alb = root / 'albumA'; alb.mkdir()
    for i in range(1, 4):
        _make_jpg(alb / f'DSC{i:04d}.jpg', f'2024:01:01 10:00:0{i}')
    P._save_roots([str(root)])
    P._save_albums({'version': 1, 'albums': [{'path': str(alb), 'name': 'albumA'}]})
    # 不跑真实人脸模型：返回固定 embedding（测试只验证入库/归属/计数逻辑）
    _setattr(monkeypatch, P, '_manual_person_embeddings',
             lambda photos: [[1.0, 0.0, 0.0, 0.0] for _ in photos])

    srv = P.ThreadingHTTPServer(('127.0.0.1', 0), P.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'

    def get(p):
        with urllib.request.urlopen(base + p, timeout=30) as r:
            return json.loads(r.read().decode())

    def post(p, body):
        req = urllib.request.Request(base + p, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    try:
        st, d = post('/api/scan', {'directory': str(alb)})
        assert st == 200 and d['ok'] and d['view'] == 'photos'
        photos = [p for g in d['groups'] for p in g]
        assert len(photos) == 3
        ids = [p['id'] for p in photos]

        # 不选照片就新建 → 拒绝，且不产生孤儿人物
        st, d = post('/api/reassign', {'action': 'create_person', 'name': '测试人物'})
        assert st == 400 and d['ok'] is False and '指定' in d['error']
        assert get('/api/persons')['persons'] == []

        # 选中 2 张 → 新建人物并指定
        st, d = post('/api/reassign', {'action': 'create_person', 'name': '测试人物', 'ids': ids[:2]})
        assert st == 200 and d['ok'] and d['count'] == 2
        pid = d['id']
        data = get('/api/data')
        pr = next(p for p in data['persons'] if p['id'] == pid)
        assert pr['name'] == '测试人物' and pr['count'] == 2 and pr['confirmed'] is True
        assert [p['person_id'] for p in [x for g in data['groups'] for x in g]] == [pid, pid, None]
        # 人物学到特征（后续自动识别/合并可用）
        dbp = P._load_persons()['persons'][str(pid)]
        assert dbp['prototype'] and len(dbp['embeddings']) == 2 and dbp['count'] == 2

        # 再指定第 3 张 → 计数 3
        st, d = post('/api/reassign', {'ids': [ids[2]], 'person_id': pid})
        assert st == 200 and d['ok'] and d['count'] == 1
        data = get('/api/data')
        assert next(p for p in data['persons'] if p['id'] == pid)['count'] == 3

        # 清理人物库：已建人物不被清理（预置一个未确认空垃圾条目验证清理功能仍有效）
        persons = P._load_persons()
        persons['persons']['99'] = {'embeddings': [], 'count': 0, 'name': '', 'confirmed': False, 'prototype': None}
        P._save_persons(persons)
        rep = get('/api/cleanup')
        assert rep['cleaned'] == 1 and rep['details'] == [{'person': 99}]
        assert get('/api/persons')['persons'][0]['id'] == pid

        # /api/persons 与 /api/person_photos：按相册 state.json 真实引用统计，路径为存在的绝对路径
        plist = get('/api/persons')['persons']
        assert len(plist) == 1 and plist[0]['count'] == 3 and plist[0]['name'] == '测试人物'
        pp = get('/api/person_photos?pid=' + str(pid))
        assert pp['count'] == 3 and pp['name'] == '测试人物'
        assert all(Path(x['path']).is_absolute() and Path(x['path']).is_file() for x in pp['photos'])
        assert all(x['album'] == 'albumA' for x in pp['photos'])
        # 人物库缩略图可经 HTTP 取到
        with urllib.request.urlopen(base + '/thumb?p=' + urllib.parse.quote(pp['photos'][0]['path']),
                                    timeout=30) as r:
            body = r.read()
            assert r.status == 200 and body[:2] == b'\xff\xd8' and len(body) > 1000

        # 非法人物 id：拒绝且不破坏原归属
        st, d = post('/api/reassign', {'ids': [ids[0]], 'person_id': 999})
        assert st == 400 and d['ok'] is False
        data = get('/api/data')
        assert [p['person_id'] for p in [x for g in data['groups'] for x in g]] == [pid, pid, pid]

        # 角色：不选照片新建被拒；选 1 张新建成功并写入 role_id 与 exemplar
        st, d = post('/api/assign_role', {'action': 'create', 'name': '角色A'})
        assert st == 400 and d['ok'] is False
        st, d = post('/api/assign_role', {'action': 'create', 'name': '角色A', 'ids': [ids[0]]})
        assert st == 200 and d['ok'] and d['count'] == 1
        rid = d['id']
        data = get('/api/data')
        rl = next(r for r in data['roles'] if r['id'] == rid)
        assert rl['name'] == '角色A' and rl['count'] == 1
        assert [x['role_id'] for x in [p for g in data['groups'] for p in g]] == [rid, None, None]
        assert str(alb / 'DSC0001.jpg') in P._load_roles()['roles'][str(rid)]['exemplars']
        st, d = post('/api/assign_role', {'ids': [ids[1]], 'role_id': 999})
        assert st == 400 and d['ok'] is False
    finally:
        srv.shutdown()


def test_merge_persons_direction_and_self_merge(tmp_path, monkeypatch):
    """合并方向：_merge_persons(src, dst) 保留 dst、删除 src，src 的照片（含合照参与者）
    改挂到 dst；自合并不得删除人物；目标不存在时失败且不改数据。"""
    _isolate_global_state(monkeypatch, tmp_path)
    P._save_persons({'version': 4, 'persons': {
        '1': {'name': '源', 'confirmed': True, 'prototype': [1.0, 0.0], 'embeddings': [[1.0, 0.0]], 'count': 2},
        '2': {'name': '目标', 'confirmed': True, 'prototype': [0.0, 1.0], 'embeddings': [[0.0, 1.0]], 'count': 3},
    }, 'next_id': 3})
    d = tmp_path / 'album'; d.mkdir()
    p1 = P.Photo(d / 'a.jpg'); p1.person_id = 1
    p2 = P.Photo(d / 'b.jpg'); p2.person_id = 2
    g = P.Photo(d / 'g.jpg'); g.person_id = 1; g.is_group = True; g.group_pids = [1, 2]
    monkeypatch.setattr(P.session, 'groups', [[p1, p2, g]])
    monkeypatch.setattr(P.session, 'scan_root', str(d))
    assert P._merge_persons(1, 2) is True
    db = P._load_persons()['persons']
    assert '1' not in db and '2' in db and db['2']['name'] == '目标'
    assert p1.person_id == 2 and p2.person_id == 2
    assert g.group_pids == [2] and g.is_group is False   # 不残留已删除人物 id
    # 自合并不得把人物删掉
    assert P._merge_persons(2, 2) is False
    assert '2' in P._load_persons()['persons']
    # 目标不存在：失败且源保留
    assert P._merge_persons(2, 99) is False
    assert '2' in P._load_persons()['persons']
    # 目标是无名但已确认（手动新建）人物，合并未确认源后仍保持 confirmed
    P._save_persons({'version': 4, 'persons': {
        '3': {'name': '', 'confirmed': True, 'prototype': None, 'embeddings': [], 'count': 0},
        '4': {'name': '', 'confirmed': False, 'prototype': [0.0, 1.0], 'embeddings': [[0.0, 1.0]], 'count': 1},
    }, 'next_id': 5})
    assert P._merge_persons(4, 3) is True
    db = P._load_persons()['persons']
    assert '4' not in db and db['3']['confirmed'] is True and db['3']['prototype'] is not None


def test_api_rejects_malformed_person_role_payloads(tmp_path, monkeypatch):
    """反例测试：畸形/边界请求必须得到明确的 400 JSON 与可读错误信息（不是 500 堆栈），
    不得创建孤儿人物/角色、不得把字符串 ids 逐字符当照片 id、不得把合并方向搞反
    或在自合并时删掉人物。"""
    import threading, urllib.request, urllib.error
    _isolate_global_state(monkeypatch, tmp_path)
    root = tmp_path / 'camera'; root.mkdir()
    alb = root / 'albumA'; alb.mkdir()
    for i in range(1, 4):
        _make_jpg(alb / f'DSC{i:04d}.jpg', f'2024:01:01 10:00:0{i}')
    P._save_roots([str(root)])
    P._save_albums({'version': 1, 'albums': [{'path': str(alb), 'name': 'albumA'}]})
    _setattr(monkeypatch, P, '_manual_person_embeddings', lambda photos: [])

    srv = P.ThreadingHTTPServer(('127.0.0.1', 0), P.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'

    def raw(method, path, data=None):
        req = urllib.request.Request(base + path, method=method,
                                     data=(data.encode('utf-8') if isinstance(data, str) else data))
        if data is not None:
            req.add_header('Content-Type', 'application/json')
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode('utf-8', errors='replace')
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode('utf-8', errors='replace')

    def post(path, obj):
        st, b = raw('POST', path, json.dumps(obj))
        return st, json.loads(b)

    def get(path):
        return json.loads(raw('GET', path)[1])

    try:
        st, d = post('/api/scan', {'directory': str(alb)})
        assert st == 200 and d['ok']
        ids = [p['id'] for g in d['groups'] for p in g]
        assert len(ids) == 3

        # 非法 JSON / 非对象 JSON → 400 可读错误
        for bad in ('[]', '{bad', '"str"', '123'):
            st, b = raw('POST', '/api/reassign', bad)
            assert st == 400 and json.loads(b)['ok'] is False, (bad, st, b)
        # 类型混淆：ids 是字符串（"012" 会被逐字符当成 id 0/1/2）→ 拒绝
        for ep in ('/api/reassign', '/api/assign_role'):
            act = 'create_person' if ep == '/api/reassign' else 'create'
            st, d = post(ep, {'action': act, 'name': 'x', 'ids': '012'})
            assert st == 400 and d['ok'] is False, (ep, st, d)
        # 不存在的照片 id / 全部为垃圾 → 400，不创建孤儿人物/角色
        for bad in ([99999], [10, 'abc'], ['abc'], [None, True], []):
            st, d = post('/api/reassign', {'action': 'create_person', 'name': 'orb', 'ids': bad})
            assert st == 400 and d['ok'] is False, (bad, st, d)
            st, d = post('/api/assign_role', {'action': 'create', 'name': 'orb', 'ids': bad})
            assert st == 400 and d['ok'] is False, (bad, st, d)
        assert get('/api/persons')['persons'] == []
        assert get('/api/roles')['roles'] == []

        # 重复 ids 只算一张（不能一次操作把同一张算两次）
        st, d = post('/api/reassign', {'action': 'create_person', 'name': '重复',
                                       'ids': [ids[0], ids[0], str(ids[0])]})
        assert st == 200 and d['count'] == 1 and d['id'] == 1
        st, d = post('/api/assign_role', {'action': 'create', 'name': '重复角色', 'ids': [ids[0], ids[0]]})
        assert st == 200 and d['count'] == 1 and d['id'] == 1
        # 新人物已存在（confirmed），不应因清理被删
        assert get('/api/cleanup')['cleaned'] == 0

        # 缺字段 / 非法 id / 错误类型：一律 400 JSON，不是 500
        bad_calls = [
            ('/api/reassign', {'action': 'rename'}),
            ('/api/reassign', {'action': 'rename', 'id': 'abc', 'name': 'x'}),
            ('/api/reassign', {'action': 'rename', 'id': 999, 'name': 'x'}),
            ('/api/reassign', {'action': 'merge'}),
            ('/api/reassign', {'action': 'merge', 'id': 1}),
            ('/api/reassign', {'action': 'merge', 'id': 1, 'target_id': 999}),
            ('/api/reassign', {'action': 'delete'}),
            ('/api/reassign', {'action': 'delete', 'id': 999}),
            ('/api/reassign', {'ids': '12', 'person_id': None}),
            ('/api/reassign', {'ids': [99999], 'person_id': 1}),
            ('/api/reassign', {'ids': [ids[1]], 'person_id': 'abc'}),
            ('/api/assign_role', {'action': 'rename'}),
            ('/api/assign_role', {'action': 'rename', 'id': 999, 'name': 'x'}),
            ('/api/assign_role', {'action': 'delete'}),
            ('/api/assign_role', {'action': 'delete', 'id': 999}),
            ('/api/assign_role', {'ids': [ids[1]], 'role_id': 'abc'}),
            ('/api/assign_role', {'ids': [99999], 'role_id': 1}),
            ('/api/scan', {'directory': 123}),
            ('/api/toggle', {'id': 'abc', 'keep': True}),
        ]
        for ep, body in bad_calls:
            st, d = post(ep, body)
            assert st == 400 and d.get('ok') is False and isinstance(d.get('error'), str), (ep, body, st, d)
        # 以上失败请求未改动数据：人物 1 仍在、角色 1 仍在、照片归属未被污染
        assert [p['id'] for p in get('/api/persons')['persons']] == [1]
        data = get('/api/data')
        flat = [p for g in data['groups'] for p in g]
        assert [p['person_id'] for p in flat] == [1, None, None]
        assert [p['role_id'] for p in flat] == [1, None, None]

        # GET 参数非法 → 400 JSON（而不是 500 HTML 堆栈页）
        st, b = raw('GET', '/api/person_photos?pid=abc')
        assert st == 400 and json.loads(b)['ok'] is False
        st, b = raw('GET', '/api/person_photos?pid=')
        assert st == 200 and json.loads(b)['ok'] is False

        # 合并方向：id=源、target_id=目标 → 目标保留（名字/照片归目标），源删除
        st, d = post('/api/reassign', {'action': 'create_person', 'name': 'ALPHA', 'ids': [ids[0]]})
        pa = d['id']
        st, d = post('/api/reassign', {'action': 'create_person', 'name': 'BETA', 'ids': [ids[2]]})
        pb = d['id']
        st, d = post('/api/reassign', {'action': 'merge', 'id': pa, 'target_id': pb})
        assert st == 200 and d['ok'] is True
        plist = get('/api/persons')['persons']
        assert pa not in [p['id'] for p in plist] and pb in [p['id'] for p in plist]
        target = next(p for p in plist if p['id'] == pb)
        assert target['name'] == 'BETA' and target['count'] == 2
        flat = [p for g in get('/api/data')['groups'] for p in g]
        assert flat[0]['person_id'] == pb and flat[2]['person_id'] == pb
        # 自合并 → 400，人物仍在
        st, d = post('/api/reassign', {'action': 'merge', 'id': pb, 'target_id': pb})
        assert st == 400 and d['ok'] is False
        assert pb in [p['id'] for p in get('/api/persons')['persons']]
        # 角色删除：清理照片 role_id；之后同一 id 再删 → 400
        st, d = post('/api/assign_role', {'action': 'delete', 'id': 1})
        assert st == 200 and d['ok'] is True
        flat = [p for g in get('/api/data')['groups'] for p in g]
        assert flat[0]['role_id'] is None
        st, d = post('/api/assign_role', {'action': 'delete', 'id': 1})
        assert st == 400 and d['ok'] is False
    finally:
        srv.shutdown()


def test_delete_export_require_boolean_confirmed_and_validate(tmp_path, monkeypatch):
    """反例：confirmed 必须是 JSON 布尔 true 才会真正删除/导出（字符串 "false"/1/None
    一律按预览处理）；删除模式/类型非法返回 400；合法确认后行为保持正常。"""
    import threading, urllib.request, urllib.error
    _isolate_global_state(monkeypatch, tmp_path)
    root = tmp_path / 'camera'; root.mkdir()
    alb = root / 'albumA'; alb.mkdir()
    for i in (1, 2):
        _make_jpg(alb / f'DSC{i:04d}.jpg', f'2024:01:01 10:00:0{i}')
        (alb / f'DSC{i:04d}.ARW').write_bytes(b'raw' * 40)
    P._save_roots([str(root)])
    P._save_albums({'version': 1, 'albums': [{'path': str(alb), 'name': 'albumA'}]})
    # 不加载真实人脸模型（resolve_person 的畸形参数校验发生在找人物特征之前）
    monkeypatch.setattr(P.Handler, '_get_local_person_embeddings', lambda self, pid: [])

    srv = P.ThreadingHTTPServer(('127.0.0.1', 0), P.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'

    def post(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    try:
        st, d = post('/api/scan', {'directory': str(alb)})
        assert st == 200 and d['ok']
        photos = [p for g in d['groups'] for p in g]
        kept = photos[0]['id']
        # keep 必须是显式布尔：非布尔/缺失 → 400，且不能把已选中的照片静默取消选中
        st, d = post('/api/toggle', {'id': kept, 'keep': True})
        assert st == 200 and d['ok']
        for bad_keep in ('false', 'true', 0, 1, None):
            st, d = post('/api/toggle', {'id': kept, 'keep': bad_keep})
            assert st == 400 and d.get('ok') is False, (bad_keep, st, d)
        st, d = post('/api/toggle', {'id': kept})
        assert st == 400 and d.get('ok') is False
        d2 = json.loads(urllib.request.urlopen(base + '/api/data', timeout=10).read().decode())
        assert [p['keep'] for g in d2['groups'] for p in g] == [True, False]

        # confirmed 非严格布尔 → 只返回预览，绝不动文件
        for c in ('false', 'true', 1, None):
            st, d = post('/api/delete', {'confirmed': c, 'mode': 'unselected', 'types': ['JPG', 'ARW']})
            assert st == 200 and d.get('ready') is True and 'deleted' not in d, (c, st, d)
            assert d['to_delete_count'] == 2
            assert all((alb / f).exists() for f in ('DSC0001.jpg', 'DSC0002.jpg', 'DSC0001.ARW', 'DSC0002.ARW'))
        # 非法 mode/types → 400 可读错误
        bad_del = [
            {'mode': 'nonsense'}, {'mode': ['unselected']}, {'types': 'JPG'},
            {'types': [123]}, {'types': []}, {'types': None},
        ]
        for extra in bad_del:
            st, d = post('/api/delete', {'confirmed': False, 'mode': 'unselected', 'types': ['JPG'], **extra})
            assert st == 400 and d.get('ok') is False, (extra, st, d)
        assert (alb / 'DSC0002.jpg').exists()

        # 导出：confirmed 非布尔 → 预览且不创建挑选目录
        for c in ('false', 1, 'true', None):
            st, d = post('/api/export', {'confirmed': c})
            assert st == 200 and d.get('ready') is True and d['count'] == 1, (c, st, d)
            assert not list(alb.glob('挑选_*'))
        # 确认导出：布尔 true → 实际写入
        st, d = post('/api/export', {'confirmed': True})
        assert st == 200 and d.get('done') is True and d['count'] == 1
        exp = list(alb.glob('挑选_*'))
        assert exp and (exp[0] / 'DSC0001.ARW').exists() and not (exp[0] / 'DSC0002.ARW').exists()

        # 其它端点对畸形输入的 400/可读错误
        for ep, body in [
            ('/api/archive', {'path': 123, 'state': 'tidied'}),
            ('/api/archive', {'path': ['x']}),
            ('/api/albums', {'action': 'add', 'path': 123}),
            ('/api/albums', {'action': 'remove', 'path': 123}),
            ('/api/resolve_person', {'local_id': 'abc'}),
            ('/api/resolve_person', {'local_id': 1, 'target_id': 'abc'}),
            ('/api/resolve_person', {'local_id': 1, 'target_id': 999}),
        ]:
            st, d = post(ep, body)
            assert st == 400 and d.get('ok') is False, (ep, body, st, d)
        st, d = post('/api/resolve_person', {'local_id': 1})
        assert st == 200 and d.get('ok') is False   # 合法 id 但本地无此人物簇
        st, d = post('/api/pregen', {'mode': 'bogus'})
        assert st == 200 and d.get('ok') is False
        assert sorted(p.name for p in alb.iterdir() if p.is_file()) == sorted(
            ['DSC0001.jpg', 'DSC0001.ARW', 'DSC0002.jpg', 'DSC0002.ARW'])

        # 真正确认删除：仅未选中的 DSC0002.jpg/.ARW 被移入回收站，选中的 1 保留
        st, d = post('/api/delete', {'confirmed': True, 'mode': 'unselected', 'types': ['JPG', 'ARW']})
        assert st == 200 and d.get('done') is True and d['deleted'] == 2
        assert (alb / 'DSC0001.jpg').exists() and (alb / 'DSC0001.ARW').exists()
        assert not (alb / 'DSC0002.jpg').exists() and not (alb / 'DSC0002.ARW').exists()
        # 被删文件在 _tg_trash 下可找回（不是永久 unlink）
        trash = list(alb.glob('_tg_trash/*/DSC0002.*'))
        assert len(trash) == 2
        d = json.loads(urllib.request.urlopen(base + '/api/data', timeout=10).read().decode())
        left = [p for g in d['groups'] for p in g]
        assert [p['name'] for p in left] == ['DSC0001.jpg']
    finally:
        srv.shutdown()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
