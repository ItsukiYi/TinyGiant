#!/usr/bin/env python3
"""
tgphoto-pick — 极简连拍照片挑选工具 v2
"""

import os, sys, json, re, threading, webbrowser, argparse, io, traceback, importlib, subprocess
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, quote, unquote
from datetime import datetime
from PIL import Image, ImageOps
import numpy as np
import pillow_heif
from pickerlib.imaging import (
    _DECODE_HI_MAX, _DECODE_LOW_MAX, _DECODE_PREVIEW_RESERVE, _DECODE_RANK, _FFMPEG_CACHE, _FFMPEG_SEARCHED,
    _PREVIEW_FULL_SIG_V, _THUMB_LOCKS, _THUMB_LOCKS_LOCK, _cache_path, _cleanup_orphan_caches,
    _cover_cache_path, _decode_acquire, _decode_active, _decode_cv, _decode_release, _decode_seq,
    _decode_stats, _decode_waiters, _find_ffmpeg, _hif_to_jpeg_bytes, _preview_full_path, _read_cache_bytes,
    _read_cover_cache, _read_preview_full, _thumb_lock, _write_cache_bytes, _write_cover_cache,
    _write_preview_full, make_thumb, pregenerate_cache, serve_image,
)
from pickerlib.storage import (
    _CLEANUP_MIN_SIM, _FOLDER_STATES_MEM, _PERSONS_MEM, _PERSONS_VERSION, _PERSON_MAX_EXEMPLARS,
    _STATE_SUFFIX, _UPDATE_MIN_SIM, _albums_path, _archived_path, _cache_dir, _cosine_sim, _dates_path,
    _exported_arw_names, _face_from_json, _face_to_json, _faces_path, _global_root, _global_root_cache,
    _key_to_path, _latest_export_dir, _load_albums, _load_dates, _load_faces, _load_folder_states,
    _load_persons, _load_pregen_mode, _load_roles, _load_roots, _mark_previously_exported, _match_person,
    _merge_persons, _migrate_album_paths, _migrate_persons_v3, _migrate_persons_v4, _normalize_keys,
    _path_hash, _person_exemplars, _person_proto, _person_sim, _persons_lock, _persons_path, _photo_sig,
    _purge_preview_full, _register_person, _rel_key, _rename_person, _rename_remove_suffix, _rename_role,
    _rename_with_suffix, _restore_state, _roles_path, _roots_path, _save_albums, _save_dates, _save_faces,
    _save_folder_states, _save_persons, _save_pregen_mode, _save_roles, _save_roots, _should_pregen,
    _state_path, _update_person, cleanup_persons, load_state, save_state,
)
from pickerlib.state import (
    CancelToken, RuntimeSession, _TASK, _TASK_LOCK, _gen_paused, _scan_gen_bump, _scan_gen_stale,
    _scan_gen_take, _scan_run_lock, _set_gen_pause, _task_begin, _task_detail, _task_end, _task_ensure,
    _task_note, _task_phase, _task_snap, _task_tick, session,
)
from pickerlib.config import (
    _RECOG_MODEL,
)
from pickerlib import config, state, storage, imaging

pillow_heif.register_heif_opener()

THUMB_W = 250
SKIP_DIRS = {'_tg_trash', '_tg_report', '_tg_cache', '__pycache__', 'jpgs', '视频', 'clip'}
PREVIEW_EXTS = {'.jpg', '.jpeg', '.JPG', '.JPEG', '.HIF', '.hif', '.HEIC', '.heic'}

def is_real_photo(path: Path) -> bool:
    name = path.name
    if name.startswith('.__') or name.startswith('._'):
        return False
    try:
        return path.stat().st_size > 15000
    except OSError:
        return False

RE_NUM = re.compile(r'_?DSC(\d+)', re.IGNORECASE)

# ═══════════════════════════════════════════════════════════
#  数据结构
# ═══════════════════════════════════════════════════════════

class Photo:
    _next_id: int = 0
    def __init__(self, preview: Path):
        self.preview = preview
        self.raw: Path | None = None
        self.keep = False
        self.star = False
        self.score = 0.0
        self.score_sharp = 0.0
        self.score_exp = 0.0
        self.score_contrast = 0.0
        self.score_face = 0.0
        self.tags: list = []
        self.burst: int = 0   # 时间组内的真连拍子序列号
        self.person_id: int | None = None  # coser 人物 ID（ArcFace，跨目录持久化）
        self.role_id: int | None = None  # 角色 ID（视觉相似度，跨目录持久化）
        self.merge_pending: bool = False  # 待确认候选（重构后：簇未确认/质心中置信）
        self.is_group: bool = False  # 是否为合照（含已知 coser + 路人）
        self.group_pids: list = []  # 合照中命中的所有已知 coser 的 person_id
        self._face_data: list = []  # 会话内暂存检测到的人脸（含 embedding），不入 to_dict
        self._dt: datetime | None = None  # 拍摄时间（scan 内解析；扫描被打断时保证属性存在）
        self.id = Photo._next_id
        Photo._next_id += 1

    def find_raw(self):
        parent = self.preview.parent
        stem = self.preview.stem
        for ext in ('.ARW', '.arw'):
            p = parent / f"{stem}{ext}"
            if p.exists(): self.raw = p; return
            p = parent / "arw" / f"{stem}{ext}"
            if p.exists(): self.raw = p; return

    @property
    def num(self) -> int:
        m = RE_NUM.search(self.preview.stem)
        return int(m.group(1)) if m else 0

    @property
    def fmt(self) -> str:
        return 'HIF' if self.preview.suffix.upper() in ('.HIF', '.HEIC') else 'JPG'

    def to_dict(self):
        return {'id': self.id, 'name': self.preview.name, 'num': self.num,
                'path': str(self.preview), 'has_raw': self.raw is not None,
                'fmt': self.fmt, 'keep': self.keep, 'star': self.star,
                'score': round(self.score, 1), 's_sharp': round(self.score_sharp, 1),
                's_exp': round(self.score_exp, 1), 's_contrast': round(self.score_contrast, 1),
                's_face': round(self.score_face, 1), 'tags': list(self.tags),
                'burst': self.burst, 'person_id': self.person_id, 'role_id': self.role_id,
                'merge_pending': self.merge_pending, 'is_group': self.is_group,
                'group_pids': list(self.group_pids)}

# ═══════════════════════════════════════════════════════════
#  扫描 & 自动分组
# ═══════════════════════════════════════════════════════════

def _get_dt(path: Path) -> datetime | None:
    try:
        # JPG：走快速解析器（只读文件头，比 PIL 全量 EXIF 快约 20 倍）
        if path.suffix.upper() in ('.JPG', '.JPEG'):
            dt = _jpeg_exif_dt_fast(path)
            if dt:
                return dt
        img = Image.open(path)
        exif = None
        try:
            exif = img._getexif()
        except AttributeError:
            exif = img.getexif()
        if exif:
            dt_str = exif.get(36867) or exif.get(306)
            if dt_str:
                return datetime.strptime(dt_str, '%Y:%m:%d %H:%M:%S')
    except Exception:
        pass
    return None

def _jpeg_exif_dt_fast(path: Path) -> datetime | None:
    """快速解析 JPEG 的 EXIF 拍摄时间：手工遍历 IFD 只取日期标签。
    实测约 0.3ms/张（PIL 的 _getexif 约 7ms/张）。解析失败返回 None，由 _get_dt 回退 PIL。"""
    try:
        with open(path, 'rb') as f:
            data = f.read(65536)
        if data[:2] != b'\xff\xd8':
            return None
        i = 2
        n = len(data)
        while i + 4 <= n:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD9:
                i += 2
                continue
            seg_len = int.from_bytes(data[i + 2:i + 4], 'big')
            if seg_len < 2 or i + 4 + seg_len > n:
                break
            if marker == 0xE1 and data[i + 4:i + 10] == b'Exif\x00\x00':
                return _exif_ifd_dt(data, i + 10)
            i += 2 + seg_len
    except Exception:
        pass
    return None

def _exif_ifd_dt(data: bytes, off: int) -> datetime | None:
    """在 TIFF 数据中找拍摄时间：优先 ExifIFD 的 DateTimeOriginal(36867)，
    其次 IFD0 的 DateTime(306)。返回 None 表示没有/解析失败。"""
    try:
        if off + 8 > len(data):
            return None
        bo = data[off:off + 2]
        if bo == b'II':
            e = 'little'
        elif bo == b'MM':
            e = 'big'
        else:
            return None
        if int.from_bytes(data[off + 2:off + 4], e) != 42:
            return None
        ifd0 = int.from_bytes(data[off + 4:off + 8], e)

        def _read_ifd(ptr):
            entries = {}
            exptr = None
            p = off + ptr
            if p + 2 > len(data):
                return entries, exptr
            count = int.from_bytes(data[p:p + 2], e)
            p += 2
            for _ in range(count):
                if p + 12 > len(data):
                    break
                tag = int.from_bytes(data[p:p + 2], e)
                typ = int.from_bytes(data[p + 2:p + 4], e)
                val_cnt = int.from_bytes(data[p + 4:p + 8], e)
                val_off = p + 8
                if tag == 0x8769:  # ExifIFD 指针
                    exptr = int.from_bytes(data[val_off:val_off + 4], e)
                else:
                    entries[tag] = (typ, val_cnt, val_off)
                p += 12
            return entries, exptr

        entries, exptr = _read_ifd(ifd0)
        # IFD0 可能直接含 DateTimeOriginal(36867，Pillow 生成的 EXIF 即如此) 或 DateTime(306)
        if 36867 in entries:
            dt = _exif_ascii_dt(data, off, entries[36867], e)
            if dt:
                return dt
        if 306 in entries:
            dt = _exif_ascii_dt(data, off, entries[306], e)
            if dt:
                return dt
        # 标准相机布局：DateTimeOriginal 在 0x8769 ExifIFD 子目录
        if exptr is not None:
            e2, _ = _read_ifd(exptr)
            if 36867 in e2:
                dt = _exif_ascii_dt(data, off, e2[36867], e)
                if dt:
                    return dt
            if 306 in e2:
                dt = _exif_ascii_dt(data, off, e2[306], e)
                if dt:
                    return dt
    except Exception:
        return None
    return None

def _exif_ascii_dt(data: bytes, tiff_off: int, entry, e) -> datetime | None:
    typ, val_cnt, val_off = entry
    if typ != 2:  # 非 ASCII 字符串
        return None
    if val_cnt <= 4:
        raw = data[val_off:val_off + val_cnt]
    else:
        ptr = tiff_off + int.from_bytes(data[val_off:val_off + 4], e)
        raw = data[ptr:ptr + val_cnt]
    s = raw.split(b'\x00')[0].decode('ascii', 'ignore').strip()
    try:
        return datetime.strptime(s, '%Y:%m:%d %H:%M:%S')
    except Exception:
        return None

def _best_dt(photo: Photo) -> datetime | None:
    dt = _get_dt(photo.preview)
    if dt: return dt
    if photo.preview.suffix.upper() not in ('.HIF', '.HEIC'):
        for sfx in ('.HIF', '.hif', '.HEIC', '.heic'):
            hif = photo.preview.with_suffix(sfx)
            if hif.exists():
                dt = _get_dt(hif)
                if dt: return dt
    if photo.raw:
        dt = _get_dt(photo.raw)
        if dt: return dt
    try:
        return datetime.fromtimestamp(photo.preview.stat().st_mtime)
    except Exception:
        return None

# ═══════════════════════════════════════════════════════════
#  自动评分（人像为主 · 组内相对排名）
#  分数=该照片在本组连拍中的百分位(100=本组最佳)，清晰度测主脸/眼区，
#  曝光看死白死黑，表情看睁眼；相对排名消除 Laplacian 绝对标定难题。
# ═══════════════════════════════════════════════════════════

_SCORE_LONG = 1280   # 评分工作图长边
_FACE_LONG = 960     # 人脸检测图长边（InsightFace 内部 letterbox 到 640，此值过小会漏小脸）
_EAR_OPEN = 0.18     # EAR 回退阈值（InsightFace 106点 EAR，≈0.18 以下视为闭眼）
_BLINK_OPEN = 0.35   # blendshape 睁眼阈值（单眼 < 此值视为该眼睁开）
_BLINK_CLOSED = 0.50  # blendshape 闭眼阈值（单眼 >= 此值视为该眼闭合）
_NEAR_IDENTICAL_CV = 0.06  # 组内原始 quality 变异系数低于此值判近同质
_SUBBURST_FLOOR = 0.04     # 真连拍边界距离下限（低于此不切分，抗噪声）

def _lap_var(gray_crop) -> float:
    """Laplacian 方差，越大越锐利。长边 >256 时缩到 256 再算（只缩不放，避免放大小 crop 造细节）。"""
    import cv2
    if gray_crop is None or gray_crop.size < 16:
        return 0.0
    h, w = gray_crop.shape
    m = max(h, w)
    if m > 256:
        s = 256.0 / m
        gray_crop = cv2.resize(gray_crop, (max(1, int(w * s)), max(1, int(h * s))),
                               interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())

def _ear_from_landmarks(lm) -> float:
    """由关键点算 EAR（眼纵横比），<0.18 视为闭眼。lm 为 (x,y) 归一化坐标列表。"""
    try:
        le = [lm[i] for i in (33, 160, 158, 133, 153, 144)]
        re = [lm[i] for i in (362, 385, 387, 263, 373, 380)]
        def _ear(eye):
            x0, _ = eye[0]; x3, _ = eye[3]
            if abs(x0 - x3) <= 0:
                return 0.0
            return (abs(eye[1][1] - eye[5][1]) + abs(eye[2][1] - eye[4][1])) / (2 * abs(x0 - x3))
        return (_ear(le) + _ear(re)) / 2
    except Exception:
        return 0.0

def _blink_from_blendshapes(bs) -> tuple | None:
    """从 MediaPipe blendshape 取 (eyeBlinkLeft, eyeBlinkRight)，0-1 越大越闭。缺失返回 None。"""
    if not bs:
        return None
    try:
        d = {c.category_name: c.score for c in bs}
        l = d.get('eyeBlinkLeft'); r = d.get('eyeBlinkRight')
        if l is None or r is None:
            return None
        return (l, r)
    except Exception:
        return None

def _box_from_lm(lm, idx_x, idx_y, xpad=1.0, ypad=1.0) -> tuple:
    """由 landmark 索引取归一化框：横向取 idx_x 的 min/max，纵向取 idx_y 的 min/max，再加 pad。"""
    xs = [lm[i][0] for i in idx_x]; ys = [lm[i][1] for i in idx_y]
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    bw, bh = max(1e-4, x1 - x0), max(1e-4, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (max(0.0, cx - bw * xpad / 2), max(0.0, cy - bh * ypad / 2),
            min(1.0, cx + bw * xpad / 2), min(1.0, cy + bh * ypad / 2))

def _percentile_rank(values: list) -> list:
    """稳健百分位 0..1（平均排名处理并列，对异常值不敏感）。"""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    out = []
    for v in values:
        less = sum(1 for x in values if x < v)
        eq = sum(1 for x in values if x == v)
        out.append((less + (eq - 1) / 2) / (n - 1))
    return out

def _resize_long(img, long_side):
    import cv2, numpy as np
    h, w = img.shape[:2]
    scale = long_side / float(max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)

def _load_score_image(root, photo):
    """加载评分用工作图：优先 1600 预览缓存（签名校验），落空生成并落盘 1600 缓存
    （HEIF 走 ffmpeg 中转，比 pillow 全分辨率解码快 3 倍左右），缩到长边 _SCORE_LONG。"""
    import numpy as np
    from PIL import Image as _PIL
    try:
        data = _read_cache_bytes(root, photo, 1600) if root else None
        if data:
            pil = _PIL.open(io.BytesIO(data)).convert('RGB')
        else:
            # 未命中：HEIF 经 ffmpeg 生成 1600 缓存（快），JPG 直接读原文件
            d = make_thumb(photo.preview, 1600) if root else None
            if d:
                if root:
                    try:
                        _write_cache_bytes(root, photo, 1600, d)
                    except Exception:
                        pass
                pil = _PIL.open(io.BytesIO(d)).convert('RGB')
            else:
                pil = _PIL.open(photo.preview).convert('RGB')
        return _resize_long(np.array(pil), _SCORE_LONG)
    except Exception:
        return None

def _ear_from_106(lm106, eye_indices) -> float:
    """从 106 点 landmark 的眼睛轮廓算 EAR。eye_indices: [外角, 上1, 上2, 内角, 下2, 下1]。"""
    try:
        pts = [lm106[i] for i in eye_indices]
        # pts: (x, y) 像素坐标
        x0, _ = pts[0]; x3, _ = pts[3]
        if abs(x0 - x3) <= 0:
            return 0.3
        v1 = abs(pts[1][1] - pts[5][1])
        v2 = abs(pts[2][1] - pts[4][1])
        return (v1 + v2) / (2 * abs(x0 - x3))
    except Exception:
        return 0.3

# 106 点 landmark 眼睛轮廓索引（标准 InsightFace 106 布局）
_L_EYE_106 = [35, 36, 37, 38, 39, 40]   # 左眼外→上→内→下
_R_EYE_106 = [89, 90, 91, 92, 93, 94]   # 右眼外→上→内→下

def _detect_faces(rgb_small) -> list:
    """用 InsightFace buffalo_s 检测人脸，返回 [{box, lm, ear, area, blink, blink_l, blink_r, embedding}]。
    box/lm 为归一化坐标。insightface 缺失返回 []。GPU 运行期失败自动回退 CPU 重试。"""
    try:
        import cv2, numpy as np
        app = _get_face_app()
        if app is None:
            return []
        h, w = rgb_small.shape[:2]
        bgr = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR)
        try:
            with _mp_lock:
                faces = app.get(bgr)
        except Exception:
            # GPU 运行期崩溃（驱动/显存不足等）→ 回退 CPU 重试一次
            if _gpu_providers()[1] == 0:
                print("  >> GPU 推理失败，人脸检测回退 CPU")
                app = _force_cpu_face_app()
                if app is None:
                    return []
                with _mp_lock:
                    faces = app.get(bgr)
            else:
                raise
        out = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            box = (max(0, x1 / w), max(0, y1 / h), min(1, x2 / w), min(1, y2 / h))
            area = (box[2] - box[0]) * (box[3] - box[1])
            # 5 点 kps → 归一化，映射到 468 关键位
            kps = getattr(face, 'kps', None)
            lm_full = [(0.0, 0.0)] * 468
            if kps is not None and len(kps) >= 5:
                lm5 = [(float(kps[j][0]) / w if w > 0 else 0,
                        float(kps[j][1]) / h if h > 0 else 0) for j in range(5)]
                lm_full[33] = lm5[0]; lm_full[263] = lm5[1]
                lm_full[1] = lm5[2]; lm_full[61] = lm5[3]
                lm_full[199] = (lm5[3][0], min(1.0, lm5[3][1] + 0.15))
            # 106 点 landmark → 算 EAR → 转为"闭合度"(0=睁开, 1=闭合)，兼容 blendshape 阈值
            lm106 = getattr(face, 'landmark_2d_106', None)
            ear_l = _ear_from_106(lm106, _L_EYE_106) if lm106 is not None else 0.25
            ear_r = _ear_from_106(lm106, _R_EYE_106) if lm106 is not None else 0.25
            # EAR→闭合度：EAR≈0.30→0, EAR≈0.10→1（线性映射，clamp）
            blink_l = max(0.0, min(1.0, (0.30 - ear_l) / 0.20))
            blink_r = max(0.0, min(1.0, (0.30 - ear_r) / 0.20))
            ear = (ear_l + ear_r) / 2
            out.append({
                'box': box, 'lm': lm_full, 'ear': ear, 'area': area,
                'blink': None, 'blink_l': blink_l, 'blink_r': blink_r,
                'embedding': getattr(face, 'embedding', None),
                'det_score': float(face.det_score),
            })
        return out
    except Exception:
        return []

def _score_photo(root, photo, image=None, faces=None) -> dict:
    """单张原始指标（未归一化）。image/faces 可注入用于测试。"""
    import numpy as np, cv2
    if image is None:
        image = _load_score_image(root, photo)
    if image is None:
        return {'lap': 0.0, 'exp': 0.0, 'contrast': 0.0, 'face': 0.0, 'tags': ['废片'],
                'person_id': None, 'blink_l': None, 'blink_r': None}
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    total = H * W
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    shadow = float(np.sum(hist[:15])) / total
    highlight = float(np.sum(hist[240:])) / total
    mean = float(gray.mean()) / 255.0
    std = float(gray.std())
    tags = []
    # 废片：全黑/镜头盖
    if std < 5:
        return {'lap': 0.0, 'exp': 0.0, 'contrast': 0.0, 'face': 0.0, 'tags': ['废片'],
                'person_id': None, 'blink_l': None, 'blink_r': None}
    # 人脸（重构后：compute_persons 先检测并填入 _face_data，此处复用避免重复检测）
    if faces is None:
        faces = (photo._face_data if photo is not None else None) or None
    if faces is None:
        small = _resize_long(image, _FACE_LONG)
        faces = _detect_faces(small)
        if photo is not None:
            photo._face_data = list(faces) if faces else []
    if faces:
        primary = max(faces, key=lambda f: f['area'])
        blink = primary.get('blink')
        ear = primary['ear']
        bx0, by0, bx1, by1 = primary['box']
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        bw, bh = (bx1 - bx0), (by1 - by0)
        # 主脸框 ×1.5 crop（清晰度，含少许头发/边缘）
        x0 = int(max(0.0, cx - bw * 0.75) * W); x1 = int(min(1.0, cx + bw * 0.75) * W)
        y0 = int(max(0.0, cy - bh * 0.75) * H); y1 = int(min(1.0, cy + bh * 0.75) * H)
        face_crop = gray[y0:y1, x0:x1]
        lap_face = _lap_var(face_crop)
        # 紧脸框（曝光主体测光用，不含背景，避免逆光误判）
        face_tight = gray[int(by0 * H):int(by1 * H), int(bx0 * W):int(bx1 * W)]
        # 眼区 crop（左眼 33外/133内、右眼 362内/263外 横向；上 159/386、下 145/374 纵向），纵向 pad 1.5×
        lm = primary.get('lm') or []
        lap = lap_face
        if len(lm) >= 380:
            ex0, ey0, ex1, ey1 = _box_from_lm(lm, (33, 133, 362, 263),
                                              (159, 145, 386, 374), xpad=1.15, ypad=1.5)
            eye_crop = gray[int(ey0 * H):int(ey1 * H), int(ex0 * W):int(ex1 * W)]
            if eye_crop.size >= 1600:
                lap = _lap_var(eye_crop) * 0.6 + lap_face * 0.4
        # 表情/睁眼：双眼同时闭合才算闭眼；单眼闭=wink=好表情不扣分
        face = 0.4
        bl = primary.get('blink_l'); br = primary.get('blink_r')
        if bl is not None and br is not None:
            l_closed = bl >= _BLINK_CLOSED
            r_closed = br >= _BLINK_CLOSED
            l_open = bl < _BLINK_OPEN
            r_open = br < _BLINK_OPEN
            if l_closed and r_closed:
                # 双眼闭合 = 真闭眼
                face -= 0.6; tags.append('闭眼')
            elif l_closed != r_closed:
                # 单眼闭合 = wink，好表情，额外加分
                face += 0.15; tags.append('wink')
            elif l_open and r_open:
                # 双眼睁开
                face += 0.4
            else:
                # 介于中间（半睁），不奖不罚
                pass
        else:
            if ear >= _EAR_OPEN:
                face += 0.4
            else:
                face -= 0.6; tags.append('闭眼')
        if primary['area'] > 0.04:
            face += 0.15
        face = max(0.0, min(1.0, face))
    else:
        cy, cx = H // 2, W // 2
        center = gray[cy - H // 4:cy + H // 4, cx - W // 4:cx + W // 4]
        lap = _lap_var(center) * 0.7 + _lap_var(gray) * 0.3
        face = 0.5
        face_tight = None
    # 曝光：有人脸时主体测光（紧脸框，不含背景），逆光背景高光不再惩罚
    if face_tight is not None and face_tight.size >= 1600:
        fhist = cv2.calcHist([face_tight], [0], None, [256], [0, 256]).flatten()
        ftotal = face_tight.size
        fshadow = float(np.sum(fhist[:15])) / ftotal
        fhighlight = float(np.sum(fhist[240:])) / ftotal
        fmean = float(face_tight.mean()) / 255.0
    else:
        fshadow, fhighlight, fmean = shadow, highlight, mean
    clip = max(0.0, fshadow - 0.02) + max(0.0, fhighlight - 0.02)
    exp = max(0.0, 1.0 - clip * 3.0)
    if fmean < 0.12 or fshadow > 0.55:
        exp *= 0.4; tags.append('欠曝')
    elif fmean > 0.88 or fhighlight > 0.32:
        exp *= 0.4; tags.append('过曝')
    # 对比度：std 软曲线 40~80 → 0~1
    contrast = max(0.0, min(1.0, (std - 40) / 40.0))
    # 收集 blink 值供人物基线重标用
    bl_out, br_out = None, None
    if faces:
        primary = max(faces, key=lambda f: f['area'])
        bl_out = primary.get('blink_l'); br_out = primary.get('blink_r')
    # person_id 由 compute_persons 预赋值（评分时读取，供闭眼基线按人标定）
    return {'lap': lap, 'exp': max(0.0, min(1.0, exp)), 'contrast': contrast,
            'face': face, 'tags': tags,
            'person_id': photo.person_id if photo is not None else None,
            'blink_l': bl_out, 'blink_r': br_out}

def _cv(vals):
    """变异系数 std/mean（均值≤0 返回 1.0 视为有差异）。"""
    if len(vals) < 2:
        return 1.0
    m = sum(vals) / len(vals)
    if m <= 0:
        return 1.0
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return (var ** 0.5) / m

# 评分维度默认权重（对焦/表情/曝光/对比度）
_DIM_WEIGHTS = {'sharp': 0.45, 'face': 0.30, 'exp': 0.15, 'contrast': 0.10}
_ALL_DIMS = ('sharp', 'face', 'exp', 'contrast')

def _single_dim_value(r: dict, dim: str) -> float:
    """单张照片某维度的原始值（0..1）。sharp 无原比值（相对量），单张时给中值 0.5。"""
    if dim == 'sharp':
        return 0.5
    if dim == 'face':
        return r.get('face', 0.0)
    if dim == 'exp':
        return r.get('exp', 0.0)
    if dim == 'contrast':
        return r.get('contrast', 0.0)
    return 0.0

def _normalize_group(raws: list, dims=None) -> tuple:
    """组内各指标转百分位 0..1，合成 quality；返回 (per_photo, near_identical)。
    dims: 参与评分的维度子集（默认全部 4 项）。未勾选的维度权重归零并重新归一化，
    保证勾选维度权重和为 1；其子分置 0。near_identical 只考察勾选维度。"""
    if not dims:
        dims = list(_ALL_DIMS)
    laps = [r['lap'] for r in raws]; exps = [r['exp'] for r in raws]
    cons = [r['contrast'] for r in raws]; faces = [r['face'] for r in raws]
    has_junk = any('废片' in r['tags'] for r in raws)
    # 逐轴 cv：仅对勾选维度判近同质
    cv_checks = {'sharp': _cv(laps), 'face': _cv(faces),
                 'exp': _cv(exps), 'contrast': _cv(cons)}
    near_identical = (not has_junk) and len(raws) > 1 and \
        all(cv_checks[d] < _NEAR_IDENTICAL_CV for d in dims)
    lp = _percentile_rank(laps); ep = _percentile_rank(exps)
    cp = _percentile_rank(cons); fp = _percentile_rank(faces)
    pct = {'sharp': lp, 'face': fp, 'exp': ep, 'contrast': cp}
    # 动态权重：勾选维度权重归一化
    total_w = sum(_DIM_WEIGHTS[d] for d in dims) or 1.0
    out = []
    for i in range(len(raws)):
        if '废片' in raws[i]['tags']:
            out.append({'quality': 0.0, 'quality_pct': 0.0, 'sharp_pct': 0.0,
                        'exp_pct': 0.0, 'contrast_pct': 0.0, 'face_pct': 0.0})
        elif near_identical:
            out.append({'quality': 0.5, 'quality_pct': 0.5, 'sharp_pct': 0.5,
                        'exp_pct': 0.5, 'contrast_pct': 0.5, 'face_pct': 0.5})
        else:
            q = sum((_DIM_WEIGHTS[d] / total_w) * pct[d][i] for d in dims)
            out.append({'quality': q, 'quality_pct': 0.0,
                        'sharp_pct': pct['sharp'][i] if 'sharp' in dims else 0.0,
                        'face_pct': pct['face'][i] if 'face' in dims else 0.0,
                        'exp_pct': pct['exp'][i] if 'exp' in dims else 0.0,
                        'contrast_pct': pct['contrast'][i] if 'contrast' in dims else 0.0})
    qp = _percentile_rank([o['quality'] for o in out])
    for i in range(len(out)):
        out[i]['quality_pct'] = qp[i]
    return out, near_identical

def _select_stars(group, norm) -> int:
    """按 quality 选 top N（>10 张选 3 否则 2），跳过相邻帧与废片，保底选最佳 1 张。"""
    n = 3 if len(group) > 10 else 2
    ranked = sorted(range(len(group)), key=lambda i: norm[i]['quality'], reverse=True)
    qualities = sorted(n['quality'] for n in norm)
    median_q = qualities[len(qualities) // 2]
    selected = []
    for idx in ranked:
        if len(selected) >= n:
            break
        if any(abs(idx - s) <= 2 for s in selected):
            continue
        if '废片' in getattr(group[idx], 'tags', []):
            continue
        if norm[idx]['quality'] <= median_q:
            continue
        selected.append(idx)
    if not selected:  # 保底：最佳非废片 1 张
        for idx in ranked:
            if '废片' in getattr(group[idx], 'tags', []):
                continue
            selected.append(idx); break
    for idx in selected:
        group[idx].star = True
    return len(selected)

_BLINK_BASELINE_MARGIN = 0.30  # 相对基线（该人最小 blink）超过此值视为闭眼

def _apply_person_blink_baseline(photos, raws):
    """按 person_id 分组，取该人本段 min(blink_l, blink_r) 作为"完全睁开"基线。
    若 blink 值 >= 基线 + margin → 重标闭眼/wink（覆盖全局阈值判定）。
    需该人本段出现 >=2 次才有基线；否则保持全局判定不变。"""
    # 收集每人的 blink 最小值
    person_baselines = {}
    for i, r in enumerate(raws):
        pid = r.get('person_id')
        if pid is None:
            continue
        bl = r.get('blink_l'); br = r.get('blink_r')
        if bl is None or br is None:
            continue
        mn = min(bl, br)
        if pid not in person_baselines:
            person_baselines[pid] = {'min': mn, 'count': 1}
        else:
            person_baselines[pid]['min'] = min(person_baselines[pid]['min'], mn)
            person_baselines[pid]['count'] += 1
    # 只对出现 >=2 次的人做基线重标
    for pid, info in person_baselines.items():
        if info['count'] < 2:
            continue
        baseline = info['min']
        closed_thr = baseline + _BLINK_BASELINE_MARGIN
        for i, (p, r) in enumerate(zip(photos, raws)):
            if r.get('person_id') != pid:
                continue
            bl = r.get('blink_l'); br = r.get('blink_r')
            if bl is None or br is None:
                continue
            l_closed = bl >= closed_thr
            r_closed = br >= closed_thr
            # 先移除全局判定留下的 闭眼/wink 标签，再用相对基线重判
            tags = [t for t in r['tags'] if t not in ('闭眼', 'wink')]
            # 撤销全局判定对 face 的影响，重算 face 分数
            face_base = r['face']
            # 简化：重设 face 的奖惩部分
            if l_closed and r_closed:
                tags.append('闭眼')
                r['face'] = max(0.0, r['face'] - 0.6)  # 闭眼扣分
            elif l_closed != r_closed:
                tags.append('wink')
                r['face'] = min(1.0, r['face'] + 0.15)
            r['tags'] = tags
            # 同步到 Photo.tags
            p.tags = list(tags)

# ── 真连拍：时间组内按相邻帧视觉相似度细分 ───────────────
def _frame_sig(root, photo):
    """96×96 灰度签名（取自缓存的 250px 缩略图）；未就绪返回 None。"""
    import numpy as np
    from PIL import Image as _PIL
    try:
        cache = _cache_dir(Path(str(root))) / f'thumb_{photo.id}.jpg'
        if not cache.exists():
            return None
        pil = _PIL.open(cache).convert('L').resize((96, 96), _PIL.BILINEAR)
        return np.array(pil, dtype=np.uint8)
    except Exception:
        return None

def _frame_distance(a, b) -> float:
    """相邻帧距离 0..1 = 像素均差×0.6 + 直方图距离×0.4。"""
    import numpy as np
    if a is None or b is None or a.shape != b.shape:
        return 1.0  # 不可比 → 视为边界
    px = float(np.mean(np.abs(a.astype(int) - b.astype(int)))) / 255.0
    ha = np.histogram(a, bins=16, range=(0, 255))[0].astype(float)
    hb = np.histogram(b, bins=16, range=(0, 255))[0].astype(float)
    sa, sb = ha.sum(), hb.sum()
    if sa > 0 and sb > 0:
        inter = np.minimum(ha / sa, hb / sb).sum()
    else:
        inter = 0.0
    return px * 0.6 + (1.0 - inter) * 0.4

def compute_subbursts(root, groups) -> None:
    """每个时间组内按相邻帧距离自适应阈值切真连拍，写回 p.burst。"""
    import numpy as np
    for g in groups:
        if len(g) <= 1:
            if g: g[0].burst = 0
            continue
        sigs = [_frame_sig(root, p) for p in g]
        dists = []
        for i in range(1, len(g)):
            d = _frame_distance(sigs[i - 1], sigs[i])
            # 签名缺失时按 num 间隔兜底：非连续编号视为边界
            if sigs[i - 1] is None or sigs[i] is None:
                d = max(d, 1.0 if g[i].num - g[i - 1].num > 1 else 0.0)
            dists.append(d)
        arr = np.array(dists)
        med = float(np.median(arr)) if len(arr) else 0.0
        mad = float(np.median(np.abs(arr - med))) if len(arr) else 0.0
        thr = max(_SUBBURST_FLOOR, med + 3 * mad)
        b = 0; g[0].burst = 0
        for i in range(1, len(g)):
            if dists[i - 1] > thr:
                b += 1
            g[i].burst = b

def _split_subbursts(photos, raws) -> list:
    """按 p.burst 切连续子段，返回 [(sub_photos, sub_raws), ...]，保持原顺序。"""
    out = []
    cur_p, cur_r = [], []
    last = None
    for p, r in zip(photos, raws):
        if last is None or p.burst == last:
            cur_p.append(p); cur_r.append(r)
        else:
            out.append((cur_p, cur_r)); cur_p, cur_r = [p], [r]
        last = p.burst
    if cur_p:
        out.append((cur_p, cur_r))
    return out

_ROLE_CONFIRM = 0.08   # 帧距离 ≤ 此值直接归类角色
_ROLE_SUGGEST = 0.15    # 帧距离 ≤ 此值归类但标 merge_pending

def compute_roles(root, groups) -> None:
    """角色自动归类：对未分配 role_id 的照片，与全局角色 exemplar 的帧签名比较，
    最小距离 < 阈值 → 自动分配 role_id。二次元友好（用视觉相似度而非 ArcFace）。"""
    import time as _t
    t0 = _t.time()
    roles_db = _load_roles()
    roles = roles_db.get('roles', {})
    if not roles:
        return
    # 预加载每个角色的 exemplar 签名
    role_sigs = {}  # rid -> [sig, ...]
    for rid, rdata in roles.items():
        sigs = []
        for ex_path in rdata.get('exemplars', [])[:10]:
            try:
                from PIL import Image as _PIL
                pil = _PIL.open(ex_path).convert('L').resize((96, 96), _PIL.BILINEAR)
                import numpy as np
                sigs.append(np.array(pil, dtype=np.uint8))
            except Exception:
                pass
        if sigs:
            role_sigs[int(rid)] = sigs
    if not role_sigs:
        return
    assigned = 0
    _task_phase('角色归类', sum(len(g) for g in groups), 0)
    for g in groups:
        for p in g:
            _task_tick()
            if p.role_id is not None:
                continue  # 已有角色，跳过
            sig = _frame_sig(root, p)
            if sig is None:
                continue
            best_rid, best_dist = None, _ROLE_SUGGEST
            for rid, sigs in role_sigs.items():
                for s in sigs:
                    d = _frame_distance(sig, s)
                    if d < best_dist:
                        best_dist = d; best_rid = rid
            if best_rid is not None:
                p.role_id = best_rid
                # 两级：> _ROLE_CONFIRM 标 merge_pending
                p.merge_pending = best_dist > _ROLE_CONFIRM
                assigned += 1
    if assigned:
        save_state(session.scan_root, groups)
        print(f"  >> 角色自动归类 {assigned} 张 ({_t.time() - t0:.1f}s)")

def score_groups(root, groups, dims=None) -> None:
    """主入口：per-photo 原始指标 → 按真连拍分片组内百分位 → 写回 p.score/score_*/tags → 星级推荐。
    dims: 参与评分的维度子集（默认全开）。"""
    import time as _t
    t0 = _t.time()
    total_star = 0
    _task_phase('质量评分', sum(len(g) for g in groups), 0)
    for _gi, g in enumerate(groups):
        raws = []
        for _pi, p in enumerate(g):
            _task_tick()
            try:
                raws.append(_score_photo(root, p))
            except Exception:
                raws.append({'lap': 0.0, 'exp': 0.0, 'contrast': 0.0, 'face': 0.0, 'tags': ['废片']})
        # 按真连拍分片，每段独立评分（百分位/近同质扁平/星标都落在真连拍粒度）
        for sub_p, sub_r in _split_subbursts(g, raws):
            if len(sub_p) <= 1:
                if sub_p:
                    r, p = sub_r[0], sub_p[0]
                    # 单张组：用 dims 动态权重（默认全开），未勾选维度子分 0
                    dims_now = dims or list(_ALL_DIMS)
                    total_w = sum(_DIM_WEIGHTS[d] for d in dims_now) or 1.0
                    q = 0.0 if '废片' in r['tags'] else \
                        sum((_DIM_WEIGHTS[d] / total_w) * _single_dim_value(r, d) for d in dims_now)
                    p.score = round(q * 100)
                    p.score_sharp = 50 if 'sharp' in dims_now else 0
                    p.score_exp = round(r['exp'] * 100) if 'exp' in dims_now else 0
                    p.score_contrast = round(r['contrast'] * 100) if 'contrast' in dims_now else 0
                    p.score_face = round(r['face'] * 100) if 'face' in dims_now else 0
                    p.tags = list(r['tags'])
                    p.star = True
                    total_star += 1
                continue
            # 人物基线重标闭眼（先于归一化，face 值会被更新，归一化用新值）
            _apply_person_blink_baseline(sub_p, sub_r)
            norm, near_identical = _normalize_group(sub_r, dims)
            for i, p in enumerate(sub_p):
                r, n = sub_r[i], norm[i]
                if '废片' in r['tags']:
                    p.score = 0; p.score_sharp = 0; p.score_exp = 0
                    p.score_contrast = 0; p.score_face = 0
                else:
                    # 非废片保底 5 分（区分"本组最差但可用"与"废片 0"）；未勾选维度子分保持 0
                    p.score = max(5, round(n['quality_pct'] * 100))
                    p.score_sharp = max(5, round(n['sharp_pct'] * 100)) if 'sharp' in (dims or _ALL_DIMS) else 0
                    p.score_exp = max(5, round(n['exp_pct'] * 100)) if 'exp' in (dims or _ALL_DIMS) else 0
                    p.score_contrast = max(5, round(n['contrast_pct'] * 100)) if 'contrast' in (dims or _ALL_DIMS) else 0
                    p.score_face = max(5, round(n['face_pct'] * 100)) if 'face' in (dims or _ALL_DIMS) else 0
                p.tags = list(r['tags'])
            if near_identical:
                for p in sub_p:
                    p.tags.append('无明显差异')
                # 近同质真连拍不制造假区分，跳过星标，让用户自决
            else:
                total_star += _select_stars(sub_p, norm)
    print(f"  >> 评分完成 ({_t.time() - t0:.1f}s, 推荐 {total_star} 张)")

def scan(root: str, max_gap: int = 0, time_gap: int = 0, start_workers: bool = False) -> list[list[Photo]]:
    global scoring_busy
    Photo._next_id = 0
    root = Path(root).resolve()
    if not root.is_dir():
        print(f"!! 目录不存在: {root}")
        return []

    # 打断机制：记录本次扫描代次，各耗时循环检查 _scan_gen_stale(gen)。
    # 主页/新相册请求递增代次后，本扫描尽快提前退出（保留已扫缓存，不发布半成品）。
    gen = _scan_gen_take()
    _task_begin('扫描相册', f'扫描 {root.name}')
    _task_phase('收集文件', 0, 0)

    # 收集文件：os.walk 替代 rglob("*")——边遍历边可打断，同时剪枝缓存/回收站目录
    files = []
    cancelled = False
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [dn for dn in dirnames if dn not in SKIP_DIRS]
            for fn in filenames:
                if files and len(files) % 500 == 0 and _scan_gen_stale(gen):
                    cancelled = True
                    break
                files.append(Path(dirpath) / fn)
            _task_tick(len(files))
            if cancelled:
                break
    except OSError:
        cancelled = True
    if cancelled:
        print("  > 扫描已打断（用户切换主页/相册），保留已收集的部分缓存")
        _task_end('扫描已取消')
    previews = [f for f in files if f.suffix in PREVIEW_EXTS
                and f.parent.name not in SKIP_DIRS and is_real_photo(f)]
    if not previews:
        print("!! 未找到预览文件（JPG/HIF/HEIC）")
        return []

    by_stem: dict[str, Path] = {}
    for f in previews:
        stem = f.stem
        if stem not in by_stem:
            by_stem[stem] = f
        else:
            cur_ext = by_stem[stem].suffix.upper()
            new_ext = f.suffix.upper()
            if new_ext == '.JPG' and cur_ext != '.JPG':
                by_stem[stem] = f
    previews = list(by_stem.values())

    photos = []
    _task_phase('构造照片', len(previews), 0)
    for i, f in enumerate(previews):
        if i % 100 == 0 and i > 0 and _scan_gen_stale(gen):
            print(f"  > 扫描已打断（构造照片阶段，已处理 {i} 张）")
            break
        p = Photo(f); p.find_raw(); photos.append(p)
        _task_tick(i + 1)

    photos.sort(key=lambda p: p.num)
    if not photos:
        _task_end('扫描完成：无照片')
        return []

    # 还原持久化状态（keep/star/score）；键为相册内相对路径（重命名后仍然有效）
    state = load_state(str(root))
    _restore_state(photos, state, root)
    # 反向选中：检测历史导出目录，把仍在原相册中的已导出 ARW 对应照片默认选中
    # （仅对尚无持久化记录的照片生效，不覆盖用户已保存的手动选择）
    newly_marked = _mark_previously_exported(root, photos, state)

    # 拍摄时间：优先命中持久化日期缓存（dates.json），未命中才解析 EXIF（JPG 走快速解析器）。
    # 二次打开同一相册时基本免解析，速度接近瞬时。
    dates = _load_dates(root)
    dates_dirty = False
    _task_phase('解析拍摄时间', len(photos), 0)
    for i, p in enumerate(photos):
        if i % 50 == 0 and i > 0 and _scan_gen_stale(gen):
            print(f"  > 扫描已打断（拍摄时间解析阶段，已处理 {i}/{len(photos)} 张）")
            break
        _task_tick(i)
        sig = _photo_sig(p.preview)
        dkey = _rel_key(root, p.preview)
        rec = dates.get(dkey) if sig else None
        if rec and rec.get('sig') == sig and rec.get('dt'):
            try:
                p._dt = datetime.fromisoformat(rec['dt'])
            except (ValueError, TypeError):
                p._dt = None
        else:
            p._dt = _best_dt(p)
            dates[dkey] = {'sig': sig, 'dt': p._dt.isoformat() if p._dt else None}
            dates_dirty = True
    if dates_dirty:
        _save_dates(root, dates)

    # 分组（EXIF 时间权威：编号跳跃或间隔 >30s 拆组）
    _task_phase('连拍分组', len(photos), 0)
    groups = [[photos[0]]]
    for i in range(1, len(photos)):
        if i % 200 == 0 and _scan_gen_stale(gen):
            print(f"  > 扫描已打断（分组阶段），返回已扫部分数据")
            break
        if i % 50 == 0:
            _task_tick(i)
        prev, cur = photos[i-1], photos[i]
        gap = cur.num - prev.num
        td = 999
        if prev._dt and cur._dt:
            td = (cur._dt - prev._dt).total_seconds()
        if gap > 3 or td > 30:
            groups.append([])
        groups[-1].append(cur)
    if _scan_gen_stale(gen):
        # 被打断：保留已扫磁盘缓存；不启动后台评分，返回已扫部分（api_scan 不会发布）
        if newly_marked:
            save_state(str(root), groups)
        _task_end('扫描已取消')
        return groups

    total_raw = sum(1 for p in photos if p.raw)
    print(f"> {len(photos)} 张, {total_raw} 张 ARW, {len(groups)} 个连拍组")
    _task_end(f'扫描完成：{len(photos)} 张 / {len(groups)} 组')

    # 后台评分（不阻塞 HTTP 响应）：缓存生成 → 清晰度/曝光评分 → 人脸评分
    if start_workers:
        scoring_busy = True
        root_s = str(root)
        def _bg_score():
            global scoring_busy
            my_gen = _scan_gen_take()  # 记录启动代次；主页/新扫描可打断本线程
            try:
                pregenerate_cache(root_s, photos, gen=my_gen)
                if _scan_gen_stale(my_gen): return
                compute_subbursts(root_s, groups)
                if _scan_gen_stale(my_gen): return
                score_groups(root_s, groups)
                if _scan_gen_stale(my_gen): return
                compute_roles(root_s, groups)
            except Exception as e:
                print(f"  >> 后台评分异常: {e}")
            finally:
                scoring_busy = False
        threading.Thread(target=_bg_score, daemon=True).start()

    for i, g in enumerate(groups):
        if len(g) > 1:
            print(f"  组{i+1}: {len(g)} 张 ({g[0].num}-{g[-1].num})")
    # 反向选中的新标记立即持久化，避免下次打开相册时丢失
    if newly_marked:
        save_state(str(root), groups)
    # 清理孤儿缓存（旧 id 命名 / 已删除照片的残留），避免磁盘堆积两套缓存
    _cleanup_orphan_caches(root, photos)
    return groups

# ═══════════════════════════════════════════════════════════
#  图片服务 + 缓存
# ═══════════════════════════════════════════════════════════







# ── 全分辨率预览缓存（HIF）──────────────────────────────
# 浏览器不原生支持 HEIF，需转 JPEG 才能预览；全分辨率转换较慢（0.7-1.5s/张）。
# 用签名 sidecar 校验源文件未变则直接复用，避免每次打开都重新解码。
# 签名带 v2 前缀：编码质量升级（qscale 修正）后旧缓存自动失效重建。





# ── 相册内相对路径键（state / faces / dates 通用）──────────
# 键用"相册内相对路径（/ 分隔）"而不是绝对路径：文件夹重命名/移动后键仍有效，
# 不再需要 _migrate_album_paths 去批量改写。读取旧版绝对路径键时自动归一化。



# ── 拍摄时间持久化缓存 ──────────────────────────────────
# 打开相册时对每张照片读 EXIF 是主要耗时（PIL 约 7ms/张）。
# 用 dates.json 按 (mtime, size) 缓存解析结果，未变化的文件直接复用，
# 二次打开同一相册时免解析 EXIF，速度接近瞬时。



# ── 人脸检测结果持久化 ──────────────────────────────────
# 评分/聚类共用同一批人脸检测；结果按 (mtime, size) 缓存到 faces.json，
# 二次评分时免重新解码图片 + 免重新跑 InsightFace，直接恢复 _face_data。










# ═══════════════════════════════════════════════════════════
#  路径安全 / 持久化 / 删除（可测纯函数）
# ═══════════════════════════════════════════════════════════

def _safe_path(root: str, p: str) -> Path | None:
    """校验 p 必须位于 root 子树内，防路径穿越。返回 resolve 后的 Path 或 None。"""
    if not p or not root:
        return None
    try:
        root_p = Path(root).resolve()
        cand = Path(p).resolve()
    except (OSError, ValueError):
        return None
    try:
        cand.relative_to(root_p)
        return cand
    except ValueError:
        return None










def compute_delete_list(groups, mode: str, types) -> tuple[list[Path], list[str]]:
    """纯计算：给定模式与类型，返回待删文件列表与保留文件名列表。"""
    type_set = set(t.upper() for t in types)
    del_list: list[Path] = []
    keep_names: list[str] = []
    for g in groups:
        for p in g:
            should_del = (p.keep and mode == 'selected') or (not p.keep and mode == 'unselected')
            if not should_del:
                if p.keep: keep_names.append(p.preview.name)
                continue
            if p.fmt in type_set: del_list.append(p.preview)
            if p.raw and 'ARW' in type_set: del_list.append(p.raw)
            if p.keep: keep_names.append(p.preview.name)
    return del_list, keep_names

def execute_delete(root, del_list) -> tuple[int, int, Path, set]:
    """将待删文件移动到 _tg_trash/<时间戳>/ 下保持相对结构（不直接 unlink）。返回 (ok, err, trash, touched_dirs)。"""
    import time as _t, shutil as _sh
    root_p = Path(str(root)).resolve()
    trash = root_p / '_tg_trash' / _t.strftime('%Y%m%d_%H%M%S')
    trash.mkdir(parents=True, exist_ok=True)
    ok, err = 0, 0
    touched = set()
    _task_phase('移入回收站', len(del_list), 0)
    for _di, f in enumerate(del_list):
        _task_tick(_di)
        try:
            if not f.exists():
                continue
            try:
                rel = f.resolve().relative_to(root_p)
                dst = trash / rel
            except ValueError:
                dst = trash / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst = trash / f"{f.stem}_{_t.strftime('%H%M%S')}{f.suffix}"
            _sh.move(str(f), str(dst))
            ok += 1
            touched.add(f.parent)
        except Exception as e:
            print(f"  !! 移动到回收站失败: {f} -- {e}"); err += 1
    return ok, err, trash, touched

def _cleanup_empty_dirs(root, dirs) -> None:
    """删除空目录，但严格限制在 root 子树内、且不得删除 root 本身。"""
    root_p = Path(str(root)).resolve()
    for d in sorted(dirs, reverse=True):
        try:
            d = d.resolve()
            if d == root_p:
                continue
            try:
                d.relative_to(root_p)
            except ValueError:
                continue
            if d.exists() and not any(d.iterdir()):
                d.rmdir()
        except Exception:
            pass







# ═══════════════════════════════════════════════════════════
#  HTTP 服务器
# ═══════════════════════════════════════════════════════════

# 并发：MediaPipe landmarker 单例初始化与 detect 调用守卫（IMAGE 模式非线程安全）
_mp_lock = threading.Lock()
# 后台评分进行中标志
scoring_busy: bool = False

# ── 会话取消令牌（CancelToken）与运行时状态（RuntimeSession）──────
# 取代此前散落的 _scan_gen(整数代次) / _gen_pause(主页暂停) / _scan_run_lock。
#  - token：当前相册浏览会话的取消令牌。回主页或发起新扫描时 renew() 会作废旧令牌，
#    正在扫描/预生成/评分的线程持有旧令牌即能感知取消（scan 的检查点、预生成闸门、
#    评分阶段切换）。保留已扫磁盘缓存，不发布半成品。
#  - paused：用户已离开相册（回到主页）→ 交互式图片请求快速返回占位图，
#    不再生成用户看不到的图；新相册 scan 成功时恢复。
#  - scan_lock：串行化 scan()（两个 /api/scan 并发会互相重置 Photo._next_id）。




# 兼容旧名：串行扫描锁别名（= session.scan_lock）

# ── 图片解码闸门（优先级 + 并发控制）────────────────────
# 目标：右键全屏预览 / 首屏可见缩略图（交互请求）不能被后台批量预生成排队饿死。
#  - 交互请求：/preview（rank 0，优先）与按需 /thumb（rank 1）最多同时 6 个 ffmpeg
#  - 后台预生成：rank 2，只在没有任何交互请求时才进入，最多同时 4 个
#  - 交互请求到来时，新预生成任务不再进入；正在跑的（~0.7s/张）让完即止




# 用户切到主页后 paused=True：在途的照片缩略图/预览生成请求快速放弃（返回占位图），
# 不再排队生成用户已经看不到的图；新开相册（scan 成功）时恢复 False。
# 仅拦截"照片"请求（photo_id 分支）；主页封面（无 id 路径）不受影响。


# 单飞去重：同一照片同一尺寸的缩略图只生成一次（交互请求与预生成共享）





# ── 统一任务进度（进度条 / 任务说明 / trace 首行）────────────
# 所有耗时操作（扫描、缩略图、评分、人物识别、导出、删除）都登记在此，
# 前端轮询 /api/task 显示：任务名 → 当前阶段（任务说明）、进度条、trace 首行。










# 缓存的 MediaPipe 模型
_face_landmarker = None
_pose_landmarker = None

def _get_face_landmarker():
    global _face_landmarker
    if _face_landmarker is None:
        with _mp_lock:
            if _face_landmarker is None:
                import mediapipe as mp
                from mediapipe.tasks.python import vision
                from mediapipe.tasks.python.core import base_options as bo
                _model = Path(__file__).parent / 'face_landmarker.task'
                if _model.exists():
                    _face_landmarker = vision.FaceLandmarker.create_from_options(
                        vision.FaceLandmarkerOptions(
                            base_options=bo.BaseOptions(model_asset_path=str(_model)),
                            running_mode=vision.RunningMode.IMAGE, num_faces=5,
                            output_face_blendshapes=True))
    return _face_landmarker

def _get_pose_landmarker():
    global _pose_landmarker
    if _pose_landmarker is None:
        with _mp_lock:
            if _pose_landmarker is None:
                import mediapipe as mp
                from mediapipe.tasks.python import vision
                from mediapipe.tasks.python.core import base_options as bo
                _model = Path(__file__).parent / 'pose_landmarker_lite.task'
                if _model.exists():
                    _pose_landmarker = vision.PoseLandmarker.create_from_options(
                        vision.PoseLandmarkerOptions(
                            base_options=bo.BaseOptions(model_asset_path=str(_model)),
                            running_mode=vision.RunningMode.IMAGE))
    return _pose_landmarker

# ── 人物识别：InsightFace buffalo_s 嵌入 + 跨目录全局持久化 ───────────────
_face_app = None  # insightFace FaceAnalysis 单例
_GPU_PROVIDERS: tuple | None = None  # 缓存 (providers, ctx_id)

_NVIDIA_DLL_DIRS: list | None = None
_CUDNN_BIN: str | None = None  # 真实 cuDNN bin 目录（probe 通过的那个）

def _find_cudnn_candidates() -> list:
    """按优先级收集 cuDNN bin 目录候选：NVIDIA 官方安装目录优先（可能是真库），
    其次 pip nvidia 包目录。逐个在子进程里真实验证，取第一个 cudnnGetVersion 可调用的。"""
    cands: list[str] = []
    try:
        import onnxruntime, os, glob
        sp = os.path.dirname(os.path.dirname(onnxruntime.__file__))
        # pip nvidia 包里的 cudnn（可能是 stub，作为低优先级兜底）
        for pat in (os.path.join(sp, 'nvidia', 'cudnn', 'bin'),
                    os.path.join(sp, 'nvidia', '**', 'bin')):
            pat = pat.replace('\\', '/')
            for d in glob.glob(pat, recursive=('**' in pat)):
                if os.path.isfile(os.path.join(d, 'cudnn64_9.dll')) and d not in cands:
                    cands.append(d)
    except Exception:
        pass
    # NVIDIA 官方安装目录（优先）
    for pat in (r'C:/Program Files/NVIDIA/CUDNN/*/bin/*/x64',
                r'C:/Program Files/NVIDIA/CUDNN/*/bin',
                r'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*/bin'):
        try:
            import glob as _g
            for d in _g.glob(pat):
                if os.path.isfile(os.path.join(d, 'cudnn64_9.dll')) and d not in cands:
                    cands.insert(0, d)
        except Exception:
            pass
    return cands

def _register_cuda_dirs() -> list:
    """把 CUDA 运行时目录注册进 DLL 搜索路径（os.add_dll_directory）：
    pip nvidia 包 bin 目录（cublas/cudart/nvrtc） + 真实 cuDNN 目录。
    只在首调用执行一次；失败静默。"""
    global _NVIDIA_DLL_DIRS
    if _NVIDIA_DLL_DIRS is not None:
        return _NVIDIA_DLL_DIRS
    dirs = []
    try:
        import onnxruntime, os, glob
        sp = os.path.dirname(os.path.dirname(onnxruntime.__file__))
        for pat in ('nvidia/*/bin', 'nvidia/*/bin/x86_64'):
            for d in glob.glob(os.path.join(sp, pat)):
                if os.path.isdir(d) and d not in dirs:
                    try:
                        os.add_dll_directory(d)
                    except Exception:
                        pass
                    dirs.append(d)
        # 真实 cuDNN 目录（若 probe 已定位到）
        if _CUDNN_BIN and os.path.isdir(_CUDNN_BIN) and _CUDNN_BIN not in dirs:
            try:
                os.add_dll_directory(_CUDNN_BIN)
            except Exception:
                pass
            dirs.append(_CUDNN_BIN)
    except Exception:
        pass
    _NVIDIA_DLL_DIRS = dirs
    return dirs

def _cuda_runtime_loaded() -> bool:
    """验证 CUDA 运行库真实可用。两层检查，都通过才启用 GPU：
    1) onnxruntime CUDA provider DLL 能加载（缺 cublas/cudnn 直接失败）；
    2) cuDNN 能真实调用（子进程里调 cudnnGetVersion）——cuDNN 9 的
       cudnn64_9.dll 可能是占位 stub，provider 能加载但会话一建就 abort，
       必须真实验证，且用子进程避免 abort 连累本进程。"""
    global _CUDNN_BIN
    _register_cuda_dirs()
    try:
        import onnxruntime, ctypes, os
        capi = os.path.join(os.path.dirname(onnxruntime.__file__), 'capi')
        ctypes.WinDLL(os.path.join(capi, 'onnxruntime_providers_cuda.dll'))
    except Exception:
        return False
    # 2) cuDNN 真实验证（子进程，防 abort）：逐个候选目录试，取第一个可用的
    for d in _find_cudnn_candidates():
        if _cudnn_probe_ok(d):
            _CUDNN_BIN = d
            try:
                os.add_dll_directory(d)  # onnxruntime 运行时按名加载 cudnn64_9.dll 需要它
            except Exception:
                pass
            # 本进程 cwd 切到 cuDNN bin 目录：dispatcher frontend 靠 cwd 解析后端 DLL，
            # 应用自身文件路径均为绝对路径，改 cwd 无副作用。
            try:
                os.chdir(d)
            except Exception:
                pass
            return True
    return False

def _cudnn_probe_ok(bin_dir: str) -> bool:
    """子进程里 chdir 到 bin_dir，加载 cudnn64_9.dll 并调 cudnnGetVersion。
    返回码 0 且版本号非 0 才算该目录可用；stub/dispatcher 起不来时子进程内 abort，不影响本进程。"""
    import subprocess, sys, textwrap
    script = textwrap.dedent(r'''
        import os, sys, ctypes
        d = sys.argv[1]
        try:
            os.chdir(d)
        except Exception:
            pass
        ver = -1
        try:
            h = ctypes.WinDLL(os.path.join(d, 'cudnn64_9.dll'))
            ver = h.cudnnGetVersion()
            print(ver, flush=True)
        except BaseException:
            sys.exit(3)
        sys.exit(0 if ver > 0 else 2)
    ''')
    try:
        r = subprocess.run([sys.executable, '-c', script, bin_dir], capture_output=True,
                           timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode == 0:
            try:
                return int(r.stdout.strip().split()[0]) > 0
            except Exception:
                return False
        return False
    except Exception:
        return False

def _gpu_providers() -> tuple:
    """检测 onnxruntime 可用推理供应商。
    CUDA 运行库真实可用（onnxruntime-gpu + CUDA 运行时）→ 优先 GPU；否则 CPU。"""
    global _GPU_PROVIDERS
    if _GPU_PROVIDERS is None:
        try:
            if _cuda_runtime_loaded():
                import onnxruntime as ort
                if 'CUDAExecutionProvider' in ort.get_available_providers():
                    _GPU_PROVIDERS = (['CUDAExecutionProvider', 'CPUExecutionProvider'], 0)
                    print("  >> 人脸检测/识别：使用 GPU (CUDAExecutionProvider)")
                else:
                    _GPU_PROVIDERS = (['CPUExecutionProvider'], -1)
            else:
                _GPU_PROVIDERS = (['CPUExecutionProvider'], -1)
        except Exception:
            _GPU_PROVIDERS = (['CPUExecutionProvider'], -1)
    return _GPU_PROVIDERS

def _force_cpu_face_app():
    """GPU 不可用/运行期失败 → 重建 CPU 版 FaceAnalysis，并缓存结果避免反复尝试。"""
    global _face_app, _GPU_PROVIDERS
    _GPU_PROVIDERS = (['CPUExecutionProvider'], -1)
    with _mp_lock:
        _face_app = None
        try:
            from insightface.app import FaceAnalysis
            _face_app = FaceAnalysis(name=_RECOG_MODEL, providers=['CPUExecutionProvider'])
            _face_app.prepare(ctx_id=-1, det_size=(640, 640))
        except Exception:
            _face_app = None
    return _face_app

def _get_face_app():
    """单例加载 InsightFace（检测+landmark+embedding+genderage）。
    模型 _RECOG_MODEL：buffalo_l（R50，识别力显著强于 buffalo_s 的 MobileFaceNet，
    类内更紧凑、跨场景/妆造更稳定，有效减少"同一人拆成多簇"）。
    有 GPU 用 GPU（ctx_id=0），初始化失败自动回退 CPU。缺失返回 None。"""
    global _face_app
    if _face_app is None:
        with _mp_lock:
            if _face_app is None:
                providers, ctx_id = _gpu_providers()
                try:
                    from insightface.app import FaceAnalysis
                    _face_app = FaceAnalysis(name=_RECOG_MODEL, providers=providers)
                    _face_app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                except Exception:
                    _face_app = None
                if _face_app is None and 'CUDAExecutionProvider' in providers:
                    # GPU 初始化失败 → 回退 CPU，并缓存结果避免反复尝试
                    print("  >> GPU 初始化失败，人脸检测回退 CPU")
                    _force_cpu_face_app()
    return _face_app
_PERSON_PALETTE = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
                   '#1abc9c', '#e67e22', '#34495e', '#e91e63', '#00bcd4']

def _person_color(pid: int | None) -> str:
    """人物 ID 映射到稳定颜色（用于 UI 色块）。"""
    if pid is None:
        return '#555'
    return _PERSON_PALETTE[pid % len(_PERSON_PALETTE)]


_onnx_lock = threading.Lock()
_face_recognizer = None  # onnxruntime.InferenceSession

                            # 换模型后 embedding 空间变化，faces/persons 缓存自动失效重建
_RECOG_THRESHOLD = 0.42   # 匹配下限：≥此值才归类到已有人物（配合 buffalo_l，类内更紧凑）
_RECOG_CONFIRM = 0.50     # 高置信直认阈值：≥此值不标 merge_pending
_ARCFACE_SIZE = 112       # ArcFace 标准输入尺寸
# ArcFace 对齐参考点（112×112 坐标系）
_ARCFACE_REF = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                         [56.0252, 71.7366], [41.5493, 92.3655],
                         [70.7299, 92.2041]], dtype=np.float32)

def _get_face_recognizer():
    """单例加载 ArcFace ONNX 模型。模型缺失返回 None（识别降级）。"""
    global _face_recognizer
    if _face_recognizer is None:
        with _onnx_lock:
            if _face_recognizer is None:
                import os
                _model = Path(__file__).parent / 'face_recognizer.onnx'
                if _model.exists() and _model.stat().st_size > 100_000:
                    import onnxruntime as ort
                    # 固定 CPU：此路径非主线（实际特征来自 buffalo_s），避免触发 CUDA 加载
                    _face_recognizer = ort.InferenceSession(
                        str(_model), providers=['CPUExecutionProvider'])
    return _face_recognizer


def _align_face(image_rgb, lm, size=_ARCFACE_SIZE):
    """用 MediaPipe 5 点(左眼外33/右眼外263/鼻1/嘴61/下巴199)做仿射对齐到 112×112。"""
    import cv2, numpy as np
    if not lm or len(lm) < 200:
        # landmark 不足，退回中心 crop
        h, w = image_rgb.shape[:2]
        s = min(h, w, size)
        y0 = max(0, (h - s) // 2); x0 = max(0, (w - s) // 2)
        crop = image_rgb[y0:y0+s, x0:x0+s]
        return cv2.resize(crop, (size, size))
    H, W = image_rgb.shape[:2]
    src = np.array([
        [lm[33][0] * W, lm[33][1] * H],   # 左眼外
        [lm[263][0] * W, lm[263][1] * H], # 右眼外
        [lm[1][0] * W, lm[1][1] * H],     # 鼻尖
        [lm[61][0] * W, lm[61][1] * H],   # 左嘴角
        [lm[199][0] * W, lm[199][1] * H], # 下巴
    ], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, _ARCFACE_REF)
    if M is None:
        h, w = image_rgb.shape[:2]
        s = min(h, w, size)
        y0 = max(0, (h - s) // 2); x0 = max(0, (w - s) // 2)
        crop = image_rgb[y0:y0+s, x0:x0+s]
        return cv2.resize(crop, (size, size))
    aligned = cv2.warpAffine(image_rgb, M, (size, size), borderValue=0)
    return aligned

def _embed_face(session, aligned_rgb) -> 'np.ndarray | None':
    """ArcFace ONNX 推理，返回 512 维 L2 归一化向量。"""
    import numpy as np
    if session is None or aligned_rgb is None:
        return None
    try:
        # ArcFace 标准：BGR, (1,3,112,112), (img-127.5)/127.5
        import cv2
        bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
        blob = (bgr.astype(np.float32) - 127.5) / 127.5
        blob = blob.transpose(2, 0, 1)[np.newaxis]  # (1,3,112,112)
        inp = session.get_inputs()[0].name
        out = session.run(None, {inp: blob})[0]
        emb = out[0].astype(np.float32)
        n = np.linalg.norm(emb)
        if n > 0:
            emb = emb / n
        return emb
    except Exception:
        return None

# ── 全局数据库：D:/0_camera/_tg_global/（跨目录，跟照片放一起方便备份）──



















# ── 相册索引（_tg_global/albums.json）── 跨目录打通 ──────────────



# ── 相册根目录配置（~/.tgphoto/roots.json，固定位置，独立于 _global_root）──



# ── 相册状态标识（手动设定，跨会话持久）────────────────
# 两种状态：
#   'tidied'   = 已整理（内容整理过，仍会浏览）
#   'archived' = 已归档（终态：只剩精华 ARW + 全部 HIF/HEIC/JPG，不再浏览，
#                设置时删除 preview_full 缓存释放空间）
# 状态由用户在主页手动切换，存全局 archived.json（与全局人物库同目录）。




# ── 缩略图预加载模式（全局开关）────────────────────────
# 'auto' = 按相册状态：无标记自动预生成；tidied/archived 不预生成
# 'on'   = 始终自动预生成；'off' = 从不自动预生成
# 用户可在界面手动切换；存 archived.json 的 pregen 字段。





# ── 相册状态 → 文件夹后缀（重命名标注）────────────────
# 已归档 → 文件夹名加 _archive（沿用用户已有命名习惯）
# 已整理 → 文件夹名加 _tidied



# ── 照片文件夹检测（相册发现）──────────────────────────
def _count_photos(dirpath: Path) -> int:
    """统计目录内直接含有的预览照片数量（不递归）。"""
    try:
        return sum(1 for f in dirpath.iterdir()
                   if f.is_file() and f.suffix in PREVIEW_EXTS and is_real_photo(f))
    except OSError:
        return 0

def _album_count_and_cover(dirpath: Path) -> tuple:
    """递归统计相册照片数并取首张封面（可跨任意深度）。

    跳过 SKIP_DIRS 与隐藏/下划线目录；按文件名过滤 mac 资源叉等小文件，
    不做 stat（快，实测与 stat 结果一致）。返回 (count, cover_path)。"""
    count = 0
    cover = ''
    try:
        for dp, dirnames, filenames in os.walk(dirpath):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS and not x.startswith(('_', '.'))]
            for fn in filenames:
                if fn.startswith(('._', '.__')):
                    continue
                if fn.lower().endswith(('.jpg', '.jpeg', '.hif', '.heic')):
                    if not cover:
                        cover = str(Path(dp) / fn)
                    count += 1
    except OSError:
        pass
    return count, cover

def _first_photo(dirpath: Path) -> Path | None:
    """返回目录内第一张预览照片路径（按文件名排序）。"""
    try:
        for f in sorted(dirpath.iterdir()):
            if f.is_file() and f.suffix in PREVIEW_EXTS and is_real_photo(f):
                return f
    except OSError:
        return None

def _is_photo_folder(dirpath: Path) -> bool:
    """判断子目录是否符合相册要求：已有 _tg_cache 标记，或含预览照片（递归）。"""
    if not dirpath.is_dir():
        return False
    if (dirpath / '_tg_cache' / 'state.json').exists():
        return True
    return _album_count_and_cover(dirpath)[0] > 0

def _all_albums() -> tuple:
    """跨所有已配置相册根目录聚合索引。返回 (roots, albums)。"""
    roots = _load_roots()
    albums = []
    for r in roots:
        rp = Path(r)
        if not rp.is_dir():
            continue
        albums.extend(_build_album_index(rp))
    return roots, albums

ALBUM_CACHE_TTL = 300  # 相册索引缓存秒数（避免大相册根每次首页都全量重扫）

def _rebuild_albums(rlist) -> list:
    """对一组相册根目录重建索引（全量扫描）。"""
    albums = []
    for r in rlist:
        rp = Path(r)
        if rp.is_dir():
            albums.extend(_build_album_index(rp))
    return albums

def _save_album_cache(albums) -> None:
    _save_albums({'version': 2, 'scanned_at': datetime.now().timestamp(), 'albums': albums})

def _cached_albums(rlist) -> list | None:
    """返回新鲜缓存索引；无/过期返回 None（调用方重建）。"""
    cached = _load_albums()
    ts = cached.get('scanned_at') or 0
    if cached.get('albums') and (datetime.now().timestamp() - ts) < ALBUM_CACHE_TTL:
        return cached['albums']
    return None

_album_refresh_lock = threading.Lock()
_album_refresh_busy = False

def _refresh_albums_async(rlist) -> None:
    """后台重新构建相册索引并写缓存（同一时刻只跑一个），供主页先展示旧缓存。"""
    global _album_refresh_busy
    with _album_refresh_lock:
        if _album_refresh_busy:
            return
        _album_refresh_busy = True

    def run():
        global _album_refresh_busy
        try:
            albums = _rebuild_albums(rlist)
            _save_album_cache(albums)
        except Exception:
            pass
        finally:
            with _album_refresh_lock:
                _album_refresh_busy = False
    threading.Thread(target=run, daemon=True).start()

def _is_album_root(path: Path) -> bool:
    """检测是否是相册根目录（含多个相册子目录）。"""
    if not path.is_dir():
        return False
    # 含 _tg_global 说明是根目录
    if (path / '_tg_global').is_dir():
        return True
    # 含 2+ 个带 _tg_cache/state.json 的子目录
    count = 0
    for d in path.iterdir():
        if not d.is_dir() or d.name.startswith('_') or d.name.startswith('.'):
            continue
        if (d / '_tg_cache' / 'state.json').exists() or (d / '_tg_cache').is_dir():
            count += 1
            if count >= 2:
                return True
    return False

# 相册文件夹名前缀数字段（年.月.日 / 年-月-日），用于自然排序与日期显示
_NUM_PREFIX_RE = re.compile(r'^(\d+)(?:[.\-](\d+))?(?:[.\-](\d+))?')

def _album_sort_key(path: Path):
    """按文件夹名前缀数字自然排序：26.1 < 26.2 < ... < 26.10 < 26.11。
    无数字前缀的目录按名字排最后。返回 (0, [y,m,d]) 或 (1, [name])。"""
    m = _NUM_PREFIX_RE.match(path.name)
    if m:
        return (0, [int(g) for g in m.groups() if g])
    return (1, [path.name])

def _album_date_str(name: str) -> str:
    """取文件夹名前缀数字段作日期（26.9.12上海... → '26.9.12'）；无则回退旧逻辑。"""
    m = _NUM_PREFIX_RE.match(name)
    if m:
        return m.group(0)
    return name.split(' ')[0] if ' ' in name else name[:10]

def _build_album_index(root: Path) -> list:
    """遍历 root 下的子目录，构建相册索引。
    有 _tg_cache/state.json 的读元数据；未扫过的目录快速直扫（计数+封面）。
    跳过不含照片的目录。按文件夹名前缀数字（时间）自然排序。"""
    import time as _t
    folder_states = _load_folder_states()
    albums = []
    for d in sorted(root.iterdir(), key=_album_sort_key):
        if not d.is_dir() or d.name.startswith('_') or d.name.startswith('.') or d.name in SKIP_DIRS:
            continue
        state_path = d / '_tg_cache' / 'state.json'
        photo_count = 0
        cover_path = ''
        persons = set()
        roles = set()
        date_str = _album_date_str(d.name)
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding='utf-8'))
                photos = state.get('photos', {})
                photo_count = len(photos)
                if photos:
                    # 键可能是相对路径（新版）或绝对路径（旧版），统一还原为绝对路径
                    cover_path = str(_key_to_path(d, next(iter(photos.keys()))))
                for v in photos.values():
                    if v.get('person_id') is not None:
                        persons.add(v['person_id'])
                    if v.get('role_id') is not None:
                        roles.add(v['role_id'])
            except Exception:
                pass
        if photo_count == 0:
            # 未扫过的目录：递归统计（支持 DCIM/子目录等多层结构）
            photo_count, cover_path = _album_count_and_cover(d)
            if cover_path:
                try:
                    ts = datetime.fromtimestamp(Path(cover_path).stat().st_mtime)
                    date_str = ts.strftime('%Y-%m-%d')
                except OSError:
                    pass
        if cover_path and not Path(cover_path).is_file():
            # 封面路径失效（如归档/整理重命名文件夹后 state.json 里的
            # 照片绝对路径已过时；或误指向目录）：重新扫描找封面，避免封面图消失
            try:
                _, cover_path = _album_count_and_cover(d)
            except Exception:
                cover_path = ''
            if cover_path and not Path(cover_path).is_file():
                cover_path = ''
        if photo_count == 0:
            continue  # 非照片文件夹，跳过
        albums.append({
            'path': str(d), 'name': d.name, 'photo_count': photo_count,
            'date': date_str, 'persons': sorted(persons), 'roles': sorted(roles),
            'cover_path': cover_path, 'root': str(root),
            'state': folder_states.get(str(d.resolve()), ''),
        })
    return albums

# ── 全局角色库持久化（~tg_global/roles.json）── coser + 角色双维度 ──






_MERGE_SUGGEST_THRESHOLD = 0.50  # 人物对相似度 ≥ 此值才建议合并（保守，避免相似不同人）

def _compute_merge_suggestions() -> list:
    """只计算**当前目录出现**的人物对，返回合并建议（避免推荐不在本目录的无关人物）。"""
    import numpy as np
    with session.lock:
        snap = [[p for p in g] for g in session.groups]
    # 当前目录出现的 person_id 集合 + 本目录张数
    dir_pids = {}
    for g in snap:
        for p in g:
            if p.person_id is not None:
                dir_pids[p.person_id] = dir_pids.get(p.person_id, 0) + 1
    pids = sorted(dir_pids.keys())
    if len(pids) < 2:
        return []
    with _persons_lock:
        persons = _load_persons()
    protos = {}
    for pid in pids:
        key = str(pid)
        if key in persons['persons']:
            pdata = persons['persons'][key]
            pr = _person_proto(pdata)
            if pr is not None:
                import numpy as np
                protos[pid] = np.asarray(pr, dtype=np.float32)
    suggestions = []
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            a, b = pids[i], pids[j]
            if a not in protos or b not in protos:
                continue
            best_sim = _cosine_sim(protos[a], protos[b])
            if best_sim >= _MERGE_SUGGEST_THRESHOLD:
                # 本目录张数小的合并到大的
                ca, cb = dir_pids[a], dir_pids[b]
                src, dst = (a, b) if ca <= cb else (b, a)
                suggestions.append({
                    'src_id': int(src), 'dst_id': int(dst), 'similarity': round(best_sim, 3),
                    'src_count': dir_pids[src],
                    'dst_count': dir_pids[dst],
                    'src_name': persons['persons'].get(str(src), {}).get('name', ''),
                    'dst_name': persons['persons'].get(str(dst), {}).get('name', ''),
                })
    suggestions.sort(key=lambda x: -x['similarity'])
    return suggestions

# ── 人物识别 v3：文件夹内批量聚类 + prototype 质心匹配 ────────────
# 设计对齐行业方案：批量聚类（非在线逐张）、人物存归一化质心、已确认/未确认分离。
# 流程：扫描时收集全部 face embedding → sklearn HAC 一次性聚类 → 每簇一个"人物候选" →
#       小簇（<3 张脸，多为路人/模糊脸）不建人物 → 簇质心与全局 confirmed 人物 prototype 匹配 →
#       sim≥0.55 自动归并 / 0.45~0.55 待确认候选(merge_pending) / <0.45 新建未确认人物。

_CLUSTER_DIST = 0.62       # HAC cosine 距离阈值（sim≥0.38 视为同一人；buffalo_l 类内更紧凑，
                           # 放宽边界以减少同人拆成多簇——用户报告"几个人拆出几十个"）
_MIN_CLUSTER = 3           # 簇最小脸数（小于则视为路人，不建人物）
_AUTO_MERGE_SIM = 0.50     # 簇质心与全局 confirmed 人物 ≥ 此值 → 自动归并
_PENDING_SIM = 0.42        # ≥ 此值但 < AUTO → 待确认候选
_PENDING_DEDUP_SIM = 0.48  # 未确认人物跨文件夹去重阈值（同人复用既有待确认簇，避免泛滥）

_FACE_MIN_DET = 0.20    # 聚类用：脸检测置信度下限（过滤误检）
_FACE_MIN_AREA = 0.004  # 聚类用：脸占图像面积下限（过滤背景路人/极小脸）

def _extract_all_faces(root, photos) -> list:
    """收集全部人脸 embedding（供聚类）。优先命中 faces.json 缓存（免解码免检测），
    未命中则现场检测并回填 _face_data + 落盘。返回 [(photo, face, emb_norm), ...]。"""
    import numpy as np
    root_p = Path(root).resolve() if root else None
    faces_map = _load_faces(root_p) if root_p else {}
    faces_dirty = False
    current_paths = set()
    rows = []
    _task_phase('人脸检测/特征提取', len(photos), 0)
    for _idx, p in enumerate(photos):
        _task_tick(_idx)
        fkey = _rel_key(root_p, p.preview) if root_p else str(p.preview)
        current_paths.add(fkey)
        faces = getattr(p, '_face_data', None) or []
        if not faces:
            sig = _photo_sig(p.preview)
            cached = faces_map.get(fkey) if sig else None
            if cached and cached.get('sig') == sig and cached.get('faces') is not None:
                # 空列表也视为有效缓存（该照片确无人脸），避免每次重检
                faces = [_face_from_json(f) for f in cached['faces']]
                p._face_data = list(faces)
            else:
                # 现场检测并回填，供后续评分复用
                try:
                    image = _load_score_image(root_p, p)
                    if image is not None:
                        small = _resize_long(image, _FACE_LONG)
                        faces = _detect_faces(small)
                        p._face_data = list(faces)
                        faces_map[fkey] = {
                            'sig': sig, 'faces': [_face_to_json(f) for f in faces]}
                        faces_dirty = True
                except Exception:
                    faces = []
        for face in faces:
            # 脸质量过滤：跳过低置信/极小脸（减少路人噪音对聚类的影响）
            if face.get('det_score', 1.0) < _FACE_MIN_DET:
                continue
            if face.get('area', 0.0) < _FACE_MIN_AREA:
                continue
            e = face.get('embedding')
            if e is None:
                continue
            arr = np.asarray(e, dtype=np.float32)
            n = np.linalg.norm(arr)
            if n > 0:
                arr = arr / n
            rows.append((p, face, arr))
    if faces_dirty and root_p:
        pruned = {k: v for k, v in faces_map.items() if k in current_paths}
        _save_faces(root_p, pruned)
    return rows

def _hac_cluster(X, dist_thr=_CLUSTER_DIST) -> list:
    """对 embedding 矩阵做层次聚类，返回每行的簇标签。sklearn 缺失时退回贪心最近邻聚类。"""
    import numpy as np
    try:
        from sklearn.cluster import AgglomerativeClustering
        model = AgglomerativeClustering(n_clusters=None, metric='cosine',
                                        linkage='average', distance_threshold=dist_thr)
        labels = model.fit_predict(X)
        return list(labels)
    except Exception:
        # 贪心：按行序，与已建簇任一成员 sim≥dist_thr 归入，否则新建簇
        labels = []
        clusters = []
        for i in range(len(X)):
            placed = None
            for ci, cl in enumerate(clusters):
                if any(_cosine_sim(X[i], X[j]) >= dist_thr for j in cl):
                    placed = ci; break
            if placed is None:
                clusters.append([i]); labels.append(len(clusters) - 1)
            else:
                clusters[placed].append(i); labels.append(placed)
        return labels

def _prototype_of(embs) -> 'np.ndarray | None':
    """一组 embedding 的归一化质心。"""
    import numpy as np
    if not embs:
        return None
    arr = np.asarray(embs, dtype=np.float32)
    proto = arr.mean(axis=0)
    n = np.linalg.norm(proto)
    if n > 0:
        return (proto / n).astype(np.float32)
    return None

def _manual_person_embeddings(photos) -> list:
    """手动新建/指定人物时，为所选照片的主要人脸提取 embedding（供后续自动识别/合并）。
    返回 list[list[float]]；没有人脸或失败返回 []（不抛异常，照片归属仍会保存）。
    优先用 faces 缓存；未命中时现场检测并回填缓存，行为与 _extract_all_faces 一致。"""
    out = []
    root_p = Path(session.scan_root).resolve() if session.scan_root else None
    if root_p is None:
        return out
    try:
        faces_map = _load_faces(root_p)
    except Exception:
        faces_map = {}
    dirty = False
    for p in photos:
        try:
            fkey = _rel_key(root_p, p.preview)
            faces = getattr(p, '_face_data', None)
            if faces is None:
                sig = _photo_sig(p.preview)
                cached = faces_map.get(fkey) if sig else None
                if cached and cached.get('sig') == sig and cached.get('faces') is not None:
                    faces = [_face_from_json(f) for f in cached['faces']]
                    p._face_data = list(faces)
                else:
                    image = _load_score_image(root_p, p)
                    if image is None:
                        continue
                    faces = _detect_faces(_resize_long(image, _FACE_LONG))
                    p._face_data = list(faces)
                    faces_map[fkey] = {'sig': sig, 'faces': [_face_to_json(f) for f in faces]}
                    dirty = True
            best = None
            for f in (faces or []):
                if f.get('det_score', 1.0) < _FACE_MIN_DET or f.get('area', 0.0) < _FACE_MIN_AREA:
                    continue
                e = f.get('embedding')
                if e is None:
                    continue
                if best is None or f.get('area', 0.0) > best[0]:
                    best = (f.get('area', 0.0), e)
            if best is not None:
                out.append([float(x) for x in best[1]])
        except Exception:
            continue
    if dirty:
        try:
            _save_faces(root_p, faces_map)
        except Exception:
            pass
    return out


def _iter_album_person_photos(pid: int | None = None):
    """遍历已登记相册 state.json 中的人物照片（相对键→真实绝对路径；跳过已不存在的文件）。
    pid 给定时仅返回该人物（主脸或合照参与者）。yield (album, Path, rec, pids)。"""
    for alb in _load_albums().get('albums', []):
        try:
            root = Path(alb.get('path', ''))
            if not root.is_dir():
                continue
            state = load_state(str(root))
            for key, rec in state.items():
                if not isinstance(rec, dict):
                    continue
                pids = set()
                if rec.get('person_id') is not None:
                    pids.add(rec['person_id'])
                for gp in (rec.get('group_pids') or []):
                    pids.add(gp)
                if pid is not None and pid not in pids:
                    continue
                fp = _key_to_path(root, key)
                if not fp.is_file():
                    continue
                yield alb, fp, rec, pids
        except Exception:
            continue


def compute_persons(root, groups) -> dict:
    """人物识别主入口：文件夹内批量聚类 + 全局质心匹配。
    对每张照片设 person_id / merge_pending / is_group / group_pids，并把聚类结果持久化到全局库。
    返回 {'auto': 自动归并, 'pending': 待确认, 'new': 新建, 'group': 合照} 统计。"""
    import time as _t, numpy as np
    t0 = _t.time()
    photos = [p for g in groups for p in g]
    rows = _extract_all_faces(root, photos)
    stats = {'auto': 0, 'pending': 0, 'new': 0, 'group': 0}
    if not rows:
        return stats
    X = np.stack([r[2] for r in rows])
    labels = _hac_cluster(X)
    # 每簇 → 全局人物（或 None=路人小簇）
    cluster_person = {}  # label -> person_id or None
    cluster_proto = {}   # label -> prototype
    cluster_pending = {} # label -> bool (待确认候选)
    n_clusters = max(labels) + 1 if labels else 0
    for c in range(n_clusters):
        idxs = [i for i, l in enumerate(labels) if l == c]
        if len(idxs) < _MIN_CLUSTER:
            cluster_person[c] = None   # 小簇：路人，不建人物
            continue
        proto = _prototype_of([X[i] for i in idxs])
        if proto is None:
            cluster_person[c] = None; continue
        cluster_proto[c] = proto
        # 与全局 confirmed 人物质心匹配
        pid, sim, _ = _match_person(proto, threshold=_PENDING_SIM)
        if pid is not None and sim >= _AUTO_MERGE_SIM:
            _update_person(pid, proto)
            cluster_person[c] = pid; cluster_pending[c] = False
            stats['auto'] += 1
        elif pid is not None:
            # 中置信待确认候选：新建未确认人物（不污染已知人物）
            new_pid = _register_person(proto, confirmed=False)
            cluster_person[c] = new_pid; cluster_pending[c] = True
            stats['pending'] += 1
        else:
            # 无 confirmed 命中：先尝试匹配既有未确认人物（跨文件夹去重，同人复用待确认簇）
            upid, usim, _ = _match_person(proto, threshold=_PENDING_DEDUP_SIM, include_unconfirmed=True)
            if upid is not None:
                _update_person(upid, proto)
                cluster_person[c] = upid; cluster_pending[c] = True
                stats['pending'] += 1
            else:
                new_pid = _register_person(proto, confirmed=False)
                cluster_person[c] = new_pid; cluster_pending[c] = True
                stats['new'] += 1
    # 逐照片写回 person_id（主脸=面积最大脸所属簇）；合照=一张照片内出现 ≥2 个不同已确认人物
    from collections import defaultdict
    face_owner = []  # 每行 face 的 person_id
    for i, (p, face, _) in enumerate(rows):
        lab = labels[i]
        face_owner.append(cluster_person.get(lab))
    # 按照片聚合（保留全局行索引，供 merge_pending 查簇）
    photo_faces = defaultdict(list)  # id(p) -> [(row_idx, face, pid)]
    for i, (p, face, _) in enumerate(rows):
        photo_faces[id(p)].append((i, face, face_owner[i]))
    for p in photos:
        pf = photo_faces.get(id(p), [])
        if not pf:
            p.person_id = None; p.merge_pending = False; p.is_group = False; p.group_pids = []
            continue
        # 主脸 = 面积最大
        primary_row, primary_face, primary_pid = max(pf, key=lambda t: t[1]['area'])
        # 合照：≥2 个不同已确认人物出现在同张照片
        known = {}
        for row, f, pid in pf:
            if pid is None:
                continue
            known.setdefault(pid, 0)
            known[pid] += 1
        distinct = list(known.keys())
        if len(distinct) >= 2:
            p.person_id = primary_pid if primary_pid is not None else distinct[0]
            p.is_group = True
            p.group_pids = sorted(distinct)
            stats['group'] += 1
        else:
            p.person_id = primary_pid
            p.is_group = False
            p.group_pids = []
        # merge_pending：主脸所属簇是否为"待确认候选"
        plabel = labels[primary_row]
        p.merge_pending = bool(primary_pid is not None and cluster_pending.get(plabel, False))
    if root:
        save_state(root, groups)
    print(f"  >> 人物聚类完成 ({_t.time()-t0:.1f}s: 自动归并{stats['auto']} 待确认{stats['pending']} 新建{stats['new']} 合照{stats['group']})")
    return stats

def _photos_view_payload(snap: list, dir_str: str | None = None) -> dict:
    """照片视图的完整响应载荷：groups + persons/roles/group_total + pregen_mode。
    api_data 与 api_scan 共用同一份组装逻辑——此前 api_scan 不返回 persons/roles，
    导致从相册首页重新打开相册（走 scan）后上方分类栏不显示。

    人物计数口径：该人**出现过的所有照片**（主脸是 TA，或 TA 是合照参与者），
    这样按人物筛选时能同时看到其单人照与合照（与前端筛选逻辑一致）。"""
    pcounts, rcounts = {}, {}
    group_total = 0
    for g in snap:
        for p in g:
            if p.is_group:
                group_total += 1
            pids = set()
            if p.person_id is not None:
                pids.add(p.person_id)
            for gp in (p.group_pids or []):
                pids.add(gp)
            for pid in pids:
                pcounts[pid] = pcounts.get(pid, 0) + 1
            if p.role_id is not None:
                rcounts[p.role_id] = rcounts.get(p.role_id, 0) + 1
    persons_db = _load_persons().get('persons', {})
    roles_db = _load_roles().get('roles', {})
    # 人物：仅当前目录出现的（含本文件夹新聚类与命中的全局人物）
    persons = [{'id': pid, 'count': pcounts.get(pid, 0), 'color': _person_color(pid),
                'name': persons_db.get(str(pid), {}).get('name', ''),
                'confirmed': persons_db.get(str(pid), {}).get('confirmed', False)}
               for pid in sorted(pcounts.keys())]
    # 合照只提供总数：前端用独立「合照」开关与人物筛选正交组合，
    # 不再预组合成"含X的合照"（会与单人照混在一起、语义混乱）。
    # 角色：仅当前目录出现的
    roles = [{'id': rid, 'count': rcounts.get(rid, 0), 'color': _person_color(rid + 100),
              'name': roles_db.get(str(rid), {}).get('name', '')}
             for rid in sorted(rcounts.keys())]
    return {
        'dir': session.current_dir if dir_str is None else dir_str,
        'view': 'photos',
        'groups': [[p.to_dict() for p in g] for g in snap],
        'persons': persons, 'roles': roles, 'group_total': group_total,
        'pregen_mode': _load_pregen_mode(),
    }

def get_photo_by_id(pid: int) -> Photo | None:
    return session.photo_dict.get(pid)

def rebuild_photo_list():

    session.photo_list = []
    session.photo_dict = {}
    for g in session.groups:
        for p in g:
            session.photo_list.append(p)
            session.photo_dict[p.id] = p

class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        pass

    def _check_host(self) -> bool:
        """仅允许本机回环 Host 头，防跨源/CSRF 打本地接口。"""
        host = self.headers.get('Host', '')
        port = self.server.server_address[1]
        allowed = {f'127.0.0.1:{port}', f'localhost:{port}',
                   '127.0.0.1', 'localhost'}
        return host in allowed

    def do_GET(self):
        if not self._check_host():
            self.send_error(403); return
        try:
            p = urlparse(self.path)
            q = parse_qs(p.query)
            if p.path == '/':           return self.html_index()
            if p.path.startswith('/static/'): return self.serve_static(p.path)
            if p.path == '/api/data':   return self.api_data()
            if p.path == '/api/status': return self.api_status()
            if p.path == '/api/task':   return self._json(_task_snap())
            if p.path == '/api/log':   return self.api_log(q)
            if p.path == '/api/reload': return self.api_reload()
            if p.path == '/api/persons': return self.api_persons(q)
            if p.path == '/api/roles':   return self.api_roles(q)
            if p.path == '/api/person_photos': return self.api_person_photos(q)
            if p.path == '/api/merge_suggestions': return self.api_merge_suggestions()
            if p.path == '/api/cleanup': return self.api_cleanup()
            photo_id = q.get('id', [None])[0]
            path_str = q.get('p', [''])[0]
            if photo_id is not None:
                try:
                    photo_id = int(photo_id)
                except ValueError:
                    photo_id = None
            if p.path == '/thumb':
                return self.serve_img(photo_id, path_str, 250)
            if p.path == '/preview':
                return self.serve_img(photo_id, path_str, 1600)
            if p.path == '/preview_quick':
                return self.serve_preview_quick(photo_id)
            if p.path == '/api/debug_photo':
                return self.api_debug_photo(photo_id)
            self.send_error(404)
        except Exception as e:
            traceback.print_exc()
            self.send_error(500)

    def do_POST(self):
        if not self._check_host():
            self.send_error(403); return
        try:
            p = urlparse(self.path)
            # /api/browse 不需要读取 body
            if p.path == '/api/browse':   return self.api_browse()
            try:
                body = self._read_json()
            except Exception:
                return self._json({'ok': False, 'error': '请求体不是合法的 JSON'}, 400)
            if not isinstance(body, dict):
                return self._json({'ok': False, 'error': '请求体必须是 JSON 对象'}, 400)
            if p.path == '/api/toggle':   return self.api_toggle(body)
            if p.path == '/api/delete':   return self.api_delete(body)
            if p.path == '/api/scan':     return self.api_scan(body)
            if p.path == '/api/export':   return self.api_export(body)
            if p.path == '/api/albums':   return self.api_albums(body)
            if p.path == '/api/archive':  return self.api_archive(body)
            if p.path == '/api/pregen':   return self.api_pregen(body)
            if p.path == '/api/reassign':  return self.api_reassign(body)
            if p.path == '/api/assign_role': return self.api_assign_role(body)
            if p.path == '/api/score':     return self.api_score(body)
            if p.path == '/api/resolve_person': return self.api_resolve_person(body)
            self.send_error(404)
        except Exception as e:
            traceback.print_exc()
            self._json({'ok': False, 'error': str(e)}, 500)

    def _read_json(self):
        n = int(self.headers.get('Content-Length', 0))
        raw = self.rfile.read(n)
        for enc in ('utf-8', 'gbk', 'gb2312', 'utf-16'):
            try:
                return json.loads(raw.decode(enc))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
        return json.loads(raw.decode('utf-8', errors='replace'))

    def _json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode())

    def _html(self, text):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.end_headers()
        self.wfile.write(text.encode('utf-8'))

    def serve_static(self, path):
        """静态前端资源（web/app.js、web/app.css）：每次从磁盘读取，热更新即时生效。"""
        name = path[len('/static/'):]
        if name not in ('app.js', 'app.css'):
            self.send_error(404); return
        try:
            data = (_WEB_DIR / name).read_bytes()
        except Exception:
            self.send_error(404); return
        ctype = ('application/javascript; charset=utf-8' if name.endswith('.js')
                 else 'text/css; charset=utf-8')
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.end_headers()
        self.wfile.write(data)

    def html_index(self):
        self._html(_get_html_template())

    def api_reload(self):
        """热更新：restart=1 重启整个 Python 进程（后端代码生效）；默认只重载 HTML 模板。"""
        try:
            restart = parse_qs(urlparse(self.path).query).get('restart', ['0'])[0] == '1'
            if restart:
                self._json({'ok': True, 'restarting': True})
                def _restart():
                    import time
                    time.sleep(0.5)  # 等响应发出
                    print(">> 重启进程...")
                    os.execv(sys.executable, [sys.executable] + sys.argv)
                threading.Thread(target=_restart, daemon=True).start()
                return
            # 前端已拆为 web/{index.html,app.css,app.js}，每次请求从磁盘读取，
            # 这里只需确认文件存在（浏览器随后会 reload 拉取新文件）
            missing = [f for f in ('index.html', 'app.css', 'app.js')
                       if not (_WEB_DIR / f).exists()]
            if missing:
                self._json({'ok': False, 'error': '缺少静态文件: ' + ', '.join(missing)})
            else:
                self._json({'ok': True})
        except Exception as e:
            self._json({'ok': False, 'error': str(e)})

    def api_status(self):
        self._json({'scoring_busy': scoring_busy})

    def api_log(self, q):
        """前端日志落盘：POST/GET msg=... 存到 _tg_cache/pv_debug.log，GET 无参=读取全部"""
        logf = _cache_dir(Path(session.scan_root)) / 'pv_debug.log' if session.scan_root else None
        msg = q.get('msg', [None])[0]
        if msg:
            line = f"[{datetime.now():%H:%M:%S}] {unquote(msg)}\n"
            try:
                if logf:
                    with open(logf, 'a', encoding='utf-8') as f:
                        f.write(line)
            except Exception:
                pass
            self._json({'ok': True})
            return
        data = ''
        if logf and logf.exists():
            try:
                data = logf.read_text(encoding='utf-8')
            except Exception:
                pass
        self._json({'ok': True, 'log': data})

    def api_data(self):
        # 视图推断：view=albums 强制相册首页（"返回相册"）；否则按当前状态推断
        q = parse_qs(urlparse(self.path).query)
        force_albums = q.get('view', [''])[0] == 'albums'
        try:
            cur_is_root = bool(session.scan_root) and _is_album_root(Path(session.scan_root))
            roots = _load_roots()
            scan_is_root = bool(session.scan_root) and str(Path(session.scan_root).resolve()) in [str(Path(r).resolve()) for r in roots]
            # 相册首页：强制返回 / 当前目录是相册根 / 尚未进入具体相册（空 scan_root）
            if force_albums or cur_is_root or scan_is_root or not session.scan_root:
                # 用户要回相册首页：递增扫描代次，让进行中的相册扫描尽快让路（打断机制）；
                # 置 gen_pause 使在途照片图片生成请求快速放弃（不占 CPU 生成用户已看不到的图）
                _scan_gen_bump()
                _set_gen_pause(True)
                rlist = list(roots)
                if (cur_is_root or scan_is_root) and str(Path(session.scan_root).resolve()) not in rlist:
                    rlist.append(str(Path(session.scan_root).resolve()))
                # 主页立即响应：有缓存先用缓存（即使过期），过期再后台刷新，
                # 避免每次回主页都同步全量扫描 35 个相册（os.walk 数千文件）卡住页面。
                cached = _load_albums()
                albums = cached.get('albums') or None
                ts = cached.get('scanned_at') or 0
                if albums:
                    if (datetime.now().timestamp() - ts) >= ALBUM_CACHE_TTL:
                        _refresh_albums_async(rlist)
                else:
                    albums = _rebuild_albums(rlist)
                    _save_album_cache(albums)
                if not rlist:
                    # 首次启动：未配置任何相册根目录 → 引导页
                    return self._json({
                        'view': 'setup', 'dir': session.current_dir or '',
                        'roots': [], 'albums': [], 'persons': [], 'roles': [],
                    })
                persons_db = _load_persons().get('persons', {})
                roles_db = _load_roles().get('roles', {})
                all_pids = sorted(persons_db.keys(), key=int)
                persons = [{'id': int(pid), 'count': persons_db[pid].get('count', 0),
                            'color': _person_color(int(pid)),
                            'name': persons_db[pid].get('name', ''),
                            'confirmed': persons_db[pid].get('confirmed', False)}
                           for pid in all_pids]
                roles = [{'id': int(rid), 'count': 0,
                          'color': _person_color(int(rid) + 100),
                          'name': roles_db[str(rid)].get('name', '')}
                         for rid in sorted(roles_db.keys(), key=int)]
                return self._json({
                    'dir': session.current_dir, 'view': 'albums',
                    'roots': rlist, 'albums': albums,
                    'persons': persons, 'roles': roles,
                    'pregen_mode': _load_pregen_mode(),
                })
        except Exception:
            import traceback; traceback.print_exc()
        with session.lock:
            snap = [[p for p in g] for g in session.groups]
        payload = _photos_view_payload(snap)
        self._json(payload)

    # ── 调试：返回人脸框和骨架数据 ─────────────────
    def api_debug_photo(self, photo_id):
        if photo_id is None:
            return self._json({'ok': False})
        p = get_photo_by_id(photo_id)
        if p is None:
            return self._json({'ok': False})
        try:
            import numpy as np
            from PIL import Image as _PIL
            lm = _get_face_landmarker()
            pm = _get_pose_landmarker()
            if not lm or not pm:
                return self._json({'ok': False, 'error': 'models not loaded'})
            cache = _cache_dir(Path(session.scan_root)) / f'thumb_{p.id}.jpg' if session.scan_root else None
            if cache and cache.exists():
                pil = _PIL.open(cache).convert('RGB')
            else:
                pil = _PIL.open(p.preview).convert('RGB')
            np_img = np.array(pil, dtype=np.uint8)
            import mediapipe as mp
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_img)
            with _mp_lock:
                fr = lm.detect(mp_img)
                pr = pm.detect(mp_img)
            faces = [[{'x': p.x, 'y': p.y, 'z': p.z} for p in f] for f in fr.face_landmarks]
            poses = [[{'x': p.x, 'y': p.y, 'z': p.z} for p in pose] for pose in pr.pose_landmarks]

            return self._json({
                'ok': True, 'w': pil.width, 'h': pil.height,
                'faces': faces, 'poses': poses,
                'score': p.score, 's_sharp': p.score_sharp,
                's_exp': p.score_exp, 's_contrast': p.score_contrast, 's_face': p.score_face
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._json({'ok': False, 'error': str(e)})

    # ── 快速预览：始终生成 800px 小图 ──────────────
    def serve_preview_quick(self, photo_id):
        if photo_id is not None:
            p = get_photo_by_id(photo_id)
            if p is None: return self._placeholder()
            # 优先用缓存的缩略图（250px，签名校验，秒出）
            if session.scan_root:
                data = _read_cache_bytes(session.scan_root, p, 250)
                if data:
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            # 用户已切到主页：不现场生成（返回占位，避免占用 CPU）
            if _gen_paused():
                return self._placeholder()
            _task_detail(f'快速预览 {p.preview.name}（400px 解码中）')
            # 无缓存时生成 400px 小图（比 800px 快）；高优先级，不排队等后台预生成
            data = make_thumb(p.preview, 400, 85, priority='thumb', cancelled=_gen_paused)
            if not data: return self._placeholder()
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._placeholder()

    # ── 缩略图/预览图：优先读缓存 ──────────────────────
    def _send_jpeg(self, data: bytes):
        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'max-age=3600')
        self.end_headers()
        self.wfile.write(data)

    def serve_img(self, photo_id, path_str, size):
        import time as _time
        _t_entry = _time.time() if size > 500 else 0
        if photo_id is not None:
            p = get_photo_by_id(photo_id)
            if p is None:
                return self._placeholder()
            # 缩略图(≤500)优先读缓存；预览图(>500)从原文件生成真正高清图
            if size <= 500:
                data = _read_cache_bytes(session.scan_root, p, 250)
                if data:
                    return self._send_jpeg(data)
            path = p.preview
        else:
            # 无 id 时仅允许 scan_root 子树内的路径（防穿越）
            safe = _safe_path(session.scan_root, unquote(path_str or ''))
            if (not safe or not safe.exists()):
                # 相册封面：也允许已配置相册根目录子树内的路径（跨根显示封面）
                for r in _load_roots():
                    s = _safe_path(r, unquote(path_str or ''))
                    if s and s.exists():
                        safe = s
                        break
            if not safe or not safe.exists():
                return self._placeholder()
            path = safe
            # 封面路径必须指向文件：相册无封面时前端会回退传相册目录，
            # 直接判掉，避免拿目录去解码导致 PermissionError 刷日志
            if not path.is_file():
                return self._placeholder()
            # 封面缩略图：读按路径哈希的缓存（无 id 场景，避免每次重算）
            if size <= 500:
                data = _read_cover_cache(path)
                if data:
                    return self._send_jpeg(data)
        if size <= 500:
            # 用户已切到主页：缓存未命中的照片缩略图不再现场生成（返回占位，避免占用 CPU）
            if photo_id is not None and _gen_paused():
                return self._placeholder()
            if photo_id is not None:
                # 单飞去重：同一照片同一尺寸同时只生成一次（与后台预生成共享）
                lk = _thumb_lock(p.preview, 250)
                _task_detail(f'缩略图 {p.preview.name}（按需解码 250px）')
                lk.acquire()
                try:
                    data = _read_cache_bytes(session.scan_root, p, 250)
                    if not data:
                        if _gen_paused():
                            return self._placeholder()
                        data = make_thumb(path, size, 85, priority='thumb',
                                          cancelled=_gen_paused)
                        if data:
                            try:
                                _write_cache_bytes(session.scan_root, p, 250, data)
                            except Exception:
                                pass
                finally:
                    lk.release()
            else:
                data = make_thumb(path, size)
                if data:
                    try:
                        _write_cover_cache(path, data)
                    except Exception:
                        pass
        else:
            # 预览图：HIF→按原分辨率转 JPEG（全量，放大不糊），JPG→原文件。
            # HIF 转换慢，走服务端缓存（签名校验源文件未变即复用）。
            if photo_id is not None and session.scan_root and path.suffix.upper() in ('.HIF', '.HEIC'):
                data = _read_preview_full(Path(session.scan_root), p)
                if not data:
                    # 用户已切到主页：不现场做慢速全分辨率转换
                    if _gen_paused():
                        return self._placeholder()
                    # 同一张全分辨率预览同时只解码一次（连点/重复请求去重）
                    # 优先级最高：立即抢占解码名额，不被后台预生成/其它缩略图阻塞
                    lk = _thumb_lock(p.preview, 9999)
                    _task_detail(f'高清预览 {p.preview.name}（全分辨率解码中…）')
                    lk.acquire()
                    try:
                        data = _read_preview_full(Path(session.scan_root), p)
                        if not data:
                            if _gen_paused():
                                return self._placeholder()
                            data = serve_image(path, priority='preview',
                                               cancelled=_gen_paused)
                            if data:
                                _write_preview_full(Path(session.scan_root), p, data)
                    finally:
                        lk.release()
            else:
                data = serve_image(path)
        if not data:
            return self._placeholder()
        if size > 500 and os.environ.get('TG_DEBUG_DECODE'):
            print(f"[srv] {_time.time():.2f} preview handler entry={_t_entry:.2f} total={_time.time()-_t_entry:.2f}s",
                  file=sys.stderr, flush=True)
        self._send_jpeg(data)

    _PLACEHOLDER = (
        b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00'
        b'\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' ",#\x1c\x1c(7),01444\x1f\'9=82<.342\xff\xdb\x00C\x01\t\t\t\x0c\x0b\x0c\x18\r\r\x182!\x1c!22222222222222222222222222222222222222222222222222\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04\x04\x00\x00\x00\x00\x00\x00\x01\x02\x03\x11\x04\x12!1\x06\x13Q\x07"aq\x142\x81\x91\xa1\xb1\xc1\xf0#$r3\x823\xb2\xe1\xd1\xff\xc4\x00\x15\x01\x01\x01\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x11\x00\x02\x01\x02\x03\x04\x05\x06\x04\x03\x00\x00\x00\x00\x00\x00\x01\x02\x03\x11\x04\x12!1\x06\x12AQ\x07"\xa1q\x13\x142\x81\x91\xa2\xb1\xc1\xf0#3\xb2\xd1r\xff\xc4\x00\x15\x01\x01\x01\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\x14\x11\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xc4\x00\x14\x11\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xd9'
    )

    def _placeholder(self):
        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Cache-Control', 'max-age=3600')
        self.end_headers()
        self.wfile.write(self._PLACEHOLDER)

    # ── 人物/角色管理 API ─────────────────────────────
    def api_persons(self, q):
        """GET /api/persons → 全局人物库（计数按各相册 state.json 的真实照片引用统计）。"""
        db = _load_persons()
        counts, checked = {}, 0
        try:
            for _alb, _fp, _rec, pids in _iter_album_person_photos():
                checked += 1
                for pid in pids:
                    counts[pid] = counts.get(pid, 0) + 1
        except Exception:
            checked = 0
        out = []
        for pid, p in sorted(db['persons'].items(), key=lambda x: int(x[0])):
            cnt = counts.get(int(pid), 0) if checked else p.get('count', 0)
            out.append({'id': int(pid), 'name': p.get('name', ''), 'count': cnt,
                        'confirmed': p.get('confirmed', False),
                        'color': _person_color(int(pid))})
        return self._json({'persons': out, 'next_id': db['next_id']})

    def api_roles(self, q):
        db = _load_roles()
        out = [{'id': int(rid), 'name': r.get('name', ''), 'color': _person_color(int(rid) + 100),
                'exemplar_count': len(r.get('exemplars', []))}
               for rid, r in sorted(db['roles'].items(), key=lambda x: int(x[0]))]
        return self._json({'roles': out, 'next_id': db['next_id']})

    def api_person_photos(self, q):
        """GET /api/person_photos?pid=1 → 跨目录返回该人物在所有相册的照片列表。
        经 load_state 归一化（相对键/相册移动改名后的旧绝对键都能还原为真实绝对路径）。"""
        pid = q.get('pid', [None])[0]
        if pid is None or str(pid).strip() == '':
            return self._json({'ok': False, 'error': 'pid required'})
        pid = self._parse_int(pid)
        if pid is None:
            return self._bad_req('pid 无效')
        results = []
        for alb, fp, rec, _pids in _iter_album_person_photos(pid):
            results.append({'path': str(fp), 'name': fp.name,
                            'album': alb.get('name') or Path(alb.get('path', '')).name,
                            'keep': rec.get('keep', False), 'star': rec.get('star', False),
                            'score': rec.get('score', 0)})
        name = _load_persons().get('persons', {}).get(str(pid), {}).get('name', '')
        return self._json({'pid': pid, 'name': name, 'photos': results, 'count': len(results)})

    def api_merge_suggestions(self):
        return self._json({'suggestions': _compute_merge_suggestions()})

    def api_cleanup(self):
        """GET /api/cleanup → 清洗全局人物库（拆分污染 person）。"""
        return self._json(cleanup_persons())

    def _bad_req(self, msg):
        return self._json({'ok': False, 'error': msg}, 400)

    def _parse_int(self, val):
        """宽松的整数 id 解析：bool / 非法字符串 / 非数字 → None。"""
        if val is None or isinstance(val, bool):
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    def _clean_name(self, raw):
        if raw is None:
            return ''
        s = raw if isinstance(raw, str) else str(raw)
        return s.strip()[:100]

    def _valid_photo_ids(self, body):
        """校验 body.ids：必须是数组；返回 (当前会话中真实存在的照片 id 列表(去重保序), 错误)。
        非数组（如字符串 "12" 会被逐字符误当成 id）、bool、无法转整数的元素一律拒绝/忽略。"""
        raw = body.get('ids', [])
        if raw is None:
            raw = []
        if not isinstance(raw, (list, tuple)):
            return [], 'ids 必须是照片 id 数组'
        out, seen = [], set()
        for x in raw:
            if isinstance(x, bool) or not isinstance(x, (int, str)):
                continue
            try:
                tid = int(x)
            except (TypeError, ValueError):
                continue
            if tid in seen:
                continue
            seen.add(tid)
            if get_photo_by_id(tid) is not None:
                out.append(tid)
        return out, None

    def api_reassign(self, body):
        """POST /api/reassign {ids, person_id, action?, target_id?, name?}"""
        action = body.get('action', 'reassign')
        if action == 'create_person':
            # 新建人物并可直接指定所选照片（ids）；只接受当前相册中真实存在的照片 id
            ids, ids_err = self._valid_photo_ids(body)
            if ids_err:
                return self._bad_req(ids_err)
            if not ids:
                return self._bad_req('请先点「✎ 指定」选中至少一张当前相册中的照片，再新建人物并指定')
            name = self._clean_name(body.get('name'))
            with _persons_lock:
                persons = _load_persons()
                pid = persons['next_id']
                # 与 v4 人物结构统一；手动新建即确认（清理人物库不会误删）
                persons['persons'][str(pid)] = {'embeddings': [], 'count': 0,
                    'exemplar': '', 'name': name, 'confirmed': True, 'prototype': None}
                persons['next_id'] = pid + 1
                _save_persons(persons)
            assigned = self._assign_person(ids, pid)
            if assigned == 0:
                # 回滚：一张都没指定成功时不留下空人物（否则它不可见且永远占编号）
                with _persons_lock:
                    persons = _load_persons()
                    persons['persons'].pop(str(pid), None)
                    _save_persons(persons)
                return self._bad_req('所选照片不在当前相册中，未创建人物')
            return self._json({'ok': True, 'id': pid, 'count': assigned})
        if action == 'rename':
            pid = self._parse_int(body.get('id'))
            if pid is None:
                return self._bad_req('人物 id 无效')
            if str(pid) not in _load_persons().get('persons', {}):
                return self._bad_req('人物不存在，可能已被清理或删除')
            _rename_person(pid, self._clean_name(body.get('name')))
            return self._json({'ok': True})
        if action == 'merge':
            src = self._parse_int(body.get('id'))
            dst = self._parse_int(body.get('target_id'))
            if src is None or dst is None:
                return self._bad_req('合并需要有效的 id 与 target_id')
            if src == dst:
                return self._bad_req('不能把人物合并到自身')
            persons = _load_persons().get('persons', {})
            if str(src) not in persons:
                return self._bad_req('源人物不存在，可能已被清理或合并')
            if str(dst) not in persons:
                return self._bad_req('目标人物不存在，可能已被清理或合并')
            # 方向：把 id（源）合并到 target_id（目标），目标人物保留
            ok = _merge_persons(src, dst)
            if not ok:
                return self._bad_req('合并失败：人物不存在或数据异常')
            return self._json({'ok': True})
        if action == 'delete':
            pid = self._parse_int(body.get('id'))
            if pid is None:
                return self._bad_req('人物 id 无效')
            with _persons_lock:
                persons = _load_persons()
                if str(pid) not in persons['persons']:
                    return self._bad_req('人物不存在')
                persons['persons'].pop(str(pid), None)
                _save_persons(persons)
            with session.lock:
                for g in session.groups:
                    for p in g:
                        if p.person_id == pid:
                            p.person_id = None
                        gp = sorted({x for x in (p.group_pids or []) if x != pid})
                        p.group_pids = gp
                        if p.is_group and len(gp) < 2:
                            p.is_group = False
                save_state(session.scan_root, session.groups)
            return self._json({'ok': True})
        # 默认：批量改 person_id
        ids, ids_err = self._valid_photo_ids(body)
        if ids_err:
            return self._bad_req(ids_err)
        raw_ids = body.get('ids')
        if isinstance(raw_ids, (list, tuple)) and raw_ids and not ids:
            return self._bad_req('所选照片不在当前相册中')
        pid = body.get('person_id')
        if pid is not None:
            pid = self._parse_int(pid)
            if pid is None:
                return self._bad_req('person_id 无效')
            if str(pid) not in _load_persons().get('persons', {}):
                return self._bad_req('人物不存在，可能已被清理或删除')
        if not ids:
            return self._json({'ok': True, 'count': 0})
        assigned = self._assign_person(ids, pid)
        return self._json({'ok': True, 'count': assigned})

    def _assign_person(self, ids, pid):
        """把照片（按当前会话 id）指定给 pid；pid=None 表示清除归属。
        指定后从人脸特征更新该人物（新建人物因此能被后续自动识别复用）。返回实际赋值张数。"""
        if pid is not None:
            with _persons_lock:
                if str(pid) not in _load_persons().get('persons', {}):
                    return 0
        assigned_photos = []
        with session.lock:
            for tid in ids:
                try:
                    p = get_photo_by_id(int(tid))
                except (TypeError, ValueError):
                    p = None
                if p:
                    p.person_id = pid
                    if pid is not None:
                        p.merge_pending = False
                    assigned_photos.append(p)
            save_state(session.scan_root, session.groups)
        if pid is not None and assigned_photos:
            try:
                for emb in _manual_person_embeddings(assigned_photos):
                    _update_person(pid, emb)
            except Exception:
                traceback.print_exc()
        return len(assigned_photos)

    def api_assign_role(self, body):
        """POST /api/assign_role {ids: [photo_id...], role_id: int|null, action?, name?}"""
        action = body.get('action', 'assign')
        if action == 'create':
            ids, ids_err = self._valid_photo_ids(body)
            if ids_err:
                return self._bad_req(ids_err)
            if not ids:
                return self._bad_req('请先点「✎ 指定」选中至少一张当前相册中的照片，再新建角色并指定')
            name = self._clean_name(body.get('name'))
            with _persons_lock:
                roles = _load_roles()
                rid = roles['next_id']
                roles['roles'][str(rid)] = {'name': name, 'exemplars': [], 'color': _person_color(rid + 100)}
                roles['next_id'] = rid + 1
                _save_roles(roles)
            # 复用角色指定逻辑（同时写入 exemplars 与 photos.role_id）
            return self._api_assign_role_impl({'ids': ids, 'role_id': rid})
        if action == 'rename':
            rid = self._parse_int(body.get('id'))
            if rid is None:
                return self._bad_req('角色 id 无效')
            if str(rid) not in _load_roles().get('roles', {}):
                return self._bad_req('角色不存在')
            _rename_role(rid, self._clean_name(body.get('name')))
            return self._json({'ok': True})
        if action == 'delete':
            rid = self._parse_int(body.get('id'))
            if rid is None:
                return self._bad_req('角色 id 无效')
            with _persons_lock:
                roles = _load_roles()
                if str(rid) not in roles['roles']:
                    return self._bad_req('角色不存在')
                roles['roles'].pop(str(rid), None)
                _save_roles(roles)
            with session.lock:
                for g in session.groups:
                    for p in g:
                        if p.role_id == rid:
                            p.role_id = None
                save_state(session.scan_root, session.groups)
            return self._json({'ok': True})
        return self._api_assign_role_impl(body)

    def _api_assign_role_impl(self, body):
        ids, ids_err = self._valid_photo_ids(body)
        if ids_err:
            return self._bad_req(ids_err)
        raw_ids = body.get('ids')
        if isinstance(raw_ids, (list, tuple)) and raw_ids and not ids:
            return self._bad_req('所选照片不在当前相册中')
        rid = body.get('role_id')
        if rid is not None:
            rid = self._parse_int(rid)
            if rid is None:
                return self._bad_req('role_id 无效')
            if str(rid) not in _load_roles().get('roles', {}):
                return self._bad_req('角色不存在，可能已被删除')
        assigned = 0
        with session.lock:
            for tid in ids:
                p = get_photo_by_id(tid)
                if p:
                    p.role_id = rid
                    assigned += 1
                    # 标注 exemplar（存路径供角色识别用）
                    if rid is not None:
                        with _persons_lock:
                            roles = _load_roles()
                            rk = str(rid)
                            if rk in roles['roles']:
                                exs = roles['roles'][rk].setdefault('exemplars', [])
                                ppath = str(p.preview)
                                if ppath not in exs:
                                    exs.append(ppath)
                                    if len(exs) > 10:
                                        exs[:] = exs[-10:]
                                _save_roles(roles)
            save_state(session.scan_root, session.groups)
        return self._json({'ok': True, 'count': assigned, 'id': rid})

    def api_toggle(self, body):
        # 严格布尔且必须显式给出：字符串 "false"/"0" 等既不能当 True 选中，也不能
        # 静默当 False 把原本选中的照片取消选中——直接拒绝（400），状态不变。
        keep = body.get('keep')
        if not isinstance(keep, bool):
            return self._bad_req('keep 必须是布尔值 true 或 false')
        pid = body.get('id')
        with session.lock:
            if pid is not None:
                pid = self._parse_int(pid)
                if pid is None:
                    return self._bad_req('照片 id 无效')
                p = get_photo_by_id(pid)
                if p:
                    p.keep = keep
                    save_state(session.scan_root, session.groups)
                    return self._json({'ok': True})
            path = body.get('path')
            if path:
                for g in session.groups:
                    for p in g:
                        if str(p.preview) == path:
                            p.keep = keep
                            save_state(session.scan_root, session.groups)
                            return self._json({'ok': True})
        self._json({'ok': False}, 404)

    def api_scan(self, body):
        global _global_root_cache
        directory = body.get('directory', '')
        if (not isinstance(directory, str) or not directory
                or not Path(directory).is_absolute() or not Path(directory).is_dir()):
            return self._json({'ok': False, 'error': '目录不存在或非绝对路径'}, 400)
        session.scan_root = str(Path(directory).resolve())
        session.current_dir = str(Path(directory).resolve())
        _global_root_cache = None  # 重置缓存以适配新根
        # 相册根目录：已配置的根或旧启发式识别为根 → 只建索引（前端用 /api/data 拿 persons/roles）
        root_resolved = str(Path(directory).resolve())
        if root_resolved in [str(Path(r).resolve()) for r in _load_roots()] or _is_album_root(Path(directory)):
            session.groups = []
            self._json({'ok': True, 'dir': session.current_dir, 'view': 'albums',
                        'groups': [], 'albums': _build_album_index(Path(directory))})
            return
        # 相册子目录：可打断 + 串行扫描。先递增代次让在途扫描（含评分/缓存线程）失效，
        # 再等前一个 scan 线程完全退出（防并发 id 冲突），期间主页请求仍可立即响应。
        my_gen = _scan_gen_bump()
        with _scan_run_lock:
            result = scan(directory)
        if _scan_gen_stale(my_gen):
            # 已被主页/新相册请求取消：保留已扫磁盘缓存，但不发布半成品数据
            _set_gen_pause(True)  # 用户已切走：在途图片生成也停止
            return self._json({'ok': True, 'cancelled': True, 'dir': session.current_dir,
                               'view': 'photos', 'groups': []})
        with session.lock:
            session.groups = result
            rebuild_photo_list()
        _set_gen_pause(False)  # 新相册浏览开始：恢复图片生成请求
        # 后台自动预生成缩略图（可打断）：仅无整理/归档标记的相册默认预热，
        # tidied/archived 相册不自动加载（省资源）；全局开关可覆盖（_should_pregen）。
        # 代次必须在启动线程前固定（my_gen），否则线程调度延迟期间用户已 bump。
        if _should_pregen(directory):
            try:
                root_s = str(Path(session.scan_root).resolve())
                photos_flat = [p for g in session.groups for p in g]
                pregen_gen = my_gen
                def _bg_pregen():
                    try:
                        pregenerate_cache(root_s, photos_flat, gen=pregen_gen)
                    except Exception as e:
                        print(f"  >> 后台缩略图预生成异常: {e}")
                threading.Thread(target=_bg_pregen, daemon=True).start()
            except Exception:
                pass
        # 与 api_data 共用同一份载荷：包含 persons/roles/group_total，
        # 否则从相册首页打开相册后上方分类栏不显示（此前 api_scan 缺这些字段）。
        with session.lock:
            snap = [[p for p in g] for g in session.groups]
        payload = _photos_view_payload(snap)
        self._json({'ok': True, **payload})

    def api_score(self, body):
        """手动触发评分/分类。tasks 控制执行内容（可独立开关）：
        'cache'   缩略图/预览缓存预热
        'score'   连拍分组 + 质量评分（清晰度/曝光/对比度/人脸）
        'persons' 人物识别聚类（compute_persons）
        'roles'   角色自动归类
        缺省执行全部。body.dims 限定评分维度子集。"""
        global scoring_busy
        if scoring_busy:
            return self._json({'ok': False, 'error': '任务进行中'})
        if not session.groups:
            return self._json({'ok': False, 'error': '没有照片'})
        # 校验 dims：只保留合法维度，空则默认全开
        raw_dims = body.get('dims') or []
        dims = [d for d in raw_dims if d in _ALL_DIMS]
        if not dims:
            dims = list(_ALL_DIMS)
        # 任务开关：缺省全部
        raw_tasks = body.get('tasks') or ['cache', 'score', 'persons', 'roles']
        tasks = set(t for t in raw_tasks if t in ('cache', 'score', 'persons', 'roles'))
        if not tasks:
            return self._json({'ok': False, 'error': '至少选择一个任务（cache/score/persons/roles）'})
        run_cache = 'cache' in tasks
        run_score = 'score' in tasks
        run_persons = 'persons' in tasks
        run_roles = 'roles' in tasks
        scoring_busy = True
        root_s = str(Path(session.scan_root).resolve()) if session.scan_root else ''
        photos_flat = [p for g in session.groups for p in g]
        # 代次在主线程固定：用户触发后立即点主页，线程启动前 bump 已发生，
        # 线程内再 take() 会取到新代次导致任务永不失效。
        score_gen = _scan_gen_take()
        def _bg_score():
            global scoring_busy
            my_gen = score_gen
            task_name = ('人物识别' if tasks & {'persons', 'roles'} and not run_score and not run_cache
                         else ('生成缩略图' if tasks == {'cache'} else '评分任务'))
            tid = _task_begin(task_name, f'{task_name}：{len(photos_flat)} 张照片')
            try:
                if run_cache:
                    pregenerate_cache(root_s, photos_flat, gen=my_gen)
                if run_score:
                    if _scan_gen_stale(my_gen): _task_end('已取消', tid=tid); return
                    compute_subbursts(root_s, session.groups)
                if run_persons:
                    if _scan_gen_stale(my_gen): _task_end('已取消', tid=tid); return
                    compute_persons(root_s, session.groups)          # 批量聚类人物 + 全局质心匹配
                if run_score:
                    if _scan_gen_stale(my_gen): _task_end('已取消', tid=tid); return
                    score_groups(root_s, session.groups, dims=dims)  # 质量评分（闭眼基线用 person_id）
                if run_roles:
                    if _scan_gen_stale(my_gen): _task_end('已取消', tid=tid); return
                    compute_roles(root_s, session.groups)
                if _scan_gen_stale(my_gen):
                    _task_end('已取消', tid=tid); return
                _task_end(f'{task_name}完成', tid=tid)
            except Exception as e:
                print(f"  >> 后台任务异常: {e}")
                _task_end('任务失败', err=str(e), tid=tid)
            finally:
                scoring_busy = False
        threading.Thread(target=_bg_score, daemon=True).start()
        self._json({'ok': True, 'dims': dims, 'tasks': sorted(tasks)})

    def _get_local_person_embeddings(self, local_pid: int) -> list:
        """取某未确认人物（局部 person）在本文件夹内的代表 embedding。
        优先用全局库的 prototype，落空则从照片重新识别。"""
        import numpy as np
        # 全局库 prototype
        with _persons_lock:
            persons = _load_persons()
            pdata = persons.get('persons', {}).get(str(local_pid))
        if pdata:
            proto = pdata.get('prototype')
            if proto:
                return [np.asarray(proto, dtype=np.float32)]
        # 从照片重新识别
        embs = []
        for g in session.groups:
            for p in g:
                if p.person_id == local_pid:
                    try:
                        image = _load_score_image(session.scan_root, p)
                        if image is None:
                            continue
                        small = _resize_long(image, _FACE_LONG)
                        faces = _detect_faces(small)
                        if faces:
                            primary = max(faces, key=lambda f: f['area'])
                            e = primary.get('embedding')
                            if e is not None:
                                e = np.asarray(e, dtype=np.float32)
                                n = np.linalg.norm(e)
                                if n > 0:
                                    embs.append(e / n)
                                    if len(embs) >= 4:
                                        break
                    except Exception:
                        continue
        return embs

    def api_resolve_person(self, body):
        """POST /api/resolve_person
        {local_id: <未确认人物ID>, name?: str, target_id?: int|null}
        - 无 target_id：用该人物 prototype 匹配全局 confirmed 人物，返回候选
        - 有 target_id：归并到 target_id（或命名注册），更新本文件夹照片 person_id"""
        import numpy as np
        local_id = self._parse_int(body.get('local_id'))
        if local_id is None:
            return self._bad_req('local_id 无效')
        target_raw = body.get('target_id')
        target_id = None
        if target_raw is not None:
            target_id = self._parse_int(target_raw)
            if target_id is None:
                return self._bad_req('target_id 无效')
            if target_id > 0 and str(target_id) not in _load_persons().get('persons', {}):
                return self._bad_req('目标人物不存在，可能已被清理或删除')
        name = self._clean_name(body.get('name'))
        embs = self._get_local_person_embeddings(local_id)
        if not embs:
            return self._json({'ok': False, 'error': '未找到该人物的照片或 prototype'})
        rep = embs[0]
        if target_id is None:
            # 匹配全局 confirmed，返回候选
            pid, sim, _ = _match_person(rep, threshold=_PENDING_SIM)
            candidates = []
            if pid is not None:
                persons_db = _load_persons().get('persons', {})
                candidates = [{'id': pid, 'name': persons_db.get(str(pid), {}).get('name', ''),
                               'avg_sim': round(sim, 3),
                               'confirm': sim >= _AUTO_MERGE_SIM}]
            return self._json({'ok': True, 'local_id': local_id,
                               'candidates': candidates, 'embs': len(embs)})

        # 归并：target_id>0 归并到已有全局人物；否则注册新人物（命名）
        global_pid = None
        if target_id > 0:
            global_pid = int(target_id)
            _update_person(global_pid, rep)
        else:
            global_pid = _register_person(rep, name=name, confirmed=bool(name))
            for e in embs[1:]:
                _update_person(global_pid, e)
        # 更新本文件夹所有该人物的照片 person_id
        with session.lock:
            for g in session.groups:
                for p in g:
                    if p.person_id == local_id:
                        p.person_id = global_pid
                        p.merge_pending = False
            save_state(session.scan_root, session.groups)
        return self._json({'ok': True, 'local_id': local_id,
                           'global_id': global_pid, 'name': name})

    def api_browse(self):
        import subprocess, os
        try:
            ps = [
                'powershell', '-NoProfile', '-Command',
                'Add-Type -AssemblyName System.Windows.Forms; '
                '$f=New-Object System.Windows.Forms.FolderBrowserDialog; '
                '$f.Description="选择照片目录"; '
                'if($f.ShowDialog() -eq "OK"){$f.SelectedPath}else{""}'
            ]
            r = subprocess.run(ps, capture_output=True, text=True, timeout=60)
            path = r.stdout.strip()
            if path and os.path.isdir(path):
                return self._json({'ok': True, 'path': path})
            return self._json({'ok': False, 'error': '未选择目录或已取消'})
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._json({'ok': False, 'error': str(e)})

    def api_albums(self, body):
        """POST /api/albums → 管理相册根目录。
        {action:'add', path} / {action:'remove', path} / {action:'rescan'}
        返回最新 roots + 跨根聚合的相册索引。"""
        global _global_root_cache
        action = body.get('action', '')
        roots = _load_roots()
        if action == 'add':
            raw_p = body.get('path')
            if not isinstance(raw_p, str):
                return self._bad_req('path 必须是目录路径字符串')
            p = raw_p.strip()
            if not p:
                return self._json({'ok': False, 'error': '缺少路径'})
            rp = Path(p).resolve()
            if not rp.is_dir():
                return self._json({'ok': False, 'error': '目录不存在: ' + p})
            rs = [Path(r).resolve() for r in roots]
            if rp not in rs:
                roots.append(str(rp))
                _save_roots(roots)
        elif action == 'remove':
            raw_p = body.get('path')
            if not isinstance(raw_p, str):
                return self._bad_req('path 必须是目录路径字符串')
            p = raw_p.strip()
            if not p:
                return self._bad_req('缺少路径')
            rp = Path(p).resolve()
            roots = [r for r in roots if Path(r).resolve() != rp]
            _save_roots(roots)
        elif action == 'rescan':
            pass  # 仅重建索引
        else:
            return self._json({'ok': False, 'error': '未知操作: ' + str(action)})
        _global_root_cache = None  # 根目录变化可能影响全局库位置
        albums = _rebuild_albums(roots)
        _save_album_cache(albums)
        return self._json({'ok': True, 'roots': roots, 'albums': albums})

    def api_archive(self, body):
        """POST /api/archive {path, state} → 手动设定相册状态，并自动重命名文件夹标注。
        state: 'archived'(已归档, 后缀 _archive) | 'tidied'(已整理, 后缀 _tidied) | ''(清除, 移除后缀)。
        设为 archived 时：互斥清除 tidied（移除 _tidied 后缀），删除 preview_full 缓存（保留 thumb）。
        设为 tidied 时：若文件夹已带 _archive 后缀则拒绝（须先取消归档）。
        返回最新跨根相册索引（带 state 字段）。"""
        raw_p = body.get('path')
        if not isinstance(raw_p, str):
            return self._bad_req('path 必须是目录路径字符串')
        p = raw_p.strip()
        if not p:
            return self._json({'ok': False, 'error': '缺少路径'})
        rp = Path(p).resolve()
        state = body.get('state', '')
        if state not in ('archived', 'tidied', ''):
            return self._json({'ok': False, 'error': '未知状态: ' + str(state)})
        old_key = str(rp)
        states = _load_folder_states()
        try:
            if state == 'archived':
                # 互斥：先移除 _tidied 后缀，再加 _archive
                removed = _rename_remove_suffix(rp)
                if removed is None:
                    return self._json({'ok': False, 'error': '文件夹重命名失败（目标已存在或不可写）'})
                rp = removed
                renamed = _rename_with_suffix(rp, 'archived')
                if renamed is None:
                    return self._json({'ok': False, 'error': '文件夹重命名失败（_archive 目标已存在）'})
                rp = renamed
                _migrate_album_paths(Path(old_key), rp)   # 迁移 state/faces/dates/缓存路径
                states.pop(old_key, None)
                states.pop(str(removed), None)
                states[str(rp)] = 'archived'
                # 删除 preview_full 缓存（只删全分辨率预览，thumb 保留）
                try:
                    n = _purge_preview_full(rp)
                    if n:
                        print(f"  > 已归档：清理 {n} 个 preview_full 缓存（thumb 保留）")
                except Exception:
                    pass
            elif state == 'tidied':
                if rp.name.endswith(_STATE_SUFFIX['archived']):
                    return self._json({'ok': False, 'error': '该相册已归档（_archive），请先取消归档'})
                renamed = _rename_with_suffix(rp, 'tidied')
                if renamed is None:
                    return self._json({'ok': False, 'error': '文件夹重命名失败（_tidied 目标已存在）'})
                rp = renamed
                _migrate_album_paths(Path(old_key), rp)   # 迁移 state/faces/dates/缓存路径
                states.pop(old_key, None)
                states[str(rp)] = 'tidied'
            else:
                # 清除：移除状态后缀
                removed = _rename_remove_suffix(rp)
                if removed is None:
                    return self._json({'ok': False, 'error': '文件夹重命名失败（目标已存在或不可写）'})
                rp = removed
                _migrate_album_paths(Path(old_key), rp)   # 迁移 state/faces/dates/缓存路径
                states.pop(old_key, None)
                states.pop(str(rp), None)
        except Exception as e:
            return self._json({'ok': False, 'error': '操作失败: ' + str(e)})
        _save_folder_states(states)
        # 重建索引并刷新缓存，让主页立即反映状态与文件夹名
        albums = _rebuild_albums(_load_roots())
        _save_album_cache(albums)
        return self._json({'ok': True, 'states': states, 'albums': albums})

    def api_pregen(self, body):
        """POST /api/pregen {mode} → 设置缩略图预加载模式（全局开关）。
        'auto'：按相册状态（无标记自动；tidied/archived 不自动）
        'on'/'off'：始终/从不自动预生成。返回当前模式。"""
        mode = body.get('mode', '')
        if mode not in ('auto', 'on', 'off'):
            return self._json({'ok': False, 'error': '未知模式: ' + str(mode)})
        _save_pregen_mode(mode)
        return self._json({'ok': True, 'mode': mode})

    def api_export(self, body):
        import shutil, datetime as dt
        kept = [p for g in session.groups for p in g if p.keep and p.raw]
        if not kept:
            return self._json({'ok': False, 'error': '没有选中的 ARW 文件'})
        # 导出统一增量追加到"最新的挑选_<时间戳>"目录：首次创建，此后复用（不新建新目录）
        export_dir = _latest_export_dir(Path(session.current_dir))
        if export_dir is None:
            ts = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
            export_dir = Path(session.current_dir) / f'挑选_{ts}'
        # 增量导出：已存在于任意历史"挑选_*"目录（含最新目录）中的 ARW 不再重复导出
        already_names = _exported_arw_names(Path(session.current_dir))
        new_photos = [p for p in kept if p.raw.name not in already_names]
        # 只有布尔 true 才真正写入/复制；字符串 "false"/"0" 等一律视为预览，避免误触发
        confirmed = body.get('confirmed') is True
        if not confirmed:
            # 预览：返回本次将新增的清单 + 已存在（将跳过）的统计
            already = [n for n in (p.raw.name for p in kept) if n in already_names]
            return self._json({
                'ok': True, 'ready': True, 'dir': str(export_dir),
                'count': len(new_photos), 'total_count': len(kept),
                'files': [p.raw.name for p in new_photos][:500],
                'already': already, 'already_count': len(already),
            })
        if not new_photos:
            # 全部已导出过：不新建目录，直接返回"无新增"
            return self._json({'ok': True, 'done': True, 'dir': str(export_dir),
                               'count': 0, 'skipped': 0, 'files': [],
                               'already_count': len(kept)})
        # 执行复制：只复制新增的 ARW（跳过已在历史导出目录中的）
        export_dir.mkdir(parents=True, exist_ok=True)
        copied, skipped = [], []
        own = _task_ensure('导出 ARW', f'导出 ARW：{len(new_photos)} 个')
        _task_phase('复制 ARW 文件', len(new_photos), 0)
        for _ei, p in enumerate(new_photos):
            _task_tick(_ei)
            dst = export_dir / p.raw.name
            if dst.exists():
                skipped.append(p.raw.name)
                continue
            shutil.copy2(p.raw, dst)
            copied.append(p.raw.name)
        if own:
            _task_end(f'导出完成：{len(copied)} 个', tid=own)
        save_state(session.scan_root, session.groups)
        prev_count = len(kept) - len(new_photos)
        if prev_count:
            print(f"> 增量导出 {len(copied)} 个新增 ARW 到 {export_dir.name}（跳过 {prev_count} 个此前已导出）")
        else:
            print(f"> 导出 {len(copied)} 个 ARW 到 {export_dir.name}")
        self._json({'ok': True, 'done': True, 'dir': str(export_dir), 'count': len(copied),
                    'skipped': len(skipped), 'files': copied, 'already_count': prev_count})

    def api_delete(self, body):
        # 只有布尔 true 才真正删除；字符串 "false"/"0"/1 等一律按预览处理，避免误删
        confirmed = body.get('confirmed') is True
        mode = body.get('mode', 'unselected')
        if mode not in ('selected', 'unselected'):
            return self._bad_req('mode 只能是 selected 或 unselected')
        types = body.get('types', ['JPG', 'HIF', 'ARW'])
        if not isinstance(types, (list, tuple)) or not all(isinstance(t, str) for t in types):
            return self._bad_req('types 必须是文件类型字符串数组（如 ["JPG","ARW"]）')
        types = sorted({t.strip().upper() for t in types if t.strip()})
        if not types:
            return self._bad_req('请至少选择一种文件类型')
        with session.lock:
            del_list, keep_names = compute_delete_list(session.groups, mode, types)
        if not confirmed:
            return self._json({
                'ready': True, 'total_previews': sum(len(g) for g in session.groups),
                'to_delete': [str(f) for f in del_list[:200]],
                'to_delete_count': len(del_list),
                'kept': keep_names, 'kept_count': len(keep_names),
            })
        own = _task_ensure('删除文件', f'删除文件：{len(del_list)} 个')
        _task_phase('移入回收站', len(del_list), 0)
        ok, err, _trash, touched = execute_delete(session.scan_root, del_list)
        if own:
            _task_end(f'删除完成：{ok} 个', tid=own)
        if ok > 0:
            with session.lock:
                for g in session.groups[:]:
                    g[:] = [p for p in g if p.preview.exists()]
                session.groups[:] = [g for g in session.groups if g]
                rebuild_photo_list()
                save_state(session.scan_root, session.groups)
        _cleanup_empty_dirs(session.scan_root, touched)
        if err: print(f"> 已移入回收站 {ok} 个文件 ({err} 个失败)")
        else: print(f"> 已移入回收站 {ok} 个文件")
        self._json({'done': True, 'deleted': ok, 'errors': err})

# ═══════════════════════════════════════════════════════════
#  HTML 模板
# ═══════════════════════════════════════════════════════════

_WEB_DIR = Path(__file__).parent / 'web'

def _get_html_template():
    """读取 web/index.html（静态前端，P2 从内嵌模板拆出）。"""
    try:
        return (_WEB_DIR / 'index.html').read_text(encoding='utf-8')
    except Exception:
        return ''



# ═══════════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════════

def main():

    ap = argparse.ArgumentParser(description='连拍照片挑选工具')
    ap.add_argument('directory', nargs='?', default='', help='照片目录（留空则在界面中输入）')
    ap.add_argument('--port', type=int, default=0, help='端口（0=自动）')
    args = ap.parse_args()

    if args.directory:
        session.scan_root = args.directory
        if _is_album_root(Path(args.directory)):
            # 相册根目录：不扫照片，只建索引
            session.current_dir = str(Path(args.directory).resolve())
            session.groups = []
            print(f"=> 相册根目录: {session.current_dir}")
        else:
            session.groups = scan(args.directory)
            session.current_dir = str(Path(args.directory).resolve())
            rebuild_photo_list()
            if not session.groups:
                print("没有需要处理的照片。")
                return

    host = '127.0.0.1'
    port = args.port or 0
    srv = _PickHTTPServer((host, port), Handler)
    port = srv.server_address[1]
    url = f'http://{host}:{port}'

    print(f"=> 服务器已启动: {url}")
    if not _load_roots():
        print("=> 首次启动：浏览器中会引导添加相册根目录（如 D:/0_camera）")
        print("   已配置的相册根保存在 ~/.tgphoto/roots.json，可随时在界面中修改")
    else:
        print("=> 在浏览器中打开，首页默认显示全部相册；顶部可输入路径扫描单个目录")
    print(f"   按 Ctrl+C 停止服务\n")

    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出。")


class _PickHTTPServer(ThreadingHTTPServer):
    """高并发连接：默认 backlog=5 在首屏几十个并发 /thumb 请求下会丢连接/重试数秒。
    加大到 128，并让 handler 线程为 daemon，避免退出时被阻塞。"""
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True

if __name__ == '__main__':
    main()
