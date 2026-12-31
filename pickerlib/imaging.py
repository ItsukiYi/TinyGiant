"""图片解码与缓存管线：优先级解码闸门、ffmpeg HEIF 解码、缩略图/预览缓存、后台预生成。"""
import io
import os
import sys
import subprocess
import threading
from pathlib import Path

from PIL import Image, ImageOps

from .config import THUMB_W
from .state import (session, _gen_paused, _scan_gen_stale, _task_ensure, _task_phase,
                    _task_tick, _task_detail, _task_note, _task_end)
from .storage import _cache_dir, _path_hash, _photo_sig

_FFMPEG_CACHE: str | None = None


_FFMPEG_SEARCHED = False


def _find_ffmpeg() -> str | None:
    """定位 ffmpeg 可执行文件：PATH → WinGet Gyan → 常见目录 → ~/.tgphoto/ffmpeg.exe。
    找不到返回 None（调用方回退 pillow-heif CPU 解码）。结果缓存。"""
    global _FFMPEG_CACHE, _FFMPEG_SEARCHED
    if _FFMPEG_SEARCHED:
        return _FFMPEG_CACHE
    _FFMPEG_SEARCHED = True
    import shutil, glob as _g
    try:
        p = shutil.which('ffmpeg')
        if p:
            _FFMPEG_CACHE = p
            return p
    except Exception:
        pass
    cands = [
        Path.home() / '.tgphoto' / 'ffmpeg.exe',
        Path(r'C:\Program Files\ffmpeg\bin\ffmpeg.exe'),
    ]
    try:
        for pat in (r'C:\Users\*\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg*\ffmpeg-*\bin\ffmpeg.exe',):
            hits = _g.glob(pat)
            if hits:
                cands.insert(0, Path(hits[0]))
                break
    except Exception:
        pass
    for c in cands:
        if c.exists():
            _FFMPEG_CACHE = str(c)
            return _FFMPEG_CACHE
    _FFMPEG_CACHE = None
    return None


def _hif_to_jpeg_bytes(src: Path, size: int = 0, qscale: int = 3,
                       priority: str = 'thumb', cancelled=None,
                       scale: tuple | None = None) -> bytes | None:
    """用 ffmpeg 解码 HEIF/HIF → JPEG bytes（stdout 管道，不经磁盘）。
    HEVC 解码器比 libheif/pillow-heif 快数倍；固定 -threads 2 让并发解码
    （多核并行）不吃亏（单张速度几乎不降）。注意：tile-grid 拼贴 HEIF 在
    ffmpeg 内部用 xstack 复杂滤镜拼图，不能加 -vf scale（简单/复杂滤镜冲突）；
    scale=(w,h) 用编码器级 -s 缩放（不建滤镜图），由 make_thumb 传缩略图尺寸。
    qscale 为 ffmpeg quantizer（2-31，越小质量越高；默认 3 高质）。
    priority: 'preview'（右键全屏，最高优先）/ 'thumb'（可见缩略图）/ 'pregen'（后台预生成）。
    cancelled: 可调用对象；返回 True 时放弃（等待信号量期间也会被唤醒放弃）。
    失败返回 None（调用方回退 pillow）。"""
    ff = _find_ffmpeg()
    if not ff:
        return None
    if cancelled is not None and cancelled():
        return None
    _dbg = bool(os.environ.get('TG_DEBUG_DECODE'))
    import time as _time
    _t0 = _time.time()
    if not _decode_acquire(priority, cancelled):
        return None
    _t1 = _time.time()
    cmd = [ff, '-y', '-hide_banner', '-loglevel', 'error', '-threads', '2',
           '-i', str(src), '-frames:v', '1']
    if scale:
        cmd += ['-s', f'{int(scale[0])}x{int(scale[1])}']
    cmd += ['-q:v', str(qscale), '-f', 'image2pipe', '-vcodec', 'mjpeg', '-']
    try:
        _cflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        if priority == 'preview':
            _cflags |= getattr(subprocess, 'HIGH_PRIORITY_CLASS', 0)
        elif priority == 'pregen':
            _cflags |= getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
        r = subprocess.run(cmd, capture_output=True, timeout=120, creationflags=_cflags)
        if r.returncode == 0 and r.stdout:
            if _dbg:
                print(f"[dec] {_time.time():.2f} {priority} {src.name} wait={_t1-_t0:.2f}s "
                      f"run={_time.time()-_t1:.2f}s size={len(r.stdout)//1024}KB",
                      file=sys.stderr, flush=True)
            return r.stdout
    except Exception as e:
        print(f"  !! ffmpeg 解码失败 {src.name}: {e}")
    finally:
        _decode_release(priority)
    return None


def make_thumb(path: Path, size: int = THUMB_W, quality: int = 85,
               priority: str = 'thumb', cancelled=None) -> bytes | None:
    if path.suffix.upper() in ('.HIF', '.HEIC'):
        # 优先：ffmpeg 直接解码并缩放输出（-s 编码器级缩放，不建滤镜图→不与 HEIF
        # tile-grid 的 xstack 冲突），比"4K JPEG → PIL 再缩放"快约 27% 且省内存。
        # 目标宽高由 HEIF 容器元数据给出（pillow_heif.open_heif 只读头，约 4ms）。
        try:
            import pillow_heif as _ph
            _w, _h = _ph.open_heif(path).size
        except Exception:
            _w = _h = 0
        if _w and _h and 0 < size < max(_w, _h):
            if _w >= _h:
                tw = size
                th = max(2, int(round(_h * size / _w / 2) * 2))
            else:
                th = size
                tw = max(2, int(round(_w * size / _h / 2) * 2))
            data = _hif_to_jpeg_bytes(path, 0, 5, priority=priority,
                                      cancelled=cancelled, scale=(tw, th))
            if data:
                return data
        # 兜底：ffmpeg 全分辨率解码 → PIL 缩放，失败回退 pillow 直解。
        data = _hif_to_jpeg_bytes(path, 0, 5, priority=priority, cancelled=cancelled)
        if data:
            try:
                img = Image.open(io.BytesIO(data))
                w, h = img.size
                if w > size:
                    img = img.resize((size, int(h * size / w)), Image.BILINEAR)
                buf = io.BytesIO()
                img.save(buf, 'JPEG', quality=quality)
                return buf.getvalue()
            except Exception:
                pass
        # 用户已切走/任务已取消：不要再用慢的 pillow 回退去做无用功
        if cancelled is not None and cancelled():
            return None
    try:
        img = Image.open(path)
        # 用 draft 快速解码到目标尺寸附近，避免解码全分辨率
        try:
            img.draft('RGB', (size, size))
        except:
            pass
        img = ImageOps.exif_transpose(img) or img
        w, h = img.size
        if w > size:
            img = img.resize((size, int(h * size / w)), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=quality)
        return buf.getvalue()
    except Exception as e:
        print(f"  !! 图片处理失败: {path.name} -- {e}")
        return None


def serve_image(path: Path, priority: str = 'preview', cancelled=None) -> bytes | None:
    ext = path.suffix.upper()
    if ext in ('.JPG', '.JPEG'):
        try:
            return path.read_bytes()
        except Exception as e:
            print(f"  !! 读取失败: {path.name} -- {e}")
            return None
    elif ext in ('.HIF', '.HEIC'):
        # 高清预览：按原分辨率解码（浏览器不原生支持 HEIF，需转 JPEG）。
        # ffmpeg qscale 2 高质量（q:v 89/92 会被当 quantizer 钳成最差质量→放大马赛克）。
        # 优先 ffmpeg 转换（快数倍），失败回退 pillow；命中缓存后秒开。
        data = _hif_to_jpeg_bytes(path, 0, 2, priority=priority, cancelled=cancelled)
        if data:
            return data
        if cancelled is not None and cancelled():
            return None
        return make_thumb(path, size=65535, quality=92, priority=priority, cancelled=cancelled)
    return None


_PREVIEW_FULL_SIG_V = 'v2|'


def _preview_full_path(root: Path, photo) -> Path:
    return _cache_dir(root) / f'preview_full_{_path_hash(photo.preview)}.jpg'


def _read_preview_full(root: Path, photo) -> bytes | None:
    cf = _preview_full_path(root, photo)
    if not cf.exists():
        return None
    try:
        sig = _PREVIEW_FULL_SIG_V + _photo_sig(photo.preview)
    except Exception:
        return None
    try:
        if cf.with_suffix('.sig').read_text().strip() == sig:
            return cf.read_bytes()
    except Exception:
        pass
    return None


def _write_preview_full(root: Path, photo, data: bytes) -> None:
    cf = _preview_full_path(root, photo)
    try:
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_suffix('.jpg.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, cf)
        try:
            sig = _PREVIEW_FULL_SIG_V + _photo_sig(photo.preview)
        except Exception:
            sig = _PREVIEW_FULL_SIG_V
        ts = cf.with_suffix('.sig.tmp')
        ts.write_text(sig)
        os.replace(ts, cf.with_suffix('.sig'))
    except Exception:
        pass


def _cache_path(root: Path, photo: Photo, size: int) -> Path:
    # 按照片绝对路径哈希命名（与路径绑定，免疫扫描顺序/id 变化导致的缓存错配）
    name = f'thumb_{_path_hash(photo.preview)}.jpg' if size <= 500 else f'preview_{_path_hash(photo.preview)}.jpg'
    return _cache_dir(root) / name


def pregenerate_cache(root: str, photos: list, gen: int | None = None):
    """批量生成缩略图缓存（250px，浏览用）。1600 预览缓存仅在评分时按需生成
    （_load_score_image 内懒生成），避免为新相册的 HIF 白生成无用的 1600 缓存。

    并发与打断（交互优先）：
    - 后台预生成只拿低优先级解码名额（_decode_acquire('pregen')），用户右键预览/
      可见缩略图（高优先级）一来就自动让路，不再把预览请求堵在队列里。
    - 取消（gen 过期或 _gen_paused）时 **不等待**正在执行的子任务：未提交的 future
      取消、线程池 shutdown(wait=False) 立即返回，任务条立刻结束；正在跑的
      ffmpeg 子进程 ≤0.7s 自然收尾（gen_one 内部也会检查取消）。
    - 同一照片同一尺寸做单飞去重（_thumb_lock），与浏览器按需 /thumb 不重复解码。
    周期性把"当前在做什么/并发多少/速度多少"写入任务 trace，进度条下方可见。
    """
    import time as _t
    from concurrent.futures import ThreadPoolExecutor, wait
    root_p = Path(root).resolve()
    cache = _cache_dir(root_p)
    cache.mkdir(exist_ok=True)
    t0 = _t.time()
    own = _task_ensure('生成缩略图', f'生成缩略图：{root_p.name}（{len(photos)} 张）')
    _task_phase('预生成缩略图（交互优先，可让路）', len(photos), 0)
    _task_detail('后台预生成中…有预览/可见缩略图请求时自动让路')

    def cancelled():
        return ((gen is not None and _scan_gen_stale(gen))
                or _gen_paused())

    # 先统计缓存命中情况，让用户知道"为什么快/为什么慢"
    hit = 0
    for p in photos:
        try:
            if _read_cache_bytes(root_p, p, 250) is not None:
                hit += 1
        except Exception:
            pass
    need = len(photos) - hit
    _task_note(f'缓存命中 {hit}/{len(photos)}，需生成 {need} 张')

    def gen_one(p) -> int:
        if cancelled():
            return 0
        lk = _thumb_lock(p.preview, 250)
        # 交互请求正在生成同一张 → 不重复做，直接跳过（它在写缓存）
        if not lk.acquire(blocking=False):
            return 0
        try:
            if cancelled():
                return 0
            if _read_cache_bytes(root_p, p, 250) is not None:
                return 0
            d = make_thumb(p.preview, 250, 85, priority='pregen', cancelled=cancelled)
            if d:
                _write_cache_bytes(root_p, p, 250, d)
                return 1
            return 0
        finally:
            lk.release()

    count = 0
    done = 0
    n = len(photos)
    workers = 4          # 实际同时解码受 _decode_acquire('pregen') 限制（_DECODE_LOW_MAX）
    ex = ThreadPoolExecutor(max_workers=workers)
    pending = set()
    it = iter(photos)

    def fill() -> None:
        while len(pending) < 16:
            try:
                p = next(it)
            except StopIteration:
                return
            pending.add(ex.submit(gen_one, p))

    cancelled_flag = False
    try:
        fill()
        last_note = t0
        while pending:
            if cancelled():
                cancelled_flag = True
                break
            finished, pending = wait(pending, timeout=0.25)
            for f in finished:
                done += 1
                try:
                    count += (f.result() or 0)
                except Exception:
                    pass
            _task_tick(done)
            fill()
            now = _t.time()
            if now - last_note >= 1.5:
                last_note = now
                el = now - t0
                dec = _decode_stats()
                speed = count / el if el > 0.5 else 0
                _task_note(
                    f'{done}/{n} 新增{count} {speed:.2f}张/s · '
                    f'执行中 预览{dec["preview"]} 缩略图{dec["thumb"]} 预生成{dec["pregen"]} '
                    f'等待{dec["waiting"]}')
                _task_detail('后台预生成中（高优先级请求到来时自动让路）')
    finally:
        if cancelled_flag:
            for f in pending:
                f.cancel()
            # 不等待正在执行的子任务（≤0.7s 自然收尾），任务条立刻结束
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except TypeError:  # Python < 3.9
                ex.shutdown(wait=False)
        else:
            ex.shutdown(wait=True)
    el = _t.time() - t0
    if cancelled_flag:
        print(f"  > 缓存生成已打断（新增 {count} 个）")
        if own:
            _task_end(f'缩略图已取消：新增 {count} 个（{el:.1f}s）', tid=own)
        return
    if count: print(f"  生成 {count} 个缓存 ({el:.0f}s)")
    else: print(f"  缓存已就绪 ({el:.0f}s)")
    if own:
        _task_end(f'缩略图完成：新增 {count} 个（{el:.1f}s）', tid=own)


def _read_cache_bytes(root, photo, size) -> bytes | None:
    """读缩略图/预览缓存。签名 sidecar（源文件 mtime|size）缺失或不匹配 → 视为无效。
    防两类问题：源文件被替换后显示旧图；扫描顺序变化导致 id 错位、缓存与照片错配。"""
    cf = _cache_path(Path(str(root)), photo, size) if root else None
    if cf and cf.exists():
        try:
            sigf = cf.with_suffix('.sig')
            if not sigf.exists():
                return None  # 旧格式缓存（无签名）→ 强制重新生成
            if sigf.read_text().strip() != _photo_sig(photo.preview):
                return None  # 源文件已变 / id 已错配 → 重新生成
            return cf.read_bytes()
        except Exception:
            return None
    return None


def _write_cache_bytes(root, photo, size, data: bytes) -> None:
    """把生成的缩略图原子写入 _tg_cache，并写签名 sidecar（下次请求校验源文件未变）。"""
    try:
        cf = _cache_path(Path(str(root)), photo, size)
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_suffix('.jpg.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, cf)
        try:
            stmp = cf.with_suffix('.sig.tmp')
            stmp.write_text(_photo_sig(photo.preview))
            os.replace(stmp, cf.with_suffix('.sig'))
        except Exception:
            pass
    except Exception:
        pass


def _cover_cache_path(path: Path) -> Path:
    """封面等无 id 缩略图：按绝对路径哈希缓存到所属相册的 _tg_cache。"""
    return path.parent / '_tg_cache' / f'cov_{_path_hash(path)}.jpg'


def _read_cover_cache(path: Path) -> bytes | None:
    try:
        cf = _cover_cache_path(path)
        return cf.read_bytes() if cf.exists() else None
    except Exception:
        return None


def _write_cover_cache(path: Path, data: bytes) -> None:
    try:
        cf = _cover_cache_path(path)
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_suffix('.jpg.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, cf)
    except Exception:
        pass


def _cleanup_orphan_caches(root: Path, photos: list) -> int:
    """清理 _tg_cache 中不属于任何当前照片的缩略图/预览缓存（孤儿）。
    场景：缓存命名升级（id → 路径哈希）后旧缓存残留；或相册增删照片后已删除照片的缓存残留。
    只删 thumb_/preview_/preview_full_ 前缀的缓存及其 .sig，保留 dates/faces/state 等。
    返回删除数。幂等：重复调用第二次删除 0 个。"""
    try:
        cache = _cache_dir(root)
        if not cache.is_dir():
            return 0
        valid = {_path_hash(p.preview) for p in photos}
        removed = 0
        for f in list(cache.iterdir()):
            n = f.name
            if not (n.endswith('.jpg') and (n.startswith('thumb_')
                                            or n.startswith('preview_')
                                            or n.startswith('preview_full_'))):
                continue
            pfx = next((p for p in ('thumb_', 'preview_', 'preview_full_') if n.startswith(p)), None)
            if pfx is None:
                continue
            h = n[len(pfx):-4]
            if h in valid:
                continue  # 当前照片的缓存，保留
            try:
                f.unlink()
                s = f.with_suffix('.sig')
                if s.exists():
                    s.unlink()
                removed += 1
            except OSError:
                pass
        if removed:
            print(f"  > 清理 {removed} 个孤儿缓存（旧命名/已删除照片）")
        return removed
    except Exception:
        return 0


_DECODE_HI_MAX = 6


_DECODE_LOW_MAX = 4


_DECODE_PREVIEW_RESERVE = 2   # 预览专属名额：即使在缩略图并发满时，右键预览也能立即进入


_DECODE_RANK = {'preview': 0, 'thumb': 1, 'pregen': 2}


_decode_cv = threading.Condition()


_decode_active = {'preview': 0, 'thumb': 0, 'pregen': 0}


_decode_waiters = []   # [(rank, seq, priority)] 按 rank 排序：预览 > 缩略图 > 预生成


_decode_seq = 0


def _decode_stats() -> dict:
    with _decode_cv:
        return {
            'preview': _decode_active['preview'], 'thumb': _decode_active['thumb'],
            'pregen': _decode_active['pregen'],
            'waiting': len(_decode_waiters),
            'waiting_hi': sum(1 for r, s, p in _decode_waiters if p != 'pregen'),
            'hi_max': _DECODE_HI_MAX, 'low_max': _DECODE_LOW_MAX,
        }


def _decode_acquire(priority: str = 'thumb', cancelled=None) -> bool:
    """按优先级获取 ffmpeg 解码名额。cancelled=True 时放弃并返回 False（打断机制）。"""
    global _decode_seq
    p = priority if priority in _DECODE_RANK else 'thumb'
    rank = _DECODE_RANK[p]
    with _decode_cv:
        _decode_seq += 1
        me = (rank, _decode_seq, p)
        _decode_waiters.append(me)
        _decode_waiters.sort(key=lambda x: (x[0], x[1]))
        try:
            while True:
                if cancelled is not None and cancelled():
                    return False
                first = _decode_waiters[0] if _decode_waiters else None
                hi_total = _decode_active['preview'] + _decode_active['thumb']
                if p == 'preview':
                    # 预览（右键全屏）：最高优先，且可用超过缩略图上限的预留名额，
                    # 这样首屏 6 个缩略图并发解码时，右键预览也能立即进入不排队
                    if (first == me and _decode_active['preview'] < _DECODE_PREVIEW_RESERVE
                            and hi_total < _DECODE_HI_MAX + _DECODE_PREVIEW_RESERVE):
                        _decode_active[p] += 1
                        _decode_waiters.remove(me)
                        _decode_cv.notify_all()
                        return True
                elif p == 'thumb':
                    # 可见缩略图：不超过交互总上限（预留给预览的名额不占）
                    if first == me and hi_total < _DECODE_HI_MAX:
                        _decode_active[p] += 1
                        _decode_waiters.remove(me)
                        _decode_cv.notify_all()
                        return True
                else:
                    # 后台预生成：没有交互请求（执行中或排队中）才放行
                    if (first == me and hi_total == 0
                            and _decode_active['pregen'] < _DECODE_LOW_MAX):
                        _decode_active['pregen'] += 1
                        _decode_waiters.remove(me)
                        _decode_cv.notify_all()
                        return True
                _decode_cv.wait(0.2)
        finally:
            if me in _decode_waiters:
                _decode_waiters.remove(me)
                _decode_cv.notify_all()


def _decode_release(priority: str = 'thumb') -> None:
    p = priority if priority in _DECODE_RANK else 'thumb'
    with _decode_cv:
        if _decode_active.get(p, 0) > 0:
            _decode_active[p] -= 1
        _decode_cv.notify_all()


_THUMB_LOCKS: dict = {}


_THUMB_LOCKS_LOCK = threading.Lock()


def _thumb_lock(path: Path, size: int = 250) -> threading.Lock:
    key = (str(path), 250 if size <= 500 else size)
    with _THUMB_LOCKS_LOCK:
        lk = _THUMB_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _THUMB_LOCKS[key] = lk
        return lk
