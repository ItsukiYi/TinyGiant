"""存储层：相册内相对路径键、dates/faces/state 持久化、全局人物库/角色库/相册根/归档状态。

数据位置约定：
- 相册内 `_tg_cache/{state,faces,dates}.json`：键为相册内相对路径（重命名免疫）
- 全局 `_tg_global/{persons,roles,archived,albums}.json`；相册根配置在 ~/.tgphoto/roots.json
"""
import json
import os
import hashlib
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .state import session

# 人物匹配阈值（与 core 保持同值；默认参数在定义时取值）
_RECOG_THRESHOLD = 0.42   # 匹配下限：≥此值才归类到已有人物
_RECOG_CONFIRM = 0.50     # 高置信直认阈值

def _cache_dir(root: Path) -> Path:
    return root / '_tg_cache'


def _path_hash(path: Path) -> str:
    """按绝对路径哈希，把缓存文件与照片路径绑定（免疫扫描顺序/id 变化导致的错配）。"""
    import hashlib
    return hashlib.md5(str(path.resolve()).encode('utf-8')).hexdigest()[:16]


def _rel_key(root, path) -> str:
    """返回 path 相对 root 的键（POSIX 风格）；不在 root 下则回退 str(path)。"""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except Exception:
        return str(path)


def _key_to_path(root, key):
    """把相对键（或旧版绝对路径）还原为绝对路径。"""
    p = Path(str(key).replace('\\', '/'))
    return p if p.is_absolute() else Path(root) / p


def _recover_rel_key(root, raw_key: str) -> str | None:
    """失效的绝对路径键（相册被移动/改名过）→ 按"路径尾部在当前相册下真实存在"还原相对键。
    例：E:\\26.12.26霜降感恩祭_tidied\\10561226\\DSC01062.HIF
        → <root>\\10561226\\DSC01062.HIF 存在 → 返回 '10561226/DSC01062.HIF'。
    从最长的路径后缀开始尝试（优先子目录结构更具体的匹配）。找不到返回 None。"""
    try:
        parts = [p for p in str(raw_key).replace('\\', '/').split('/') if p and ':' not in p]
    except Exception:
        return None
    root_p = Path(root)
    for k in range(len(parts), 0, -1):
        try:
            if root_p.joinpath(*parts[-k:]).is_file():
                return '/'.join(parts[-k:])
        except OSError:
            continue
    return None


def _normalize_keys(root, mapping: dict) -> dict:
    """把字典里的旧版绝对路径键归一化为相对路径键（兼容旧文件，不改写磁盘）。
    若绝对键不在当前 root 下（相册被整体移动/改名的旧数据），尝试按路径尾部
    在当前相册下找回真实文件并还原为相对键，从而恢复 keep/人物归属等选中信息。"""
    if not isinstance(mapping, dict):
        return {}
    out = {}
    root_p = Path(root)
    for k, v in mapping.items():
        ks = str(k)
        if Path(ks).is_absolute():
            try:
                ks = Path(ks).resolve().relative_to(root_p.resolve()).as_posix()
            except Exception:
                rec = _recover_rel_key(root_p, ks)
                if rec is not None:
                    ks = rec
        out[ks] = v
    return out


def _dates_path(root: Path) -> Path:
    return _cache_dir(root) / 'dates.json'


def _load_dates(root: Path) -> dict:
    try:
        p = _dates_path(root)
        if p.exists():
            return _normalize_keys(root, json.loads(p.read_text(encoding='utf-8')))
    except Exception:
        pass
    return {}


def _save_dates(root: Path, dates: dict) -> None:
    try:
        p = _dates_path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(dates, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


def _faces_path(root: Path) -> Path:
    return _cache_dir(root) / 'faces.json'


def _load_faces(root: Path) -> dict:
    """读取人脸检测缓存 {相对路径: {sig, faces}}。模型与当前 config._RECOG_MODEL
    不一致 → 忽略（重新检测）。旧版绝对路径键会自动归一化为相对键。"""
    try:
        p = _faces_path(root)
        if p.exists():
            d = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(d, dict) and isinstance(d.get('faces'), dict):
                if d.get('model') == config._RECOG_MODEL:
                    return _normalize_keys(root, d['faces'])
    except Exception:
        pass
    return {}


def _save_faces(root: Path, faces: dict) -> None:
    try:
        p = _faces_path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps({'version': 2, 'model': config._RECOG_MODEL, 'faces': faces},
                                  ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


def _photo_sig(path: Path) -> str:
    """源文件签名：纳秒级 mtime + size。用于缓存/解析结果与源文件绑定，
    秒级 mtime 在同秒写入、大小相近的照片（连拍）之间会碰撞导致缓存错配。"""
    try:
        st = path.stat()
        return f'{st.st_mtime_ns}|{st.st_size}'
    except OSError:
        return ''


def _face_to_json(f) -> dict:
    lm = f.get('lm') or []
    emb = f.get('embedding')
    return {
        'box': [float(v) for v in (f.get('box') or (0, 0, 0, 0))],
        'lm': [[float(x), float(y)] for x, y in lm] if lm else [],
        'ear': float(f['ear']) if f.get('ear') is not None else 0.25,
        'area': float(f.get('area', 0.0)),
        'blink_l': float(f['blink_l']) if f.get('blink_l') is not None else 0.25,
        'blink_r': float(f['blink_r']) if f.get('blink_r') is not None else 0.25,
        # embedding 可能是 numpy 数组：不能 `or []`（真值歧义），显式判 None
        'embedding': [float(v) for v in (emb if emb is not None else [])],
        'det_score': float(f.get('det_score', 0.5)),
    }


def _face_from_json(d) -> dict:
    return {
        'box': tuple(d.get('box', (0, 0, 0, 0))),
        'lm': [tuple(pt) for pt in (d.get('lm') or [])],
        'ear': d.get('ear', 0.25),
        'area': d.get('area', 0.0),
        'blink': None,
        'blink_l': d.get('blink_l'),
        'blink_r': d.get('blink_r'),
        'embedding': d.get('embedding'),
        'det_score': d.get('det_score', 0.5),
    }


def _state_path(root) -> Path:
    return _cache_dir(Path(str(root)).resolve()) / 'state.json'


def save_state(root, groups) -> None:
    """把 keep/star/score 落盘到 _tg_cache/state.json（相册内相对路径键，原子写）。
    相对键使相册文件夹重命名/移动后状态仍然有效（旧版绝对路径键由 load_state 兼容归一化）。"""
    try:
        sp = _state_path(root)
        sp.parent.mkdir(parents=True, exist_ok=True)
        photos = {}
        for g in groups:
            for p in g:
                photos[_rel_key(root, p.preview)] = {
                    'keep': p.keep, 'star': p.star,
                    'score': p.score, 's_sharp': p.score_sharp,
                    's_exp': p.score_exp, 's_contrast': p.score_contrast,
                    's_face': p.score_face,
                    'person_id': p.person_id,
                    'role_id': p.role_id,
                    'merge_pending': p.merge_pending,
                    'is_group': p.is_group,
                    'group_pids': list(p.group_pids),
                }
        data = {'version': 2, 'key': 'relpath', 'photos': photos}
        tmp = sp.with_suffix('.json.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, sp)
    except Exception as e:
        print(f"  !! 保存状态失败: {e}")


def load_state(root) -> dict:
    """读取持久化状态 {相对路径键: {...}}；文件缺失或损坏返回 {}。
    旧版（绝对路径键）自动归一化为相对路径键（不改写磁盘，下次 save 时迁移）。"""
    try:
        sp = _state_path(root)
        if not sp.exists():
            return {}
        with open(sp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return _normalize_keys(root, data.get('photos', {}))
    except Exception:
        return {}


def _restore_state(photos, state: dict, root=None) -> None:
    """用 load_state 的结果还原 Photo 的 keep/star/score。
    state 的键为相对路径；root 缺省时用照片所在目录推断（兼容直接调用的测试/旧代码）。"""
    for p in photos:
        key = _rel_key(root, p.preview) if root is not None else p.preview.name
        rec = state.get(key)
        if rec is None and root is not None:
            rec = state.get(str(p.preview))   # 兼容未归一化的绝对路径键
        if not rec:
            continue
        p.keep = bool(rec.get('keep', False))
        p.star = bool(rec.get('star', False))
        try:
            p.score = float(rec.get('score', 0.0))
            p.score_sharp = float(rec.get('s_sharp', 0.0))
            p.score_exp = float(rec.get('s_exp', 0.0))
            p.score_contrast = float(rec.get('s_contrast', 0.0))
            p.score_face = float(rec.get('s_face', 0.0))
            pid = rec.get('person_id')
            p.person_id = int(pid) if pid is not None else None
            rid = rec.get('role_id')
            p.role_id = int(rid) if rid is not None else None
            p.merge_pending = bool(rec.get('merge_pending', False))
            p.is_group = bool(rec.get('is_group', False))
            gp = rec.get('group_pids', [])
            p.group_pids = [int(x) for x in gp] if isinstance(gp, list) else []
        except (TypeError, ValueError):
            pass


def _exported_arw_names(root: Path) -> set:
    """收集相册内所有"挑选_*"导出目录中已导出的 ARW 文件名（去重）。"""
    if not root.is_dir():
        return set()
    exported = set()
    try:
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith('挑选_'):
                try:
                    for f in d.iterdir():
                        if f.suffix.upper() == '.ARW':
                            exported.add(f.name)
                except OSError:
                    continue
    except OSError:
        pass
    return exported


def _latest_export_dir(root: Path) -> Path | None:
    """返回相册内最新的"挑选_*"导出目录（按名称时间戳排序取最后一个）；不存在返回 None。
    导出一律增量追加到该目录，避免每次新建目录导致挑选结果分散。"""
    if not root.is_dir():
        return None
    dirs = []
    try:
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith('挑选_'):
                dirs.append(d)
    except OSError:
        return None
    if not dirs:
        return None
    dirs.sort(key=lambda d: d.name)
    return dirs[-1]


def _mark_previously_exported(root: Path, photos: list, state: dict | None = None) -> int:
    """反向选中：检测相册内"挑选_YYYYMMDD_HHMMSS"导出目录里的 ARW 文件名。
    若这些 ARW 仍存在于原相册（photo.raw 存在），则对应照片默认标记 keep=True（提醒已导出过）。
    state 为已加载的持久化状态（{相对路径键: {...}}）：仅当该照片尚无持久化记录（首次发现）时才自动选中，
    否则尊重用户此前在界面上的手动选择（含取消），不覆盖。
    返回本次新标记选中的照片数（供调用方决定是否持久化）。"""
    exported = _exported_arw_names(root)
    if not exported:
        return 0
    count = 0
    for p in photos:
        if p.raw and p.raw.name in exported:
            if state is None or _rel_key(root, p.preview) not in state:
                p.keep = True
                count += 1
    if count:
        print(f"  > 反向选中 {count} 张历史已导出照片（{len(exported)} 个 ARW 曾在挑选目录中）")
    return count


_persons_lock = threading.RLock()  # 可重入：_load_persons 内部也加锁（内存缓存）


def _cosine_sim(a, b) -> float:
    """余弦相似度，返回 -1..1。"""
    import numpy as np
    na = np.asarray(a, dtype=np.float32); nb = np.asarray(b, dtype=np.float32)
    na = na.ravel(); nb = nb.ravel()
    denom = (np.linalg.norm(na) * np.linalg.norm(nb))
    if denom <= 0:
        return 0.0
    return float(np.dot(na, nb) / denom)


_global_root_cache: Path | None = None


def _global_root() -> Path:
    """全局库根目录。优先第一个配置的相册根目录/_tg_global；
    否则从 scan_root 上溯启发式；最后回退 ~/.tgphoto/。"""
    global _global_root_cache
    if _global_root_cache is not None:
        return _global_root_cache
    # 0) 用户配置的相册根目录（roots.json），优先使用第一个
    roots = _load_roots()
    if roots:
        rp = Path(roots[0])
        if rp.is_dir():
            _global_root_cache = rp / '_tg_global'
            return _global_root_cache
    # 1) 如果 scan_root 已设，检测其父目录是否含多个相册子目录
    if session.scan_root:
        root = Path(session.scan_root)
        # 上溯找含 _tg_global 或多个含 _state.json 子目录的祖先
        for ancestor in [root, root.parent, root.parent.parent]:
            if (ancestor / '_tg_global').is_dir():
                _global_root_cache = ancestor / '_tg_global'
                return _global_root_cache
            # 检测是否是相册根（多个子目录含照片）
            if ancestor.is_dir():
                sub_albums = [d for d in ancestor.iterdir()
                              if d.is_dir() and not d.name.startswith('_')
                              and ((d / '_tg_cache' / 'state.json').exists() or (d / '_tg_cache').is_dir())]
                if len(sub_albums) >= 2:
                    _global_root_cache = ancestor / '_tg_global'
                    return _global_root_cache
    # 2) 回退到 ~/.tgphoto/
    _global_root_cache = Path.home() / '.tgphoto'
    return _global_root_cache


def _persons_path() -> Path:
    return _global_root() / 'persons.json'


_PERSONS_MEM: dict | None = None  # 内存缓存：匹配循环不再反复读盘


def _load_persons() -> dict:
    """加载全局人物库（内存缓存 + 磁盘）。自动迁移旧版本到 v4。
    识别模型更换（config._RECOG_MODEL 变化）时：embedding 空间不兼容，
    备份旧库后重建空库（保留 model 标记），提示用户重新聚类。"""
    global _PERSONS_MEM
    with _persons_lock:
        if _PERSONS_MEM is not None:
            return _PERSONS_MEM
        p = _persons_path()
        data = None
        try:
            if p.exists():
                data = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            data = None
        # 迁移：旧位置有但新位置没有
        if data is None:
            old = Path.home() / '.tgphoto' / 'persons.json'
            if old.exists() and not p.exists():
                try:
                    data = json.loads(old.read_text(encoding='utf-8'))
                except Exception:
                    data = None
        if data is None or not isinstance(data, dict) or 'persons' not in data:
            data = {'version': _PERSONS_VERSION, 'model': config._RECOG_MODEL, 'persons': {}, 'next_id': 1}
        ver = int(data.get('version', 1))
        orig_model = data.get('model')
        if ver < 3:
            data = _migrate_persons_v3(data)
        if int(data.get('version', 1)) < 4:
            data = _migrate_persons_v4(data)
        # 迁移函数重建 dict 会丢掉 model 字段，补回（否则误判"换模型"触发重建）
        if 'model' not in data and orig_model is not None:
            data['model'] = orig_model
        # 识别模型不匹配（换模型后 embedding 空间不同，旧向量无法匹配）
        if data.get('model') != config._RECOG_MODEL:
            had_persons = bool(data.get('persons'))
            try:
                backup = p.with_name(f"persons_backup_{data.get('model') or 'old'}_{datetime.now():%Y%m%d_%H%M%S}.json")
                backup.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            except Exception:
                pass
            if had_persons:
                print(f"  >> 识别模型已更换为 {config._RECOG_MODEL}（原 {data.get('model')}）："
                      f"人物库 embedding 不兼容，已备份旧库并重建，请重新聚类/命名")
            data = {'version': _PERSONS_VERSION, 'model': config._RECOG_MODEL, 'persons': {}, 'next_id': 1}
        _PERSONS_MEM = data
        return data


def _migrate_persons_v3(data: dict) -> dict:
    """v1/v2 → v3：把每人的滑动窗口 embeddings 聚成一个归一化质心 prototype；
    name 非空置 confirmed=True；无 embedding 的删除。"""
    import numpy as np
    out = {'version': 3, 'persons': {}, 'next_id': int(data.get('next_id', 1))}
    for pid, pdata in (data.get('persons') or {}).items():
        embs = pdata.get('embeddings') or []
        if not embs:
            continue  # 无 embedding 的人物删除
        arr = np.asarray(embs, dtype=np.float32)
        proto = arr.mean(axis=0)
        n = np.linalg.norm(proto)
        if n > 0:
            proto = (proto / n).astype(np.float32)
        name = pdata.get('name', '') or ''
        out['persons'][pid] = {
            'name': name,
            'confirmed': bool(name),          # 命名过的视为已确认
            'prototype': proto.tolist(),
            'count': len(embs),
            'created_at': pdata.get('created_at', 0),
        }
        # next_id 至少大于所有现有 id
        try:
            out['next_id'] = max(out['next_id'], int(pid) + 1)
        except (TypeError, ValueError):
            pass
    return out


def _save_persons(persons: dict) -> None:
    """原子写入全局人物库（v4，带识别模型标记），并同步内存缓存。"""
    global _PERSONS_MEM
    with _persons_lock:
        data = dict(persons)
        data['model'] = config._RECOG_MODEL
        _PERSONS_MEM = data
        p = _persons_path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, p)
        except Exception:
            pass


_PERSONS_VERSION = 4


def _migrate_persons_v4(data: dict) -> dict:
    """v3 → v4：单质心 prototype 升级为多示例 embeddings（首个示例=原质心）。
    保留 prototype 字段（质心，供快速计算与旧读路径兼容），匹配改用示例最大余弦。"""
    out = {'version': 4, 'persons': {}, 'next_id': int(data.get('next_id', 1))}
    for pid, pdata in (data.get('persons') or {}).items():
        if not isinstance(pdata, dict):
            continue
        p = dict(pdata)
        proto = p.get('prototype')
        if proto is not None:
            p.setdefault('embeddings', [proto])
        out['persons'][pid] = p
        try:
            out['next_id'] = max(out['next_id'], int(pid) + 1)
        except (TypeError, ValueError):
            pass
    return out


_PERSON_MAX_EXEMPLARS = 8  # 每人保留的特征示例上限（多示例匹配，抗姿势/光照变化）


def _person_proto(pdata: dict) -> list | None:
    """取人物的质心向量。无 prototype 时从示例列表推导（兼容 v2/v3 旧数据）。"""
    proto = pdata.get('prototype')
    if proto:
        return proto
    embs = pdata.get('embeddings') or []
    if embs:
        import numpy as np
        arr = np.asarray(embs, dtype=np.float32)
        m = arr.mean(axis=0)
        n = np.linalg.norm(m)
        if n > 0:
            return (m / n).astype(np.float32).tolist()
    return None


def _person_exemplars(pdata: dict) -> list:
    """取人物的特征示例列表（v4 多示例）；无示例时回退单质心。"""
    embs = pdata.get('embeddings')
    if embs:
        return embs
    proto = pdata.get('prototype')
    return [proto] if proto else []


def _person_sim(emb, pdata) -> float:
    """与该人物库条目的相似度：取所有示例中的最大余弦（对姿势/光照变化更稳健）。"""
    best = 0.0
    for ex in _person_exemplars(pdata):
        s = _cosine_sim(emb, np.asarray(ex, dtype=np.float32))
        if s > best:
            best = s
    return best


def _match_person(emb, threshold=_RECOG_THRESHOLD, include_unconfirmed=False) -> tuple:
    """匹配全局人物库（示例最大余弦）。返回 (person_id, similarity, n=1/0)。
    include_unconfirmed=False 只匹配 confirmed（默认，跨库自动归并用）；
    =True 也匹配未确认人物（用于待确认簇跨文件夹去重）。"""
    if emb is None:
        return None, 0.0, 0
    import numpy as np
    with _persons_lock:
        persons = _load_persons()
    best_id, best_sim = None, 0.0
    for pid, pdata in persons['persons'].items():
        if not include_unconfirmed and not pdata.get('confirmed', False):
            continue  # 未确认人物默认不参与自动匹配
        sim = _person_sim(emb, pdata)
        if sim > best_sim:
            best_sim, best_id = sim, int(pid)
    if best_id is not None and best_sim >= threshold:
        return best_id, best_sim, 1
    return None, 0.0, 0


def _register_person(emb, exemplar_path: str = '', name: str = '', confirmed: bool = False) -> int:
    """新建人物 v4：存 prototype（质心）+ embeddings（示例列表）。返回 person_id。"""
    if emb is None:
        return -1
    import numpy as np
    proto = np.asarray(emb, dtype=np.float32)
    n = np.linalg.norm(proto)
    if n > 0:
        proto = proto / n
    proto_list = proto.astype(np.float32).tolist()
    with _persons_lock:
        persons = _load_persons()
        pid = persons['next_id']
        persons['persons'][str(pid)] = {
            'name': name, 'confirmed': confirmed,
            'prototype': proto_list, 'embeddings': [proto_list], 'count': 1, 'created_at': 0}
        persons['next_id'] = pid + 1
        _save_persons(persons)
        return pid


_UPDATE_MIN_SIM = 0.55  # 新 embedding 与该人物质心相似度低于此值视为 outlier，拒绝更新


def _update_person(pid: int, emb, exemplar_path: str = '') -> bool:
    """用新 embedding 更新人物（在线均值质心 + 多示例列表）。outlier 拒绝。返回是否更新。"""
    if emb is None or pid is None or pid < 0:
        return False
    import numpy as np
    e = np.asarray(emb, dtype=np.float32)
    n = np.linalg.norm(e)
    if n > 0:
        e = e / n
    with _persons_lock:
        persons = _load_persons()
        key = str(pid)
        if key not in persons['persons']:
            return False
        pdata = persons['persons'][key]
        proto = _person_proto(pdata)
        # 内部一致性：与现有质心足够相似才更新，防污染
        if proto is not None:
            if _cosine_sim(e, np.asarray(proto, dtype=np.float32)) < _UPDATE_MIN_SIM:
                return False
        cnt = int(pdata.get('count', 1))
        if proto is None:
            new_proto = e
        else:
            new_proto = (np.asarray(proto, dtype=np.float32) * cnt + e) / (cnt + 1)
        nn = np.linalg.norm(new_proto)
        if nn > 0:
            new_proto = new_proto / nn
        pdata['prototype'] = new_proto.astype(np.float32).tolist()
        # 多示例维护：上限 _PERSON_MAX_EXEMPLARS；满时替换与新增最相似的旧示例（保持多样性）
        e_list = e.astype(np.float32).tolist()
        embs = pdata.get('embeddings') or []
        if len(embs) < _PERSON_MAX_EXEMPLARS:
            embs.append(e_list)
        else:
            idx = max(range(len(embs)), key=lambda j: _cosine_sim(e, np.asarray(embs[j], dtype=np.float32)))
            embs[idx] = e_list
        pdata['embeddings'] = embs
        pdata['count'] = cnt + 1
        _save_persons(persons)
        return True


_CLEANUP_MIN_SIM = 0.60  # 兼容保留（v3 用质心，不再拆分）


def cleanup_persons() -> dict:
    """清理人物库：删除 count=0 或 prototype 为空的人物。返回清理报告。
    已确认/已命名的人物（含用户手动新建但尚未提取到人脸特征的）永不清理，
    避免把用户刚建好的人物删掉、导致照片的 person_id 变成悬空引用。"""
    with _persons_lock:
        persons = _load_persons()
        removed = []
        for pid, pdata in list(persons['persons'].items()):
            if pdata.get('count', 0) <= 0 or not _person_proto(pdata):
                if pdata.get('confirmed') or pdata.get('name'):
                    continue
                del persons['persons'][pid]
                removed.append(int(pid))
        if removed:
            _save_persons(persons)
    return {'cleaned': len(removed), 'details': [{'person': p} for p in removed]}


def _albums_path() -> Path:
    return _global_root() / 'albums.json'


def _load_albums() -> dict:
    p = _albums_path()
    try:
        if p.exists():
            data = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(data, dict) and 'albums' in data:
                return data
    except Exception:
        pass
    return {'version': 1, 'albums': []}


def _save_albums(albums: dict) -> None:
    try:
        p = _albums_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(albums, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


def _roots_path() -> Path:
    return Path.home() / '.tgphoto' / 'roots.json'


def _load_roots() -> list:
    try:
        p = _roots_path()
        if p.exists():
            data = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(data, list):
                return [r for r in data if isinstance(r, str)]
            if isinstance(data, dict) and isinstance(data.get('roots'), list):
                return [r for r in data['roots'] if isinstance(r, str)]
    except Exception:
        pass
    return []


def _save_roots(roots: list) -> None:
    try:
        p = _roots_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(roots, ensure_ascii=False, indent=1), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


_FOLDER_STATES_MEM: dict | None = None


def _archived_path() -> Path:
    return _global_root() / 'archived.json'


def _load_folder_states() -> dict:
    """返回 {绝对路径: 'archived'|'tidied'}（内存缓存 + 磁盘）。
    兼容旧格式：v1 只有 archived 列表，v2 增加 tidied 列表。"""
    global _FOLDER_STATES_MEM
    if _FOLDER_STATES_MEM is not None:
        return _FOLDER_STATES_MEM
    out = {}
    try:
        p = _archived_path()
        if p.exists():
            d = json.loads(p.read_text(encoding='utf-8'))
            for x in (d.get('archived') or []):
                if x:
                    out[str(Path(x).resolve())] = 'archived'
            for x in (d.get('tidied') or []):
                if x:
                    out[str(Path(x).resolve())] = 'tidied'
    except Exception:
        pass
    _FOLDER_STATES_MEM = out
    return out


def _save_folder_states(states: dict) -> None:
    """原子写入相册状态并同步内存缓存。states: {path: 'archived'|'tidied'}"""
    global _FOLDER_STATES_MEM
    _FOLDER_STATES_MEM = dict(states)
    archived = sorted(p for p, s in states.items() if s == 'archived')
    tidied = sorted(p for p, s in states.items() if s == 'tidied')
    try:
        p = _archived_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps({'version': 2, 'archived': archived, 'tidied': tidied,
                                   'pregen': _load_pregen_mode()},
                                  ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


def _migrate_album_paths(old: Path, new: Path) -> dict:
    """相册文件夹重命名后，把 _tg_cache 内的数据从旧路径前缀迁移到新路径前缀。
    必须迁移（否则 state 失效 → 保留选择/评分/人物归属全部丢失、分类栏消失）：
      - state.json  photos 键（照片绝对路径）
      - faces.json  faces 键
      - dates.json  键
      - 缩略图/预览/封面缓存文件（按路径哈希命名）
    返回迁移统计。"""
    st = {'state': 0, 'faces': 0, 'dates': 0, 'cache': 0}
    old_s, new_s = str(old), str(new)
    cache = new / '_tg_cache'
    if not cache.is_dir():
        return st
    old_new_photos = {}

    def _mig(resolve_s: str) -> str:
        return new_s + resolve_s[len(old_s):] if resolve_s.startswith(old_s) else resolve_s

    def _mig_json(filename: str, container_key: str | None, stat_key: str) -> None:
        p = cache / filename
        if not p.exists():
            return
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
            obj = d if container_key is None else d.get(container_key)
            if not isinstance(obj, dict):
                return
            out, changed = {}, 0
            for k, v in obj.items():
                nk = _mig(k)
                if nk != k:
                    old_new_photos[k] = nk
                    changed += 1
                out[nk] = v
            if not changed:
                return
            if container_key is None:
                d = out
            else:
                d[container_key] = out
            tmp = p.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, p)
            st[stat_key] = changed
        except Exception:
            pass

    _mig_json('state.json', 'photos', 'state')
    _mig_json('faces.json', 'faces', 'faces')
    _mig_json('dates.json', None, 'dates')

    # 缓存文件按新旧照片路径哈希重命名（thumb/preview/preview_full/封面）
    seen = set()
    for old_photo, new_photo in old_new_photos.items():
        try:
            h_old = _path_hash(Path(old_photo))
            h_new = _path_hash(Path(new_photo))
        except Exception:
            continue
        if h_old == h_new or h_old in seen:
            continue
        seen.add(h_old)
        for pfx in ('thumb_', 'preview_', 'preview_full_', 'cov_'):
            for ext in ('.jpg', '.sig'):
                a = cache / f'{pfx}{h_old}{ext}'
                if not a.exists():
                    continue
                b = cache / f'{pfx}{h_new}{ext}'
                try:
                    if b.exists():
                        b.unlink()
                    a.rename(b)
                    st['cache'] += 1
                except OSError:
                    pass
    if any(st.values()):
        print(f"  > 文件夹重命名：已迁移 state {st['state']} / faces {st['faces']} / "
              f"dates {st['dates']} / 缓存 {st['cache']} 项")
    return st


def _load_pregen_mode() -> str:
    """当前缩略图预加载模式（'auto'|'on'|'off'），默认 auto。"""
    try:
        p = _archived_path()
        if p.exists():
            mode = json.loads(p.read_text(encoding='utf-8')).get('pregen')
            if mode in ('auto', 'on', 'off'):
                return mode
    except Exception:
        pass
    return 'auto'


def _save_pregen_mode(mode: str) -> None:
    """保存缩略图预加载模式。"""
    if mode not in ('auto', 'on', 'off'):
        return
    try:
        p = _archived_path()
        d = {}
        if p.exists():
            d = json.loads(p.read_text(encoding='utf-8'))
        d['pregen'] = mode
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, p)
    except Exception:
        pass


def _should_pregen(folder_path: str) -> bool:
    """该相册是否应自动预生成缩略图：全局开关 + 相册状态默认。"""
    mode = _load_pregen_mode()
    if mode == 'on':
        return True
    if mode == 'off':
        return False
    # auto：有整理/归档标记的相册不再自动预加载缩略图
    state = _load_folder_states().get(str(Path(folder_path).resolve()), '')
    return state not in ('tidied', 'archived')


def _purge_preview_full(root: Path) -> int:
    """删除相册 _tg_cache 下的全分辨率预览缓存（preview_full_*.jpg 及 .sig）。
    归档终态不再需要预览，释放空间。只删 preview_full，保留 thumb/preview 等。
    返回删除数。"""
    try:
        cache = _cache_dir(root)
        if not cache.is_dir():
            return 0
        removed = 0
        for f in list(cache.glob('preview_full_*.jpg')):
            try:
                f.unlink()
                s = f.with_suffix('.sig')
                if s.exists():
                    s.unlink()
                removed += 1
            except OSError:
                pass
        return removed
    except Exception:
        return 0


_STATE_SUFFIX = {'archived': '_archive', 'tidied': '_tidied'}


def _rename_with_suffix(path: Path, state: str) -> Path | None:
    """把文件夹重命名为带状态后缀的名字（幂等：已有后缀则不变）。
    返回新路径；失败返回 None。"""
    try:
        if not path.is_dir():
            return None
        suffix = _STATE_SUFFIX.get(state)
        if not suffix:
            return None
        if path.name.endswith(suffix):
            return path
        new = path.with_name(path.name + suffix)
        if new.exists():
            return None  # 目标已存在，不覆盖
        path.rename(new)
        return new
    except Exception:
        return None


def _rename_remove_suffix(path: Path) -> Path | None:
    """移除文件夹名末尾的状态后缀（_archive / _tidied）。
    返回新路径；无后缀/失败返回原路径或 None。"""
    try:
        for suffix in _STATE_SUFFIX.values():
            if path.name.endswith(suffix):
                new = path.with_name(path.name[:-len(suffix)])
                if new.exists():
                    return None  # 目标已存在
                path.rename(new)
                return new
        return path
    except Exception:
        return None


def _roles_path() -> Path:
    return _global_root() / 'roles.json'


def _load_roles() -> dict:
    p = _roles_path()
    try:
        if p.exists():
            data = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(data, dict) and 'roles' in data:
                return data
    except Exception:
        pass
    old = Path.home() / '.tgphoto' / 'roles.json'
    if old.exists() and not p.exists():
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(old.read_bytes())
            return json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            pass
    return {'version': 2, 'roles': {}, 'next_id': 1}


def _save_roles(roles: dict) -> None:
    try:
        path = _roles_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(roles, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, path)
    except Exception:
        pass


def _merge_persons(src_id: int, dst_id: int):
    """合并 src→dst（v4 多示例模型）：dst 质心 = 两质心按 count 加权平均并归一化，
    示例列表合并（截取上限），删除 src。src_id == dst_id 时直接返回 False（自合并
    曾在「先取 dst、再删除 src」的实现里把人物自己删掉）。"""
    import numpy as np
    if src_id == dst_id:
        return False
    with _persons_lock:
        persons = _load_persons()
        sk, dk = str(src_id), str(dst_id)
        if sk not in persons['persons'] or dk not in persons['persons']:
            return False
        src = persons['persons'][sk]
        dst = persons['persons'][dk]
        sp = src.get('prototype'); dp = dst.get('prototype')
        sc, dc = int(src.get('count', 1)), int(dst.get('count', 1))
        if sp is not None and dp is not None:
            merged = (np.asarray(sp, dtype=np.float32) * sc +
                      np.asarray(dp, dtype=np.float32) * dc) / (sc + dc)
            n = np.linalg.norm(merged)
            if n > 0:
                dst['prototype'] = (merged / n).astype(np.float32).tolist()
        elif sp is not None:
            dst['prototype'] = sp
        # 合并多示例（保持上限）
        sembs = src.get('embeddings') or []
        if sembs:
            embs = (dst.get('embeddings') or []) + sembs
            dst['embeddings'] = embs[:_PERSON_MAX_EXEMPLARS]
        dst['count'] = sc + dc
        # 命名优先保留已确认的名字
        if not dst.get('name') and src.get('name'):
            dst['name'] = src.get('name', '')
        # 任一方已确认/已命名 → 合并结果仍视为已确认（不再让清理误删）
        dst['confirmed'] = bool(dst.get('confirmed') or src.get('confirmed')
                                or dst.get('name') or src.get('name'))
        del persons['persons'][sk]
        _save_persons(persons)
    with session.lock:
        for g in session.groups:
            for p in g:
                if p.person_id == src_id:
                    p.person_id = dst_id
                if src_id in (p.group_pids or []):
                    p.group_pids = sorted({dst_id if x == src_id else x for x in p.group_pids})
                    if p.is_group and len(p.group_pids) < 2:
                        p.is_group = False
        save_state(session.scan_root, session.groups)
    return True


def _rename_person(pid: int, name: str):
    """重命名人物，并标记 confirmed=True（命名即确认，参与跨库自动匹配）。"""
    with _persons_lock:
        persons = _load_persons()
        key = str(pid)
        if key in persons['persons']:
            persons['persons'][key]['name'] = name
            persons['persons'][key]['confirmed'] = True
            _save_persons(persons)


def _rename_role(rid: int, name: str):
    with _persons_lock:
        roles = _load_roles()
        key = str(rid)
        if key in roles['roles']:
            roles['roles'][key]['name'] = name
            _save_roles(roles)
