"""运行时状态：CancelToken 取消令牌、RuntimeSession 会话、统一任务进度系统。"""
import threading
import time

class CancelToken:
    """一次相册会话的取消令牌：cancel() 后所有持有该令牌的检查点立即感知。"""
    __slots__ = ('_event',)

    def __init__(self):
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        """等待被取消（可被 cancel() 立即唤醒）；返回 True 表示已取消。"""
        return self._event.wait(timeout)


class RuntimeSession:
    """进程级运行时状态（单用户本地工具）：
    - 控制面：取消令牌 token、paused 标志、scan_lock（串行扫描）
    - 数据面：当前照片库会话 groups / photo_list / photo_dict / current_dir / scan_root
      统一由 self.lock（RLock）守护。原先它们是散落的模块级全局变量。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._token = CancelToken()
        self._paused = False
        self.scan_lock = threading.Lock()
        # ── 照片库会话数据（原模块级全局变量）──
        self.lock = threading.RLock()
        self.groups: list = []          # list[list[Photo]]
        self.photo_list: list = []      # 扁平照片列表
        self.photo_dict: dict = {}      # {photo_id: Photo}
        self.current_dir: str = ""      # 当前相册路径
        self.scan_root: str = ""        # 扫描根（安全校验用）

    def current(self) -> CancelToken:
        with self._lock:
            return self._token

    def renew(self) -> CancelToken:
        """进入新相册 / 回主页：作废旧令牌并返回新令牌。"""
        with self._lock:
            self._token.cancel()
            self._token = CancelToken()
            return self._token

    def set_paused(self, v: bool) -> None:
        with self._lock:
            self._paused = bool(v)

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused


session = RuntimeSession()


_scan_run_lock = session.scan_lock


def _set_gen_pause(v: bool) -> None:
    session.set_paused(v)


def _gen_paused() -> bool:
    return session.is_paused()


def _scan_gen_take() -> CancelToken:
    """取当前相册会话的取消令牌（本次扫描/预生成/评分共享）。"""
    return session.current()


def _scan_gen_bump() -> CancelToken:
    """作废旧的取消令牌并返回新令牌（主页/新扫描请求调用）。"""
    return session.renew()


def _scan_gen_stale(gen) -> bool:
    """该令牌是否已被更新请求（主页/新相册）取消。"""
    return gen.cancelled() if isinstance(gen, CancelToken) else True


_TASK = {'id': 0, 'name': '', 'phase': '', 'cur': 0, 'total': 0,
         'msg': '', 'trace': [''], 'detail': '', 't0': 0.0, 'done': True, 'err': ''}


_TASK_LOCK = threading.RLock()


def _task_ensure(name: str, msg: str = '') -> int:
    """若当前无活跃任务则开一个并返回任务 id（>0）；
    已有任务（嵌套调用）则返回 0，由上层统一 end，避免任务名被覆盖。"""
    with _TASK_LOCK:
        if _TASK['done']:
            return _task_begin(name, msg)
        return 0


def _task_begin(name: str, msg: str = '') -> int:
    """开始一个新任务（同时只有一个前台任务在展示）。"""
    import time as _t
    with _TASK_LOCK:
        _TASK.update(id=_TASK['id'] + 1, name=name, phase='', cur=0, total=0,
                     msg=msg, trace=[(msg or name)], detail='', t0=_t.time(),
                     done=False, err='')
        return _TASK['id']


def _task_detail(msg: str) -> None:
    """更新"当前正在做什么"的实时说明（进度条下方第二行；不写 trace）。"""
    with _TASK_LOCK:
        if _TASK['done']:
            return
        _TASK['detail'] = msg


def _task_phase(phase: str, total: int = 0, cur: int = 0) -> None:
    """切换阶段（即"任务说明"），并重置/设定该阶段总量。"""
    with _TASK_LOCK:
        if _TASK['done']:
            return
        _TASK['phase'] = phase
        _TASK['total'] = total
        _TASK['cur'] = cur


def _task_tick(cur: int | None = None, total: int | None = None) -> None:
    """推进进度（每处理一项调用；调用频率低，开销可忽略）。"""
    with _TASK_LOCK:
        if _TASK['done']:
            return
        if total is not None:
            _TASK['total'] = total
        if cur is not None:
            _TASK['cur'] = cur
        else:
            _TASK['cur'] += 1


def _task_note(msg: str) -> None:
    """追加一条 trace（首行在开始时就已固定，这里记录过程/异常）。"""
    with _TASK_LOCK:
        tr = _TASK['trace']
        tr.append(msg)
        if len(tr) > 20:
            del tr[1:len(tr) - 19]   # 保留首行 + 最近 19 条


def _task_end(msg: str = '', err: str = '', tid: int | None = None) -> None:
    """结束任务。tid 非空时只有当前任务 id 匹配才生效，
    避免旧的已取消后台任务迟到的 end 把新任务（如扫描）误标为完成。"""
    with _TASK_LOCK:
        if tid is not None and tid and _TASK['id'] != tid:
            return
        _TASK['done'] = True
        if msg:
            _TASK['msg'] = msg
            _TASK['trace'].append(msg)
            _TASK['detail'] = ''
        if err:
            _TASK['err'] = err
            _TASK['trace'].append('错误: ' + err)


def _task_snap() -> dict:
    """前端轮询用的快照（含耗时、百分比、trace 首行、实时说明、解码并发统计）。"""
    import time as _t
    with _TASK_LOCK:
        d = dict(_TASK)
        d['trace'] = list(_TASK['trace'])
    d['elapsed'] = round(_t.time() - d['t0'], 1) if d['t0'] else 0
    t = d['total']
    d['pct'] = (round(100 * d['cur'] / t) if t else 0)
    d['head'] = d['trace'][0] if d['trace'] else ''
    try:
        # 延迟导入：imaging 依赖 state（避免模块级循环导入）
        from .imaging import _decode_stats
        d['decoder'] = _decode_stats()
    except Exception:
        d['decoder'] = {}
    return d
