#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""每次运行一个独立日志文件：时间戳命名、分级、轮转、清理，并与 rospy 桥接。

设计目标：
  * 独立文件：<log_dir>/run_YYYYmmdd_HHMMSS_p<pid>.log
    时间戳精确到秒 + pid，连续两次启动不会互相覆盖；
  * 单次运行内轮转：超过 max_bytes 切成 .1/.2…，最多保留 backup_count 份；
  * 跨运行清理：删除 keep_days 天前的日志，并把文件总数压到 max_files 以内
    （清理在新建文件之前做，不会误删当前文件）；
  * 分级：DEBUG / INFO / WARNING / ERROR，由 ~log_level 控制；
  * 内容：启动横幅（时间/pid/主机/python/命令行）、关键函数进出与耗时、
    变量状态、异常与完整堆栈、结束时间与总时长；
  * rospy.loginfo/logwarn/... 走 'rosout' logger 冒泡到 root，自动写进同一个
    文件，所以业务代码里既有的日志不需要改一行。

用法（LZR_run.py）：
    from run_logger import setup_run_logger, log_calls, log_state
    log = setup_run_logger(base_dir='/home/abot/117843', level='info')

    @log_calls()                    # INFO：记录入参、返回值、耗时
    def goto(self, p, ...): ...

    @log_calls('debug')             # 高频函数压到 DEBUG，避免刷屏
    def _make_plan(self, ...): ...

    log_state('脱困候选', count=3, first=(1.2, 1.0))

离线（没有 ROS）也能单独用：不依赖 rospy，纯标准库。
"""
import atexit
import functools
import glob
import logging
import logging.handlers
import os
import socket
import sys
import time
import traceback

LOG_FORMAT = '%(asctime)s.%(msecs)03d %(levelname)-5s [%(name)s] %(message)s'
LOG_DATEFMT = '%Y-%m-%d %H:%M:%S'

# 字符串级别 -> logging 常量；'warn' 与 ROS 的写法保持一致
_LEVELS = {
    'debug': logging.DEBUG,
    'info': logging.INFO,
    'warn': logging.WARNING,
    'warning': logging.WARNING,
    'error': logging.ERROR,
    'fatal': logging.CRITICAL,
}

_state = {'logger': None, 'path': None, 'start': None, 'finished': False}


def _level(value, default=logging.INFO):
    """接受 'debug'/'info'/… 或 logging 常量。"""
    if isinstance(value, int):
        return value
    return _LEVELS.get(str(value).strip().lower(), default)


def _brief(value, max_len=80):
    """把入参/返回值压成一行，超长截断——日志里不需要完整数组。"""
    try:
        text = repr(value)
    except Exception:                       # noqa: BLE001 自定义对象 repr 可能抛
        text = '<unrepr %s>' % type(value).__name__
    if len(text) > max_len:
        text = text[:max_len - 3] + '...'
    return text


def _human(seconds):
    seconds = int(round(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return '%dh%02dm%02ds' % (hours, minutes, secs)
    if minutes:
        return '%dm%02ds' % (minutes, secs)
    return '%ds' % secs


def cleanup_old(log_dir, keep_days=7.0, max_files=30, prefix='run', logger=None):
    """删除过期日志与超额的最旧日志，返回删除个数。

    两级策略：
      1) mtime 超过 keep_days 天的全部删除（keep_days<=0 表示不按时间清）；
      2) 剩下的按 mtime 升序，只保留最新的 max_files 个（<=0 表示不按数量清）。
    轮转出来的 .1/.2 也匹配 '*_*.log*'，一起参与统计。
    """
    logger = logger or logging.getLogger('run_logger')
    pattern = os.path.join(log_dir, '%s_*.log*' % prefix)
    files = sorted(glob.glob(pattern), key=lambda p: _mtime(p))
    if not files:
        return 0

    removed = 0
    now = time.time()
    keep = []
    for path in files:
        mtime = _mtime(path)
        if mtime is None:
            continue
        age_days = (now - mtime) / 86400.0
        if keep_days > 0 and age_days > keep_days:
            if _remove(path):
                removed += 1
            continue
        keep.append(path)

    if max_files > 0:
        while len(keep) > max_files:
            if _remove(keep.pop(0)):
                removed += 1

    if removed:
        logger.info('日志清理：删除 %d 个旧文件，现有 %d 个（上限 %d 个 / %.1f 天）',
                    removed, len(keep), max_files, keep_days)
    return removed


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _remove(path):
    try:
        os.remove(path)
        return True
    except OSError:
        return False


def setup_run_logger(base_dir=None, log_dir=None, level='info',
                     max_bytes=5 * 1024 * 1024, backup_count=3,
                     keep_days=7.0, max_files=30, console=False,
                     prefix='run', node='navigation_demo'):
    """创建本次运行的日志文件并接管 root / rosout，返回 logger。

    参数都可以由调用方从 ROS 私有参数读进来（见 LZR_run.py 的 ~log_*），
    本模块不依赖 rospy，便于离线单测。
    """
    lvl = _level(level)
    base_dir = base_dir or os.getcwd()
    log_dir = os.path.abspath(log_dir or os.path.join(base_dir, 'logs'))
    try:
        os.makedirs(log_dir)
    except OSError:
        pass

    logger = logging.getLogger('run_logger')
    logger.setLevel(lvl)
    # 不给自己挂 handler：文件 handler 挂在 root 上，靠冒泡统一落盘。
    # propagate 必须是 True，否则 setup() 自己的启动/结束横幅写不进文件。
    logger.propagate = True

    # 先清理再建文件：预留本次要新建的 1 个位置，否则清理到 max_files 后
    # 再建一个就会变成 max_files + 1
    cleanup_old(log_dir, keep_days=keep_days,
                max_files=(max_files - 1) if max_files > 0 else 0,
                prefix=prefix, logger=logger)

    path = os.path.join(
        log_dir, '%s_%s_p%d.log' % (prefix, time.strftime('%Y%m%d_%H%M%S'),
                                    os.getpid()))
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATEFMT)

    file_handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=max_bytes, backupCount=backup_count, encoding='utf-8')
    file_handler.setLevel(lvl)
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    # root 不能低于 INFO，否则 rosout 的 info 在冒泡途中就被丢了；
    # 真正的级别过滤交给 file_handler。
    root.setLevel(min(lvl, logging.INFO))
    root.addHandler(file_handler)

    ros_logger = logging.getLogger('rosout')
    ros_logger.setLevel(lvl)
    ros_logger.propagate = True

    if console:
        stream = logging.StreamHandler()
        stream.setLevel(lvl)
        stream.setFormatter(formatter)
        root.addHandler(stream)

    _state.update({'logger': logger, 'path': path,
                   'start': time.time(), 'finished': False})

    logger.info('=' * 78)
    logger.info('运行开始 %s', time.strftime('%Y-%m-%d %H:%M:%S'))
    logger.info('日志文件 %s', path)
    logger.info('轮转策略 单文件 %.1fMB × %d 份；保留 %.1f 天 / 最多 %d 个文件',
                max_bytes / 1048576.0, backup_count, keep_days, max_files)
    logger.info('运行环境 主机 %s  pid %d  python %s  节点 %s',
                socket.gethostname(), os.getpid(),
                sys.version.split()[0], node)
    logger.info('命令行 %s', ' '.join(sys.argv))
    logger.info('=' * 78)

    atexit.register(finish)
    install_excepthook(logger)
    return logger


def finish(reason=''):
    """记录结束时间与总时长（atexit 自动调用，也可手动调用）。"""
    st = _state
    if st['finished'] or st['logger'] is None or st['start'] is None:
        return
    st['finished'] = True
    elapsed = time.time() - st['start']
    st['logger'].info('=' * 78)
    st['logger'].info('运行结束 %s，总时长 %s（%.1fs）%s',
                      time.strftime('%Y-%m-%d %H:%M:%S'),
                      _human(elapsed), elapsed,
                      ('，原因：%s' % reason) if reason else '')
    st['logger'].info('=' * 78)


def install_excepthook(logger=None):
    """未捕获异常（含 ROS 回调里冒出来的）写完整堆栈，再交给原 hook。"""
    logger = logger or logging.getLogger('run_logger')
    previous = sys.excepthook

    def hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            logger.warning('收到 Ctrl-C，进程退出')
            finish('KeyboardInterrupt')
            return previous(exc_type, exc_value, exc_tb)
        logger.error('未捕获异常：\n%s',
                     ''.join(traceback.format_exception(exc_type, exc_value, exc_tb)))
        finish('未捕获异常 %s' % getattr(exc_type, '__name__', exc_type))
        return previous(exc_type, exc_value, exc_tb)

    sys.excepthook = hook


def log_calls(level='info', max_len=80, skip_self=True):
    """函数进出记录：入参、返回值、耗时；异常时打堆栈并原样抛出。

    skip_self=True 时把第一个参数（self/cls）换成类名，日志里是
    'NavigationDemo.goto(...)'，不会把整个对象 repr 打出来。
    """
    log_level = _level(level)

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = logging.getLogger('call')
            owner = ''
            shown = args
            if skip_self and args:
                owner = type(args[0]).__name__
                shown = args[1:]
            name = '%s.%s' % (owner, func.__name__) if owner else func.__name__

            parts = [_brief(a, max_len) for a in shown]
            parts += ['%s=%s' % (k, _brief(v, max_len)) for k, v in kwargs.items()]
            logger.log(log_level, '-> %s(%s)', name, ', '.join(parts))

            started = time.time()
            try:
                result = func(*args, **kwargs)
            except Exception:                       # noqa: BLE001 记完照常抛
                logger.exception('!! %s 抛出异常（%.1f ms）',
                                 name, (time.time() - started) * 1000.0)
                raise
            logger.log(log_level, '<- %s = %s（%.1f ms）', name,
                       _brief(result, max_len), (time.time() - started) * 1000.0)
            return result

        return wrapper

    return decorator


def log_state(tag, **values):
    """记录一组变量快照（决策依据、候选列表、参数值等）。"""
    logging.getLogger('state').info(
        '[state] %s: %s', tag,
        ', '.join('%s=%s' % (k, _brief(v, 120)) for k, v in values.items()))


def get_logger(name='mission'):
    """业务模块自己的 logger（同样写进本次运行的文件）。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    return logger


def current_path():
    """本次运行的日志路径；未初始化返回 None。"""
    return _state['path']
