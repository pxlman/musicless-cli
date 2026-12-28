import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import vapoursynth as vs
from modesty_engine import ModestyFilter, pixelate_plane_inplace

core = vs.core
core.num_threads = 2

STATE_PATH = os.environ.get("MUSICLESS_MODESTY_STATE") or f"/tmp/musicless-mpv-{os.getpid()}/modesty.json"
MODEL_DIR = os.environ.get("MUSICLESS_MODESTY_DIR") or None
THREADS = int(os.environ.get("MUSICLESS_MODESTY_THREADS", "3"))
STRIDE = int(os.environ.get("MUSICLESS_MODESTY_STRIDE", "4"))

engine = ModestyFilter(model_dir=MODEL_DIR, threads=THREADS, stride=STRIDE)

_cfg = {"target": "women", "style": "outline", "indecent": False}
_cfg_mtime = -1


def _reload_cfg(force=False):
    global _cfg, _cfg_mtime
    try:
        st = os.stat(STATE_PATH)
        if not force and st.st_mtime_ns == _cfg_mtime:
            return
        _cfg_mtime = st.st_mtime_ns
        with open(STATE_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        new_cfg = {
            "target": data.get("target", "off"),
            "style": data.get("style", "outline"),
            "indecent": bool(data.get("indecent", False)),
        }
        if new_cfg != _cfg:
            _cfg = new_cfg
            engine.reset_temporal()
    except FileNotFoundError:
        pass
    except Exception:
        pass


_reload_cfg(force=True)

clip = video_in  # injected by mpv
sw = min(clip.width, 320)
sh = max(16, int(round(clip.height * (sw / float(max(1, clip.width))))))
sw = max(16, sw & ~1)
sh = max(16, sh & ~1)

if clip.format.id == vs.YUV420P8:
    yuv = clip
elif clip.format.color_family == vs.RGB:
    yuv = core.resize.Bilinear(clip, format=vs.YUV420P8, matrix_s="709")
else:
    yuv = core.resize.Bilinear(clip, format=vs.YUV420P8)

if clip.format.color_family == vs.RGB:
    small_rgb = core.resize.Bilinear(clip, width=sw, height=sh, format=vs.RGB24)
else:
    small_rgb = core.resize.Bilinear(clip, width=sw, height=sh, format=vs.RGB24, matrix_in_s="709")


def _process_frame(n, f):
    _reload_cfg()
    main_f, det_f = f[0], f[1]
    target = _cfg["target"]
    style = _cfg["style"]
    indecent = _cfg["indecent"]
    if target == "off" and not indecent:
        return main_f

    r = np.asarray(det_f[0])
    g = np.asarray(det_f[1])
    b = np.asarray(det_f[2])
    bgr_small = np.ascontiguousarray(np.stack((b, g, r), axis=-1))

    full_f, mask = engine.analyze(n, bgr_small, target, style, indecent)
    if not full_f and mask is None:
        return main_f

    fout = main_f.copy()
    for p in range(3):
        pixelate_plane_inplace(np.asarray(fout[p]), full_f, mask)
    return fout


out = core.std.ModifyFrame(yuv, [yuv, small_rgb], _process_frame)
out.set_output()
