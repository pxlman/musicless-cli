#!/usr/bin/env python3
"""
modesty_engine.py — Local ONNX person-covering engine (YOLO11n-seg + YuNet + InsightFace genderage + nsfwjs)
Used by mpv/modesty_filter.vpy (live VapourSynth) and offline ffmpeg video export.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "sha256": None,
    },
    "genderage": {
        "filename": "genderage.onnx",
        "url": "https://huggingface.co/rupeshs/antelopev2/resolve/main/genderage.onnx",
        "sha256": "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
    },
    "yolo11n_seg": {
        "filename": "yolo11n-seg.onnx",
        "url": "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/dynamic/yolo11n-seg.onnx",
        "sha256": None,
    },
    "nsfw": {
        "filename": "nsfwjs.onnx",
        "url": "https://huggingface.co/deepghs/imgutils-models/resolve/main/nsfw/nsfwjs.onnx",
        "sha256": "510dce55edcd1cf8281cbe906dedb3f4963f8814bc1edfbd42d3bf261148df2d",
    },
}


def default_model_dir() -> Path:
    env = os.environ.get("MUSICLESS_MODESTY_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(xdg) / "musicless" / "modesty"


def ensure_model(key: str, model_dir: Path) -> Path:
    spec = MODELS[key]
    dest = model_dir / spec["filename"]
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[modesty] downloading {spec['filename']} -> {dest}", file=sys.stderr, flush=True)
    try:
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "musicless-cli"})
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                if spec["sha256"]:
                    h.update(chunk)
        if spec["sha256"] and h.hexdigest().lower() != spec["sha256"].lower():
            raise ValueError(f"SHA-256 mismatch for {spec['filename']}: {h.hexdigest()}")
        os.replace(tmp, dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def required_models(target: str, style: str, indecent: bool):
    keys = []
    if target != "off":
        keys.append("yolo11n_seg")
        if style == "face" or target in ("women", "men"):
            keys.append("yunet")
        if target in ("women", "men"):
            keys.append("genderage")
    if indecent:
        keys.append("nsfw")
    return keys


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def _iou(a, b) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


class ModestyFilter:
    """Fail-closed person & scene covering engine."""

    YOLO_SIZE = 320
    PERSON_CONF = 0.35
    FACE_CONF = 0.55
    GENDER_MARGIN = 0.25

    def __init__(self, model_dir=None, threads: int = 4, stride: int = 3):
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self.threads = max(1, int(threads))
        self.stride = max(1, int(stride))

        self._ort = None
        self._yolo = None
        self._gender = None
        self._nsfw = None
        self._nsfw_nhwc = False
        self._nsfw_hw = (224, 224)
        self._yunet = None
        self._yunet_size = (0, 0)

        self._last_n = -9999
        self._last_thumb = None
        self._last_mask = None
        self._last_full = False
        self._tracks = []

    def _make_session(self, path: Path):
        if self._ort is None:
            import onnxruntime as ort
            self._ort = ort
        opts = self._ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return self._ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _ensure_loaded(self, target: str, style: str, indecent: bool):
        for key in required_models(target, style, indecent):
            if key == "yolo11n_seg" and self._yolo is None:
                self._yolo = self._make_session(ensure_model("yolo11n_seg", self.model_dir))
            elif key == "genderage" and self._gender is None:
                self._gender = self._make_session(ensure_model("genderage", self.model_dir))
            elif key == "nsfw" and self._nsfw is None:
                self._nsfw = self._make_session(ensure_model("nsfw", self.model_dir))
                shp = self._nsfw.get_inputs()[0].shape
                if len(shp) == 4 and shp[-1] == 3:
                    self._nsfw_nhwc = True
                    h = shp[1] if isinstance(shp[1], int) and shp[1] > 0 else 224
                    w = shp[2] if isinstance(shp[2], int) and shp[2] > 0 else 224
                    self._nsfw_hw = (h, w)
                else:
                    self._nsfw_nhwc = False
                    h = shp[2] if len(shp) == 4 and isinstance(shp[2], int) and shp[2] > 0 else 224
                    w = shp[3] if len(shp) == 4 and isinstance(shp[3], int) and shp[3] > 0 else 224
                    self._nsfw_hw = (h, w)
            elif key == "yunet" and self._yunet is None:
                mpath = str(ensure_model("yunet", self.model_dir))
                ctor = getattr(cv2, "FaceDetectorYN_create", None) or cv2.FaceDetectorYN.create
                self._yunet = ctor(mpath, "", (320, 320), self.FACE_CONF, 0.3, 50)
                self._yunet_size = (320, 320)

    def reset_temporal(self):
        self._last_n = -9999
        self._last_thumb = None
        self._last_mask = None
        self._last_full = False
        self._tracks = []

    def _detect_faces(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        if self._yunet_size != (w, h):
            self._yunet.setInputSize((w, h))
            self._yunet_size = (w, h)
        _, faces = self._yunet.detect(bgr)
        if faces is None or len(faces) == 0:
            return []
        res = []
        for f in faces:
            x1, y1, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            score = float(f[14]) if len(f) > 14 else 1.0
            if bw > 2 and bh > 2 and score >= self.FACE_CONF:
                res.append((max(0.0, x1), max(0.0, y1), min(float(w), x1 + bw), min(float(h), y1 + bh), score))
        return res

    def _classify_gender(self, bgr: np.ndarray, box) -> float:
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = box[:4]
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(bw, bh) * 1.5
        half = side * 0.5
        ix1, iy1 = int(round(cx - half)), int(round(cy - half))
        ix2, iy2 = int(round(cx + half)), int(round(cy + half))
        pad_l, pad_t = max(0, -ix1), max(0, -iy1)
        pad_r, pad_b = max(0, ix2 - w), max(0, iy2 - h)
        crop = bgr[max(0, iy1):min(h, iy2), max(0, ix1):min(w, ix2)]
        if crop.size == 0:
            return 0.0
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_LINEAR)
        rgb = crop[:, :, ::-1].astype(np.float32)
        inp = np.transpose(rgb, (2, 0, 1))[None, :, :, :]
        in_name = self._gender.get_inputs()[0].name
        out = self._gender.run(None, {in_name: inp})[0][0]
        diff = float(out[1] - out[0])
        if abs(diff) < self.GENDER_MARGIN:
            return 0.0
        return float(np.tanh(diff))

    def _detect_persons(self, bgr: np.ndarray, need_masks: bool):
        h, w = bgr.shape[:2]
        sz = self.YOLO_SIZE
        scale = min(sz / w, sz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (sz - nw) // 2, (sz - nh) // 2

        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        rgb = canvas[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        inp = np.transpose(rgb, (2, 0, 1))[None, :, :, :]

        in_name = self._yolo.get_inputs()[0].name
        outs = self._yolo.run(None, {in_name: inp})
        pred = outs[0][0].T
        scores = pred[:, 4]
        keep_idx = scores >= self.PERSON_CONF
        if not np.any(keep_idx):
            return []

        pred = pred[keep_idx]
        scores = scores[keep_idx]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)
        nms_idx = _nms(boxes, scores, 0.45)[:12]

        protos = outs[1][0] if (need_masks and len(outs) > 1) else None
        results = []
        for idx in nms_idx:
            bx1, by1, bx2, by2 = boxes[idx]
            x1 = float(np.clip((bx1 - pad_x) / scale, 0, w))
            y1 = float(np.clip((by1 - pad_y) / scale, 0, h))
            x2 = float(np.clip((bx2 - pad_x) / scale, 0, w))
            y2 = float(np.clip((by2 - pad_y) / scale, 0, h))
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            pmask = None
            if protos is not None and pred.shape[1] >= 116:
                mh, mw = protos.shape[1], protos.shape[2]
                coeff = pred[idx, 84:116]
                logits = coeff @ protos.reshape(32, -1)
                prob = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).reshape(mh, mw)
                sx, sy = mw / float(sz), mh / float(sz)
                px1 = max(0, int(round(pad_x * sx)))
                py1 = max(0, int(round(pad_y * sy)))
                px2 = min(mw, int(round((pad_x + nw) * sx)))
                py2 = min(mh, int(round((pad_y + nh) * sy)))
                crop_p = prob[py1:py2, px1:px2]
                if crop_p.size > 0:
                    full_p = cv2.resize(crop_p, (w, h), interpolation=cv2.INTER_LINEAR)
                    pmask = np.zeros((h, w), dtype=np.uint8)
                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
                    pmask[iy1:iy2, ix1:ix2] = (full_p[iy1:iy2, ix1:ix2] >= 0.45).astype(np.uint8)
            results.append({"box": (x1, y1, x2, y2), "score": float(scores[idx]), "mask": pmask})
        return results

    def _is_indecent(self, bgr: np.ndarray) -> bool:
        nh, nw = self._nsfw_hw
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        inp = img[None, :, :, :] if self._nsfw_nhwc else np.transpose(img, (2, 0, 1))[None, :, :, :]
        in_name = self._nsfw.get_inputs()[0].name
        logits = self._nsfw.run(None, {in_name: inp})[0][0].astype(np.float32)
        if float(np.min(logits)) < 0.0 or abs(float(np.sum(logits)) - 1.0) > 0.05:
            e = np.exp(logits - np.max(logits))
            probs = e / np.sum(e)
        else:
            probs = logits
        if len(probs) >= 5:
            hentai, porn, sexy = float(probs[1]), float(probs[3]), float(probs[4])
            return (porn >= 0.45) or (hentai >= 0.50) or (sexy >= 0.70) or ((porn + hentai + 0.6 * sexy) >= 0.60)
        return len(probs) == 2 and float(probs[1]) >= 0.60

    def _smooth_gender_vote(self, box, raw_vote: float, new_tracks: list) -> float:
        best_iou, prev_score = 0.0, 0.0
        for tr in self._tracks:
            ov = _iou(box, tr["box"])
            if ov > best_iou:
                best_iou = ov
                prev_score = tr["score"]
        if best_iou >= 0.25:
            score = prev_score * 0.65 + raw_vote * 0.35 if raw_vote != 0.0 else prev_score * 0.85
        else:
            score = raw_vote
        new_tracks.append({"box": box, "score": score})
        return score

    def _should_cover_vote(self, target: str, vote: float) -> bool:
        if target == "everyone":
            return True
        if target == "women":
            return vote < 0.22
        if target == "men":
            return vote > -0.22
        return False

    def analyze(self, frame_n: int, bgr_small: np.ndarray, target: str, style: str, indecent: bool):
        if target == "off" and not indecent:
            return False, None

        thumb = cv2.resize(bgr_small, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        scene_cut = False
        if self._last_thumb is not None:
            if float(np.mean(np.abs(thumb - self._last_thumb))) > 18.0:
                scene_cut = True
                self._tracks = []

        need_run = (
            scene_cut
            or self._last_thumb is None
            or abs(frame_n - self._last_n) >= self.stride
            or frame_n < self._last_n
        )
        if not need_run:
            return self._last_full, self._last_mask

        self._last_n = frame_n
        self._last_thumb = thumb

        try:
            self._ensure_loaded(target, style, indecent)
        except Exception as e:
            print(f"[modesty] model load failed (fail-closed): {e}", file=sys.stderr, flush=True)
            self._last_full, self._last_mask = True, None
            return True, None

        if indecent and self._is_indecent(bgr_small):
            self._last_full, self._last_mask = True, None
            return True, None

        if target == "off":
            self._last_full, self._last_mask = False, None
            return False, None

        h, w = bgr_small.shape[:2]
        persons = self._detect_persons(bgr_small, need_masks=(style == "outline"))
        faces = self._detect_faces(bgr_small) if (style == "face" or target in ("women", "men")) else []

        mask = np.zeros((h, w), dtype=np.uint8)
        any_covered = False
        used_faces = set()
        new_tracks = []
        pad_px = max(4, int(round(w * 0.025)))

        def paint_box(b, pad=pad_px):
            nonlocal any_covered
            x1 = max(0, int(b[0]) - pad)
            y1 = max(0, int(b[1]) - pad)
            x2 = min(w, int(np.ceil(b[2])) + pad)
            y2 = min(h, int(np.ceil(b[3])) + pad)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1
                any_covered = True

        for p in persons:
            px1, py1, px2, py2 = p["box"]
            matched_faces = []
            for fi, fb in enumerate(faces):
                fcx, fcy = (fb[0] + fb[2]) * 0.5, (fb[1] + fb[3]) * 0.5
                if (px1 - 6 <= fcx <= px2 + 6) and (py1 - 6 <= fcy <= py1 + (py2 - py1) * 0.65):
                    matched_faces.append((fi, fb))
                    used_faces.add(fi)

            if target == "everyone":
                cover = True
            else:
                raw_vote = 0.0
                if matched_faces:
                    best_f = max(matched_faces, key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]))[1]
                    raw_vote = self._classify_gender(bgr_small, best_f)
                smooth_vote = self._smooth_gender_vote(p["box"], raw_vote, new_tracks)
                cover = self._should_cover_vote(target, smooth_vote)

            if not cover:
                continue

            if style == "frame":
                self._tracks = new_tracks
                self._last_full, self._last_mask = True, None
                return True, None
            elif style == "face":
                if matched_faces:
                    for _, fb in matched_faces:
                        paint_box(fb, pad=max(pad_px, int((fb[2] - fb[0]) * 0.25)))
                else:
                    head_h = max(12.0, (py2 - py1) * 0.28)
                    paint_box((px1, py1, px2, min(py2, py1 + head_h)), pad=pad_px)
            elif style == "outline" and p["mask"] is not None:
                mask = np.maximum(mask, p["mask"])
                any_covered = True
            else:
                paint_box(p["box"], pad=pad_px)

        for fi, fb in enumerate(faces):
            if fi in used_faces:
                continue
            if target == "everyone":
                cover = True
            else:
                raw_vote = self._classify_gender(bgr_small, fb)
                smooth_vote = self._smooth_gender_vote(fb[:4], raw_vote, new_tracks)
                cover = self._should_cover_vote(target, smooth_vote)
            if not cover:
                continue
            if style == "frame":
                self._tracks = new_tracks
                self._last_full, self._last_mask = True, None
                return True, None
            paint_box(fb, pad=max(pad_px, int((fb[2] - fb[0]) * 0.30)))

        self._tracks = new_tracks
        if any_covered:
            k = max(3, pad_px | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.dilate(mask, kernel, iterations=1)
            self._last_full, self._last_mask = False, mask
            return False, mask

        self._last_full, self._last_mask = False, None
        return False, None


def pixelate_plane_inplace(plane: np.ndarray, full_frame: bool, mask_small):
    h, w = plane.shape
    blocks_w = 28
    blocks_h = max(16, int(round(blocks_w * h / max(1, w))))
    if full_frame:
        small = cv2.resize(plane, (blocks_w, blocks_h), interpolation=cv2.INTER_AREA)
        plane[:, :] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return
    if mask_small is None:
        return
    ys, xs = np.nonzero(mask_small)
    if ys.size == 0:
        return
    mh, mw = mask_small.shape
    sx, sy = w / float(mw), h / float(mh)
    x1 = max(0, int(np.floor(xs.min() * sx)))
    y1 = max(0, int(np.floor(ys.min() * sy)))
    x2 = min(w, int(np.ceil((xs.max() + 1) * sx)))
    y2 = min(h, int(np.ceil((ys.max() + 1) * sy)))
    rw, rh = x2 - x1, y2 - y1
    if rw <= 0 or rh <= 0:
        return
    roi = plane[y1:y2, x1:x2]
    cell = max(8.0, w / float(blocks_w))
    bw, bh = max(2, int(round(rw / cell))), max(2, int(round(rh / cell)))
    pix = cv2.resize(cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA), (rw, rh), interpolation=cv2.INTER_NEAREST)
    m_crop = mask_small[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    m_full = cv2.resize(m_crop, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    roi[m_full] = pix[m_full]


def pixelate_bgr_inplace(bgr: np.ndarray, full_frame: bool, mask_small):
    if full_frame:
        h, w = bgr.shape[:2]
        bw = 28
        bh = max(16, int(round(bw * h / max(1, w))))
        bgr[:, :, :] = cv2.resize(cv2.resize(bgr, (bw, bh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
        return
    if mask_small is None:
        return
    ys, xs = np.nonzero(mask_small)
    if ys.size == 0:
        return
    h, w = bgr.shape[:2]
    mh, mw = mask_small.shape
    sx, sy = w / float(mw), h / float(mh)
    x1 = max(0, int(np.floor(xs.min() * sx)))
    y1 = max(0, int(np.floor(ys.min() * sy)))
    x2 = min(w, int(np.ceil((xs.max() + 1) * sx)))
    y2 = min(h, int(np.ceil((ys.max() + 1) * sy)))
    rw, rh = x2 - x1, y2 - y1
    if rw <= 0 or rh <= 0:
        return
    roi = bgr[y1:y2, x1:x2]
    cell = max(8.0, w / 28.0)
    bw, bh = max(2, int(round(rw / cell))), max(2, int(round(rh / cell)))
    pix = cv2.resize(cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA), (rw, rh), interpolation=cv2.INTER_NEAREST)
    m_crop = mask_small[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    m_full = cv2.resize(m_crop, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    roi[m_full] = pix[m_full]


def _write_progress(path, payload):
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, p)


def _probe_video(ffprobe_bin: str, path: str):
    res = subprocess.run(
        [
            ffprobe_bin, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames:format=duration",
            "-of", "json", path,
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout)
    st = data["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    fps_str = st.get("r_frame_rate", "30/1")
    num, den = fps_str.split("/")
    fps = float(num) / max(1.0, float(den))
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    nb = st.get("nb_frames")
    total_frames = int(nb) if (nb and str(nb).isdigit()) else int(round(dur * fps))
    return w, h, fps_str, max(1, total_frames)


def _vaapi_available(ffmpeg_bin: str) -> bool:
    if not os.path.exists("/dev/dri/renderD128"):
        return False
    r = subprocess.run(
        [
            ffmpeg_bin, "-v", "error", "-nostdin",
            "-vaapi_device", "/dev/dri/renderD128",
            "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.1",
            "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-f", "null", "-",
        ],
        capture_output=True,
    )
    return r.returncode == 0


def export_blurred_video(args):
    ffmpeg = args.ffmpeg
    w, h, fps_str, total_frames = _probe_video(args.ffprobe, args.input)
    eng = ModestyFilter(args.model_dir, threads=args.threads, stride=args.stride)
    eng._ensure_loaded(args.target, args.style, args.indecent)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.parent / ("." + out_path.name + ".part" + out_path.suffix)

    dec_cmd = [
        ffmpeg, "-v", "error", "-nostdin",
        "-i", args.input, "-an", "-sn", "-dn",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]

    use_vaapi = _vaapi_available(ffmpeg)
    enc_cmd = [ffmpeg, "-v", "error", "-nostdin", "-y"]
    if use_vaapi:
        enc_cmd += ["-vaapi_device", "/dev/dri/renderD128"]
    enc_cmd += [
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", fps_str, "-i", "-",
        "-i", args.input,
    ]
    if args.audio:
        enc_cmd += ["-i", args.audio, "-map", "0:v:0", "-map", "2:a:0", "-map", "1:s?", "-disposition:a:0", "default"]
    else:
        enc_cmd += ["-map", "0:v:0", "-map", "1:a?", "-map", "1:s?"]

    if use_vaapi:
        enc_cmd += ["-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", "22"]
    else:
        enc_cmd += ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]

    ext_low = out_path.suffix.lower()
    if ext_low == ".webm":
        enc_cmd += ["-c:a", "libopus", "-b:a", "160k"]
    else:
        enc_cmd += ["-c:a", "copy"]
    enc_cmd += ["-c:s", "copy"]
    if ext_low in (".mp4", ".m4v", ".mov"):
        enc_cmd += ["-movflags", "+faststart"]
    enc_cmd.append(str(tmp_out))

    frame_bytes = w * h * 3
    work_w = min(w, 320)
    work_h = max(16, int(round(h * (work_w / float(w)))))

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            bgr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            small = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            full_f, mask = eng.analyze(n, small, args.target, args.style, args.indecent)
            if full_f or mask is not None:
                pixelate_bgr_inplace(bgr, full_f, mask)
            enc.stdin.write(bgr.tobytes())
            n += 1
            if n % 15 == 0:
                pct = int(min(99, round((n / float(total_frames)) * 100)))
                _write_progress(args.progress_file, {"type": "saving", "pct": pct})
        enc.stdin.close()
        dec.wait()
        enc.wait()
        if enc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg export failed (dec={dec.returncode}, enc={enc.returncode})")
        os.replace(tmp_out, out_path)
        _write_progress(args.progress_file, {"type": "done", "pct": 100})
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink()
        raise
    finally:
        for proc in (dec, enc):
            if proc and proc.poll() is None:
                proc.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(default_model_dir()))
    ap.add_argument("--download", action="store_true", help="download required models and exit")
    ap.add_argument("--target", choices=["off", "women", "men", "everyone"], default="women")
    ap.add_argument("--style", choices=["outline", "box", "face", "frame"], default="outline")
    ap.add_argument("--indecent", action="store_true")
    ap.add_argument("--export", action="store_true", help="export blurred video via ffmpeg")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--audio", default="")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--progress-file", default="")
    args = ap.parse_args()

    if args.download:
        mdir = Path(args.model_dir)
        for key in required_models(args.target, args.style, args.indecent):
            ensure_model(key, mdir)
        print("models ready", flush=True)
        return

    if args.export:
        if not args.input or not args.output:
            raise SystemExit("--export requires --input and --output")
        export_blurred_video(args)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
