#!/usr/bin/env python3
"""
extract_audio.py — Streaming full-video music remover for mpv/musicless.lua.
Separates audio in 10s chunks into a seekable progressive HLS playlist + final gapless .m4a.
Supports spleeter, uvr (MDX-Net), and tiger (TIGER-DnR, always keeps dialogue+sfx).
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SR = 44100
UVR_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models"
TIGER_URL = "https://huggingface.co/audiojs/tiger-dnr/resolve/main/tiger.int8.onnx"
TIGER_SHA256 = "2189859ac7e89cf4d9d284c6f393e737aaa2b3233ed7ee424ad622012bce7bca"


def default_model_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(xdg) / "musicless"


def ensure_download(url: str, dest: Path, sha256: str = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[musicless] downloading {dest.name} -> {dest}", file=sys.stderr, flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "musicless-cli"})
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                if sha256:
                    h.update(chunk)
        if sha256 and h.hexdigest().lower() != sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {dest.name}: {h.hexdigest()}")
        os.replace(tmp, dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


class TigerSeparator:
    """TIGER-DnR INT8 ONNX separator: always keeps dialogue + sfx (single-pass mono + stereo Wiener mask)."""

    N_FFT = 2048
    HOP = 512
    PAD = 1024
    SEG_LEN = 529200    # 12.0s @ 44.1 kHz -> 1034 STFT frames
    STEP_LEN = 441000   # 10.0s hop -> 2.0s overlap
    OV_LEN = 88200
    N_FRAMES = 1034

    def __init__(self, model_path: Path, threads: int):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.N_FFT, dtype=np.float64) / self.N_FFT)).astype(np.float32)
        self.fade = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, self.OV_LEN, dtype=np.float32))).astype(np.float32)
        self.out_len = self.N_FFT + (self.N_FRAMES - 1) * self.HOP
        w2 = self.win * self.win
        win_sq = np.zeros(self.out_len, dtype=np.float32)
        for i in range(self.N_FRAMES):
            s = i * self.HOP
            win_sq[s:s + self.N_FFT] += w2
        self.win_sq_trim = np.maximum(win_sq[self.PAD:self.PAD + self.SEG_LEN], 1e-8)

    def _stft_c(self, x: np.ndarray) -> np.ndarray:
        xp = np.pad(x.astype(np.float32, copy=False), (self.PAD, self.PAD), mode="reflect")
        strides = (xp.strides[0] * self.HOP, xp.strides[0])
        frames = np.lib.stride_tricks.as_strided(xp, shape=(self.N_FRAMES, self.N_FFT), strides=strides)
        return np.fft.rfft(frames * self.win, n=self.N_FFT, axis=1).T.astype(np.complex64)

    def _istft_c(self, spec: np.ndarray) -> np.ndarray:
        frames = np.fft.irfft(spec.T, n=self.N_FFT, axis=1).astype(np.float32) * self.win
        y = np.zeros(self.out_len, dtype=np.float32)
        for i in range(self.N_FRAMES):
            s = i * self.HOP
            y[s:s + self.N_FFT] += frames[i]
        return y[self.PAD:self.PAD + self.SEG_LEN] / self.win_sq_trim

    def _run_segment(self, seg_lr: np.ndarray) -> np.ndarray:
        mono = seg_lr.mean(axis=0)
        spec_m = self._stft_c(mono)
        inp = np.empty((1, 2, self.N_FFT // 2 + 1, self.N_FRAMES), dtype=np.float32)
        inp[0, 0] = spec_m.real
        inp[0, 1] = spec_m.imag
        stems = self.sess.run([self.out_name], {self.in_name: inp})[0]
        keep_re = stems[0, 0] + stems[0, 4]
        keep_im = stems[0, 1] + stems[0, 5]
        if seg_lr.shape[0] == 1:
            return self._istft_c(keep_re + 1j * keep_im)[None, :]
        if np.allclose(seg_lr[0], seg_lr[1], atol=1e-6):
            y = self._istft_c(keep_re + 1j * keep_im)
            return np.stack([y, y], axis=0)
        mus_re, mus_im = stems[0, 2], stems[0, 3]
        keep_pow = keep_re * keep_re + keep_im * keep_im
        mus_pow = mus_re * mus_re + mus_im * mus_im
        mask = (keep_pow / (keep_pow + mus_pow + 1e-8)).astype(np.float32)
        out_l = self._istft_c(self._stft_c(seg_lr[0]) * mask)
        out_r = self._istft_c(self._stft_c(seg_lr[1]) * mask)
        return np.stack([out_l, out_r], axis=0)

    def process(self, sample_rate: int, samples: np.ndarray):
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=0)
        c, n = arr.shape
        if n <= self.SEG_LEN:
            seg = np.zeros((c, self.SEG_LEN), dtype=np.float32)
            seg[:, :n] = arr
            keep = self._run_segment(seg)[:, :n]
        else:
            keep = np.zeros((c, n), dtype=np.float32)
            wsum = np.zeros(n, dtype=np.float32)
            pos = 0
            while pos < n:
                end = min(pos + self.SEG_LEN, n)
                seg_n = end - pos
                seg = np.zeros((c, self.SEG_LEN), dtype=np.float32)
                seg[:, :seg_n] = arr[:, pos:end]
                y = self._run_segment(seg)[:, :seg_n]
                w = np.ones(seg_n, dtype=np.float32)
                if pos > 0:
                    fl = min(self.OV_LEN, seg_n)
                    w[:fl] *= self.fade[:fl]
                if end < n:
                    fl = min(self.OV_LEN, seg_n)
                    w[-fl:] *= (1.0 - self.fade[:fl])
                keep[:, pos:end] += y * w[None, :]
                wsum[pos:end] += w
                if end == n:
                    break
                pos += self.STEP_LEN
            keep /= np.maximum(wsum[None, :], 1e-6)
        music = arr - keep
        return SimpleNamespace(
            stems=[SimpleNamespace(data=keep), SimpleNamespace(data=music)],
            sample_rate=sample_rate,
        )


def make_separator(model_dir: Path, threads: int, model: str, uvr_model: str):
    if model == "tiger":
        mpath = model_dir / "tiger.int8.onnx"
        ensure_download(TIGER_URL, mpath, sha256=TIGER_SHA256)
        return TigerSeparator(mpath, threads)

    import sherpa_onnx

    if model == "uvr":
        mpath = Path(uvr_model) if os.path.isabs(uvr_model) else (model_dir / uvr_model)
        if not mpath.is_file():
            ensure_download(f"{UVR_BASE_URL}/{mpath.name}", mpath)
        cfg = sherpa_onnx.OfflineSourceSeparationConfig(
            model=sherpa_onnx.OfflineSourceSeparationModelConfig(
                uvr=sherpa_onnx.OfflineSourceSeparationUvrModelConfig(model=str(mpath)),
                num_threads=threads,
                debug=False,
                provider="cpu",
            )
        )
        if not cfg.validate():
            raise ValueError(f"Invalid sherpa-onnx UVR config for {mpath}")
        return sherpa_onnx.OfflineSourceSeparation(cfg)

    if model == "spleeter":
        voc = model_dir / "vocals.fp16.onnx"
        acc = model_dir / "accompaniment.fp16.onnx"
        if not (voc.is_file() and acc.is_file()):
            voc = model_dir / "vocals.onnx"
            acc = model_dir / "accompaniment.onnx"
        if not (voc.is_file() and acc.is_file()):
            raise FileNotFoundError(
                f"Spleeter models not found in {model_dir}; run musicless once to populate cache."
            )
        cfg = sherpa_onnx.OfflineSourceSeparationConfig(
            model=sherpa_onnx.OfflineSourceSeparationModelConfig(
                spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                    vocals=str(voc),
                    accompaniment=str(acc),
                ),
                num_threads=threads,
                debug=False,
                provider="cpu",
            )
        )
        if not cfg.validate():
            raise ValueError(f"Invalid sherpa-onnx Spleeter config in {model_dir}")
        return sherpa_onnx.OfflineSourceSeparation(cfg)

    raise ValueError(f"Unknown model: {model}")


def probe_duration(ffprobe_bin: str, path: str) -> float:
    try:
        res = subprocess.run(
            [
                ffprobe_bin, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True, text=True, timeout=15,
        )
        val = float(res.stdout.strip())
        return val if val > 0 else 0.0
    except Exception:
        return 0.0


def write_progress(path: str, payload: dict):
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Input video/audio file")
    ap.add_argument("--out", required=True, help="Final output .m4a path")
    ap.add_argument("--hls-dir", default="", help="Temporary HLS directory")
    ap.add_argument("--progress-file", default="", help="Atomic JSON progress file")
    ap.add_argument("--model", choices=["spleeter", "uvr", "tiger"], default="spleeter")
    ap.add_argument("--uvr-model", default="UVR_MDXNET_9482.onnx")
    ap.add_argument("--model-dir", default=str(default_model_dir()))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--audio-stream", type=int, default=0)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--json-progress", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hls_dir = Path(a.hls_dir) if a.hls_dir else out_path.parent / (out_path.stem + ".hls")
    hls_dir.mkdir(parents=True, exist_ok=True)

    stream_m3u8 = hls_dir / "stream.m3u8"
    done_m3u8 = hls_dir / "done.m3u8"
    seg_pattern = str(hls_dir / "seg_%05d.ts")

    total_s = probe_duration(a.ffprobe, a.input)
    write_progress(a.progress_file, {
        "type": "loading", "pct": 0, "done_s": 0.0, "total_s": total_s,
        "model": a.model, "partial_m3u8": "", "audio_path": "",
    })

    sp = make_separator(Path(a.model_dir), a.threads, a.model, a.uvr_model)

    hop_s, past_s, fut_s, fade_s = 10.0, 1.0, 1.0, 0.05
    hop_n = int(round(SR * hop_s))
    past_n = int(round(SR * past_s))
    fut_n = int(round(SR * fut_s))
    fade_n = int(round(SR * fade_s))
    b_per_sample = 2 * 4
    hann_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))[:, None]

    stopping = False

    def on_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)

    dec_cmd = [
        a.ffmpeg, "-v", "error", "-nostdin",
        "-i", a.input, "-map", f"0:a:{a.audio_stream}", "-vn",
        "-f", "f32le", "-ac", "2", "-ar", str(SR), "-",
    ]
    enc_cmd = [
        a.ffmpeg, "-v", "error", "-nostdin", "-y",
        "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
        "-c:a", "aac", "-b:a", "192k",
        "-f", "hls", "-hls_time", "10", "-hls_list_size", "0",
        "-hls_playlist_type", "event", "-hls_flags", "temp_file",
        "-hls_segment_filename", seg_pattern,
        str(stream_m3u8),
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    def read_samples(n_samples: int) -> np.ndarray:
        need = n_samples * b_per_sample
        buf = bytearray()
        while len(buf) < need:
            chunk = dec.stdout.read(need - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        usable = (len(buf) // b_per_sample) * b_per_sample
        if usable == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.frombuffer(buf[:usable], dtype=np.float32).reshape(-1, 2).copy()

    def publish_partial_m3u8() -> str:
        if not stream_m3u8.is_file():
            return ""
        text = stream_m3u8.read_text()
        if "#EXTINF:" not in text:
            return ""
        if "#EXT-X-ENDLIST" not in text:
            if not text.endswith("\n"):
                text += "\n"
            text += "#EXT-X-ENDLIST\n"
        tmp = done_m3u8.with_suffix(".m3u8.tmp")
        tmp.write_text(text)
        os.replace(tmp, done_m3u8)
        return str(done_m3u8)

    done_samples = 0
    try:
        past = np.zeros((past_n, 2), dtype=np.float32)
        pending = read_samples(hop_n + fut_n)
        prev_over = None

        while len(pending) > 0 and not stopping:
            cur_hop = min(hop_n, len(pending))
            ctx_body = pending[:cur_hop + fut_n]
            need_pad = (cur_hop + fut_n) - len(ctx_body)
            if need_pad > 0:
                ctx = np.concatenate([past, ctx_body, np.zeros((need_pad, 2), dtype=np.float32)], axis=0)
            else:
                ctx = np.concatenate([past, ctx_body], axis=0)

            if float(np.max(np.abs(ctx))) < 1e-4:
                seg = np.zeros((cur_hop + fade_n, 2), dtype=np.float32)
            else:
                out = sp.process(sample_rate=SR, samples=np.ascontiguousarray(ctx.T))
                voc = np.transpose(out.stems[0].data)
                seg_end = past_n + cur_hop + fade_n
                if len(voc) < seg_end:
                    voc = np.pad(voc, ((0, seg_end - len(voc)), (0, 0)))
                seg = np.ascontiguousarray(voc[past_n:seg_end], dtype=np.float32)

            if prev_over is not None:
                fl = min(fade_n, len(seg))
                seg[:fl] = prev_over[:fl] * (1.0 - hann_in[:fl]) + seg[:fl] * hann_in[:fl]
            prev_over = seg[cur_hop:cur_hop + fade_n].copy()

            enc.stdin.write(np.ascontiguousarray(seg[:cur_hop], dtype=np.float32).tobytes())
            enc.stdin.flush()

            done_samples += cur_hop
            done_s = done_samples / SR
            pct = int(min(99, round((done_s / total_s) * 100))) if total_s > 0 else 0
            partial = publish_partial_m3u8()
            payload = {
                "type": "progress", "pct": pct, "done_s": round(done_s, 2),
                "total_s": round(total_s, 2), "model": a.model,
                "partial_m3u8": partial, "audio_path": "",
            }
            write_progress(a.progress_file, payload)
            if a.json_progress:
                print(json.dumps(payload), flush=True)

            if cur_hop >= past_n:
                past = pending[cur_hop - past_n:cur_hop].copy()
            else:
                past = np.concatenate([past[cur_hop:], pending[:cur_hop]], axis=0)
            pending = pending[cur_hop:]
            need_more = (hop_n + fut_n) - len(pending)
            if need_more > 0:
                more = read_samples(need_more)
                if len(more) > 0:
                    pending = np.concatenate([pending, more], axis=0)

        try:
            enc.stdin.close()
        except Exception:
            pass
        dec.wait()
        enc.wait()

        if stopping:
            write_progress(a.progress_file, {"type": "cancelled", "pct": 0, "model": a.model})
            return

        if enc.returncode != 0 or not stream_m3u8.is_file():
            raise RuntimeError(f"HLS encoding failed (dec={dec.returncode}, enc={enc.returncode})")

        tmp_out = out_path.with_suffix(".part.m4a")
        subprocess.run(
            [
                a.ffmpeg, "-v", "error", "-nostdin", "-y",
                "-i", str(stream_m3u8),
                "-c", "copy", "-bsf:a", "aac_adtstoasc",
                str(tmp_out),
            ],
            check=True,
        )
        os.replace(tmp_out, out_path)
        shutil.rmtree(hls_dir, ignore_errors=True)

        done_s = done_samples / SR
        final_payload = {
            "type": "done", "pct": 100, "done_s": round(done_s, 2),
            "total_s": round(total_s or done_s, 2), "model": a.model,
            "partial_m3u8": "", "audio_path": str(out_path),
        }
        write_progress(a.progress_file, final_payload)
        if a.json_progress:
            print(json.dumps(final_payload), flush=True)
    except Exception as e:
        write_progress(a.progress_file, {"type": "error", "error": str(e), "model": a.model})
        raise
    finally:
        for proc in (dec, enc):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
