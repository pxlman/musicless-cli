#!/usr/bin/env python3
# musicless.py — remove music (keep voices) using Spleeter 2-stems ONNX via sherpa-onnx
#
#   musicless.py IN OUT                 whole file -> file
#   musicless.py --serve IN CACHEDIR    local HLS server: each chunk is served music-free if ready, else with the original audio
import argparse, collections, http.server, math, os, re, signal, subprocess, sys, tempfile, threading, time, traceback, urllib.request
import numpy as np
import soundfile as sf
import sherpa_onnx

REPO = "https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems-fp16/resolve/main"
FILES = ["vocals.fp16.onnx", "accompaniment.fp16.onnx"]
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg"}
TS_VIDEO_CODECS = {"h264", "hevc", "mpeg2video"}
SR = 44100
PAD = 2.0  # seconds of context around each chunk, trimmed after separation


def run(cmd):
    subprocess.run(cmd, check=True)


def ffmpeg(*args):
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args])


def probe(path, *extra):
    r = subprocess.run(["ffprobe", "-v", "error", *extra, "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return r.stdout.strip()


def video_codec(path):
    c = probe(path, "-select_streams", "v:0", "-show_entries", "stream=codec_name")
    return None if c in ("", "mjpeg", "png") else c


def ensure_models(model_dir):
    os.makedirs(model_dir, exist_ok=True)
    for f in FILES:
        p = os.path.join(model_dir, f)
        if not os.path.exists(p):
            print(f"Downloading {f} ...", flush=True)
            urllib.request.urlretrieve(f"{REPO}/{f}", p + ".part")
            os.replace(p + ".part", p)
    return [os.path.join(model_dir, f) for f in FILES]


def make_separator(model_dir, threads):
    vocals_m, accomp_m = ensure_models(model_dir)
    config = sherpa_onnx.OfflineSourceSeparationConfig(
        model=sherpa_onnx.OfflineSourceSeparationModelConfig(
            spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                vocals=vocals_m, accompaniment=accomp_m),
            num_threads=threads, debug=False, provider="cpu"))
    if not config.validate():
        sys.exit("Invalid model config")
    return sherpa_onnx.OfflineSourceSeparation(config)


def separate(sp, wav_path):
    samples, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    out = sp.process(sample_rate=sr, samples=np.ascontiguousarray(samples.T))
    return np.transpose(out.stems[0].data), out.sample_rate  # (samples, channels)


def decode(src, wav, start=None, dur=None):
    args = []
    if start is not None:
        args += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}"]
    ffmpeg(*args, "-i", src, "-vn", "-ar", str(SR), "-ac", "2", wav)


# ---------- whole-file mode ----------
def convert(a):
    sp = make_separator(a.model_dir, a.threads)
    with tempfile.TemporaryDirectory() as tmp:
        wav_in, wav_out = os.path.join(tmp, "in.wav"), os.path.join(tmp, "voices.wav")
        decode(a.input, wav_in)
        vocals, sr = separate(sp, wav_in)
        sf.write(wav_out, vocals, samplerate=sr)
        ext = os.path.splitext(a.output)[1].lower()
        args = ["-i", a.input, "-i", wav_out]
        if ext in VIDEO_EXTS and video_codec(a.input):
            args += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-shortest"]
        else:
            args += ["-map", "1:a:0"]
        ffmpeg(*args, a.output)
    print(f"Done: {a.output}")


# ---------- streaming (chunked HLS) mode ----------
def write_atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def plan_segments(a, out, vcodec):
    """Returns [(video_segment_path_or_None, start, end)]."""
    if not vcodec:
        total = float(probe(a.input, "-show_entries", "format=duration"))
        n = max(1, math.ceil(total / a.chunk))
        return [(None, i * a.chunk, min(total, (i + 1) * a.chunk)) for i in range(n)]

    tag = f"{a.chunk:g}"
    raw = os.path.join(out, f"raw_{tag}")
    csv, done = os.path.join(out, f"segments_{tag}.csv"), os.path.join(out, f"segmented_{tag}")
    if not os.path.exists(done):
        subprocess.run(["rm", "-rf", raw, csv])
        os.makedirs(raw)
        ffmpeg("-i", a.input, "-map", "0:v:0", "-an", "-c", "copy", "-f", "segment",
               "-segment_time", str(a.chunk), "-reset_timestamps", "1",
               "-segment_format", "matroska", "-segment_list", csv,
               "-segment_list_type", "csv", os.path.join(raw, "v_%05d.mkv"))
        open(done, "w").close()
    segs = []
    for line in open(csv):
        name, s, e = line.strip().rsplit(",", 2)
        segs.append((os.path.join(raw, os.path.basename(name)), float(s), float(e)))
    return segs


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Job:
    def __init__(self, a, out):
        self.a, self.out = a, out
        self.vcodec = video_codec(a.input)
        self.venc = ["-c:v", "copy"] if self.vcodec in TS_VIDEO_CODECS else \
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        self.segs = []
        self.cv = threading.Condition()
        self.playhead = 0
        self.wait_ok = True
        self.stopping = False
        self.last_req = time.time()
        self.locks = collections.defaultdict(threading.Lock)

    def clean_path(self, i):
        return os.path.join(self.out, f"clean_{i:05d}.ts")

    def orig_path(self, i):
        return os.path.join(self.out, f"orig_{i:05d}.ts")

    def playlist(self):
        durs = [e - s for _, s, e in self.segs]
        lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{math.ceil(max(durs))}",
                 "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-PLAYLIST-TYPE:VOD"]
        for i, d in enumerate(durs):
            lines += [f"#EXTINF:{d:.3f},", f"seg_{i:05d}.ts"]
        lines.append("#EXT-X-ENDLIST")
        return "\n".join(lines) + "\n"

    def build_ts(self, i, dst, wav=None):
        """Mux segment i: copied video + (separated wav if given, else the original audio)."""
        vf, start, end = self.segs[i]
        args, maps, n = [], [], 0
        if vf:
            args += ["-i", vf]
            maps += ["-map", "0:v:0", *self.venc]
            n = 1
        if wav:
            args += ["-i", wav]
        else:
            args += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", self.a.input]
        maps += ["-map", f"{n}:a:0"]
        ffmpeg(*args, *maps, "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
               "-output_ts_offset", f"{start:.3f}", "-f", "mpegts", dst + ".tmp")
        os.replace(dst + ".tmp", dst)

    def get_segment(self, i):
        """removed_music[i] if ready, else original_audio[i]."""
        with self.cv:
            self.playhead = i
            self.cv.notify_all()
        clean = self.clean_path(i)
        if os.path.exists(clean):
            self.wait_ok = True
            return clean
        if self.wait_ok:  # the separator may be about to finish it: wait a little
            deadline = time.time() + self.a.wait
            with self.cv:
                while not os.path.exists(clean) and time.time() < deadline:
                    self.cv.wait(0.1)
            if os.path.exists(clean):
                return clean
            self.wait_ok = False
        orig = self.orig_path(i)
        with self.locks[i]:
            if not os.path.exists(orig):
                self.build_ts(i, orig)
        return orig

    def next_index(self):
        look = max(1, math.ceil(self.a.lookahead / self.a.chunk))
        with self.cv:
            while not self.stopping:
                for i in range(self.playhead, min(len(self.segs), self.playhead + look)):
                    if not os.path.exists(self.clean_path(i)):
                        return i
                self.cv.wait(1.0)
        return None

    def worker(self):
        try:
            sp = make_separator(self.a.model_dir, self.a.threads)
        except Exception:
            traceback.print_exc()
            return
        with tempfile.TemporaryDirectory() as tmp:
            wav_in, wav_out = os.path.join(tmp, "in.wav"), os.path.join(tmp, "voices.wav")
            while True:
                i = self.next_index()
                if i is None:
                    return
                try:
                    _, start, end = self.segs[i]
                    s0 = max(0.0, start - PAD)
                    decode(self.a.input, wav_in, s0, (end + PAD) - s0)
                    vocals, sr = separate(sp, wav_in)
                    lead = int(round((start - s0) * sr))
                    sf.write(wav_out, vocals[lead:lead + int(round((end - start) * sr))], samplerate=sr)
                    self.build_ts(i, self.clean_path(i), wav_out)
                    print(f"cleaned {i + 1}/{len(self.segs)}", flush=True)
                except Exception:
                    traceback.print_exc()
                    time.sleep(2)
                with self.cv:
                    self.cv.notify_all()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body=None, path=None, ctype="video/mp2t"):
        if path:
            with open(path, "rb") as f:
                body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        job = self.server.job
        job.last_req = time.time()
        path = self.path.split("?")[0]
        try:
            if path == "/playlist.m3u8":
                self.reply(job.playlist().encode(), ctype="application/vnd.apple.mpegurl")
                return
            m = re.fullmatch(r"/seg_(\d+)\.ts", path)
            if m and int(m.group(1)) < len(job.segs):
                self.reply(path=job.get_segment(int(m.group(1))))
                return
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            try:
                self.send_error(500)
            except Exception:
                pass


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True


def serve(a):
    out = a.output
    os.makedirs(out, exist_ok=True)
    lock, ready = os.path.join(out, "lock"), os.path.join(out, "ready")
    if os.path.exists(lock):
        try:
            pid = int(open(lock).read().strip())
        except ValueError:
            pid = 0
        if pid and pid != os.getpid() and pid_alive(pid):
            print("Already running")
            return
    if os.path.exists(ready):
        os.remove(ready)
    write_atomic(lock, str(os.getpid()))
    job = None
    try:
        job = Job(a, out)
        job.segs = plan_segments(a, out, job.vcodec)
        job.playhead = next((i for i, (_, st, en) in enumerate(job.segs) if en > a.start), 0)
        signal.signal(signal.SIGTERM, lambda *_: setattr(job, "stopping", True))
        threading.Thread(target=job.worker, daemon=True).start()
        server = Server(("127.0.0.1", 0), Handler)
        server.job = job
        threading.Thread(target=server.serve_forever, daemon=True).start()
        write_atomic(ready, str(server.server_address[1]))
        print(f"Serving on port {server.server_address[1]}", flush=True)
        while not job.stopping and time.time() - job.last_req < a.idle:
            time.sleep(1)
    finally:
        if job:
            with job.cv:
                job.stopping = True
                job.cv.notify_all()
        for f in (ready, lock):
            if os.path.exists(f):
                os.remove(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--serve", action="store_true", help="output is a cache dir; serve an HLS stream on localhost")
    ap.add_argument("--chunk", type=float, default=20.0, help="chunk length in seconds (serve mode)")
    ap.add_argument("--start", type=float, default=0.0, help="start cleaning from this playback time (seconds)")
    ap.add_argument("--lookahead", type=float, default=90.0, help="only clean this far ahead of the playhead")
    ap.add_argument("--wait", type=float, default=3.0, help="max seconds to wait for a chunk being cleaned")
    ap.add_argument("--idle", type=float, default=1800.0, help="exit after this many idle seconds")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/.cache/musicless"))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    (serve if a.serve else convert)(a)


if __name__ == "__main__":
    main()
