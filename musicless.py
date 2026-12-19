#!/usr/bin/env python3
# musicless.py — remove music (keep voices) using Spleeter 2-stems ONNX via sherpa-onnx
#
#   musicless.py IN OUT                 whole file -> file
#   musicless.py --live URL CACHEDIR    live streams: local HLS server with a short delay, same clean-or-original rule per chunk
#   musicless.py --serve IN CACHEDIR    local HLS server: each chunk is served music-free if ready, else with the original audio
import argparse, collections, http.server, math, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, traceback, urllib.request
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
        self.working = None   # chunk the separator is cleaning right now
        self.last_i = None    # last chunk served (to tell playback from seeking)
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
        """removed_music[i] if ready, else original_audio[i] (never makes the player wait long)."""
        clean = self.clean_path(i)
        with self.cv:
            sequential = self.last_i is not None and i in (self.last_i, self.last_i + 1)
            self.last_i = i
            self.playhead = i
            self.cv.notify_all()
            if not os.path.exists(clean) and sequential:   # after a seek or at start: never wait
                if self.working is None:       # idle separator: give it a moment to pick this chunk
                    self.cv.wait(0.15)
                if self.working == i:          # being cleaned right now: wait for it
                    deadline = time.time() + self.a.wait
                    while not os.path.exists(clean) and self.working == i and time.time() < deadline:
                        self.cv.wait(0.1)
        if os.path.exists(clean):
            return clean
        orig = self.orig_path(i)
        with self.locks[i]:
            if not os.path.exists(orig):
                self.build_ts(i, orig)
        return orig

    def prebuild(self):
        """Keep original-audio fallbacks for the next chunks ready, so a fallback is instant."""
        while not self.stopping:
            with self.cv:
                ph = self.playhead
            for i in range(ph, min(len(self.segs), ph + 4)):
                if self.stopping or self.playhead != ph:
                    break
                if i == self.working or os.path.exists(self.clean_path(i)):
                    continue
                with self.locks[i]:
                    if not os.path.exists(self.orig_path(i)):
                        try:
                            self.build_ts(i, self.orig_path(i))
                        except Exception:
                            traceback.print_exc()
            with self.cv:
                if self.playhead == ph:
                    self.cv.wait(0.5)

    def next_index(self):
        look = max(1, math.ceil(self.a.lookahead / self.a.chunk))
        with self.cv:
            while not self.stopping:
                for i in range(self.playhead, min(len(self.segs), self.playhead + look)):
                    if not os.path.exists(self.clean_path(i)):
                        self.working = i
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
                    self.working = None
                    self.cv.notify_all()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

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
        threading.Thread(target=job.prebuild, daemon=True).start()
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


def probe_kv(path, *extra):
    r = subprocess.run(["ffprobe", "-v", "error", *extra, "-of", "default=nw=1", path],
                       capture_output=True, text=True)
    d = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d.setdefault(k, v)
    return d


class Live:
    """Live streams: ingest -> clean each chunk -> publish clean[i] if ready (or at its deadline) else original[i]."""

    def __init__(self, a, out):
        self.a, self.out = a, out
        self.ing, self.cl = os.path.join(out, "ingest"), os.path.join(out, "clean")
        for d in (self.ing, self.cl):
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
        self.cv = threading.Condition()
        self.segs, self.clean, self.pub, self.pubmap = [], {}, [], {}
        self.ended = self.stopping = self.finished = False
        self.last_req = time.time()
        self.has_video, self.afmt = None, ("aac", 44100, 2)
        self.proc = None
        self.port = 0

    # ---- ingest: copy the stream into short .ts chunks
    def ingest(self):
        a = self.a
        net = []
        if re.match(r"https?://", a.input) and ".m3u8" not in a.input.lower():
            # plain HTTP streams: reconnect on drops (HLS playlists handle that themselves, and break with these flags)
            net += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_at_eof", "1", "-reconnect_delay_max", "5"]
        if a.user_agent:
            net += ["-user_agent", a.user_agent]
        if a.header:
            net += ["-headers", "".join(h + "\r\n" for h in a.header)]
        k, quick_fails = 0, 0
        while not self.stopping:
            t0 = time.time()
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *net, "-i", a.input,
                   "-map", "0:v:0?", "-map", "0:a:0", "-c", "copy", "-muxdelay", "0", "-muxpreload", "0",
                   "-f", "segment", "-segment_time", str(a.chunk), "-segment_format", "mpegts",
                   "-segment_start_number", str(k), os.path.join(self.ing, "in_%06d.ts")]
            self.proc = subprocess.Popen(cmd)
            while not self.stopping:
                alive = self.proc.poll() is None
                cur = os.path.join(self.ing, f"in_{k:06d}.ts")
                nxt = os.path.join(self.ing, f"in_{k + 1:06d}.ts")
                if os.path.exists(cur) and (os.path.exists(nxt) or not alive):
                    self.add_segment(cur)
                    k += 1
                    continue
                if not alive:
                    break
                time.sleep(0.2)
            if self.stopping:
                break
            quick_fails = quick_fails + 1 if time.time() - t0 < 10 else 0
            if quick_fails >= 3:   # the stream is really gone
                break
            time.sleep(2)
        with self.cv:
            self.ended = True
            self.cv.notify_all()

    def add_segment(self, path):
        f = probe_kv(path, "-show_entries", "format=duration")
        v = probe_kv(path, "-select_streams", "v:0", "-show_entries", "stream=codec_name")
        au = probe_kv(path, "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels,start_time")
        try:
            dur = float(f.get("duration", self.a.chunk))
            astart = float(au.get("start_time", 0))
        except ValueError:
            dur, astart = self.a.chunk, 0.0
        with self.cv:
            if self.has_video is None:
                self.has_video = bool(v.get("codec_name"))
                self.afmt = (au.get("codec_name", "aac"), int(au.get("sample_rate", SR)), int(au.get("channels", 2)))
            self.segs.append({"path": path, "dur": dur, "astart": astart, "t_done": time.time()})
            self.cv.notify_all()

    # ---- cleaning
    def processor(self):
        try:
            sp = make_separator(self.a.model_dir, self.a.threads)
        except Exception:
            traceback.print_exc()
            return
        tail, k = None, 0
        with tempfile.TemporaryDirectory() as tmp:
            wav_in, wav_full, wav_out = (os.path.join(tmp, n) for n in ("in.wav", "full.wav", "out.wav"))
            while not self.stopping:
                with self.cv:
                    while k >= len(self.segs) and not self.ended and not self.stopping:
                        self.cv.wait(0.5)
                    if self.stopping or k >= len(self.segs):
                        return
                    seg = self.segs[k]
                try:
                    decode(seg["path"], wav_in)
                    x, sr = sf.read(wav_in, dtype="float32", always_2d=True)
                    lead = 0 if tail is None else len(tail)
                    sf.write(wav_full, x if tail is None else np.concatenate([tail, x]), sr)
                    vocals, sr = separate(sp, wav_full)
                    sf.write(wav_out, vocals[lead:], samplerate=sr)
                    tail = x[-int(PAD * sr):]
                    dst = os.path.join(self.cl, f"c_{k:06d}.ts")
                    _, rate, ch = self.afmt
                    args = ["-copyts", "-i", seg["path"], "-itsoffset", f"{seg['astart']:.6f}", "-i", wav_out]
                    if self.has_video:
                        args += ["-map", "0:v:0", "-c:v", "copy"]
                    args += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", str(rate), "-ac", str(ch),
                             "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts", dst + ".tmp"]
                    ffmpeg(*args)
                    os.replace(dst + ".tmp", dst)
                    with self.cv:
                        self.clean[k] = dst
                        self.cv.notify_all()
                    print(f"cleaned chunk {k}", flush=True)
                except Exception:
                    traceback.print_exc()
                k += 1

    # ---- publishing: clean if ready, else original once the deadline passes
    def publisher(self):
        n = 0
        while not self.stopping:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    if n < len(self.segs):
                        due = self.segs[n]["t_done"] + self.a.delay
                        if n in self.clean or time.time() >= due:
                            break
                        self.cv.wait(max(0.02, min(0.25, due - time.time())))
                    elif self.ended:
                        self.finished = True
                        self.cv.notify_all()
                        return
                    else:
                        self.cv.wait(0.5)
                seg = self.segs[n]
                self.pubmap[n] = self.clean.get(n) or seg["path"]
                self.pub.append((n, seg["dur"]))
                first = len(self.pub) == 1
            if first:
                write_atomic(os.path.join(self.out, "ready"), str(self.port))
            old = n - 40  # keep disk use bounded
            for p in (os.path.join(self.ing, f"in_{old:06d}.ts"), os.path.join(self.cl, f"c_{old:06d}.ts")):
                if old >= 0 and os.path.exists(p):
                    os.remove(p)
            n += 1

    def playlist(self):
        with self.cv:
            win = self.pub[-self.a.window:]
            fin = self.finished
        if not win:
            return None
        lines = ["#EXTM3U", "#EXT-X-VERSION:3",
                 f"#EXT-X-TARGETDURATION:{math.ceil(max(d for _, d in win))}",
                 f"#EXT-X-MEDIA-SEQUENCE:{win[0][0]}"]
        for i, d in win:
            lines += [f"#EXTINF:{d:.3f},", f"seg_{i:06d}.ts"]
        if fin:
            lines.append("#EXT-X-ENDLIST")
        return "\n".join(lines) + "\n"


class LiveHandler(Handler):
    def do_GET(self):
        job = self.server.job
        job.last_req = time.time()
        path = self.path.split("?")[0]
        try:
            if path == "/live.m3u8":
                text = job.playlist()
                if text is None:
                    self.send_error(503)
                else:
                    self.reply(text.encode(), ctype="application/vnd.apple.mpegurl")
                return
            m = re.fullmatch(r"/seg_(\d+)\.ts", path)
            if m and int(m.group(1)) in job.pubmap and os.path.exists(job.pubmap[int(m.group(1))]):
                self.reply(path=job.pubmap[int(m.group(1))])
                return
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()


def live(a):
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
        job = Live(a, out)
        signal.signal(signal.SIGTERM, lambda *_: setattr(job, "stopping", True))
        server = Server(("127.0.0.1", 0), LiveHandler)
        server.job = job
        job.port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for fn in (job.ingest, job.processor, job.publisher):
            threading.Thread(target=fn, daemon=True).start()
        print(f"Live on port {job.port}", flush=True)
        while not job.stopping and time.time() - job.last_req < a.idle:
            time.sleep(1)
    finally:
        if job:
            with job.cv:
                job.stopping = True
                job.cv.notify_all()
            if job.proc and job.proc.poll() is None:
                job.proc.terminate()
        for f in (ready, lock):
            if os.path.exists(f):
                os.remove(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--live", action="store_true", help="input is a live stream URL; output is a cache dir")
    ap.add_argument("--delay", type=float, default=12.0, help="live: seconds to wait for a chunk to be cleaned before using the original")
    ap.add_argument("--window", type=int, default=6, help="live: chunks kept in the playlist")
    ap.add_argument("--header", action="append", default=[], help='live: extra HTTP header, e.g. "Referer: https://..."')
    ap.add_argument("--user-agent", default=None, help="live: HTTP user agent")
    ap.add_argument("--serve", action="store_true", help="output is a cache dir; serve an HLS stream on localhost")
    ap.add_argument("--chunk", type=float, default=None, help="chunk length in seconds (default 20, live 6)")
    ap.add_argument("--start", type=float, default=0.0, help="start cleaning from this playback time (seconds)")
    ap.add_argument("--lookahead", type=float, default=90.0, help="only clean this far ahead of the playhead")
    ap.add_argument("--wait", type=float, default=2.5, help="max seconds to wait for a chunk being cleaned")
    ap.add_argument("--idle", type=float, default=None, help="exit after this many idle seconds (default 1800, live 300)")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/.cache/musicless"))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    if a.chunk is None:
        a.chunk = 6.0 if a.live else 20.0
    if a.idle is None:
        a.idle = 300.0 if a.live else 1800.0
    (live if a.live else serve if a.serve else convert)(a)


if __name__ == "__main__":
    main()
