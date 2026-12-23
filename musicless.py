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


def _make_spleeter_separator(model_dir, threads):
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
    if samples.shape[0] == 0:
        raise ValueError(f"Empty audio decoded from {wav_path}")
    out = sp.process(sample_rate=sr, samples=np.ascontiguousarray(samples.T))
    return np.transpose(out.stems[0].data), out.sample_rate  # (samples, channels)


def net_args(a):
    net = []
    if re.match(r"https?://", a.input) and ".m3u8" not in a.input.lower():
        net += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_at_eof", "1", "-reconnect_delay_max", "5"]
    hdrs = list(getattr(a, "header", None) or [])
    has_ua = any(h.lower().startswith("user-agent:") for h in hdrs)
    if getattr(a, "user_agent", None) and not has_ua:
        net += ["-user_agent", a.user_agent]
    if hdrs:
        net += ["-headers", "".join(h + "\r\n" for h in hdrs)]
    return net


def decode(src, wav, start=None, dur=None, net=()):
    args = list(net)
    if start is not None:
        args += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}"]
    ffmpeg(*args, "-i", src, "-vn", "-ar", str(SR), "-ac", "2", wav)


# ---------- whole-file mode ----------
def convert(a):
    sp = make_separator(a.model_dir, a.threads, a.model, a.uvr_model)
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
        total = a.duration if a.duration else float(probe(a.input, *net_args(a), "-show_entries", "format=duration"))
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
        self.net = net_args(a)
        self.vcodec = None if a.audio_only else video_codec(a.input)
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
        self.served_orig = set()
        self.worker_alive = True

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
            args += [*self.net, "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", self.a.input]
        maps += ["-map", f"{n}:a:0"]
        ffmpeg(*args, *maps, "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
               "-muxdelay", "0", "-muxpreload", "0", "-output_ts_offset", f"{start:.3f}", "-f", "mpegts", dst + ".tmp")
        os.replace(dst + ".tmp", dst)

    def get_segment(self, i):
        """removed_music[i] if ready, else original_audio[i] (never makes the player wait long)."""
        clean = self.clean_path(i)
        with self.cv:
            sequential = self.last_i is not None and i in (self.last_i, self.last_i + 1)
            self.last_i = i
            self.playhead = i
            self.cv.notify_all()
            if not os.path.exists(clean) and sequential and self.worker_alive:
                deadline = time.time() + self.a.wait
                while not os.path.exists(clean) and not self.stopping and self.worker_alive and time.time() < deadline:
                    self.cv.wait(0.1)
            if not os.path.exists(clean):
                self.served_orig.add(i)
                self.cv.notify_all()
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
                end = min(len(self.segs), self.playhead + look)
                for i in range(self.playhead, end):
                    if i not in self.served_orig and not os.path.exists(self.clean_path(i)):
                        self.working = i
                        return i
                for i in range(self.playhead, end):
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
            with self.cv:
                self.worker_alive = False
                self.cv.notify_all()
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
                    decode(self.a.input, wav_in, s0, (end + PAD) - s0, net=self.net)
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
        if not (a.audio_only and re.match(r"https?://", a.input)):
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
        self.proc_k = 0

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
            pace = ["-re"] if a.pace else []
            seek = ["-ss", f"{a.start:.3f}"] if (a.start > 0 and k == 0) else []
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *net, *pace, *seek, "-i", a.input,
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
                    if k < len(self.pub):
                        k = len(self.pub)
                        tail = None
                    self.proc_k = k
                    while k >= len(self.segs) and not self.ended and not self.stopping:
                        self.cv.wait(0.5)
                        if k < len(self.pub):
                            k = len(self.pub)
                            tail = None
                            self.proc_k = k
                    if self.stopping or k >= len(self.segs):
                        return
                    seg = self.segs[k]
                if not os.path.exists(seg["path"]):
                    tail = None
                    k += 1
                    continue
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
                    tail = None
                k += 1

    # ---- publishing: clean if ready, else original once the deadline passes
    def publisher(self):
        n, pruned = 0, 0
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
            limit = min(n - max(40, self.a.window + 10), self.proc_k - 1)
            while pruned <= limit:
                for p in (os.path.join(self.ing, f"in_{pruned:06d}.ts"), os.path.join(self.cl, f"c_{pruned:06d}.ts")):
                    if os.path.exists(p):
                        os.remove(p)
                pruned += 1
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



UVR_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models"
TIGER_URL = "https://huggingface.co/audiojs/tiger-dnr/resolve/main/tiger.int8.onnx"
TIGER_SHA256 = "2189859ac7e89cf4d9d284c6f393e737aaa2b3233ed7ee424ad622012bce7bca"


def _ensure_download(url, dest, sha256=None):
    import hashlib, urllib.request
    from pathlib import Path
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} -> {dest}", file=sys.stderr, flush=True)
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
            raise ValueError(f"SHA-256 mismatch for {dest.name}: got {h.hexdigest()}")
        os.replace(tmp, dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


class TigerSeparator:
    """TIGER-DnR (audiojs/tiger-dnr) INT8 ONNX separator: always keeps dialogue + sfx.
    Uses single-pass mono inference + stereo Wiener masking and 10s hops (~5x faster offline).
    """
    N_FFT = 2048
    HOP = 512
    PAD = 1024
    SEG_LEN = 529200    # 12.0s @ 44.1 kHz -> 1034 STFT frames
    STEP_LEN = 441000   # 10.0s hop -> 2.0s raised-cosine overlap
    OV_LEN = 88200
    N_FRAMES = 1034

    def __init__(self, model_path, threads):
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

    def _stft_c(self, x):
        xp = np.pad(x.astype(np.float32, copy=False), (self.PAD, self.PAD), mode="reflect")
        strides = (xp.strides[0] * self.HOP, xp.strides[0])
        frames = np.lib.stride_tricks.as_strided(xp, shape=(self.N_FRAMES, self.N_FFT), strides=strides)
        return np.fft.rfft(frames * self.win, n=self.N_FFT, axis=1).T.astype(np.complex64)

    def _istft_c(self, spec):
        frames = np.fft.irfft(spec.T, n=self.N_FFT, axis=1).astype(np.float32) * self.win
        y = np.zeros(self.out_len, dtype=np.float32)
        for i in range(self.N_FRAMES):
            s = i * self.HOP
            y[s:s + self.N_FFT] += frames[i]
        return y[self.PAD:self.PAD + self.SEG_LEN] / self.win_sq_trim

    def _run_segment(self, seg_lr):
        mono = seg_lr.mean(axis=0)
        spec_m = self._stft_c(mono)
        inp = np.empty((1, 2, self.N_FFT // 2 + 1, self.N_FRAMES), dtype=np.float32)
        inp[0, 0] = spec_m.real
        inp[0, 1] = spec_m.imag
        stems = self.sess.run([self.out_name], {self.in_name: inp})[0]
        # Channels: [dialogue_re, dialogue_im, music_re, music_im, effects_re, effects_im]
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

    def process(self, sample_rate, samples):
        from types import SimpleNamespace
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

def make_separator(model_dir, threads, model="spleeter", uvr_model="UVR_MDXNET_9482.onnx"):
    from pathlib import Path
    mdir = Path(model_dir)
    if model == "spleeter":
        return _make_spleeter_separator(model_dir, threads)
    if model == "uvr":
        mpath = Path(uvr_model) if os.path.isabs(uvr_model) else (mdir / uvr_model)
        if not mpath.is_file():
            _ensure_download(f"{UVR_BASE_URL}/{mpath.name}", mpath)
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
    if model == "tiger":
        mpath = mdir / "tiger.int8.onnx"
        _ensure_download(TIGER_URL, mpath, sha256=TIGER_SHA256)
        return TigerSeparator(mpath, threads)
    raise ValueError(f"Unknown model: {model}")

def pipe_mode(a):
    """Real-time PCM filter: raw stereo float32le @ 44100 Hz with fixed delay and managed audio I/O."""
    block = int(round(SR * 0.02))       # 20 ms = 882 exact frames
    bbytes = block * 2 * 4              # stereo float32le
    if a.model == 'tiger':
        print('Warning: --model tiger is ~4x slower than real-time on CPU; best used for offline files.', file=sys.stderr, flush=True)
        hop_b, past_b, fut_b = 200, 100, 100  # 4.00s hop, 2.00s past, 2.00s future
    elif a.model == 'uvr':
        hop_b, past_b, fut_b = 140, 35, 30    # 2.80s hop, 0.70s past, 0.60s future (4.10s = 1 MDX-Net window)
    else:
        hop_b, past_b, fut_b = 40, 20, 15     # 0.80s hop, 0.40s past, 0.30s future (1.50s total)
    fade_n = int(round(SR * 0.04))      # 40 ms raised-cosine crossfade (1764 frames)
    ramp_n = int(round(SR * 0.005))     # 5 ms click-free mute/unmute ramp
    prefill_b = 4                       # 80 ms deterministic playback cushion
    min_headroom = 90 if a.model == 'uvr' else 20
    delay_b = max(hop_b + fut_b + min_headroom, int(round(a.delay / 0.02)))

    def plog(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)

    sp = make_separator(a.model_dir, a.threads, a.model, a.uvr_model)
    if a.pidfile:
        write_atomic(a.pidfile, str(os.getpid()))

    lock = threading.Lock()
    cv = threading.Condition(lock)
    raw_blocks, clean_blocks = {}, {}
    w_idx, flush_until, gen = 0, 0, 0
    stopping, flush_req, reset_req, reset_reason = False, False, False, ""
    zeros = np.zeros((block, 2), dtype=np.float32)
    zbytes = zeros.tobytes()
    hann_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))[:, None]
    ramp_in = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)[:, None]

    def on_flush(*_):
        nonlocal flush_req
        flush_req = True

    def on_reset(*_):
        nonlocal reset_req, reset_reason
        reset_req = True
        reset_reason = "SIGUSR2"

    def on_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGUSR1, on_flush)
    signal.signal(signal.SIGUSR2, on_reset)
    signal.signal(signal.SIGTERM, on_stop)

    def open_io():
        if not a.sink:
            return None, None, sys.stdin.buffer, sys.stdout.buffer
        if a.backend == "pipewire":
            cap_cmd = [
                "pw-cat", "--record", "--raw", "--format", "f32",
                "--rate", str(SR), "--channels", "2", "--target", a.sink,
                "--latency", "50ms",
                "-P", "{ stream.capture.sink=true }", "-",
            ]
            play_cmd = [
                "pw-cat", "--playback", "--raw", "--format", "f32",
                "--rate", str(SR), "--channels", "2",
                "--latency", "100ms", "-",
            ]
        else:
            cap_cmd = [
                "parec", "-d", f"{a.sink}.monitor",
                f"--rate={SR}", "--channels=2", "--format=float32le",
                "--latency-msec=60", "--process-time-msec=20",
            ]
            play_cmd = [
                "pacat", f"--rate={SR}", "--channels=2", "--format=float32le",
                "--latency-msec=100", "--process-time-msec=20",
            ]
        cap = subprocess.Popen(cap_cmd, stdout=subprocess.PIPE)
        play = subprocess.Popen(play_cmd, stdin=subprocess.PIPE)
        try:
            play.stdin.write(zbytes * prefill_b)
            play.stdin.flush()
        except BrokenPipeError:
            pass
        return cap, play, cap.stdout, play.stdin

    def close_io(cap, play):
        for proc, stream in ((cap, "stdout"), (play, "stdin")):
            if not proc:
                continue
            try:
                getattr(proc, stream).close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def worker():
        nxt, prev_over, my_gen = 0, None, -1
        logged_first = False
        while True:
            with cv:
                if gen != my_gen:
                    my_gen = gen
                    nxt, prev_over = 0, None
                while not stopping and gen == my_gen and w_idx < nxt + hop_b + fut_b:
                    cv.wait(0.05)
                if stopping:
                    return
                if gen != my_gen:
                    continue
                play_idx = w_idx - delay_b
                min_nxt = max(play_idx + 2, flush_until)
                if nxt < min_nxt:
                    nxt = min_nxt
                    prev_over = None
                    if w_idx < nxt + hop_b + fut_b:
                        continue
                if a.bypass_file and os.path.exists(a.bypass_file):
                    nxt += hop_b
                    prev_over = None
                    continue
                fl = flush_until
                ctx_list = [
                    zeros if idx < fl else raw_blocks.get(idx, zeros)
                    for idx in range(nxt - past_b, nxt + hop_b + fut_b)
                ]
                cur = nxt
            ctx = np.concatenate(ctx_list, axis=0)
            hop_n = hop_b * block
            if float(np.max(np.abs(ctx))) < 1e-4:
                seg = np.zeros((hop_n + fade_n, 2), dtype=np.float32)
            else:
                t_inf = time.monotonic()
                try:
                    out = sp.process(sample_rate=SR, samples=np.ascontiguousarray(ctx.T))
                    voc = np.transpose(out.stems[0].data)
                    need = past_b * block + hop_n + fade_n
                    if len(voc) < need:
                        voc = np.pad(voc, ((0, need - len(voc)), (0, 0)))
                    seg = np.ascontiguousarray(voc[past_b * block:need], dtype=np.float32)
                    dt = time.monotonic() - t_inf
                    if not logged_first or dt > hop_b * 0.02 * 0.85:
                        logged_first = True
                        plog(f"separated {hop_b * 0.02:.2f}s chunk in {dt:.2f}s")
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    seg = ctx[past_b * block:past_b * block + hop_n + fade_n].copy()
            if prev_over is not None:
                seg[:fade_n] = prev_over * (1.0 - hann_in) + seg[:fade_n] * hann_in
            prev_over = seg[hop_n:hop_n + fade_n].copy()
            with cv:
                if gen != my_gen:
                    continue
                for k in range(hop_b):
                    clean_blocks[cur + k] = seg[k * block:(k + 1) * block]
            nxt = cur + hop_b

    threading.Thread(target=worker, daemon=True).start()
    cap, play, stdin, stdout = open_io()
    plog(f"Pipe ready (model={a.model}, backend={a.backend}, delay={delay_b * 0.02:.2f}s, headroom={(delay_b - hop_b - fut_b) * 0.02:.2f}s)")

    was_silent, was_paused, saw_audio = True, False, False
    misses, last_miss_log = 0, 0.0
    try:
        while not stopping:
            if reset_req:
                reason = reset_reason or "unknown"
                reset_req, reset_reason = False, ""
                was_silent, saw_audio = True, False
                if a.sink:
                    close_io(cap, play)
                    with cv:
                        gen += 1
                        raw_blocks.clear()
                        clean_blocks.clear()
                        w_idx = 0
                        flush_until = 0
                        flush_req = False
                        cv.notify_all()
                    cap, play, stdin, stdout = open_io()
                    plog(f"Audio I/O reset ({reason})")
                    continue
                else:
                    with cv:
                        flush_until = max(flush_until, w_idx)
                        cv.notify_all()

            buf = bytearray()
            eof = False
            while len(buf) < bbytes:
                chunk = stdin.read(bbytes - len(buf))
                if not chunk:
                    eof = True
                    break
                buf.extend(chunk)
            if stopping:
                break
            if eof:
                if a.sink:
                    plog("Capture stream ended; reconnecting...")
                    time.sleep(0.2)
                    reset_reason = "capture-eof"
                    reset_req = True
                    continue
                break

            paused_now = bool(a.pause_file and os.path.exists(a.pause_file))
            if paused_now != was_paused:
                was_paused = paused_now
                plog(f"pipe pause={paused_now}")
            if paused_now:
                was_silent = True
                with cv:
                    if flush_req:
                        flush_req = False
                        flush_until = max(flush_until, w_idx)
                        cv.notify_all()
                try:
                    stdout.write(zbytes)
                    stdout.flush()
                except BrokenPipeError:
                    if a.sink and not stopping:
                        reset_reason = "playback-eof"
                        reset_req = True
                        continue
                    break
                continue

            arr = np.frombuffer(buf, dtype=np.float32).reshape(block, 2).copy()
            if not saw_audio and float(np.max(np.abs(arr))) >= 1e-4:
                saw_audio = True
                plog("first non-silent audio captured from sink")

            silent_now = False
            with cv:
                idx = w_idx
                raw_blocks[idx] = arr
                w_idx += 1
                if flush_req:
                    flush_req = False
                    flush_until = max(flush_until, w_idx)
                    saw_audio = False
                cv.notify_all()
                r_idx = idx - delay_b
                if r_idx < 0 or r_idx < flush_until:
                    out_arr = zeros
                    silent_now = True
                elif a.bypass_file and os.path.exists(a.bypass_file):
                    out_arr = raw_blocks.get(r_idx, zeros)
                else:
                    out_arr = clean_blocks.get(r_idx)
                    if out_arr is None:
                        misses += 1
                        now = time.monotonic()
                        if now - last_miss_log >= 5.0:
                            last_miss_log = now
                            plog(f"Worker behind: {misses} fallback blocks")
                        out_arr = raw_blocks.get(r_idx, zeros)
                drop = r_idx - past_b - 50
                raw_blocks.pop(drop, None)
                clean_blocks.pop(drop, None)

            if not silent_now and was_silent:
                out_arr = out_arr.copy()
                out_arr[:ramp_n] *= ramp_in
            was_silent = silent_now

            try:
                stdout.write(out_arr.tobytes())
                stdout.flush()
            except BrokenPipeError:
                if a.sink and not stopping:
                    plog("Playback stream ended; reconnecting...")
                    time.sleep(0.2)
                    reset_reason = "playback-eof"
                    reset_req = True
                    continue
                break
    except KeyboardInterrupt:
        pass
    finally:
        with cv:
            stopping = True
            cv.notify_all()
        close_io(cap, play)
        if a.pidfile and os.path.exists(a.pidfile):
            os.remove(a.pidfile)


def _probe_duration(path):
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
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


def _write_progress(path, payload):
    if not path:
        return
    import json
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, p)


def extract_audio_mode(a):
    """Stream-separate a full video/audio file into progressive seekable HLS + final .m4a."""
    import json, shutil
    from pathlib import Path

    if not a.extract_out:
        raise SystemExit("--extract-audio requires --extract-out <path.m4a>")

    in_path = a.extract_audio
    out_path = Path(a.extract_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hls_dir = Path(a.hls_dir) if a.hls_dir else out_path.parent / (out_path.stem + ".hls")
    hls_dir.mkdir(parents=True, exist_ok=True)

    stream_m3u8 = hls_dir / "stream.m3u8"
    done_m3u8 = hls_dir / "done.m3u8"
    seg_pattern = str(hls_dir / "seg_%05d.ts")

    total_s = _probe_duration(in_path)
    _write_progress(a.progress_file, {
        "type": "loading", "pct": 0, "done_s": 0.0, "total_s": total_s,
        "model": a.model, "partial_m3u8": "", "audio_path": "",
    })

    sp = make_separator(a.model_dir, a.threads, a.model, a.uvr_model)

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

    a_map = f"0:a:{a.audio_stream}"
    dec_cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", in_path, "-map", a_map, "-vn",
        "-f", "f32le", "-ac", "2", "-ar", str(SR), "-",
    ]
    enc_cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
        "-c:a", "aac", "-b:a", "192k",
        "-f", "hls", "-hls_time", "10", "-hls_list_size", "0",
        "-hls_playlist_type", "event", "-hls_flags", "temp_file",
        "-hls_segment_filename", seg_pattern,
        str(stream_m3u8),
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    def read_samples(n_samples):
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

    def publish_partial_m3u8():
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
            _write_progress(a.progress_file, payload)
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
            _write_progress(a.progress_file, {"type": "cancelled", "pct": 0, "model": a.model})
            return

        if enc.returncode != 0 or not stream_m3u8.is_file():
            raise RuntimeError(f"HLS encoding failed (dec={dec.returncode}, enc={enc.returncode})")

        tmp_out = out_path.with_suffix(".part.m4a")
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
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
        _write_progress(a.progress_file, final_payload)
        if a.json_progress:
            print(json.dumps(final_payload), flush=True)
    except Exception as e:
        _write_progress(a.progress_file, {"type": "error", "error": str(e), "model": a.model})
        raise
    finally:
        for proc in (dec, enc):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--pipe", action="store_true", help="real-time PCM filter: raw stereo float32le @ 44100 Hz stdin -> stdout")
    ap.add_argument("--bypass-file", default=None, help="pipe: bypass separation while this file exists")
    ap.add_argument("--pause-file", default=None, help="pipe: freeze buffer and output silence while this file exists")
    ap.add_argument("--sink", default=None, help="pipe: manage capture/playback directly for this virtual sink")
    ap.add_argument("--backend", choices=["pipewire", "pulse", "stdio"], default="stdio", help="pipe: audio I/O backend")
    ap.add_argument("--pidfile", default=None, help="pipe: write worker PID here (SIGUSR1 flushes buffer)")
    ap.add_argument("--live", action="store_true", help="input is a live stream URL; output is a cache dir")
    ap.add_argument("--delay", type=float, default=None, help="live/pipe: delay in seconds (default 12 live, 3.5 pipe)")
    ap.add_argument("--window", type=int, default=6, help="live: chunks kept in the playlist")
    ap.add_argument("--pace", action="store_true", help="live: read input at 1x realtime (for HTTP VOD streams)")
    ap.add_argument("--header", action="append", default=[], help='live: extra HTTP header, e.g. "Referer: https://..."')
    ap.add_argument("--user-agent", default=None, help="live: HTTP user agent")
    ap.add_argument("--serve", action="store_true", help="output is a cache dir; serve an HLS stream on localhost")
    ap.add_argument("--audio-only", action="store_true", help="serve: audio-only HLS stream (fast startup, attach as external track)")
    ap.add_argument("--duration", type=float, default=None, help="serve: total media duration in seconds (skips ffprobe)")
    ap.add_argument("--chunk", type=float, default=None, help="chunk length in seconds (default 20, live 6)")
    ap.add_argument("--start", type=float, default=0.0, help="start cleaning from this playback time (seconds)")
    ap.add_argument("--lookahead", type=float, default=90.0, help="only clean this far ahead of the playhead")
    ap.add_argument("--wait", type=float, default=2.5, help="max seconds to wait for a chunk being cleaned")
    ap.add_argument("--idle", type=float, default=None, help="exit after this many idle seconds (default 1800, live 300)")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/.cache/musicless"))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--model", choices=["spleeter", "uvr", "tiger"], default="spleeter", help="separation model (tiger keeps dialogue+sfx)")
    ap.add_argument("--uvr-model", default="UVR_MDXNET_9482.onnx", help="UVR ONNX filename or path (from sherpa-onnx releases)")
    ap.add_argument("--extract-audio", metavar="FILE", help="stream-separate full media file into progressive HLS + .m4a")
    ap.add_argument("--extract-out", metavar="PATH", help="output .m4a path for --extract-audio")
    ap.add_argument("--hls-dir", metavar="DIR", help="temporary HLS directory for --extract-audio")
    ap.add_argument("--progress-file", metavar="PATH", help="atomic JSON progress file for --extract-audio")
    ap.add_argument("--audio-stream", type=int, default=0, help="0-based audio stream index for --extract-audio")
    ap.add_argument("--json-progress", action="store_true", help="emit JSON progress lines to stdout")
    a = ap.parse_args()
    if a.delay is None:
        a.delay = ({"spleeter": 2.2, "uvr": 5.2, "tiger": 7.0}[a.model]) if a.pipe else 12.0
    if a.chunk is None:
        a.chunk = 6.0 if a.live else 20.0
    if a.idle is None:
        a.idle = 300.0 if a.live else 1800.0
    if a.extract_audio:
        return extract_audio_mode(a)
    if a.pipe:
        pipe_mode(a)
        return
    if not a.input or not a.output:
        ap.error("input and output are required unless --pipe is set")
    (live if a.live else serve if a.serve else convert)(a)


if __name__ == "__main__":
    main()
