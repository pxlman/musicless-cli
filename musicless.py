#!/usr/bin/env python3
# musicless.py — remove music (keep voices) using Spleeter 2-stems ONNX via sherpa-onnx
#
#   musicless.py IN OUT                 whole file -> file
#   musicless.py --stream IN OUTDIR     chunked HLS playlist (OUTDIR/playlist.m3u8), playable while processing
import argparse, math, os, subprocess, sys, tempfile, urllib.request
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


def write_playlist(path, durs, ended):
    target = max(60, math.ceil(max(durs)))
    lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{target}",
             "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-PLAYLIST-TYPE:EVENT"]
    for i, d in enumerate(durs):
        lines += [f"#EXTINF:{d:.3f},", f"seg_{i:05d}.ts"]
    if ended:
        lines.append("#EXT-X-ENDLIST")
    write_atomic(path, "\n".join(lines) + "\n")


def plan_segments(a, out, vcodec):
    """Returns [(video_segment_path_or_None, start, end)]."""
    if not vcodec:
        total = float(probe(a.input, "-show_entries", "format=duration"))
        n = max(1, math.ceil(total / a.chunk))
        return [(None, i * a.chunk, min(total, (i + 1) * a.chunk)) for i in range(n)]

    raw = os.path.join(out, "raw")
    csv, done = os.path.join(out, "segments.csv"), os.path.join(out, "segmented")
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


def stream(a):
    out = a.output
    os.makedirs(out, exist_ok=True)
    m3u8 = os.path.join(out, "playlist.m3u8")
    if os.path.exists(m3u8) and "#EXT-X-ENDLIST" in open(m3u8).read():
        open(os.path.join(out, "ready"), "w").close()
        print("Already processed")
        return

    vcodec = video_codec(a.input)
    segs = plan_segments(a, out, vcodec)
    sp = make_separator(a.model_dir, a.threads)
    venc = ["-c:v", "copy"] if vcodec in TS_VIDEO_CODECS else \
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]

    durs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (vf, start, end) in enumerate(segs):
            seg = os.path.join(out, f"seg_{i:05d}.ts")
            if not os.path.exists(seg):
                s0 = max(0.0, start - PAD)
                wav_in, wav_out = os.path.join(tmp, "in.wav"), os.path.join(tmp, "voices.wav")
                decode(a.input, wav_in, s0, (end + PAD) - s0)
                vocals, sr = separate(sp, wav_in)
                lead = int(round((start - s0) * sr))
                vocals = vocals[lead:lead + int(round((end - start) * sr))]
                sf.write(wav_out, vocals, samplerate=sr)

                args = ["-i", wav_out]
                if vf:
                    args = ["-i", vf, "-i", wav_out, "-map", "0:v:0", "-map", "1:a:0", *venc]
                args += ["-c:a", "aac", "-b:a", "192k", "-output_ts_offset", f"{start:.3f}",
                         "-f", "mpegts", seg + ".tmp"]
                ffmpeg(*args)
                os.replace(seg + ".tmp", seg)
            durs.append(end - start)
            last = i == len(segs) - 1
            write_playlist(m3u8, durs, last)
            if i == min(1, len(segs) - 1):
                open(os.path.join(out, "ready"), "w").close()
            print(f"{i + 1}/{len(segs)}", flush=True)
    print("Done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--stream", action="store_true", help="output is a directory with an HLS playlist")
    ap.add_argument("--chunk", type=float, default=60.0, help="chunk length in seconds (stream mode)")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/.cache/musicless"))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    (stream if a.stream else convert)(a)


if __name__ == "__main__":
    main()
