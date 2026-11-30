#!/usr/bin/env python3
# musicless.py — remove music (keep voices) using Spleeter 2-stems ONNX via sherpa-onnx
import argparse, os, subprocess, sys, tempfile, urllib.request
import numpy as np
import soundfile as sf
import sherpa_onnx

REPO = "https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems-fp16/resolve/main"
FILES = ["vocals.fp16.onnx", "accompaniment.fp16.onnx"]
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


def ensure_models(model_dir):
    os.makedirs(model_dir, exist_ok=True)
    for f in FILES:
        p = os.path.join(model_dir, f)
        if not os.path.exists(p):
            print(f"Downloading {f} ...")
            urllib.request.urlretrieve(f"{REPO}/{f}", p + ".part")
            os.replace(p + ".part", p)
    return [os.path.join(model_dir, f) for f in FILES]


def has_video(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name", "-of", "csv=p=0", path],
        capture_output=True, text=True)
    return bool(r.stdout.strip()) and r.stdout.strip() not in ("mjpeg", "png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/.cache/musicless"))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    vocals_m, accomp_m = ensure_models(a.model_dir)

    config = sherpa_onnx.OfflineSourceSeparationConfig(
        model=sherpa_onnx.OfflineSourceSeparationModelConfig(
            spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                vocals=vocals_m, accompaniment=accomp_m),
            num_threads=a.threads, debug=False, provider="cpu"))
    if not config.validate():
        sys.exit("Invalid model config")
    sp = sherpa_onnx.OfflineSourceSeparation(config)

    with tempfile.TemporaryDirectory() as tmp:
        wav_in = os.path.join(tmp, "in.wav")
        wav_out = os.path.join(tmp, "voices.wav")

        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", a.input, "-vn", "-ar", "44100", "-ac", "2", wav_in], check=True)

        samples, sr = sf.read(wav_in, dtype="float32", always_2d=True)
        samples = np.ascontiguousarray(samples.T)  # (channels, samples)

        out = sp.process(sample_rate=sr, samples=samples)
        vocals = np.transpose(out.stems[0].data)  # (samples, channels)
        sf.write(wav_out, vocals, samplerate=out.sample_rate)

        ext = os.path.splitext(a.output)[1].lower()
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", a.input, "-i", wav_out]
        if ext in VIDEO_EXTS and has_video(a.input):
            cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-shortest"]
        else:
            cmd += ["-map", "1:a:0"]
        cmd.append(a.output)
        subprocess.run(cmd, check=True)

    print(f"Done: {a.output}")


if __name__ == "__main__":
    main()
