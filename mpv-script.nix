{
  lib,
  stdenvNoCC,
  musicless-cli,
  ffmpeg,
  pipewire,
  pulseaudio,
  modestyPython,
}:

stdenvNoCC.mkDerivation {
  pname = "mpv-musicless";
  version = musicless-cli.version or "0.1.0";
  src = ./mpv;

  dontBuild = true;

  installPhase = ''
    runHook preInstall

    MUSICLESS_PY="$(grep -h -oE '/nix/store/[a-zA-Z0-9.+_-]+/bin/python[0-9.]*' \
      "${musicless-cli}/bin/musicless" \
      "${musicless-cli}/bin/.musicless-wrapped" 2>/dev/null | head -n 1 || true)"
    if [ -z "$MUSICLESS_PY" ]; then
      MUSICLESS_PY="${lib.getExe modestyPython}"
    fi

    install -Dm444 musicless.lua "$out/share/mpv/scripts/musicless.lua"
    install -Dm755 extract_audio.py "$out/share/mpv/musicless/extract_audio.py"
    install -Dm755 modesty_engine.py "$out/share/mpv/musicless/modesty_engine.py"
    install -Dm444 modesty_filter.vpy "$out/share/mpv/musicless/modesty_filter.vpy"

    substituteInPlace "$out/share/mpv/scripts/musicless.lua" \
      --replace-fail "@musicless_bin@" "${lib.getExe musicless-cli}" \
      --replace-fail "@musicless_python_bin@" "$MUSICLESS_PY" \
      --replace-fail "@extract_audio_py@" "$out/share/mpv/musicless/extract_audio.py" \
      --replace-fail "@ffmpeg_bin@" "${lib.getExe' ffmpeg "ffmpeg"}" \
      --replace-fail "@ffprobe_bin@" "${lib.getExe' ffmpeg "ffprobe"}" \
      --replace-fail "@pw_cli_bin@" "${lib.getExe' pipewire "pw-cli"}" \
      --replace-fail "@pactl_bin@" "${lib.getExe' pulseaudio "pactl"}" \
      --replace-fail "@modesty_python_bin@" "${lib.getExe modestyPython}" \
      --replace-fail "@modesty_engine_py@" "$out/share/mpv/musicless/modesty_engine.py" \
      --replace-fail "@modesty_vpy@" "$out/share/mpv/musicless/modesty_filter.vpy"

    runHook postInstall
  '';

  passthru.scriptName = "musicless.lua";

  meta = {
    description = "MPV module for live/background music removal and ONNX person covering";
    platforms = lib.platforms.linux;
  };
}
