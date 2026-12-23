{
  lib,
  stdenvNoCC,
  musicless-cli,
  ffmpeg,
  pipewire,
  pulseaudio,
}:

stdenvNoCC.mkDerivation {
  pname = "mpv-musicless";
  version = musicless-cli.version or "0.1.0";
  src = ./mpv;

  dontBuild = true;

  installPhase = ''
    runHook preInstall

    install -Dm444 musicless.lua "$out/share/mpv/scripts/musicless.lua"
    substituteInPlace "$out/share/mpv/scripts/musicless.lua" \
      --replace-fail "@musicless_bin@" "${lib.getExe musicless-cli}" \
      --replace-fail "@ffmpeg_bin@" "${lib.getExe' ffmpeg "ffmpeg"}" \
      --replace-fail "@pw_cli_bin@" "${lib.getExe' pipewire "pw-cli"}" \
      --replace-fail "@pactl_bin@" "${lib.getExe' pulseaudio "pactl"}"

    runHook postInstall
  '';

  passthru.scriptName = "musicless.lua";

  meta = {
    description = "MPV module for live and background music removal using musicless-cli";
    platforms = lib.platforms.linux;
  };
}
