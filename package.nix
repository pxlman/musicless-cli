{
  lib,
  stdenvNoCC,
  python3,
  ffmpeg-headless,
  makeWrapper,
}:

let
  pythonEnv = python3.withPackages (ps: [
    ps.sherpa-onnx
    ps.soundfile
    ps.numpy
    ps.onnxruntime
  ]);
in
stdenvNoCC.mkDerivation {
  pname = "musicless-cli";
  version = "0.1.0";

  dontUnpack = true;
  nativeBuildInputs = [ makeWrapper ];

  installPhase = ''
    runHook preInstall
    install -Dm755 ${./musicless.py} $out/libexec/musicless/musicless.py
    makeWrapper ${pythonEnv}/bin/python $out/bin/musicless \
      --add-flags $out/libexec/musicless/musicless.py \
      --prefix PATH : ${lib.makeBinPath [ ffmpeg-headless ]}
    runHook postInstall
  '';

  meta = {
    description = "Remove music from audio/video, keep voices (Spleeter 2-stems ONNX via sherpa-onnx)";
    mainProgram = "musicless";
    platforms = lib.platforms.linux;
  };
}
