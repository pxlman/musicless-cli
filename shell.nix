{
  pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/nixos-unstable.tar.gz") { },
}:

pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: [
      ps.sherpa-onnx
      ps.soundfile
      ps.numpy
    ]))
    pkgs.ffmpeg-headless
  ];
}
