{
  description = "musicless-cli: remove music from media, keep voices";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      mkMpvStack = pkgs: musicless-cli:
        let
          vsPy = pkgs.vapoursynth.python3 or pkgs.python3;
          vsPyDeps = with vsPy.pkgs; [
            numpy
            onnxruntime
            opencv4
          ];
          modestyPython = vsPy.withPackages (_: vsPyDeps);
          vsPythonPath = "${vsPy.pkgs.makePythonPath vsPyDeps}:${pkgs.vapoursynth}/${vsPy.sitePackages}";

          mpv-musicless = pkgs.callPackage ./mpv-script.nix {
            inherit musicless-cli modestyPython;
          };

          mpvConf = pkgs.writeText "musicless-mpv.conf" ''
            osc=no
            osd-bar=no
            script-opts-append=uosc-controls=menu,gap,subtitles,<has_many_audio>audio,gap,button:musicless-live,button:musicless-process,button:musicless-blur,button:musicless-save,button:musicless-model,space,speed,space,shuffle,loop-playlist,loop-file,gap,prev,items,next,gap,fullscreen
          '';

          mpv = pkgs.mpv.override {
            mpv-unwrapped = pkgs.mpv-unwrapped.override {
              vapoursynthSupport = true;
            };
            scripts = [
              pkgs.mpvScripts.uosc
              mpv-musicless
            ];
            extraMakeWrapperArgs = [
              "--set-default" "VSSCRIPT_PATH" "${pkgs.lib.getLib pkgs.vapoursynth}/lib/libvapoursynth-script.so"
              "--prefix" "PYTHONPATH" ":" "${vsPythonPath}"
              "--add-flags" "--include=${mpvConf}"
            ];
          };
        in
        {
          inherit mpv-musicless mpv;
        };
    in
    {
      packages = forAll (pkgs:
        let
          musicless-cli = pkgs.callPackage ./package.nix { };
          stack = mkMpvStack pkgs musicless-cli;
        in
        {
          inherit musicless-cli;
          inherit (stack) mpv-musicless mpv;
          mpvScript = stack.mpv-musicless;
          default = musicless-cli;
        }
      );

      apps = forAll (pkgs: {
        default = {
          type = "app";
          program = nixpkgs.lib.getExe self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        };
        mpv = {
          type = "app";
          program = nixpkgs.lib.getExe self.packages.${pkgs.stdenv.hostPlatform.system}.mpv;
        };
      });

      devShells = forAll (pkgs: {
        default = import ./shell.nix { inherit pkgs; };
      });

      overlays.default = final: prev:
        let
          musicless-cli = final.callPackage ./package.nix { };
          stack = mkMpvStack final musicless-cli;
        in
        {
          inherit musicless-cli;
          mpv-musicless-player = stack.mpv;
          mpvScripts = prev.mpvScripts // {
            musicless = stack.mpv-musicless;
          };
        };
    };
}
