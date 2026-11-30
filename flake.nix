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
    in
    {
      packages = forAll (pkgs: rec {
        musicless-cli = pkgs.callPackage ./package.nix { };
        default = musicless-cli;
      });

      apps = forAll (pkgs: {
        default = {
          type = "app";
          program = nixpkgs.lib.getExe self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        };
      });

      devShells = forAll (pkgs: {
        default = import ./shell.nix { inherit pkgs; };
      });

      overlays.default = final: _prev: {
        musicless-cli = final.callPackage ./package.nix { };
      };
    };
}
