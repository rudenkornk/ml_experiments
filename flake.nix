{
  inputs = {
    nixpkgs = {
      url = "github:nixos/nixpkgs/nixos-unstable";
    };
  };

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      python = pkgs.python3.override {
        packageOverrides = final: prev: {
          torch = final.torch-bin;
          torchvision = final.torchvision-bin;
          pytorchviz = prev.pytorchviz.overridePythonAttrs (old: {
            dependencies = old.dependencies ++ [ final.distutils ];
          });
        };
      };
      pythonPkgs = python.pkgs;

      dependencies = with pythonPkgs; [
        catboost
        geopandas
        kagglehub
        matplotlib
        numpy
        optuna
        pandas
        pandas-stubs
        plotly
        pytorchviz
        scikit-learn
        seaborn
        statsmodels
        torch
        torchinfo
        types-tqdm
        xgboost
      ];

      genericDependencies = with pythonPkgs; [
        click
        rich
        typer
      ];

      devDependencies = with pythonPkgs; [
        python
        ipykernel
        ipython
        ipywidgets
        jupyterlab

        pkgs.bashInteractive # Without this there would be broken console when using direnv.
      ];

      lintDependencies = with pkgs; [
        # Format & lint tools.
        git
        gitleaks
        markdownlint-cli2
        (mdformat.withPlugins (
          ps: with ps; [
            mdformat-beautysh
            mdformat-gfm
          ]
        ))
        nixfmt
        prettier
        ruff
        shellcheck
        shfmt
        statix
        stylua
        ty
        typos
        yamllint
      ];

      typingSnapshot = pkgs.runCommand "typing-snapshot" {
        nativeBuildInputs = [ python ];
        buildInputs = dependencies ++ genericDependencies ++ devDependencies;
        allowedReferences = [ ];
      } "python ${./scripts/typing_snapshot.py}";

      repo = pkgs.writeShellApplication {
        name = "repo";
        runtimeInputs = [ (python.withPackages (_: genericDependencies)) ] ++ lintDependencies;
        text = ''
          cd "$(git rev-parse --show-toplevel)"
          printf -v TY_PYTHONPATH '%s:' "${typingSnapshot}"/*
          export TY_PYTHONPATH="''${TY_PYTHONPATH%:}"
          exec python3 ./repo.py "$@"
        '';
      };

    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = dependencies ++ genericDependencies ++ devDependencies ++ lintDependencies ++ [ repo ];
        shellHook = ''
          export IN_NIX_SHELL=impure
          export JUPYTER_PATH="${pythonPkgs.jupyterlab-widgets}/share/jupyter''${JUPYTER_PATH:+:$JUPYTER_PATH}"
          echo "Welcome to the project devshell!"
        '';
      };

      packages.${system} = { inherit repo typingSnapshot; };

      apps.${system}.default = {
        type = "app";
        program = pkgs.lib.getExe repo;
      };
    };
}
