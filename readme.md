# `ml_experiments`

<!-- markdownlint-disable link-fragments -->

<!-- mdformat-toc start --slug=gitlab --no-anchors --maxlevel=6 --minlevel=1 -->

- [`ml_experiments`](#ml_experiments)
  - [Development](#development)

<!-- mdformat-toc end -->

<!-- markdownlint-enable link-fragments -->

## Development

```bash
nix run . -- format         # Format code.
nix run . -- format --check # Check formatting.
nix run . -- lint           # Run linters.
```

Inside `nix develop --ignore-env`, the same commands are available as `repo format`, `repo format --check`, and `repo lint`.

To avoid installing & compiling heavy ML runtime libraries in CI,
the lint command uses a source-only typing snapshot from `rudenkornk.cachix.org`

On machines with a restricted Nix daemon, configure the daemon to trust this cache before using it.
After changing Python dependencies, updating `flake.lock`, or changing `scripts/typing_snapshot.py`,
build and publish the new snapshot locally:

```bash
nix build .#typingSnapshot --no-link --print-out-paths | cachix push rudenkornk
```
