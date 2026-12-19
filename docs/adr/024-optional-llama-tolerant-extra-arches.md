# ADR-024: Optional `ocrai` extra; tolerant extra-arches registration

**Status:** Accepted  
**Date:** 2026-12-19  
**Supersedes:** [ADR-022](./022-opt-in-vlm-ocr-ocrai.md) decision item 4 (hard `llama-cpp-python` dependency)

## Context

Other projects use easyupscaler as a library for `SpandrelBackend` and tiling. Two dependencies made that costly:

1. `llama-cpp-python` builds llama.cpp from source on most installs (about a minute, needs a C++ compiler). Only `--ocrai` uses it.
2. `spandrel-extra-arches` fails to import on newer torch: its CodeFormer module calls `torch.jit.script`, which torch removed. Every backend called `install()` unguarded, so no model loaded at all. A second `install()` also raised a duplicate-architecture error.

## Decision

1. Move `llama-cpp-python` to the optional extra `ocrai`. `--ocrai` without it fails with the install command (spec §6.2).
2. Register extra architectures through one helper, `easyupscaler.extra_arches.ensure_extra_arches()`. It installs once with `ignore_duplicates=True`. Any failure prints one warning and returns `False`; core Spandrel architectures still load.
3. `SpandrelBackend` takes `extra_arches: bool = True`. Library callers that load only core architectures pass `False` and skip the import.

## Consequences

- A plain install has no native build step.
- On a torch without `torch.jit.script`, extra-arch models (CodeFormer, DAT variants and others in that package) fail to load with Spandrel's unsupported-architecture error. Core models work.
- The `dev` dependency group also lists `llama-cpp-python`, so the test suite covers `--ocrai`.
