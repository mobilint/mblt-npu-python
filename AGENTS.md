---
description: Guidance for coding agents working on the shared Mobilint NPU Python runtime.
paths:
  - "**"
---

# Mobilint NPU Python Agent Guide

## Scope

`mblt-npu-python` owns the shared runtime boundary used by Mobilint Python
packages: MXQ backend selection and lifecycle, board normalization, Hugging
Face MXQ resolution, optional ONNX Runtime inference, logging, and shared
pytest options. Vision and Model Zoo own their own model APIs and CLI behavior.

Before editing, run `git status --short`; read `pyproject.toml`, package exports,
the affected backend, and focused tests. Preserve unrelated changes.

The package supports Python 3.10 through 3.12. Keep package metadata and classifiers
aligned with that floor before using newer language syntax or standard-library APIs.

## Runtime Contracts

- Keep `MobilintNPUBackend` as the MXQ compatibility surface. Preserve `create`,
  `launch`, callable inference, `get_dtype`, `dispose`, serialization, and board
  selection behavior.
- `max_batch_size` is aggregate capacity: probe the compiled per-slot batch axis
  `K`, launch `ceil(max_batch_size / K)` slots, share accelerators per device,
  and preserve slot-zero compatibility handles. Accept only non-boolean integers
  from 1 through 1024 and cap the derived allocation at 64 model slots. Keep
  allocation rollback and `infer_slot()` deterministic across all slots.
- Normalize legacy `aries` to `aries-rb` and `regulus` to `regulus-ra`. Supported
  `target_device` values are `aries-rb`, `aries-rc`, `regulus-ra`, `regulus-rb`,
  `regulus-rc`, `regulus-ra-usb`, `regulus-rb-usb`, and `regulus-rc-usb`.
  The resolved `target_device` is passed unchanged as the first argument to
  `qbruntime.Accelerator`, so `mobilint-qb-runtime>=1.4.0` is required.
- `dev_no` sugar expansion in `NPUTargetSpec.from_kwargs` /
  `NPUTargetSpecPending.finalize` is board-aware: Aries expands to its 2×4
  grid, every Regulus variant expands to its sole `d:0:0` core. Callers that
  supply only `target_device` from a config load must produce a spec the
  concrete backend accepts. Preserve this by threading `target_device`
  through any new spec entry point rather than hardcoding a topology.
- Keep core-mode validation board-specific. Do not let an unsupported mode reach
  the native runtime when it can be rejected clearly in Python.
- Keep Hub artifact lookup deterministic. Callers supply the resolved artifact
  path; do not add Vision-specific folder or core-mode fallback policy here.
- Keep `ONNXBackend` independent of the MXQ runtime lifecycle. Import
  `onnxruntime` only from its lazy session-creation path and retain the clear
  `mblt-npu-python[onnxruntime]` installation error.

## Packaging and Tests

- Export every intended public backend from `mblt_npu.__init__` and declare any
  optional runtime in `pyproject.toml` extras.
- Do not require hardware, a model download, or ONNX Runtime for ordinary unit
  tests. Use injected runtime/session doubles for backend tests.
- Begin with focused tests, run Ruff on touched files, and run `git diff --check`.

## Documentation Synchronization

`.claude/skills/mblt-npu/SKILL.md` is a symlink to `.agents/skills/mblt-npu/SKILL.md`; there is
one skill file to edit, not two.

For a significant package change—public API, backend contract, supported board,
runtime dependency, artifact-resolution behavior, or package structure—update
this guide, `.agents/skills/mblt-npu/SKILL.md`, and the relevant README in the same change.
