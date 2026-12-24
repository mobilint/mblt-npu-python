# Changelog

## 0.2.0 (Unreleased)

### Added

- Accept `aries-rc` for ARIES and `regulus-rc` and `regulus-rc-usb` for REGULUS as explicit
  `target_device` values. The backend passes each identifier unchanged to `qbruntime.Accelerator`.
  Use a runtime build that supports the selected target. The default remains `aries-rb`, and the
  aliases `aries` and `regulus` still resolve to `aries-rb` and `regulus-ra`, respectively.
  [#10](https://github.com/mobilint/mblt-npu-python/pull/10)

### Changed

- Limit `max_batch_size` to integers from 1 through 1,024, excluding booleans. A backend can allocate
  at most 64 model slots. If the requested capacity requires more, the backend releases the first
  slot and fails before allocating additional slots.
  [#9](https://github.com/mobilint/mblt-npu-python/pull/9)

## [0.1.0](https://github.com/mobilint/mblt-npu-python/releases/tag/v0.1.0) - 2026-09-09

- Added `regulus-ra-usb` and `regulus-rb-usb` and raised the minimum `mobilint-qb-runtime` version
  to 1.4.0. Device selection now expands `dev_no` according to the target chip's core topology.

## [0.0.2](https://github.com/mobilint/mblt-npu-python/releases/tag/v0.0.2) - 2026-08-26

- Preserved unset configuration fields across `deepcopy` and widened the `target_clusters` type
  annotation to accept sequences.

## [0.0.1](https://github.com/mobilint/mblt-npu-python/releases/tag/v0.0.1) - 2026-08-24

- Added multi-slot NPU execution with aggregate batch capacity, per-slot inference and cleanup
  after allocation or launch failures.

## [0.0.0](https://github.com/mobilint/mblt-npu-python/releases/tag/v0.0.0) - 2026-08-11

- Initial standalone release of `mblt-npu-python`.
