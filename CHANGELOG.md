# Changelog of pyzsync

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [1.6.0] - 2026-12-14
### Added
- Add parameter `expected_hash` to `patch_file` to verify the patched file before it replaces the output file

### Changed
- Speed up the search for matching blocks in local files (rolling window over a read buffer, bit filters for the block lookup)
- Release the GIL while scanning, hashing and calculating checksums
- Hash blocks in batches with the SIMD MD4 implementation
- Merge adjacent patch instructions of local files
- Skip the scan of identical local files even if a progress callback is set
- `get_patch_instructions` no longer creates missing local files
- The progress callback of `get_patch_instructions` reports the position in the file and the file size
- `optimize_instructions` no longer sorts the passed list in place
- Write zsync files atomically
- Calculate the SHA-1 and SHA-256 of a file only if they are needed

### Fixed
- Fix corrupted data if a multipart boundary is split across chunks in `HTTPPatcher`
- Write the `url` of `ZsyncFileInfo` to the zsync file
- Report write errors when writing a zsync file
- Fix a stack overflow in threads with a small stack
- Fix `copy.deepcopy` for `PatchInstruction`
- Find blocks at the end of local files and the last block of the remote file
- Keep the query string of URLs in `HTTPPatcher`
- Close the HTTP connections of `HTTPPatcher`
- Calculate the transfer rate since the last progress update
- Validate the block size when reading a zsync file
- Replace the output file of `patch_file` atomically and do not modify the passed lists and headers
- Support zsync URLs with a query string and without Content-Length in the CLI

## [1.5.5] - 2026-09-24
### Added
- Add Python 3.15 support

### Changed
- Update PyO3 to 0.29

## [1.5.4] - 2026-04-27
### Changed
- Improve performance
- Update dependencies

### Fixed
- Fix Python free threading support

## [1.4.23] - 2026-01-12
### Added
- Add Python 3.14 free threading support

## [1.4.21] - 2025-11-18
### Fixed
- Do not abort if Content-Type header is missing

## [1.4.20] - 2025-10-22
### Fixed
- Avoid using spaces in the Range header, as this can cause issues with certain versions of Apache

## [1.4.19] - 2025-08-01
### Added
- Add Python 3.14 support

### Changed
- Move from poetry to uv

## [1.3.2] - 2024-08-22
### Changed
- Bump version

## [1.3.1] - 2024-08-21
### Changed
- Update python packages
- Add Python 3.13 support

## [1.3.0] - 2024-06-14
### Fixed
- Fix runner tags

### Changed
- Callback with block 0

### Added
- Implement progress_callback for zsync file creation

## [1.2.6] - 2024-03-18
### Changed
- Use clippy as linter

## [1.2.5] - 2024-02-01
### Changed
- Bump version

## [1.2.4] - 2024-02-01
### Fixed
- Fix release workflow

## [1.2.3] - 2024-02-01
### Changed
- Use build-backend maturin

## [1.2.2] - 2024-02-01
### Changed
- Bump version

## [1.2.1] - 2024-02-01
### Changed
- Update dependencies

## [1.2.0] - 2023-07-14
### Changed
- Use ruff

### Added
- Add Python 3.12 support

### Fixed
- Fix pyi

### Added
- Optimize patch instructions

## [1.0.0] - 2023-07-05
### Added
- Add progress_callback to get_patch_instructions
- Add Patcher.abort()

## [0.9.0] - 2023-06-15
### Changed
- Do not raise

### Fixed
- Fix update_rsum

## [0.8.0] - 2023-06-14
### Fixed
- Fix file delete

## [0.7.0] - 2023-06-13
### Changed
- Refactor RangeReader

### Added
- Add __repr__ to PatchInstruction

## [0.6.2] - 2023-06-13
### Changed
- Improve logging

## [0.6.1] - 2023-06-12
### Fixed
- Fix tests

## [0.6.0] - 2023-06-02
### Changed
- Do not call request in init

## [0.5.0] - 2023-06-02
### Fixed
- Fix division by zero

## [0.4.0] - 2023-06-01
### Changed
- Change limit

## [0.3.0] - 2023-06-01
### Fixed
- Fix test for windows

## [0.2.0] - 2023-05-31
### Fixed
- Fix reader

## [0.1.0] - 2023-05-30
### Changed
- Initial release
