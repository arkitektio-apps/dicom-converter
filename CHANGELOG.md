# CHANGELOG

<!-- version list -->

## v1.0.0 (2026-12-25)

### Bug Fixes

- A scanner's frequency is in megahertz, whoever made it
  ([`f0f5750`](https://github.com/arkitektio-apps/dicom-converter/commit/f0f575074d2674b1eee5bb331b8905ff78c2ea2b))

### Build System

- Need the released mikro 17 and arkitekt 19.10
  ([`3a33adb`](https://github.com/arkitektio-apps/dicom-converter/commit/3a33adb6e239c3d31250f9445932c29b5fd95f6e))

### Features

- A dataset is recorded with one instrument, whatever goes through it
  ([`bd91478`](https://github.com/arkitektio-apps/dicom-converter/commit/bd914785bad0104b5a386ca9cfd2931fc581a5a1))

- A header's results are stated where they hold, not set to a part
  ([`325f057`](https://github.com/arkitektio-apps/dicom-converter/commit/325f0573677a07a03a9c1aafe8f5d583838c51fc))

- A series tells how it was recorded, instead of what state the scanner was in
  ([`0f97cc4`](https://github.com/arkitektio-apps/dicom-converter/commit/0f97cc4d0adbcdb53dd7374ba2581019efe5c327))


## v0.2.0 (2026-12-22)

### Bug Fixes

- Scanner metadata is what the header says, held against dcm2niix for every vendor
  ([`f1592bb`](https://github.com/arkitektio-apps/dicom-converter/commit/f1592bbb1d6218c301906b809d6ac234166f8a56))

### Features

- An MR series states its pulse train, its nucleus and the scanner it ran on
  ([`6ceebdd`](https://github.com/arkitektio-apps/dicom-converter/commit/6ceebddbc60f82791e7667028a19ae65b9e1c308))


## v0.1.0 (2026-12-18)

- Initial Release
