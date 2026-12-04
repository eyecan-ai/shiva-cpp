---
type: Playbook
title: Development
description: Building, checking changes, tests, versioning, and documentation maintenance.
tags: [development, cmake, testing, documentation]
sources:
  - resource: ../../CMakeLists.txt
  - resource: ../../Taskfile.yml
  - resource: ../../examples/simple_client.cpp
  - resource: ../../tests/test_placeholder.cpp
  - resource: ../../.gitignore
---

# Development

## Prepare the environment

You need CMake 3.14 or later, a C++20 compiler (`g++` on Linux) and network
access: CMake fetches `nlohmann_json` on the first configure. There is no Python
environment, package build, image or documentation build in this repository.
[Task](https://taskfile.dev) is optional; [`Taskfile.yml`](../../Taskfile.yml)
wraps the CMake commands.

| Task | Effect |
| --- | --- |
| `task build` | Configure in `build/` (Release) and build `simple-client`. |
| `task build:debug` | Same with `-DCMAKE_BUILD_TYPE=Debug`, which adds `--coverage` flags. |
| `task run -- <ip> <port>` | Build, then run the example against a server. |
| `task test` | Configure in `build-test/` with `-DBUILD_TESTING=ON` (Debug), build `tests` and run CTest. |
| `task coverage` | Run `task test`, then generate an `lcov` HTML report in `build-test/coverage/`. |
| `task clean` | Delete `build/` and `build-test/`, which are Git-ignored. |

## Check a change

- Build `simple-client`: it includes every header, so it catches compile errors
  in all of them.
- The example needs a live Shiva server (for instance the Python implementation),
  runs until interrupted and prints throughput. Run it only when a server is
  available and say so when it was not run.
- `CMakeLists.txt` builds a GoogleTest `tests` executable from `tests/*.cpp` when
  `-DBUILD_TESTING=ON` (the glob is evaluated at configure time, so re-run
  `cmake` after adding a file), plus a `coverage` target that needs `lcov` and
  `genhtml`. `tests/` currently holds only
  [`test_placeholder.cpp`](../../tests/test_placeholder.cpp), which checks that
  the headers compile; replace it as real tests are added. Use `task test` to
  run them.
- Changes to the wire format must be checked against another implementation of the
  protocol and against existing servers and clients.
- For documentation-only changes, check frontmatter, local links and source
  paths, and run `git diff --check`. A build is unnecessary.

## Versioning

The version lives in `project(shiva VERSION ...)` in `CMakeLists.txt` and is
mirrored by Git tags such as `v0.3.0`, which consumers pin through `GIT_TAG`.
Bump the version in a dedicated commit before tagging a release.

## Maintain the documentation

- `README.md` owns the overview, installation and example; `ARTIFACTS.yaml` owns
  deliverable declarations (one header-only library family); `AGENTS.md` owns working
  instructions.
- Keep each concept's `type`, `title`, `description` and `sources` accurate, and
  add new concepts to [the index](index.md).
- When the build gains a publishable deliverable, such as a package or image,
  declare it in `ARTIFACTS.yaml` and add matching Taskfile tasks.
