# Working on Shiva C++

Shiva C++ is a header-only C++20 client for the Shiva binary messaging protocol:
it sends JSON metadata, a namespace and typed tensors to a Shiva server over TCP and
reads the reply. Start with [README.md](README.md) for usage and limitations, then
open the relevant guide from the [knowledge index](docs/knowledge/index.md). Work
from the repository root and preserve unrelated changes.

## Find the responsible file

| Task | Start here |
| --- | --- |
| Connection, timeouts, request/reply calls | `include/shiva/shiva_client.hpp` |
| Message layout, header/CRC, dtype table, tensors | `include/shiva/shiva_message.hpp` |
| Endianness or socket send/receive loops | `include/shiva/utils.hpp` |
| Exception types | `include/shiva/exceptions.hpp` |
| Build, version, tests | `CMakeLists.txt`, `Taskfile.yml`, `tests/` |
| Usage example | `examples/simple_client.cpp` |

Read [architecture](docs/knowledge/architecture.md) before restructuring headers
and [wire protocol](docs/knowledge/wire-protocol.md) before changing anything that
is sent or parsed.

## Environment and checks

- You need CMake >= 3.14 and a C++20 compiler. `task build` configures into
  `build/` and builds `simple-client`; the first configure fetches `nlohmann_json`
  from the network. `task --list` shows the other tasks.
- There is no Python environment, package, image or docs build. `task test`
  builds `tests/*.cpp` with GoogleTest (fetched on first run) and runs them with
  CTest; `task coverage` adds an `lcov` HTML report. `tests/` currently contains
  only a placeholder test, so a pass says little about behavior.
- `simple-client` includes every header and is the main compile check. Running it
  needs a live Shiva server and loops forever; do not run it without one.
- Report skipped checks and missing prerequisites accurately.

## Change conventions

- The wire format must stay compatible with the other implementations of the Shiva
  protocol (for example the Python one) and with existing servers and clients.
  Do not change magic bytes, header layout, dtype codes or byte order casually.
  Dtype codes are assigned by the protocol, not by this repository.
- Everything is header-only: free functions and variables defined in headers must
  be `inline`, and new headers need include guards.
- Match the existing style: namespace `shiva`, PascalCase types and utilities,
  camelCase methods, POSIX socket calls. No formatter is configured.
- Keep `include/` self-contained: the headers use `nlohmann::json` but do not
  link it, so consumers must provide it.
- Version bumps go in `project(shiva VERSION ...)` and are paired with a Git tag.

## Documentation maintenance

- `README.md` owns the user overview, installation and example; `ARTIFACTS.yaml`
  owns deliverable declarations (one header-only `cpp-library` family). This file owns working
  instructions.
- `docs/knowledge/` is an OKF 0.2 bundle. Keep concept `type`, `title`,
  `description` and `sources` accurate; relative source paths resolve from the
  concept file. The root `index.md` has only `okf_version` in frontmatter.
- Add new concepts to the index and cross-link related guides. Update the guides
  when the implementation changes, and cite source files rather than copying code.
- Record verification or human-review metadata only when it actually occurred.
  Git history is the change log.
