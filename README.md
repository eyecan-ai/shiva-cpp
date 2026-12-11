# Shiva C++

Shiva C++ is a header-only C++20 client library for the Shiva binary messaging
protocol. C++ applications use it to send a message made of JSON metadata, a
namespace string and any number of typed multi-dimensional tensors to a Shiva
server over TCP, and to read the server's synchronous reply. A typical consumer
is a vision application that ships image tensors to an inference server and
receives result tensors and metadata back.

The repository implements the client side only. It does not provide a server,
message routing or any application logic: what the metadata, namespace and tensors
mean is decided by the server and its callers. The protocol is shared with other
implementations (for example a Python one), which provide the server side. Shiva C++ has no UI, CLI, database or
persistent state.

For repository work, start with [AGENTS.md](AGENTS.md) and the
[knowledge index](docs/knowledge/index.md). The guides form a source-linked
[Open Knowledge Format 0.2](https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md)
bundle and can be read directly as Markdown.

## Interfaces and repository layout

The public interface is the C++ API in namespace `shiva`, exposed through the
CMake `INTERFACE` target `shiva`. Include `shiva/shiva_client.hpp` to get all of it.

| Path | Responsibility |
| --- | --- |
| [`include/shiva/shiva_client.hpp`](include/shiva/shiva_client.hpp) | `ShivaClient`: opens a TCP connection and exchanges one request/reply message at a time. |
| [`include/shiva/shiva_message.hpp`](include/shiva/shiva_message.hpp) | `ShivaMessage`, `Tensor<T>` and the header/CRC/dtype encoding of the wire format. |
| [`include/shiva/utils.hpp`](include/shiva/utils.hpp) | Endianness conversion and the blocking `SocketSend`/`SocketRecv` loops. |
| [`include/shiva/exceptions.hpp`](include/shiva/exceptions.hpp) | `ShivaTimeoutException`, thrown when a send or receive times out. |
| [`examples/simple_client.cpp`](examples/simple_client.cpp) | Example that streams tensors to a server and prints the achieved FPS. |

[ARTIFACTS.yaml](ARTIFACTS.yaml) declares the library as a single `cpp-library`
family. Consumers obtain it as source at a Git tag (see
[Installation](#installation)); nothing is published as a binary package, image or
installer.

## Inputs, outputs and state

A `ShivaMessage` carries three parts, and a reply has the same shape:

- `metadata`: a `nlohmann::json` object, sent as a JSON string.
- `namespace_`: a string of at most 255 bytes, typically used by the server to
  route the message to a handler.
- `tensors`: up to 255 `Tensor<T>` objects, each with a `shape` (rank up to 255)
  and a flat `data` vector. Supported element types are `float`, `double`,
  `long double`, `uint8_t`, `int8_t`, `uint16_t`, `int16_t`, `uint32_t`, `int`,
  `unsigned long`, `long` and `long long`. Integers in headers and tensor data are
  big-endian on the wire; the library converts them on little-endian hosts.

Tensors received from a server arrive as `std::shared_ptr<BaseTensor>`; cast to
`Tensor<T>` using `tensor->header.dtype` to read `data`. The library keeps no state
beyond the open socket held by each `ShivaClient`.

## Dependencies and relationships

| Dependency | Purpose and scope |
| --- | --- |
| [nlohmann/json](https://github.com/nlohmann/json) 3.11.3 | Required. Metadata type, included by the headers. This repository fetches it for its own build; consuming projects must provide and link it. |
| POSIX sockets and a C++20 compiler | Required. The headers use `<sys/socket.h>`, `<arpa/inet.h>` and `<unistd.h>`, so Linux and other POSIX systems are supported; Windows is not. |
| [CMake](https://cmake.org) >= 3.14 | Build system. |
| [GoogleTest](https://github.com/google/googletest), `lcov` | Development only, enabled with `-DBUILD_TESTING=ON` (`task test`, `task coverage`). `tests/` currently holds only a placeholder test. |
| [Task](https://taskfile.dev) | Optional runner for the build commands in [`Taskfile.yml`](Taskfile.yml). |
| A Shiva server | Required at runtime. Any implementation of the protocol, for example a Python one. |

## Installation

Shiva C++ is not published as a package. Add it to a CMake project with
`FetchContent`, pinning a release tag. The `shiva` target only exports the include
directory and does not link the JSON library for you, so make `nlohmann_json`
available in your project too and link both:

```cmake
include(FetchContent)

FetchContent_Declare(
    json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(json)

FetchContent_Declare(
    shiva
    GIT_REPOSITORY https://github.com/eyecan-ai/shiva-cpp.git
    GIT_TAG v0.3.1
)
FetchContent_MakeAvailable(shiva)

target_link_libraries(my_app PRIVATE shiva nlohmann_json::nlohmann_json)
```

The project requires C++20 (set it on your target, for example with
`target_compile_features(my_app PRIVATE cxx_std_20)`).

When Shiva C++ is the top-level project it also builds the example client. To build
it yourself you need CMake, a C++20 compiler and network access to fetch the JSON
library:

```bash
task build            # or: cmake -S . -B build && cmake --build build
./build/simple-client <server_ip> <server_port>
```

## Example: exchange a message with a Shiva server

Prerequisite: a Shiva server reachable at an IPv4 address and port, for example the
Python implementation, that accepts the `inference` namespace. The program sends one
image-shaped tensor and prints the metadata of the reply:

```cpp
#include <iostream>
#include "shiva/shiva_client.hpp"

int main()
{
    // Connect, with a 2 s timeout applied to every send and receive.
    shiva::ShivaClient client("127.0.0.1", 5000, 2000);

    auto image = std::make_shared<shiva::Tensor<uint8_t>>();
    image->shape = {480, 640, 3};
    image->data = std::vector<uint8_t>(480 * 640 * 3, 0);

    shiva::ShivaMessage request;
    request.namespace_ = "inference";
    request.metadata = {{"counter", 0}, {"__tensors__", {"image"}}};
    request.tensors.push_back(image);

    try
    {
        shiva::ShivaMessage reply = client.sendAndReceiveMessage(request);
        std::cout << reply.metadata.dump() << std::endl;
        std::cout << "tensors returned: " << reply.tensors.size() << std::endl;
    }
    catch (const shiva::ShivaTimeoutException &e)
    {
        std::cerr << "timeout: " << e.what() << std::endl;
    }
}
```

The `__tensors__` metadata key, which names the tensors by position, is a
convention of the servers this library is used with, not something the library
enforces. [`examples/simple_client.cpp`](examples/simple_client.cpp) is a
longer, runnable version that loops and reports throughput.

## Limitations

- Client only; there is no server implementation.
- `ShivaClient` accepts a dotted IPv4 address (`inet_addr`), not a hostname or
  IPv6 address. The constructor connects without a timeout; `timeoutMs` applies to
  later sends and receives, which throw `ShivaTimeoutException`. `0` disables it.
- A client is a single blocking socket and is not thread-safe. Calls are strictly
  request then reply.
- The dtype table covers the types listed above. The Python implementation also
  defines `float16`, `complex64`, `complex128` and `bool`, which this library
  cannot send and rejects on receive.
- The namespace is limited to 255 bytes and the tensor count to 255, because the
  header stores them in one byte.
- Headers use POSIX socket APIs, so Windows is not supported.
