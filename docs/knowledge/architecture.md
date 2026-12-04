---
type: Reference
title: Architecture
description: Header responsibilities, the send/receive flow, and how consumers use the library.
tags: [architecture, cpp, library, networking]
sources:
  - resource: ../../CMakeLists.txt
  - resource: ../../include/shiva/shiva_client.hpp
  - resource: ../../include/shiva/shiva_message.hpp
  - resource: ../../include/shiva/utils.hpp
  - resource: ../../include/shiva/exceptions.hpp
  - resource: ../../examples/simple_client.cpp
  - resource: ../../tests/test_placeholder.cpp
---

# Architecture

Shiva C++ is a header-only client for the Shiva binary messaging protocol. It
contains no server, no compiled library and no state beyond one socket per
client. See the [README](../../README.md) for purpose, installation and
limitations, and [Wire protocol](wire-protocol.md) for the byte layout.

## Build model

[`CMakeLists.txt`](../../CMakeLists.txt) declares `shiva` as an `INTERFACE`
library that only exports `include/` and requires C++20. It fetches
`nlohmann_json` 3.11.3 with `FetchContent` for its own builds. When the
repository is the top-level project it builds the `simple-client` example, or a
`tests` executable (GoogleTest from `tests/`, `lcov` coverage target) when
`BUILD_TESTING` is set. Consuming projects fetch the repository at a Git tag and link `shiva`
themselves.

## Headers and responsibilities

| Header | Responsibility |
| --- | --- |
| [`shiva_client.hpp`](../../include/shiva/shiva_client.hpp) | `ShivaClient`: creates a TCP socket, connects, sets `TCP_NODELAY` and optional send/receive timeouts, and offers `sendAndReceiveMessage`. The destructor closes the socket. |
| [`shiva_message.hpp`](../../include/shiva/shiva_message.hpp) | `ShivaMessage` (metadata, namespace, tensors), `BaseTensor`/`Tensor<T>`, `MessageHeader`, `TensorHeader`, `be_uint32_t` and `TensorTypeMap`. Owns serialization and parsing. |
| [`utils.hpp`](../../include/shiva/utils.hpp) | Endianness helpers and `SocketSend`/`SocketRecv`, which loop until the full buffer is transferred and map `EAGAIN`/`EWOULDBLOCK` to `ShivaTimeoutException`. |
| [`exceptions.hpp`](../../include/shiva/exceptions.hpp) | `ShivaTimeoutException`. Other failures are `std::runtime_error`. |

`shiva_client.hpp` includes `shiva_message.hpp`, which includes `utils.hpp`, which
includes `exceptions.hpp`; including the client header is enough.

## Request/reply flow

1. The caller builds a `ShivaMessage` and fills `metadata`, `namespace_` and
   `tensors` (`Tensor<T>` with `shape` and `data`).
2. `ShivaClient::sendAndReceiveMessage` calls `ShivaMessage::sendMessage`, which
   writes the message header, then each tensor (header, shape, data), then the
   metadata JSON and the namespace.
3. It then calls `ShivaMessage::receive`, which reads the same sequence and
   instantiates a `Tensor<T>` per received dtype, returned as `BaseTensorPtr`.
4. The caller inspects `reply.metadata`, `reply.namespace_` and `reply.tensors`.

Everything is synchronous and blocking, on one socket. There is no connection
pool, reconnect logic or threading; a client must not be used concurrently.
Timeouts come from `SO_SNDTIMEO`/`SO_RCVTIMEO`, set once in the constructor when
`timeoutMs > 0`, and surface as `ShivaTimeoutException` from `SocketSend` and
`SocketRecv`. The connect call itself has no timeout.

## Relationships

Other implementations of the protocol, for example a Python one, provide the
server side. Applications consume this library by fetching the repository at a Git
tag. The example [`simple_client.cpp`](../../examples/simple_client.cpp)
shows the intended calling pattern, including re-sending the previous reply.
