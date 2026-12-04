---
type: Reference
title: Wire protocol
description: Message layout, header CRCs, dtype table, endianness, and implementation quirks.
tags: [protocol, serialization, endianness, tensors]
sources:
  - resource: ../../include/shiva/shiva_message.hpp
  - resource: ../../include/shiva/utils.hpp
  - resource: ../../include/shiva/shiva_client.hpp
---

# Wire protocol

This page describes what the C++ implementation sends and accepts. Other
implementations of the protocol (for example a Python one) share the format; where
they differ, treat it as a compatibility question and check both implementations.

## Message layout

A message is a byte stream in this order
(`ShivaMessage::sendMessage` / `ShivaMessage::receive`):

1. `MessageHeader`, 12 bytes: `MAGIC[4]` = `6, 66, 11, 1`; `metadata_size`
   (big-endian `uint32`); `n_tensors` (`uint8`); `trail_size` (`uint8`, the
   namespace length); `CRC`; `CRC2`.
2. For each tensor: a `TensorHeader` of 2 bytes (`rank`, `dtype`), then `rank`
   big-endian `uint32` shape values, then the tensor data.
3. The metadata, as the compact JSON string produced by `nlohmann::json::dump()`
   (`metadata_size` bytes).
4. The namespace string (`trail_size` bytes), no terminator.

Because `n_tensors`, `rank` and `trail_size` are single bytes, a message holds at
most 255 tensors of rank at most 255 and a namespace of at most 255 bytes. The
sender does not check these limits; larger values wrap silently.

## Header checks

`CRC` is the sum, modulo 256, of the four magic bytes, `metadata_size`,
`n_tensors` and `trail_size`; `CRC2` is `(CRC + CRC) % 256`. The C++ receiver
reads the header but does not verify the magic bytes or either CRC.

## Endianness and tensor data

Header integers use `be_uint32_t`, which converts with `htonl`/`ntohl`. Tensor
data is converted element by element with `ToBigEndian`/`FromBigEndian`, which
swap bytes only on little-endian hosts. The data length is the product of the
shape times `sizeof(T)`; an empty shape or empty data sends no data bytes.

## Dtype table

`TensorTypeMap` maps C++ types to dtype codes on send; `receiveTensor` maps them
back.

| Code | C++ type | Code | C++ type |
| --- | --- | --- | --- |
| 1 | `float` | 8 | `int` |
| 2 | `double` (receive only, legacy) | 9 | `unsigned long` |
| 3 | `uint8_t` | 10 | `long` |
| 4 | `int8_t` | 11 | `double` |
| 5 | `uint16_t` | 12 | `long double` |
| 6 | `int16_t` | 13 | `long long` |
| 7 | `uint32_t` | | |

Any other code, including the Python-side `float16` (0), `complex64` (14),
`complex128` (15) and `bool` (17), makes `receiveTensor` throw
`std::runtime_error`. Sending a `Tensor<T>` with a `T` that is not in the map
inserts a default entry (code 0) rather than failing.

## Known implementation quirks

These are observations, not guarantees; check the source before relying on them.

- `Tensor<T>::receiveData` allocates `elements * sizeof(T)` elements of `T`, which
  is larger than needed, and counts elements in an `int`.
- `receiveMetadata` and `receiveNamespace` take sizes as `int`.
- `ShivaClient` does not close the socket if its constructor throws after
  creating it, because the destructor does not run.
- `ShivaClient::close` tests `m_sock > 0` and so would not close a descriptor
  numbered 0.
- The constructor sleeps 10 ms after connecting, to wait for the server handshake.
- `exceptions.hpp` has no include guard.
