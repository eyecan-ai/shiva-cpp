---
okf_version: "0.2"
---

# Shiva C++ knowledge

## Understand the repository

- [Architecture](architecture.md) - Header responsibilities, the send/receive flow, and how consumers use the library.
- [Wire protocol](wire-protocol.md) - Message layout, header CRCs, dtype table, endianness, and implementation quirks.

## Work on the repository

- [Development](development.md) - Building, checking changes, tests, versioning, and documentation maintenance.

## About this bundle

These source-linked guides use
[Open Knowledge Format 0.2](https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md).
Read this index first and open the concepts relevant to the task. Each concept's
YAML `sources` names its implementation evidence; relative paths resolve from
that concept's directory. Follow the sources for exact behavior and update the
guide when the implementation changes.

The bundle is maintained alongside the repository and references code outside
`docs/knowledge/`; retain the checkout when distributing it. It requires no
documentation build. Optional trust metadata is omitted; these pages do not
claim independent verification or human review.

[AGENTS.md](../../AGENTS.md) provides repository working instructions.
[README.md](../../README.md) explains usage and installation, and
[ARTIFACTS.yaml](../../ARTIFACTS.yaml) declares deliverable families.
