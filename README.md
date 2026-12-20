# CesiumDB

A key-value store focused on performance.

## Inspiration

This project was heavily inspired and influenced by (in no particular order):

* Long compile times for Facebook's `rocksdb`
* Howard Chu's `lmdb`
* CockroachDB's `pebble`
* Ben Johnson's `boltdb`
* Google's `leveldb`
* Giorgos Xanthakis et al's `parallax`
* A burning desire to have a rust-native LSM-tree that has column family/namespace support

## Interesting Features

It's ✨ __FAST__ ✨ and has a few interesting features:

* LSM-tree with tiered L0–L2 and leveled L3–L7 compaction
* Configurable per-level target segment sizes via `target_file_size_multiplier`
* Background compaction scheduler with autoconfiguration support
* Namespaces for logical key grouping within a single LSM-tree
* Hybrid Logical Clock (HLC) for deterministic versioning
* Memory-mapped segment files with bloom-filter-accelerated lookups

## Unsafety: Or... How To Do Dangerous Things Safely

There is a non-trivial amount of `unsafe` code. Most of it is related to the internal implementation with `mmap` (which cannot be made safe) and its entrypoints (the handlers and such). I also make use of pointer arithmetic on memory-mapped file locations. This is one of the areas where safety comes at the cost of performance. However, if you can find a way to make it safe, please submit an issue or PR. I would love to see it!

There is ✨ __EXTENSIVE__ ✨ testing around the `unsafe` code, and I am confident in its correctness. My goal is to keep this project at a high degree of code coverage with tests to help continue to ensure said confidence. However, if you find a bug, please submit an issue or PR.

## Contributing

Contributions are welcome! Please submit a PR with your changes. If you're unsure about the changes, please submit an
issue first.

## To Do's

An alphabetical list of things I'd like to actually do for the long-term safety and stability of the project.

- [x] Write some kind of auto-configuration for the generalized configs.
- [ ] Add `loom` integration tests.
- [ ] Add `miri` integration tests.
- [ ] Add more granular `madvise` commands to the filesystem to give the kernel some hints.
- [ ] Add some kind of `fsck` and block checksums since journaling is already present. There are basic unit tests for
  this but no supported tool for it.
- [ ] Bloom filter size is currently hardcoded. I'd like to make it configurable.
- [ ] Determine how to expose the untrustworthiness of the bloom filter.
- [ ] Figure out how hard it would be to support `no_std` for the embedded workloads. I suspect it would be... difficult
  lol
- [ ] Investigate the point at which we can no longer `mmap` a physical device. Theoretically, even without swap space,
  I can `mmap` a 1TiB physical device to the filesystem implementation. But I feel like shit gets real weird. Idk, it's
  a Linux-ism I want to investigate.
- [ ] Remove the question mark operator.
- [ ] Revisit the merge iterator. The benchmarks have it at ~115ms for a full scan of 8 memtables with 100,000 keys
  each. I have no idea if this is a mismatch of my expectations or a gross inability of mine to optimize it further.
  Every optimization I've tried is 5-20% slower (including my own cache-optimized min heap) than this.

## License

CesiumDB is licensed under GPL v3.0. That means any software you distribute that links CesiumDB must itself be GPL —
fine for internal use, for services you run on your own infrastructure, and for open-source projects; not fine for
shipping a closed-source product. If you would like a non-GPL or commercial license, please reach out :simple_smile:

The developer tooling is separate: `sunbeam-callgraph` (`tools/callgraph/`) and `sunbeam-lints` (`tools/lints/`) are
proprietary, source-available software licensed under the Sunbeam Labs Source-Available License 1.0
(`LicenseRef-Sunbeam-Source-Available`) — see each directory's `LICENSE` file. They may be read and studied in the
repository, but not modified, redistributed, or executed outside their permitted use.
