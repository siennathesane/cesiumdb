// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

extern crate cbindgen;

use std::env::var;

use cbindgen::Builder;

fn main() {
    let crate_dir = var("CARGO_MANIFEST_DIR").unwrap();

    // TODO(@siennathesane): enable ffi support.
    let enable_str = match var("ENABLE_FFI") {
        | Ok(v) => v,
        | Err(_) => "false".to_string(),
    };
    if enable_str != "true" {
        return;
    }

    Builder::new()
        .with_crate(crate_dir)
        .generate()
        .expect("Unable to generate bindings")
        .write_to_file("cesiumdb.h");
}
