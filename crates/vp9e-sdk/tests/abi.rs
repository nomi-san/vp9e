//! The public header is generated from this crate and committed. These tests regenerate it and
//! fail on any difference, then compile C against the committed copy.

use std::path::PathBuf;

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn include_dir() -> PathBuf {
    crate_dir().join("../../include")
}

fn generate() -> String {
    let config = cbindgen::Config::from_root_or_default(crate_dir());
    let bindings = cbindgen::Builder::new()
        .with_crate(crate_dir())
        .with_config(config)
        .generate()
        .expect("cbindgen generates the header");
    let mut out = Vec::new();
    bindings.write(&mut out);
    String::from_utf8(out).expect("the header is UTF-8")
}

#[test]
fn the_committed_header_is_current() {
    let generated = generate();
    let path = include_dir().join("vp9e.h");
    if std::env::var_os("VP9E_BLESS").is_some() {
        std::fs::write(&path, &generated).expect("write include/vp9e.h");
        return;
    }
    // A checkout with CRLF line endings holds the same header.
    let committed = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .replace("\r\n", "\n");
    assert!(
        committed == generated,
        "include/vp9e.h is stale: regenerate it with VP9E_BLESS=1 cargo test -p vp9e-sdk --test abi"
    );
    assert!(generated.is_ascii(), "the public header is ASCII only");
}

#[test]
#[cfg(all(windows, target_arch = "x86_64", target_env = "msvc"))]
fn the_header_compiles_as_c_and_cpp() {
    const TARGET: &str = "x86_64-pc-windows-msvc";
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    for (source, cpp) in [("abi.c", false), ("abi.cpp", true)] {
        cc::Build::new()
            .file(crate_dir().join("tests/c").join(source))
            .include(include_dir())
            .cpp(cpp)
            .warnings_into_errors(true)
            .out_dir(&out)
            .target(TARGET)
            .host(TARGET)
            .opt_level(0)
            .debug(false)
            .cargo_metadata(false)
            .try_compile(&format!("vp9e_abi_{}", if cpp { "cpp" } else { "c" }))
            .unwrap_or_else(|e| panic!("{source}: {e}"));
    }
}
