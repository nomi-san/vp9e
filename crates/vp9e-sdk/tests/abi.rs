//! The C ABI as C sees it. The public header is generated from this crate and committed: these
//! tests regenerate it and fail on any difference, compile C and C++ against the committed copy,
//! and drive a freshly built vp9e.dll from a C program linked to it as an application links it.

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
    join_postfix(&String::from_utf8(out).expect("the header is UTF-8"))
}

/// Keeps `VP9E_NOEXCEPT` on the line that closes a declaration's arguments. cbindgen puts the
/// postfix on a line of its own whenever it wraps them, where it reads as a stray statement.
fn join_postfix(header: &str) -> String {
    let mut out = String::with_capacity(header.len());
    for line in header.lines() {
        if line == "VP9E_NOEXCEPT;" && out.ends_with(")\n") {
            out.pop();
            out.push(' ');
        }
        out.push_str(line);
        out.push('\n');
    }
    out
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

/// `tests/c/run.c`, linked to vp9e.dll.
#[cfg(all(windows, target_arch = "x86_64", target_env = "msvc"))]
mod program {
    #![allow(clippy::cast_possible_truncation)]

    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::Duration;

    use api::rate::Rate;
    use api::runtime::{AnySession, Runtime, devices};
    use api::session::{Color, Input, Picture, Profile, SessionParams};

    use super::{crate_dir, include_dir};

    // The sequences run.c encodes.
    const WIDTH: usize = 331;
    const HEIGHT: usize = 193;
    const FRAMES: u64 = 10;
    const IN_FLIGHT: usize = 3;
    const FORCED_KEY: u64 = 6;
    const Q: u8 = 60;
    const LUMA_PITCH: usize = WIDTH + 13;
    const UV_PITCH: usize = 2 * WIDTH.div_ceil(2) + 6;
    const BGRA_PITCH: usize = 4 * WIDTH + 12;
    /// In samples of 16 bits, and of 32.
    const LUMA_16_PITCH: usize = WIDTH + 13;
    const UV_16_PITCH: usize = 2 * WIDTH.div_ceil(2) + 6;
    const HALF_PITCH: usize = 4 * WIDTH + 8;
    const RGB_10_PITCH: usize = WIDTH + 5;

    /// What a session codes: 8 bits, 10 bits in SDR, or HDR, numbered as run.c names its files.
    const KINDS: [(Profile, Color); 3] = [
        (Profile::Zero, Color::Bt709),
        (Profile::Two, Color::Bt709),
        (Profile::Two, Color::Bt2020Pq),
    ];

    /// The profile directory, where cargo puts vp9e.dll and its import library. Found by name: a
    /// test executable's depth below it differs between cargo versions.
    fn profile() -> PathBuf {
        let exe = std::env::current_exe().expect("a running test has a path");
        exe.ancestors()
            .find(|dir| {
                dir.file_name()
                    .is_some_and(|name| name == "debug" || name == "release")
            })
            .expect("a test executable lives under a profile directory")
            .to_path_buf()
    }

    /// Builds vp9e.dll, which `cargo test` does not: it builds this crate's tests, and the DLL in
    /// the profile directory would otherwise be whatever an earlier build left there.
    fn build_library() -> PathBuf {
        let profile = profile();
        let mut cargo = Command::new(env!("CARGO"));
        cargo.args(["build", "--quiet", "-p", "vp9e-sdk"]);
        if profile.file_name().is_some_and(|name| name == "release") {
            cargo.arg("--release");
        }
        let built = cargo.output().expect("cargo runs");
        assert!(
            built.status.success(),
            "vp9e.dll does not build:\n{}",
            String::from_utf8_lossy(&built.stderr)
        );
        profile
    }

    /// Compiles run.c into a directory of its own, `name`, beside a copy of vp9e.dll, which
    /// Windows looks for in the program's directory first.
    fn build_program(name: &str) -> PathBuf {
        let profile = build_library();
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a directory for the program");
        let mut cl = cc::windows_registry::find("x86_64-pc-windows-msvc", "cl.exe")
            .expect("cl.exe is installed with Visual Studio");
        cl.current_dir(&dir)
            .args(["/nologo", "/std:c11", "/W4", "/WX", "/I"])
            .arg(include_dir())
            .arg(crate_dir().join("tests/c/run.c"))
            .arg("/link")
            .arg(profile.join("vp9e.dll.lib"))
            .args(["d3d11.lib", "dxguid.lib"]);
        let built = cl.output().expect("cl.exe runs");
        assert!(
            built.status.success(),
            "run.c does not compile:\n{}{}",
            String::from_utf8_lossy(&built.stdout),
            String::from_utf8_lossy(&built.stderr)
        );
        std::fs::copy(profile.join("vp9e.dll"), dir.join("vp9e.dll"))
            .expect("vp9e.dll copies beside the program");
        dir
    }

    /// Runs the program in `dir`, which must succeed, and gives what it printed.
    fn run(dir: &Path, args: &[&OsStr]) -> String {
        let ran = Command::new(dir.join("run.exe"))
            .args(args)
            .current_dir(dir)
            .output()
            .expect("the program runs");
        let printed = String::from_utf8_lossy(&ran.stdout).into_owned();
        assert!(
            ran.status.success(),
            "the program failed:\n{printed}{}",
            String::from_utf8_lossy(&ran.stderr)
        );
        printed
    }

    /// A frame of the sequences in every format, as run.c makes it.
    struct Planes {
        luma: Vec<u8>,
        uv: Vec<u8>,
        bgra: Vec<u8>,
        luma_16: Vec<u8>,
        uv_16: Vec<u8>,
        half: Vec<u8>,
        rgb_10: Vec<u8>,
    }

    fn planes(n: u64) -> Planes {
        let n = n as usize;
        let mut luma = vec![0; LUMA_PITCH * HEIGHT];
        let mut uv = vec![0; UV_PITCH * HEIGHT.div_ceil(2)];
        let mut bgra = vec![0; BGRA_PITCH * HEIGHT];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let blue = (((x + 2 * n) * 3) ^ (y * 5)) as u8;
                luma[y * LUMA_PITCH + x] = blue;
                let at = y * BGRA_PITCH + 4 * x;
                bgra[at..at + 4].copy_from_slice(&[blue, (x + y) as u8, (y * 2 + n) as u8, 255]);
            }
        }
        for y in 0..HEIGHT.div_ceil(2) {
            for x in 0..WIDTH.div_ceil(2) {
                uv[y * UV_PITCH + 2 * x] = (128 + ((x + n) & 31)) as u8;
                uv[y * UV_PITCH + 2 * x + 1] = (96 + ((y * 3) & 63)) as u8;
            }
        }
        let mut luma_16 = vec![0u16; LUMA_16_PITCH * HEIGHT];
        let mut uv_16 = vec![0u16; UV_16_PITCH * HEIGHT.div_ceil(2)];
        let mut half = vec![0u16; HALF_PITCH * HEIGHT];
        let mut rgb_10 = vec![0u32; RGB_10_PITCH * HEIGHT];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                luma_16[y * LUMA_16_PITCH + x] =
                    u16::from(luma[y * LUMA_PITCH + x]) << 8 | (x * 7 + y) as u16 & 255;
                let at = y * BGRA_PITCH + 4 * x;
                let [blue, green, red] = [0, 1, 2].map(|c| bgra[at + c]);
                let light = [red, green, blue].map(|c| 0x3400 + (u16::from(c) << 4));
                let at = y * HALF_PITCH + 4 * x;
                half[at..at + 3].copy_from_slice(&light);
                half[at + 3] = 0x3c00;
                rgb_10[y * RGB_10_PITCH + x] =
                    u32::from(red) << 2 | u32::from(green) << 12 | u32::from(blue) << 22 | 3 << 30;
            }
        }
        for y in 0..HEIGHT.div_ceil(2) {
            for x in 0..WIDTH.div_ceil(2) {
                for (c, low) in [64, 255].into_iter().enumerate() {
                    uv_16[y * UV_16_PITCH + 2 * x + c] =
                        u16::from(uv[y * UV_PITCH + 2 * x + c]) << 8 | low;
                }
            }
        }
        let bytes = |words: Vec<u16>| words.into_iter().flat_map(u16::to_le_bytes).collect();
        Planes {
            luma,
            uv,
            bgra,
            luma_16: bytes(luma_16),
            uv_16: bytes(uv_16),
            half: bytes(half),
            rgb_10: rgb_10.into_iter().flat_map(u32::to_le_bytes).collect(),
        }
    }

    /// The sequence of `kind` encoded through the Rust API on `device` of `runtime`, a frame at a
    /// time.
    fn encode_in_rust(kind: usize, runtime: Runtime, device: usize) -> Vec<Vec<u8>> {
        let (profile, color) = KINDS[kind];
        let params = SessionParams {
            profile,
            color,
            frames_in_flight: IN_FLIGHT,
            ..SessionParams::new(WIDTH, HEIGHT, Rate::constant_q(Q))
        };
        let session = AnySession::open(runtime, device, params).expect("the session opens");
        (0..FRAMES)
            .map(|n| {
                let planes = planes(n);
                let picture = match (kind, n % 2, n % 3) {
                    (0, 0, _) => Picture::Nv12 {
                        luma: &planes.luma,
                        luma_pitch: LUMA_PITCH,
                        uv: &planes.uv,
                        uv_pitch: UV_PITCH,
                    },
                    (0, ..) => Picture::Bgra {
                        pixels: &planes.bgra,
                        pitch: BGRA_PITCH,
                    },
                    (1, ..) | (_, _, 0) => Picture::P010 {
                        luma: &planes.luma_16,
                        luma_pitch: 2 * LUMA_16_PITCH,
                        uv: &planes.uv_16,
                        uv_pitch: 2 * UV_16_PITCH,
                    },
                    (_, _, 1) => Picture::Rgba16f {
                        pixels: &planes.half,
                        pitch: 2 * HALF_PITCH,
                    },
                    _ => Picture::Rgb10a2 {
                        pixels: &planes.rgb_10,
                        pitch: 4 * RGB_10_PITCH,
                    },
                };
                let input = Input {
                    picture,
                    timestamp: n * 1000 + 1,
                    force_key: n == FORCED_KEY,
                };
                let ticket = session.encode(&input).expect("the frame encodes");
                let locked = session
                    .lock_raw(ticket, Duration::MAX)
                    .expect("the frame locks");
                // SAFETY: the frame stays locked until it is unlocked below.
                let bytes = unsafe { &*locked.bytes }.to_vec();
                session.unlock(ticket).expect("the frame unlocks");
                bytes
            })
            .collect()
    }

    /// The frames run.c wrote to `file`.
    fn frames_of(file: &Path) -> Vec<Vec<u8>> {
        let bytes = std::fs::read(file)
            .unwrap_or_else(|e| panic!("{} was not written: {e}", file.display()));
        let mut frames = Vec::new();
        let mut rest = bytes.as_slice();
        while let Some((length, after)) = rest.split_first_chunk::<4>() {
            let (frame, after) = after.split_at(u32::from_le_bytes(*length) as usize);
            frames.push(frame.to_vec());
            rest = after;
        }
        frames
    }

    /// The checks every call makes of its arguments, which need no GPU.
    #[test]
    fn a_c_program_has_its_arguments_checked() {
        let dir = build_program("run-checks");
        run(&dir, &[OsStr::new("checks")]);
    }

    /// Direct3D 11 input, through the C ABI, on each runtime the default adapter has: texture
    /// frames code as host-memory frames, completion events fire, refusals are statuses.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_c_program_encodes_d3d11_textures() {
        let dir = build_program("run-d3d11");
        let printed = run(&dir, &[OsStr::new("d3d11")]);
        for kind in ["8 bits", "HDR"] {
            let coded = format!("6 texture frames coded as from host memory, {kind}");
            assert!(printed.contains(&coded), "{printed}");
        }
    }

    /// On every device of each runtime: the checks that need a session, and sequences in 8 bits, in
    /// 10 and in HDR encoded through the C ABI, frames in flight, byte for byte as the Rust API
    /// encodes them.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_c_program_encodes_as_the_rust_api_does() {
        let dir = build_program("run-encode");
        let frames = dir.join("frames");
        std::fs::create_dir_all(&frames).expect("a directory for the frames");
        let printed = run(&dir, &[OsStr::new("encode"), frames.as_os_str()]);
        let mut compared = 0;
        for (runtime, name) in [(Runtime::Cuda, "cuda"), (Runtime::Vulkan, "vulkan")] {
            let listed = devices(runtime).expect("the runtime lists its devices");
            for (device, info) in listed.iter().enumerate() {
                for (kind, named) in KINDS.iter().enumerate() {
                    let what = format!("{} ({name}), {named:?}", info.name);
                    let from_c = frames_of(&frames.join(format!("{name}-{device}-{kind}.bin")));
                    let from_rust = encode_in_rust(kind, runtime, device);
                    assert_eq!(from_c.len(), from_rust.len(), "{what}");
                    for (n, (c, rust)) in from_c.iter().zip(&from_rust).enumerate() {
                        assert!(
                            c == rust,
                            "{what}: frame {n} differs, {} bytes from C, {} from Rust",
                            c.len(),
                            rust.len()
                        );
                    }
                }
                compared += 1;
            }
        }
        assert!(compared > 0, "no device encoded:\n{printed}");
    }
}
