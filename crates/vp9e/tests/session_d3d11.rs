//! Sessions on an application's Direct3D 11 device, on every runtime. Frames drawn into
//! registered BGRA8 textures, three in turn with two frames in flight, code to the bytes the same
//! pictures give from host memory, a host-memory frame and a key frame asked for among them. Each
//! frame is submitted before D3D11 draws its picture and signals the application's fence, which
//! the frame waits for on the GPU, and sets the completion event it is given; a lock that only checks, made once the
//! event is set, finds the frame done. What a session does not take is refused: an NV12 texture,
//! textures of another size or not shareable, inputs not registered or no longer, a wait in a
//! session without the application's fence, textures in a session not made on a D3D11 device or of
//! 10-bit frames in SDR (D333). A session that scales larger pictures down takes textures of their
//! size, and codes them as it codes the same pictures from host memory (D315). An HDR session takes
//! half-float and HDR10 textures likewise, and no BGRA8 ones, as other sessions take none of its
//! own (D334).

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use std::time::Duration;

use vp9e::rate::Rate;
use vp9e::session::{Color, Error, Input, InputId, Picture, Session, SessionParams, Ticket};
use vp9e_core::header::Profile;
use vp9e_gpu::Gpu;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_sys::d3d11::{Com, D3d11, Handle, luid_bytes};
use vp9e_sys::ffi::windows::d3d11::*;
use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// A D3D11 device and its immediate context on the adapter whose LUID is `luid`. `d3d11` must
/// outlive them: it holds the libraries their code is in.
fn d3d11_on(d3d11: &D3d11, luid: [u8; 8]) -> (Com<ID3D11Device>, Com<ID3D11DeviceContext>) {
    let (adapter, _) = d3d11
        .adapters()
        .unwrap()
        .into_iter()
        .find(|(_, info)| luid_bytes(info.luid) == luid)
        .expect("the device's adapter");
    d3d11.create_device(&adapter).unwrap()
}

/// A texture's description: BGRA8 unless `nv12`, shareable by NT handle if `shared`.
fn texture_desc(width: usize, height: usize, nv12: bool, shared: bool) -> D3D11_TEXTURE2D_DESC {
    D3D11_TEXTURE2D_DESC {
        Width: width as u32,
        Height: height as u32,
        MipLevels: 1,
        ArraySize: 1,
        Format: if nv12 {
            DXGI_FORMAT_NV12
        } else {
            DXGI_FORMAT_B8G8R8A8_UNORM
        },
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE as u32,
        CPUAccessFlags: 0,
        MiscFlags: if shared {
            (D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED) as u32
        } else {
            0
        },
    }
}

/// A shareable texture's description, in `format`.
fn hdr_desc(width: usize, height: usize, format: DXGI_FORMAT) -> D3D11_TEXTURE2D_DESC {
    D3D11_TEXTURE2D_DESC {
        Format: format,
        ..texture_desc(width, height, false, true)
    }
}

/// A manual-reset event, not set.
fn event() -> Handle {
    // SAFETY: no name or security attributes; the handle owns the event.
    unsafe { Handle::from_raw(CreateEventW(core::ptr::null(), 1, 0, core::ptr::null())) }
}

/// Frame `n` of a moving BGRA picture, rows `4 * width` bytes apart.
fn picture(width: usize, height: usize, n: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; 4 * width * height];
    for y in 0..height {
        for x in 0..width {
            let at = 4 * (y * width + x);
            let v = ((x + 3 * n) * 5) ^ (y * 3);
            pixels[at..at + 4].copy_from_slice(&[v as u8, (x + y) as u8, (y + n) as u8, 255]);
        }
    }
    pixels
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_sessions_take_d3d11_textures() {
    let luid = CudaDevice::devices().unwrap()[0].luid.unwrap();
    sessions_take_d3d11_textures(|| CudaDevice::open(0).unwrap(), luid);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_sessions_take_d3d11_textures() {
    let instance = VulkanInstance::new().unwrap();
    for physical in instance.physical_devices().unwrap() {
        let luid = instance.device_info(physical).luid.unwrap();
        sessions_take_d3d11_textures(|| instance.open(physical).unwrap(), luid);
    }
}

fn sessions_take_d3d11_textures<G: Gpu>(open: impl Fn() -> G, luid: [u8; 8]) {
    let (width, height) = (333, 199);
    let params = SessionParams::new(width, height, Rate::constant_q(100));
    let d3d11 = D3d11::load().unwrap();
    let (device, context) = d3d11_on(&d3d11, luid);
    let fence = device.create_shared_fence(0).unwrap();
    // SAFETY: the device and the fence are on the GPU's adapter, the fence created shared.
    let session = unsafe {
        Session::with_d3d11(
            open(),
            params,
            device.as_ptr().cast(),
            fence.as_ptr().cast(),
        )
    }
    .unwrap();
    let name = session.gpu().name().to_owned();
    let desc = texture_desc(width, height, false, true);
    let textures: Vec<_> = (0..3)
        .map(|_| device.create_texture(&desc, None).unwrap())
        .collect();
    // SAFETY: the textures are on the session's adapter.
    let ids: Vec<InputId> = textures
        .iter()
        .map(|t| unsafe { session.register_input(t.as_ptr().cast()) }.unwrap())
        .collect();
    let pictures: Vec<Vec<u8>> = (0..8).map(|n| picture(width, height, n)).collect();

    // Frame 4 comes from host memory; frame 5 is a key frame asked for.
    let input = |n: usize, wait: u64| Input {
        picture: if n == 4 {
            Picture::Bgra {
                pixels: &pictures[n],
                pitch: 4 * width,
            }
        } else {
            Picture::Texture {
                input: ids[n % 3],
                wait,
            }
        },
        timestamp: n as u64,
        force_key: n == 5,
    };
    let mut coded = Vec::new();
    let mut held: Option<(Ticket, Handle)> = None;
    let mut take = |(ticket, done): (Ticket, Handle)| {
        // SAFETY: the event is live.
        let set = unsafe { WaitForSingleObject(done.as_raw(), 10_000) };
        assert_eq!(
            set, WAIT_OBJECT_0,
            "{name}: frame {ticket:?} never completed"
        );
        let output = session
            .lock(ticket, Duration::ZERO)
            .unwrap_or_else(|e| panic!("{name}: frame {ticket:?} set its event, then {e:?}"));
        coded.push(output.bytes().to_vec());
    };
    for n in 0..8 {
        // The frame is submitted before D3D11 draws its picture: it must wait for the fence.
        let ticket = session.encode(&input(n, n as u64 + 1)).unwrap();
        assert_eq!(ticket, Ticket(n as u64), "{name}");
        // The texture's last frame, three back, is done: two frames are in flight at most.
        context
            .update_texture(&textures[n % 3], &pictures[n], 4 * width as u32)
            .unwrap();
        context.signal(&fence, n as u64 + 1).unwrap();
        context.flush().unwrap();
        let done = event();
        // SAFETY: the event stays open until it is waited for.
        unsafe { session.completion_event(ticket, done.as_raw()) }.unwrap();
        if let Some(previous) = held.replace((ticket, done)) {
            take(previous);
        }
    }
    take(held.take().unwrap());

    // The same pictures from host memory, in another session on the same GPU.
    let reference = Session::new(open(), params).unwrap();
    for (n, coded) in coded.iter().enumerate() {
        let input = Input {
            picture: Picture::Bgra {
                pixels: &pictures[n],
                pitch: 4 * width,
            },
            timestamp: n as u64,
            force_key: n == 5,
        };
        let ticket = reference.encode(&input).unwrap();
        let output = reference.lock(ticket, Duration::MAX).unwrap();
        assert!(
            output.bytes() == coded.as_slice(),
            "{name}: frame {n} differs"
        );
    }

    // What the session refuses, taking no ticket.
    let refuse = |texture: &Com<ID3D11Texture2D>| {
        // SAFETY: the texture is on the session's adapter.
        unsafe { session.register_input(texture.as_ptr().cast()) }.err()
    };
    let nv12 = device
        .create_texture(&texture_desc(width + 1, height + 1, true, true), None)
        .unwrap();
    assert_eq!(refuse(&nv12), Some(Error::Unsupported), "{name}");
    let small = device
        .create_texture(&texture_desc(width - 1, height, false, true), None)
        .unwrap();
    assert_eq!(refuse(&small), Some(Error::InvalidInput), "{name}");
    let private = device
        .create_texture(&texture_desc(width, height, false, false), None)
        .unwrap();
    assert_eq!(refuse(&private), Some(Error::InvalidInput), "{name}");
    let unknown = Input {
        picture: Picture::Texture {
            input: InputId(99),
            wait: 0,
        },
        ..input(0, 0)
    };
    assert_eq!(session.encode(&unknown), Err(Error::UnknownInput), "{name}");
    session.unregister_input(ids[0]).unwrap();
    assert_eq!(
        session.encode(&input(0, 0)),
        Err(Error::UnknownInput),
        "{name}"
    );
    assert_eq!(
        session.unregister_input(ids[0]),
        Err(Error::UnknownInput),
        "{name}"
    );
    // A freed input is the next one registered.
    // SAFETY: the texture is on the session's adapter.
    let again = unsafe { session.register_input(textures[0].as_ptr().cast()) }.unwrap();
    assert_eq!(again, ids[0], "{name}");
    assert_eq!(session.encode(&input(1, 0)).unwrap(), Ticket(8), "{name}");

    // A session without the application's fence takes no wait, and one not made on a D3D11
    // device no texture.
    let small_params = SessionParams {
        width: 64,
        height: 64,
        ..params
    };
    let small_desc = texture_desc(64, 64, false, true);
    let small_texture = device.create_texture(&small_desc, None).unwrap();
    // SAFETY: as above, without a fence.
    let unfenced = unsafe {
        Session::with_d3d11(
            open(),
            small_params,
            device.as_ptr().cast(),
            core::ptr::null_mut(),
        )
    }
    .unwrap();
    // SAFETY: the texture is on the session's adapter.
    let id = unsafe { unfenced.register_input(small_texture.as_ptr().cast()) }.unwrap();
    let texture_input = |wait| Input {
        picture: Picture::Texture { input: id, wait },
        timestamp: 0,
        force_key: false,
    };
    assert_eq!(
        unfenced.encode(&texture_input(1)),
        Err(Error::InvalidInput),
        "{name}"
    );
    assert_eq!(unfenced.encode(&texture_input(0)), Ok(Ticket(0)), "{name}");
    let host = Session::new(open(), small_params).unwrap();
    // SAFETY: as above.
    let registered = unsafe { host.register_input(small_texture.as_ptr().cast()) };
    assert_eq!(registered, Err(Error::Unsupported), "{name}");
    assert_eq!(
        host.encode(&texture_input(0)),
        Err(Error::Unsupported),
        "{name}"
    );

    // Nor does one of 10-bit frames, which codes P010 pictures and sets their events all the same.
    let ten_params = SessionParams {
        profile: Profile::Two,
        ..small_params
    };
    // SAFETY: as above, without a fence.
    let ten = unsafe {
        Session::with_d3d11(
            open(),
            ten_params,
            device.as_ptr().cast(),
            core::ptr::null_mut(),
        )
    }
    .unwrap();
    // SAFETY: as above.
    let registered = unsafe { ten.register_input(small_texture.as_ptr().cast()) };
    assert_eq!(registered, Err(Error::Unsupported), "{name}");
    assert_eq!(
        ten.encode(&texture_input(0)),
        Err(Error::UnknownInput),
        "{name}"
    );
    let p010 = vec![128u8; 2 * 64 * 64];
    let input_10 = Input {
        picture: Picture::P010 {
            luma: &p010,
            luma_pitch: 128,
            uv: &p010,
            uv_pitch: 128,
        },
        timestamp: 0,
        force_key: false,
    };
    let ticket = ten.encode(&input_10).unwrap();
    let done = event();
    // SAFETY: the event stays open until it is waited for.
    unsafe { ten.completion_event(ticket, done.as_raw()) }.unwrap();
    // SAFETY: the event is live.
    let set = unsafe { WaitForSingleObject(done.as_raw(), 10_000) };
    assert_eq!(set, WAIT_OBJECT_0, "{name}: a 10-bit frame never completed");
    assert!(ten.lock(ticket, Duration::ZERO).is_ok(), "{name}");

    // Under a bitrate, the lock after a frame's event codes a frame far over the VBV again (D279),
    // and does not time out meanwhile: a strip that changes every frame, then noise.
    let rate = Rate::cbr(4_000_000, (30, 1));
    // SAFETY: as above, with the application's fence.
    let bitrate = unsafe {
        Session::with_d3d11(
            open(),
            SessionParams::new(width, height, rate),
            device.as_ptr().cast(),
            fence.as_ptr().cast(),
        )
    }
    .unwrap();
    // SAFETY: the texture is on the session's adapter.
    let id = unsafe { bitrate.register_input(textures[1].as_ptr().cast()) }.unwrap();
    let mut pixels = vec![200u8; 4 * width * height];
    let strip = 4 * width * 64;
    let mut hiss = 1u32;
    for n in 0..13u64 {
        if n < 12 {
            pixels[..strip].copy_from_slice(&pictures[n as usize % 8][..strip]);
        } else {
            for sample in &mut pixels {
                hiss = hiss.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *sample = (hiss >> 24) as u8;
            }
        }
        let wait = 100 + n;
        let input = Input {
            picture: Picture::Texture { input: id, wait },
            timestamp: n,
            force_key: false,
        };
        let ticket = bitrate.encode(&input).unwrap();
        context
            .update_texture(&textures[1], &pixels, 4 * width as u32)
            .unwrap();
        context.signal(&fence, wait).unwrap();
        context.flush().unwrap();
        let done = event();
        // SAFETY: the event stays open until it is waited for.
        unsafe { bitrate.completion_event(ticket, done.as_raw()) }.unwrap();
        // SAFETY: the event is live.
        let set = unsafe { WaitForSingleObject(done.as_raw(), 10_000) };
        assert_eq!(set, WAIT_OBJECT_0, "{name}: frame {n} never completed");
        let output = bitrate
            .lock(ticket, Duration::ZERO)
            .unwrap_or_else(|e| panic!("{name}: frame {n} set its event, then {e:?}"));
        let info = output.info();
        assert_eq!(
            info.coded_again,
            n == 12,
            "{name}: frame {n} at {} in {} bytes",
            info.base_q_idx,
            output.bytes().len()
        );
    }

    // A session that scales larger pictures down takes textures of their size, not the frame's,
    // and codes them as it codes the same pictures from host memory.
    let input_size = (width + 101, height + 53);
    let scaling_params = SessionParams {
        input_size: Some(input_size),
        ..params
    };
    // SAFETY: as above, with the application's fence.
    let scaling = unsafe {
        Session::with_d3d11(
            open(),
            scaling_params,
            device.as_ptr().cast(),
            fence.as_ptr().cast(),
        )
    }
    .unwrap();
    // SAFETY: the textures are on the session's adapter.
    let frame_sized = unsafe { scaling.register_input(textures[2].as_ptr().cast()) };
    assert_eq!(frame_sized.err(), Some(Error::InvalidInput), "{name}");
    let large = device
        .create_texture(&texture_desc(input_size.0, input_size.1, false, true), None)
        .unwrap();
    // SAFETY: as above.
    let id = unsafe { scaling.register_input(large.as_ptr().cast()) }.unwrap();
    let host = Session::new(open(), scaling_params).unwrap();
    for n in 0..3u64 {
        let pixels = picture(input_size.0, input_size.1, n as usize);
        let wait = 200 + n;
        let input = Input {
            picture: Picture::Texture { input: id, wait },
            timestamp: n,
            force_key: false,
        };
        let ticket = scaling.encode(&input).unwrap();
        context
            .update_texture(&large, &pixels, 4 * input_size.0 as u32)
            .unwrap();
        context.signal(&fence, wait).unwrap();
        context.flush().unwrap();
        let from_texture = scaling
            .lock(ticket, Duration::MAX)
            .unwrap()
            .bytes()
            .to_vec();
        let input = Input {
            picture: Picture::Bgra {
                pixels: &pixels,
                pitch: 4 * input_size.0,
            },
            ..input
        };
        let ticket = host.encode(&input).unwrap();
        let output = host.lock(ticket, Duration::MAX).unwrap();
        assert!(
            output.bytes() == from_texture.as_slice(),
            "{name}: scaled frame {n} differs"
        );
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_hdr_sessions_take_d3d11_textures() {
    let luid = CudaDevice::devices().unwrap()[0].luid.unwrap();
    hdr_sessions_take_d3d11_textures(|| CudaDevice::open(0).unwrap(), luid);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_hdr_sessions_take_d3d11_textures() {
    let instance = VulkanInstance::new().unwrap();
    for physical in instance.physical_devices().unwrap() {
        let luid = instance.device_info(physical).luid.unwrap();
        hdr_sessions_take_d3d11_textures(|| instance.open(physical).unwrap(), luid);
    }
}

/// Half-float and HDR10 textures in turn, of the frame size and larger, code to the bytes the same
/// pictures give from host memory.
fn hdr_sessions_take_d3d11_textures<G: Gpu>(open: impl Fn() -> G, luid: [u8; 8]) {
    let d3d11 = D3d11::load().unwrap();
    let (device, context) = d3d11_on(&d3d11, luid);
    let fence = device.create_shared_fence(0).unwrap();
    let mut value = 0;
    for ((width, height), frame) in [((333, 199), (333, 199)), ((640, 360), (426, 240))] {
        let params = SessionParams {
            profile: Profile::Two,
            color: Color::Bt2020Pq,
            input_size: Some((width, height)),
            ..SessionParams::new(frame.0, frame.1, Rate::constant_q(60))
        };
        // SAFETY: the device and the fence are on the GPU's adapter, the fence created shared.
        let session = unsafe {
            Session::with_d3d11(
                open(),
                params,
                device.as_ptr().cast(),
                fence.as_ptr().cast(),
            )
        }
        .unwrap();
        let reference = Session::new(open(), params).unwrap();
        let name = session.gpu().name().to_owned();
        let formats = [
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8),
            (DXGI_FORMAT_R10G10B10A2_UNORM, 4),
        ];
        let textures = formats.map(|(format, _)| {
            let desc = hdr_desc(width, height, format);
            device.create_texture(&desc, None).unwrap()
        });
        let register = |session: &Session<G>, texture: &Com<ID3D11Texture2D>| {
            // SAFETY: the texture is on the session's adapter.
            unsafe { session.register_input(texture.as_ptr().cast()) }
        };
        let ids = [0, 1].map(|k| register(&session, &textures[k]).unwrap());
        for n in 0..4 {
            let bytes = formats[n % 2].1;
            // Bytes that make light a screen shows as half floats, and any colour in 10 bits.
            let pixels: Vec<u8> = picture(width * bytes / 4, height, n)
                .chunks(2)
                .flat_map(|h| [h[0], if bytes == 8 { 0x34 + h[1] % 16 } else { h[1] }])
                .collect();
            let pitch = bytes * width;
            value += 1;
            let input = |picture| Input {
                picture,
                timestamp: n as u64,
                force_key: false,
            };
            let ticket = session
                .encode(&input(Picture::Texture {
                    input: ids[n % 2],
                    wait: value,
                }))
                .unwrap();
            // Drawn after the frame is submitted, which waits for the fence.
            context
                .update_texture(&textures[n % 2], &pixels, pitch as u32)
                .unwrap();
            context.signal(&fence, value).unwrap();
            context.flush().unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let pixels = &pixels[..];
            let host = if bytes == 8 {
                Picture::Rgba16f { pixels, pitch }
            } else {
                Picture::Rgb10a2 { pixels, pitch }
            };
            let ticket = reference.encode(&input(host)).unwrap();
            let expected = reference.lock(ticket, Duration::MAX).unwrap();
            assert!(
                output.bytes() == expected.bytes(),
                "{name}: {width}x{height}, frame {n} differs"
            );
        }
        if frame != (width, height) {
            continue;
        }
        // Each kind of session takes its own textures alone.
        let bgra = device
            .create_texture(&texture_desc(width, height, false, true), None)
            .unwrap();
        assert_eq!(register(&session, &bgra), Err(Error::Unsupported), "{name}");
        for (profile, taken) in [(Profile::Zero, true), (Profile::Two, false)] {
            let params = SessionParams {
                profile,
                ..SessionParams::new(width, height, Rate::constant_q(60))
            };
            // SAFETY: as above, without a fence.
            let sdr = unsafe {
                Session::with_d3d11(
                    open(),
                    params,
                    device.as_ptr().cast(),
                    core::ptr::null_mut(),
                )
            }
            .unwrap();
            assert_eq!(register(&sdr, &bgra).is_ok(), taken, "{name}");
            for texture in &textures {
                assert_eq!(
                    register(&sdr, texture),
                    Err(Error::Unsupported),
                    "{name}, {profile:?}"
                );
            }
        }
    }
}
