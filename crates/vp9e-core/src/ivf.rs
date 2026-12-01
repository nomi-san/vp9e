//! The IVF container: a 32-byte file header, then each frame behind a 12-byte header, all
//! little-endian. The test tools write it, and decoders such as FFmpeg and libvpx read it directly.

/// The file header of a VP9 stream of `frames` frames, `width` x `height`, with timestamps in
/// units of `scale / rate` seconds (for 60 fps, rate 60 and scale 1).
pub fn file_header(width: u16, height: u16, rate: u32, scale: u32, frames: u32) -> [u8; 32] {
    let fields: [&[u8]; 9] = [
        b"DKIF",
        &0u16.to_le_bytes(),  // version
        &32u16.to_le_bytes(), // header size
        b"VP90",
        &width.to_le_bytes(),
        &height.to_le_bytes(),
        &rate.to_le_bytes(),
        &scale.to_le_bytes(),
        &frames.to_le_bytes(),
    ];
    let mut out = [0u8; 32]; // the last four bytes are unused
    for (dst, src) in out.iter_mut().zip(fields.iter().flat_map(|f| f.iter())) {
        *dst = *src;
    }
    out
}

/// The header before each frame: its size in bytes and its timestamp.
pub fn frame_header(size: u32, pts: u64) -> [u8; 12] {
    let mut out = [0u8; 12];
    for (dst, src) in out
        .iter_mut()
        .zip(size.to_le_bytes().iter().chain(&pts.to_le_bytes()))
    {
        *dst = *src;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_have_the_documented_layout() {
        let h = file_header(1920, 1080, 60, 1, 3);
        assert_eq!(&h[0..4], b"DKIF");
        assert_eq!(&h[4..8], &[0, 0, 32, 0]);
        assert_eq!(&h[8..12], b"VP90");
        assert_eq!(&h[12..16], &[0x80, 0x07, 0x38, 0x04]);
        assert_eq!(&h[16..24], &[60, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&h[24..32], &[3, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            frame_header(0x0102_0304, 5),
            [4, 3, 2, 1, 5, 0, 0, 0, 0, 0, 0, 0]
        );
    }
}
