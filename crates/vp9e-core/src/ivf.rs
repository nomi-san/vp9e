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

/// What an IVF file's header says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileHeader {
    /// `VP90` for VP9.
    pub fourcc: [u8; 4],
    pub width: u16,
    pub height: u16,
    pub rate: u32,
    pub scale: u32,
    /// As the writer counted them; [`Frames`] reads what is there.
    pub frames: u32,
}

/// Why bytes could not be read as IVF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadError {
    /// The bytes do not start with an IVF file header.
    NotIvf,
    /// A frame's header or data runs past the end of the bytes.
    Truncated,
}

/// One frame of an IVF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame<'a> {
    pub pts: u64,
    pub data: &'a [u8],
}

/// The frames of an IVF file, in order. A frame cut short ends them with
/// [`ReadError::Truncated`].
#[derive(Debug, Clone)]
pub struct Frames<'a> {
    rest: &'a [u8],
}

impl<'a> Iterator for Frames<'a> {
    type Item = Result<Frame<'a>, ReadError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let frame = self
            .rest
            .split_first_chunk::<12>()
            .and_then(|(head, rest)| {
                let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                let pts = u64::from_le_bytes([
                    head[4], head[5], head[6], head[7], head[8], head[9], head[10], head[11],
                ]);
                let (data, rest) = rest.split_at_checked(usize::try_from(size).ok()?)?;
                Some((Frame { pts, data }, rest))
            });
        match frame {
            Some((frame, rest)) => {
                self.rest = rest;
                Some(Ok(frame))
            }
            None => {
                self.rest = &[];
                Some(Err(ReadError::Truncated))
            }
        }
    }
}

/// Reads an IVF file's header, and returns it with the frames that follow it.
pub fn read(bytes: &[u8]) -> Result<(FileHeader, Frames<'_>), ReadError> {
    let (head, _) = bytes.split_first_chunk::<32>().ok_or(ReadError::NotIvf)?;
    let version = u16::from_le_bytes([head[4], head[5]]);
    if [head[0], head[1], head[2], head[3]] != *b"DKIF" || version != 0 {
        return Err(ReadError::NotIvf);
    }
    // The header gives its own size, which later versions of the format may grow.
    let size = usize::from(u16::from_le_bytes([head[6], head[7]]));
    let rest = bytes
        .get(size..)
        .filter(|_| size >= 32)
        .ok_or(ReadError::NotIvf)?;
    let header = FileHeader {
        fourcc: [head[8], head[9], head[10], head[11]],
        width: u16::from_le_bytes([head[12], head[13]]),
        height: u16::from_le_bytes([head[14], head[15]]),
        rate: u32::from_le_bytes([head[16], head[17], head[18], head[19]]),
        scale: u32::from_le_bytes([head[20], head[21], head[22], head[23]]),
        frames: u32::from_le_bytes([head[24], head[25], head[26], head[27]]),
    };
    Ok((header, Frames { rest }))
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

    #[test]
    fn what_is_written_reads_back() {
        let frames: [&[u8]; 3] = [b"key", b"", b"inter frame"];
        let mut file = file_header(352, 288, 30, 1, 3).to_vec();
        for (pts, data) in (7u64..).zip(frames) {
            file.extend(frame_header(data.len() as u32, pts));
            file.extend(data);
        }
        let (header, read_frames) = read(&file).unwrap();
        assert_eq!(
            header,
            FileHeader {
                fourcc: *b"VP90",
                width: 352,
                height: 288,
                rate: 30,
                scale: 1,
                frames: 3,
            }
        );
        let read_frames: std::vec::Vec<_> = read_frames.map(Result::unwrap).collect();
        assert_eq!(read_frames.len(), 3);
        for ((pts, data), frame) in (7u64..).zip(frames).zip(read_frames) {
            assert_eq!(frame, Frame { pts, data });
        }

        // A frame cut short ends the frames with an error.
        let (_, mut cut) = read(&file[..file.len() - 1]).unwrap();
        assert!(cut.next().unwrap().is_ok());
        assert!(cut.next().unwrap().is_ok());
        assert_eq!(cut.next(), Some(Err(ReadError::Truncated)));
        assert_eq!(cut.next(), None);
        assert_eq!(read(&file[..31]).unwrap_err(), ReadError::NotIvf);
        assert_eq!(read(b"RIFF....").unwrap_err(), ReadError::NotIvf);
    }
}
