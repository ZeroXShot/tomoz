//! Coding from and to files gives the bytes and samples of coding in memory.

#![allow(clippy::unwrap_used)] // Helpers of tests panic on unexpected errors.

use std::io::{self, Cursor};
use std::sync::Mutex;

use tomoz_codec::{
    DecodeOptions, EncodeOptions, Error, FormatVersion, ModelSet, Profile, ReadVolume, Shared, Volume, VolumeInfo,
    WriteVolume, decode, decode_into, encode_from, encode_with_metadata, load,
};

/// A volume in a file of 16-bit words, which fails after some operations.
struct Words {
    info: VolumeInfo,
    words: Mutex<Vec<u16>>,
    budget: Mutex<usize>,
}

impl Words {
    fn new(info: VolumeInfo, words: Vec<u16>) -> Self {
        Self { info, words: Mutex::new(words), budget: Mutex::new(usize::MAX) }
    }

    fn of(v: &Volume) -> Self {
        let info = VolumeInfo {
            depth: v.depth(),
            height: v.height(),
            width: v.width(),
            channels: v.channels() as u8,
            bits: v.bits(),
            signed: v.signed(),
        };
        Self::new(info, v.to_i32_vec().into_iter().map(|s| s as u16).collect())
    }

    fn failing_after(mut self, operations: usize) -> Self {
        self.budget = Mutex::new(operations);
        self
    }

    fn spend(&self) -> io::Result<()> {
        let mut left = self.budget.lock().unwrap();
        *left = left.checked_sub(1).ok_or_else(|| io::Error::other("disk on fire"))?;
        Ok(())
    }
}

impl ReadVolume for Words {
    fn info(&self) -> VolumeInfo {
        self.info
    }

    fn read_samples(&self, first: usize, out: &mut [u16]) -> io::Result<()> {
        self.spend()?;
        out.copy_from_slice(&self.words.lock().unwrap()[first..first + out.len()]);
        Ok(())
    }
}

impl WriteVolume for Words {
    fn write_samples(&self, first: usize, samples: &[u16]) -> io::Result<()> {
        self.spend()?;
        self.words.lock().unwrap()[first..first + samples.len()].copy_from_slice(samples);
        Ok(())
    }
}

fn volume((d, h, w): (usize, usize, usize), bits: u8, signed: bool, step: i32) -> Volume {
    let (lo, hi) = tomoz_codec::value_range(bits, signed);
    let mut state = 0x9E37_79B9u32;
    let samples = (0..d * h * w)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (y, x) = (i / w % h, i % w);
            let smooth = ((x * x + y * 7 + i / (w * h) * 5) % 900) as i32;
            let v = if x < w / 5 { 0 } else { smooth + (state >> 27) as i32 };
            (lo / 2 + v / step * step).clamp(lo, hi)
        })
        .collect();
    Volume::new(d, h, w, bits, signed, samples).unwrap()
}

fn encode_file(v: &dyn ReadVolume, metadata: &[u8], options: &EncodeOptions) -> Result<Vec<u8>, Error> {
    // The container may start anywhere in the file.
    let mut out = Cursor::new(vec![7u8; 5]);
    out.set_position(5);
    let header = encode_from(v, metadata, options, &mut out)?;
    let bytes = out.into_inner();
    assert_eq!(bytes[..5], [7; 5]);
    assert_eq!(header, tomoz_codec::inspect(&bytes[5..]).unwrap());
    Ok(bytes[5..].to_vec())
}

fn blank(info: VolumeInfo) -> Words {
    Words::new(info, vec![0; info.samples().unwrap()])
}

#[test]
fn files_code_like_memory() {
    let registry = ModelSet::builtin_registry();
    let cases = [
        (volume((9, 40, 37), 12, true, 1), 4, 512),
        (volume((7, 50, 24), 16, false, 1), 3, 16),
        (volume((3, 33, 70), 8, false, 1), 32, 10),
        // Even values only: histogram packing.
        (volume((5, 30, 31), 13, true, 2), 2, 512),
        (volume((1, 90, 41), 14, false, 1), 1, 40),
    ];
    for (i, (v, slab, stripe)) in cases.iter().enumerate() {
        for profile in [Profile::Turbo, Profile::Fast, Profile::Balanced] {
            for threads in [Some(1), Some(3)] {
                let options =
                    EncodeOptions { slab: *slab, stripe: *stripe, threads, ..EncodeOptions::with_profile(profile) };
                let expected = encode_with_metadata(v, b"note", &options).unwrap();
                let bytes = encode_file(&Words::of(v), b"note", &options).unwrap();
                assert!(bytes == expected, "case {i}, {profile}, {threads:?} threads");

                let options = DecodeOptions { threads, ..DecodeOptions::with_registry(&registry) };
                let (header, back) = decode_into(&bytes[..], &options, |h| Ok(blank(h.into()))).unwrap();
                assert_eq!(header.metadata, b"note");
                assert_eq!(&load(&back).unwrap(), v);
                let file = Shared::new(Cursor::new(bytes));
                let (_, back) = decode_into(&file, &options, |h| Ok(blank(h.into()))).unwrap();
                assert_eq!(&load(&back).unwrap(), v);
            }
        }
    }
}

#[test]
fn rgb_and_v1_are_coded_in_memory() {
    let registry = ModelSet::builtin_registry();
    let decoding = DecodeOptions::with_registry(&registry);
    let v = volume((3, 24, 20), 12, false, 1);
    let options = EncodeOptions { version: FormatVersion::V1, ..EncodeOptions::with_profile(Profile::Fast) };
    let bytes = encode_file(&Words::of(&v), &[], &options).unwrap();
    assert_eq!(bytes, encode_with_metadata(&v, &[], &options).unwrap());
    let (_, back) = decode_into(&bytes[..], &decoding, |h| Ok(blank(h.into()))).unwrap();
    assert_eq!(load(&back).unwrap(), v);

    let samples = (0..2 * 17 * 21 * 3).map(|i| (i * 7 % 251) as u16).collect();
    let v = Volume::from_u16_rgb(2, 17, 21, 8, samples).unwrap();
    let options = EncodeOptions::with_profile(Profile::Turbo);
    let bytes = encode_file(&Words::of(&v), &[], &options).unwrap();
    assert_eq!(bytes, encode_with_metadata(&v, &[], &options).unwrap());
    let (_, back) = decode_into(&bytes[..], &decoding, |h| Ok(blank(h.into()))).unwrap();
    assert_eq!(load(&back).unwrap(), v);
}

#[test]
fn values_outside_the_format_are_rejected() {
    let v = volume((2, 20, 20), 12, false, 1);
    let mut words = Words::of(&v);
    words.words.get_mut().unwrap()[17] = 5000;
    let options = EncodeOptions::with_profile(Profile::Turbo);
    assert!(matches!(encode_file(&words, &[], &options), Err(Error::InvalidVolume(_))));
}

/// Whatever operation fails, every worker stops and the error is reported.
#[test]
fn errors_stop_every_worker() {
    let registry = ModelSet::builtin_registry();
    let v = volume((12, 24, 24), 12, true, 1);
    for threads in [Some(1), Some(3)] {
        let options = EncodeOptions { slab: 2, threads, ..EncodeOptions::with_profile(Profile::Turbo) };
        let bytes = encode_with_metadata(&v, &[], &options).unwrap();
        let decoding = DecodeOptions { threads, ..DecodeOptions::with_registry(&registry) };
        for operations in 0..14 {
            let e = encode_file(&Words::of(&v).failing_after(operations), &[], &options).unwrap_err();
            assert!(matches!(e, Error::Io(_)), "{e}");
        }
        for operations in 0..12 {
            let e = decode_into(&bytes[..], &decoding, |h| Ok(blank(h.into()).failing_after(operations)))
                .map(|_| ())
                .unwrap_err();
            assert!(matches!(e, Error::Io(_)), "{e}");
        }
        // Damage in any tile, or in the digest, is found like in memory.
        let header_len = tomoz_codec::inspect(&bytes).unwrap().header_len;
        for at in [10, 90, header_len + 3, bytes.len() - 3] {
            let mut damaged = bytes.clone();
            damaged[at] ^= 0x40;
            assert!(decode(&damaged, &decoding).is_err());
            assert!(decode_into(&damaged[..], &decoding, |h| Ok(blank(h.into()))).is_err());
        }
        for len in [0, 3, 43, 60, header_len, bytes.len() - 1] {
            assert!(decode_into(&bytes[..len], &decoding, |h| Ok(blank(h.into()))).is_err());
        }
    }
}

/// A file rewritten while it is being compressed never yields a container.
#[test]
fn changing_samples_are_noticed() {
    struct Changing {
        volume: Words,
        reads: std::sync::atomic::AtomicUsize,
        after: usize,
        value: u16,
    }
    impl ReadVolume for Changing {
        fn info(&self) -> VolumeInfo {
            self.volume.info
        }
        fn read_samples(&self, first: usize, out: &mut [u16]) -> io::Result<()> {
            if self.reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == self.after {
                self.volume.words.lock().unwrap()[700] ^= self.value;
            }
            self.volume.read_samples(first, out)
        }
    }
    let v = volume((4, 24, 24), 12, false, 1);
    let options = EncodeOptions { slab: 2, threads: Some(1), ..EncodeOptions::with_profile(Profile::Turbo) };
    // One read analyses the values, four (one per slice) code them, and the
    // rest compute the digest.
    for (after, value) in [(1, 1), (2, 1), (4, 0x4000), (6, 1)] {
        let source = Changing { volume: Words::of(&v), reads: Default::default(), after, value };
        let result = encode_file(&source, &[], &options);
        // Sample 700 is in slice 1: a change after that slice was coded is
        // seen by the digest, one before it is a consistent input unless the
        // value is new.
        let consistent = result.as_ref().is_ok_and(|b| {
            let registry = ModelSet::builtin_registry();
            decode(b, &DecodeOptions::with_registry(&registry)).is_ok()
        });
        assert!(consistent || matches!(result, Err(Error::InvalidVolume(_))), "after {after}");
        if after >= 4 {
            assert!(result.is_err());
        }
    }
}
