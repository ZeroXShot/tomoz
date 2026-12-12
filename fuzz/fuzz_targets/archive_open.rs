//! Opening and restoring arbitrary archives fails cleanly.

#![no_main]

use libfuzzer_sys::fuzz_target;
use tomoz_archive::Archive;
use tomoz_codec::ModelSet;

fuzz_target!(|input: &[u8]| {
    let Some((&flags, rest)) = input.split_first() else { return };
    let models = ModelSet::builtin();
    let mut owned = rest.to_vec();
    if flags & 1 == 1 {
        // Repair archive CRCs and point every stack at the built-in models so
        // mutated headers and instance tables reach decoding.
        tomoz_fuzz::retarget_archive(&mut owned, &models);
    }
    let data = owned.as_slice();
    let Ok(archive) = Archive::open(data) else { return };
    let archive = archive.with_max_samples(1 << 20);
    let _ = archive.metadata();
    for i in 0..archive.instances().len().min(8) {
        let _ = archive.restore(i, &models);
    }
    let _ = archive.restore_all(&models);
});
