//! Helpers shared by the fuzz targets.

use tomoz_codec::ModelSet;

/// Rewrites the model identifiers of a Tomoz container in place to those of
/// `models` and fixes the header checksum, so that mutated inputs reach tile
/// decoding instead of stopping at "unknown model" (a fuzzer cannot forge a
/// 16-byte hash). Inputs that are not containers are left alone.
pub fn retarget(container: &mut [u8], models: &ModelSet) {
    if container.len() < 112 || container[..4] != [0x89, b'T', b'M', b'Z'] {
        return;
    }
    let variable = u32::from_le_bytes([container[40], container[41], container[42], container[43]]) as usize;
    let Some(end) = variable.checked_add(44).filter(|&e| e >= 112 && e <= container.len()) else { return };
    container[44..60].copy_from_slice(&models.two_d.id().0);
    container[60..76].copy_from_slice(&models.three_d.id().0);
    let crc = crc32c::crc32c(&container[..end - 4]);
    container[end - 4..end].copy_from_slice(&crc.to_le_bytes());
}

/// Repairs the header and instance-table CRCs of a `.tmzd` archive and
/// retargets every stack container inside it so that mutated archives reach
/// instance-table validation, metadata decompression and slice decoding.
pub fn retarget_archive(archive: &mut [u8], models: &ModelSet) {
    const FIXED: usize = 72;
    if archive.len() < FIXED || archive[..4] != [0x89, b'T', b'Z', b'D'] {
        return;
    }
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let u64_at = |b: &[u8], o: usize| {
        u64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]])
    };
    let stack_count = u32_at(archive, 12) as usize;
    let Some(stack_table_end) = stack_count.checked_mul(16).and_then(|n| FIXED.checked_add(n)) else { return };
    if stack_table_end > archive.len() {
        return;
    }
    let table_off = u64_at(archive, 16) as usize;
    let table_len = u64_at(archive, 24) as usize;
    let mut spans = Vec::with_capacity(stack_count.min(64));
    for i in 0..stack_count {
        let pos = FIXED + i * 16;
        let off = u64_at(archive, pos) as usize;
        let len = u64_at(archive, pos + 8) as usize;
        if let Some(end) = off.checked_add(len)
            && end <= archive.len()
        {
            spans.push((off, end));
        }
    }
    for (off, end) in spans {
        retarget(&mut archive[off..end], models);
    }
    if let Some(table_end) = table_off.checked_add(table_len)
        && table_end <= archive.len()
    {
        let table_crc = crc32c::crc32c(&archive[table_off..table_end]);
        archive[64..68].copy_from_slice(&table_crc.to_le_bytes());
    }
    let mut header_crc = crc32c::crc32c(&archive[..68]);
    header_crc = crc32c::crc32c_append(header_crc, &archive[FIXED..stack_table_end]);
    archive[68..72].copy_from_slice(&header_crc.to_le_bytes());
}
