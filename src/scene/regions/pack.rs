//! RLRP v3 placement pages. All integer fields are little endian, the header and
//! columns are 16-byte aligned, and the bounded LZ4 block is independently verifiable.
use super::*;
use sha2::{Digest, Sha256};

const HEADER: usize = 64;
fn layout(n: usize) -> (usize, usize, usize) {
    let prototypes = (n * 8).next_multiple_of(16);
    let matrices = (prototypes + n * 4).next_multiple_of(16);
    (prototypes, matrices, matrices + n * 64)
}
pub(super) fn valid_len(n: usize, bytes: usize) -> bool {
    (1..=PAGE_ROWS).contains(&n)
        && bytes.is_multiple_of(16)
        && (HEADER
            ..=(HEADER + lz4_flex::block::get_maximum_output_size(layout(n).2))
                .next_multiple_of(16))
            .contains(&bytes)
}
pub(super) fn encode(rows: &[Placement]) -> Vec<u8> {
    let n = rows.len();
    let (prototypes, matrices, len) = layout(n);
    let mut cols = vec![0u8; len];
    for (i, r) in rows.iter().enumerate() {
        cols[i * 8..i * 8 + 8].copy_from_slice(&r.key.to_le_bytes());
        cols[prototypes + i * 4..prototypes + i * 4 + 4]
            .copy_from_slice(&r.prototype.to_le_bytes());
        for (dst, v) in cols[matrices + i * 64..matrices + (i + 1) * 64]
            .chunks_exact_mut(4)
            .zip(r.matrix)
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    let compressed = lz4_flex::block::compress(&cols);
    let mut out = Vec::with_capacity((HEADER + compressed.len()).next_multiple_of(16));
    out.extend_from_slice(b"RLRP");
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // placement columns
    for axis in rows[0].cell {
        out.extend_from_slice(&axis.to_le_bytes());
    }
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&cols));
    out.extend_from_slice(&compressed);
    out.resize(out.len().next_multiple_of(16), 0);
    out
}
pub(super) fn decode(data: &[u8], tile: [i64; 2], n: usize) -> Result<Vec<Placement>> {
    ensure!(
        valid_len(n, data.len()) && &data[..8] == b"RLRP\x03\x00\x01\x00",
        "invalid RLRP placement header"
    );
    ensure!(
        i64::from_le_bytes(data[8..16].try_into()?) == tile[0]
            && i64::from_le_bytes(data[16..24].try_into()?) == tile[1]
            && u32::from_le_bytes(data[24..28].try_into()?) as usize == n,
        "RLRP sector or row count mismatch"
    );
    let stored = u32::from_le_bytes(data[28..32].try_into()?) as usize;
    let end = HEADER.checked_add(stored).context("RLRP length overflow")?;
    ensure!(
        end <= data.len() && data.len() - end < 16 && data[end..].iter().all(|&b| b == 0),
        "invalid RLRP padding"
    );
    let (prototypes, matrices, len) = layout(n);
    let mut cols = vec![0; len];
    ensure!(
        lz4_flex::block::decompress_into(&data[HEADER..end], &mut cols)? == len
            && Sha256::digest(&cols)[..] == data[32..64],
        "invalid RLRP column payload"
    );
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut matrix = [0.; 16];
        for (v, src) in matrix
            .iter_mut()
            .zip(cols[matrices + i * 64..].chunks_exact(4))
        {
            *v = f32::from_le_bytes(src.try_into()?);
        }
        rows.push(Placement {
            key: u64::from_le_bytes(cols[i * 8..i * 8 + 8].try_into()?),
            cell: tile,
            matrix,
            prototype: u32::from_le_bytes(
                cols[prototypes + i * 4..prototypes + i * 4 + 4].try_into()?,
            ),
            reserved: 0,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_round_trips_and_rejects_corruption_and_foreign_coordinates() -> Result<()> {
        let rows = (0..17)
            .map(|i| {
                Placement::in_cell(
                    900 + i,
                    i as u32,
                    [-4, 9],
                    Mat4::from_translation(Vec3::X * i as f32),
                )
            })
            .collect::<Vec<_>>();
        let mut bytes = encode(&rows);
        let decoded = decode(&bytes, [-4, 9], rows.len())?;
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&decoded),
            bytemuck::cast_slice::<_, u8>(&rows)
        );
        assert!(decode(&bytes, [-3, 9], rows.len()).is_err());
        bytes[32] ^= 1;
        assert!(decode(&bytes, [-4, 9], rows.len()).is_err());
        Ok(())
    }
}
