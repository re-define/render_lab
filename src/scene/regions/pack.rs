//! RLRP v3 placement pages with optional content dependency tables and transactional
//! package dependency leasing shared by cook, open, cancel, late-reply, and unload paths.
use super::*;
use crate::assets::registry::{
    AssetDigest, AssetKind, TypedAssetHandle, TypedAssetPayload, WorldAssets,
};
use sha2::{Digest, Sha256};

const HEADER: usize = 64;
const DEP_RECORD_BYTES: usize = 40; // kind: u8, pad: [u8; 7], digest: [u8; 32]
const KIND_PLACEMENTS: u16 = 1;
const KIND_PLACEMENTS_WITH_DEPS: u16 = 2;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PackDependency {
    pub kind: AssetKind,
    pub digest: AssetDigest,
}

#[derive(Clone)]
pub struct DecodedPack {
    pub rows: Vec<Placement>,
    pub dependencies: Vec<PackDependency>,
}

fn layout(n: usize) -> (usize, usize, usize) {
    let prototypes = (n * 8).next_multiple_of(16);
    let matrices = (prototypes + n * 4).next_multiple_of(16);
    (prototypes, matrices, matrices + n * 64)
}

fn layout_with_deps(n: usize, dep_count: usize) -> (usize, usize, usize, usize) {
    let (prototypes, matrices, base_len) = layout(n);
    let deps_offset = base_len.next_multiple_of(16);
    let total = deps_offset + 16 + dep_count * DEP_RECORD_BYTES;
    (prototypes, matrices, deps_offset, total)
}

pub(super) fn valid_len(n: usize, bytes: usize) -> bool {
    (1..=PAGE_ROWS).contains(&n)
        && bytes.is_multiple_of(16)
        && (HEADER
            ..=(HEADER + lz4_flex::block::get_maximum_output_size(layout_with_deps(n, 256).3))
                .next_multiple_of(16))
            .contains(&bytes)
}

pub(super) fn encode(rows: &[Placement]) -> Vec<u8> {
    encode_internal(rows, &[], KIND_PLACEMENTS)
}

pub fn encode_with_deps(rows: &[Placement], deps: &[PackDependency]) -> Vec<u8> {
    let mut unique: Vec<PackDependency> = deps.to_vec();
    unique.sort_unstable();
    unique.dedup();
    encode_internal(rows, &unique, KIND_PLACEMENTS_WITH_DEPS)
}

fn encode_internal(rows: &[Placement], deps: &[PackDependency], kind: u16) -> Vec<u8> {
    let n = rows.len();
    let (prototypes, matrices, deps_offset, len) = if kind == KIND_PLACEMENTS_WITH_DEPS {
        layout_with_deps(n, deps.len())
    } else {
        let (p, m, l) = layout(n);
        (p, m, l, l)
    };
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
    if kind == KIND_PLACEMENTS_WITH_DEPS {
        cols[deps_offset..deps_offset + 4].copy_from_slice(&(deps.len() as u32).to_le_bytes());
        let mut at = deps_offset + 16;
        for dep in deps {
            cols[at] = dep.kind as u8;
            cols[at + 8..at + 40].copy_from_slice(&dep.digest);
            at += DEP_RECORD_BYTES;
        }
    }
    let compressed = lz4_flex::block::compress(&cols);
    let mut out = Vec::with_capacity((HEADER + compressed.len()).next_multiple_of(16));
    out.extend_from_slice(b"RLRP");
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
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

#[cfg(test)]
pub(super) fn decode(data: &[u8], tile: [i64; 2], n: usize) -> Result<Vec<Placement>> {
    Ok(decode_with_deps(data, tile, n)?.rows)
}

pub fn decode_with_deps(data: &[u8], tile: [i64; 2], n: usize) -> Result<DecodedPack> {
    ensure!(
        valid_len(n, data.len()) && &data[..6] == b"RLRP\x03\x00",
        "invalid RLRP placement header"
    );
    let kind = u16::from_le_bytes(data[6..8].try_into()?);
    ensure!(
        kind == KIND_PLACEMENTS || kind == KIND_PLACEMENTS_WITH_DEPS,
        "unsupported RLRP payload kind {kind}"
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
    let (prototypes, matrices, base_len) = layout(n);
    let cols = if kind == KIND_PLACEMENTS {
        let mut buf = vec![0; base_len];
        ensure!(
            lz4_flex::block::decompress_into(&data[HEADER..end], &mut buf)? == base_len,
            "invalid RLRP column payload"
        );
        buf
    } else {
        let max_len = layout_with_deps(n, 256).3;
        lz4_flex::block::decompress(&data[HEADER..end], max_len)
            .context("invalid RLRP dependency payload")?
    };
    ensure!(
        Sha256::digest(&cols)[..] == data[32..64],
        "corrupt RLRP column digest"
    );
    let dependencies = if kind == KIND_PLACEMENTS_WITH_DEPS {
        let deps_offset = base_len.next_multiple_of(16);
        ensure!(
            cols.len() >= deps_offset + 16,
            "truncated RLRP dependency table"
        );
        let dep_count = u32::from_le_bytes(cols[deps_offset..deps_offset + 4].try_into()?) as usize;
        ensure!(
            dep_count <= 256 && cols.len() == deps_offset + 16 + dep_count * DEP_RECORD_BYTES,
            "invalid RLRP dependency table length"
        );
        let mut deps = Vec::with_capacity(dep_count);
        let mut at = deps_offset + 16;
        for _ in 0..dep_count {
            let kind = AssetKind::from_u8(cols[at]).context("invalid RLRP dependency kind")?;
            let digest: AssetDigest = cols[at + 8..at + 40].try_into()?;
            deps.push(PackDependency { kind, digest });
            at += DEP_RECORD_BYTES;
        }
        deps
    } else {
        Vec::new()
    };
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
    Ok(DecodedPack { rows, dependencies })
}

/// Generation-tagged load ticket so cancelled or superseded package replies drop with zero leaks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LoadTicket {
    pub pack_id: usize,
    pub generation: u64,
}

/// Shared transactional package dependency lifecycle for open, cancel, late-reply, and unload.
#[derive(Default)]
pub struct PackageDependencyManager {
    next_gen: u64,
    in_flight: BTreeMap<usize, u64>,
    active: BTreeMap<usize, Vec<TypedAssetHandle>>,
}

impl PackageDependencyManager {
    pub fn begin_load(&mut self, pack_id: usize) -> LoadTicket {
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let generation = self.next_gen;
        self.in_flight.insert(pack_id, generation);
        LoadTicket {
            pack_id,
            generation,
        }
    }

    /// Cancel an in-flight load. Any late reply carrying the old ticket is discarded cleanly.
    pub fn cancel_load(&mut self, pack_id: usize) -> bool {
        self.in_flight.remove(&pack_id).is_some()
    }

    /// Atomically acquire all content dependencies for a loaded package.
    /// Returns `Ok(false)` if the ticket was cancelled/superseded (late reply).
    /// On any missing or kind-mismatched dependency, rolls back all acquired leases.
    pub fn commit_load(
        &mut self,
        ticket: LoadTicket,
        deps: &[PackDependency],
        payloads: &BTreeMap<AssetDigest, TypedAssetPayload>,
        assets: &mut WorldAssets,
    ) -> Result<bool> {
        if self.in_flight.get(&ticket.pack_id) != Some(&ticket.generation) {
            return Ok(false);
        }
        self.in_flight.remove(&ticket.pack_id);
        let mut acquired = Vec::with_capacity(deps.len());
        for dep in deps {
            let Some(payload) = payloads.get(&dep.digest) else {
                for h in acquired {
                    assets.release_typed(h);
                }
                anyhow::bail!("missing package content dependency");
            };
            if payload.kind() != dep.kind {
                for h in acquired {
                    assets.release_typed(h);
                }
                anyhow::bail!("package dependency kind mismatch");
            }
            let (handle, _) = assets.acquire_typed(&dep.digest, payload);
            acquired.push(handle);
        }
        if let Some(old) = self.active.insert(ticket.pack_id, acquired) {
            for h in old {
                assets.release_typed(h);
            }
        }
        Ok(true)
    }

    /// Release every dependency lease held by `pack_id`, returning how many assets reached 0 leases.
    pub fn unload(&mut self, pack_id: usize, assets: &mut WorldAssets) -> usize {
        self.in_flight.remove(&pack_id);
        let Some(handles) = self.active.remove(&pack_id) else {
            return 0;
        };
        let mut reclaimed = 0;
        for h in handles {
            if assets.release_typed(h) {
                reclaimed += 1;
            }
        }
        reclaimed
    }

    pub fn is_active(&self, pack_id: usize) -> bool {
        self.active.contains_key(&pack_id)
    }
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

    #[test]
    fn dependency_table_covers_corruption_cancel_late_reply_and_shared_reclaim() -> Result<()> {
        let rows = vec![Placement::in_cell(1, 0, [2, -1], Mat4::IDENTITY)];
        let dep_mesh = PackDependency {
            kind: AssetKind::Mesh,
            digest: [0x11; 32],
        };
        let dep_mat = PackDependency {
            kind: AssetKind::Material,
            digest: [0x22; 32],
        };
        let mut encoded = encode_with_deps(&rows, &[dep_mat, dep_mesh, dep_mesh]);
        let decoded = decode_with_deps(&encoded, [2, -1], 1)?;
        assert_eq!(decoded.dependencies, vec![dep_mesh, dep_mat]);

        // Tampering any payload byte fails integrity check before publishing anything.
        encoded[HEADER] ^= 0x80;
        assert!(decode_with_deps(&encoded, [2, -1], 1).is_err());

        let mut assets = WorldAssets::default();
        let mut mgr = PackageDependencyManager::default();
        let mut payloads = BTreeMap::new();
        payloads.insert(
            dep_mesh.digest,
            TypedAssetPayload::Mesh(Arc::new(crate::assets::primitives::cube())),
        );
        payloads.insert(
            dep_mat.digest,
            TypedAssetPayload::Material(Arc::new(crate::scene::MaterialDefinition::default())),
        );

        // 1. Cancelled load + late reply drops with zero leaked leases.
        let cancelled_ticket = mgr.begin_load(10);
        assert!(mgr.cancel_load(10));
        assert!(!mgr.commit_load(
            cancelled_ticket,
            &decoded.dependencies,
            &payloads,
            &mut assets
        )?);
        assert_eq!(assets.total_live(), 0);
        assert!(!mgr.is_active(10));

        // 2. Missing second dependency rolls back the first acquired lease (no half-published pack).
        let partial_payloads: BTreeMap<_, _> =
            [(dep_mesh.digest, payloads[&dep_mesh.digest].clone())]
                .into_iter()
                .collect();
        let bad_ticket = mgr.begin_load(11);
        assert!(
            mgr.commit_load(
                bad_ticket,
                &decoded.dependencies,
                &partial_payloads,
                &mut assets
            )
            .is_err()
        );
        assert_eq!(assets.total_live(), 0);
        assert!(!mgr.is_active(11));

        // 3. Two packages share the same content dependencies; unloading one keeps them live,
        // unloading the second reclaims all assets back to 0.
        let t_a = mgr.begin_load(1);
        let t_b = mgr.begin_load(2);
        assert!(mgr.commit_load(t_a, &decoded.dependencies, &payloads, &mut assets)?);
        assert!(mgr.commit_load(t_b, &decoded.dependencies, &payloads, &mut assets)?);
        assert_eq!(assets.total_live(), 2);
        assert_eq!(mgr.unload(1, &mut assets), 0);
        assert_eq!(assets.total_live(), 2);
        assert_eq!(mgr.unload(2, &mut assets), 2);
        assert_eq!(assets.total_live(), 0);
        Ok(())
    }
}
