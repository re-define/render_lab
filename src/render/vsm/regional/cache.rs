//! Retain projected proxy silhouettes and their clipped page memberships for each view.
use super::*;
use crate::scene::regions::{Proxy, ProxySet};
use std::{collections::HashMap, sync::Weak};

pub(super) struct Projected {
    pub(super) caster: Caster,
    pub(super) rect: (Vec2, Vec2),
    pub(super) signature: u32,
}
impl Projected {
    pub(super) fn bin(&self, target: &mut PageBins, cfg: VsmConfig) {
        target.push(cfg, self.caster, self.rect, self.signature);
    }
}
struct CachedPage {
    _owner: Arc<[Proxy]>,
    shapes: Vec<(Id, Projected)>,
    bounds: (Vec2, Vec2),
    excluded: Vec<usize>,
    origins: Option<[Option<IVec2>; LEVELS]>,
    casters: Vec<Caster>,
    bins: Vec<(usize, Bin)>,
}
impl CachedPage {
    fn project(
        owner: &Arc<[Proxy]>,
        source: &RegionalCasters,
        world_offset: Vec3,
        basis: Mat4,
    ) -> Self {
        let shapes: Vec<_> = owner
            .iter()
            .filter_map(|p| {
                let mesh = source.tags.get(&p.mesh)?;
                Some((p.id, source.project(*mesh, p.model, world_offset, basis)?))
            })
            .collect();
        let bounds = shapes.iter().fold(
            (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
            |(lo, hi), (_, p)| (lo.min(p.rect.0), hi.max(p.rect.1)),
        );
        Self {
            _owner: owner.clone(),
            shapes,
            bounds,
            excluded: Vec::new(),
            origins: None,
            casters: Vec::new(),
            bins: Vec::new(),
        }
    }
    fn rebin(
        &mut self,
        cfg: VsmConfig,
        origins: [Option<IVec2>; LEVELS],
        view_origins: [IVec2; LEVELS],
        scratch: &mut Option<PageBins>,
    ) {
        self.origins = Some(origins);
        self.casters.clear();
        self.bins.clear();
        if origins.iter().any(Option::is_some) {
            let tmp = scratch.get_or_insert_with(|| PageBins::new(cfg, Vec2::ZERO));
            tmp.origins = view_origins;
            let mut excluded = self.excluded.iter().copied().peekable();
            for (i, (_, shape)) in self.shapes.iter().enumerate() {
                if excluded.next_if_eq(&i).is_none() {
                    shape.bin(tmp, cfg);
                }
            }
            std::mem::swap(&mut self.casters, &mut tmp.casters);
            for &index in &tmp.touched {
                self.bins
                    .push((index, std::mem::take(&mut tmp.pages[index])));
            }
            tmp.touched.clear();
        }
    }
}
#[derive(Default)]
pub(super) struct ProxyCache {
    pages: HashMap<usize, CachedPage>,
    owners: Weak<Vec<Arc<[Proxy]>>>,
    coordinates: Option<([i64; 2], [i64; 2])>,
    layout: Weak<()>,
    live: crate::scene::IdMap<()>,
}
impl ProxyCache {
    pub(super) fn append(
        &mut self,
        source: &RegionalCasters,
        s: &Snapshot,
        anchor: [i64; 2],
        world_offset: Vec3,
        basis: Mat4,
        bins: &mut PageBins,
    ) -> usize {
        let coordinates = (s.region_origin, anchor);
        if self.coordinates.replace(coordinates) != Some(coordinates) {
            self.pages.clear();
        }
        let owners: &ProxySet = &s.region_proxies;
        let key = Arc::downgrade(owners);
        if !self.owners.ptr_eq(&key) {
            let active: std::collections::HashSet<_> =
                owners.iter().map(|p| p.as_ptr() as usize).collect();
            self.pages.retain(|id, _| active.contains(id));
            self.owners = key;
        }
        let layout = s.scene.instances.layout_key();
        let changed = !self.layout.ptr_eq(&layout);
        if changed {
            self.live.clear();
            self.live
                .extend(s.scene.instances.iter().map(|i| (i.id, ())));
            self.layout = layout;
        }
        let mut rebuilt = 0;
        let mut scratch = None;
        for owner in owners.iter().filter(|p| !p.is_empty()) {
            let page = self
                .pages
                .entry(owner.as_ptr() as usize)
                .or_insert_with(|| CachedPage::project(owner, source, world_offset, basis));
            if page.shapes.is_empty() {
                continue;
            }
            if changed || page.origins.is_none() {
                let excluded = page
                    .shapes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (id, _))| self.live.contains_key(id).then_some(i))
                    .collect::<Vec<_>>();
                if excluded != page.excluded {
                    page.excluded = excluded;
                    page.origins = None;
                }
            }
            // A near clipmap scrolling cannot affect a page which only overlaps the far levels.
            let origins = std::array::from_fn(|l| {
                let origin = bins.origins[l];
                let lo = source.cfg.page_xy(page.bounds.0, l);
                let hi = source.cfg.page_xy(page.bounds.1, l);
                (hi.cmpge(origin).all() && lo.cmplt(origin + IVec2::splat(GRID as i32)).all())
                    .then_some(origin)
            });
            if page.origins != Some(origins) {
                page.rebin(source.cfg, origins, bins.origins, &mut scratch);
                rebuilt += 1;
            }
            let base = bins.casters.len() as u32;
            bins.casters.extend_from_slice(&page.casters);
            for (slot, part) in &page.bins {
                let bin = &mut bins.pages[*slot];
                bin.revision = bin.revision.wrapping_add(part.revision);
                bin.members.extend(part.members.iter().map(|&i| i + base));
            }
        }
        rebuilt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_shadow_membership_matches_full_binning_after_scroll_and_replacement() -> Result<()> {
        let cfg = VsmConfig {
            base_metres: 1.,
            sun_direction: Vec3::Y,
            ..Default::default()
        };
        let mesh = MeshId(7);
        let source = RegionalCasters::new(
            cfg,
            [(1, mesh)].into(),
            Default::default(),
            [(mesh, Arc::new(crate::assets::primitives::cube()))].into(),
            32,
        )?;
        let basis = cfg.light_space();
        let mut snap = Snapshot::new(
            &World::default(),
            Default::default(),
            [32, 32],
            Default::default(),
        )?;
        let page = |id, x| {
            Arc::<[Proxy]>::from([Proxy {
                id,
                mesh: 1,
                model: Mat4::from_translation(Vec3::X * x),
                interest_cell: None,
            }])
        };
        let fixed = page(10, 0.);
        let far = page(20, 22.);
        snap.region_proxies = Arc::new(vec![fixed.clone(), far.clone()]);
        let mut cache = ProxyCache::default();
        let mut check = |s: &Snapshot, center: Vec2| {
            let mut cached = PageBins::new(cfg, center);
            let rebuilt = cache.append(&source, s, [0; 2], Vec3::ZERO, basis, &mut cached);
            let mut direct = PageBins::new(cfg, center);
            for placement in s.region_proxies.iter().flat_map(|page| page.iter()) {
                source
                    .project(mesh, placement.model, Vec3::ZERO, basis)
                    .unwrap()
                    .bin(&mut direct, cfg);
            }
            assert_eq!(
                bytemuck::cast_slice::<Caster, u8>(&cached.casters),
                bytemuck::cast_slice::<Caster, u8>(&direct.casters)
            );
            for (a, b) in cached.pages.iter().zip(&direct.pages) {
                assert_eq!(a.revision, b.revision);
                assert_eq!(a.members, b.members);
            }
            rebuilt
        };
        assert_eq!(check(&snap, Vec2::ZERO), 2);
        assert_eq!(check(&snap, Vec2::ZERO), 0);
        snap.region_proxies = Arc::new(vec![far, fixed.clone()]);
        assert_eq!(check(&snap, Vec2::ZERO), 0);
        snap.region_proxies = Arc::new(vec![page(20, 4.), fixed]);
        assert_eq!(check(&snap, Vec2::ZERO), 1);
        let scrolled = Vec2::splat(16.);
        assert!(check(&snap, scrolled) > 0);
        assert_eq!(check(&snap, scrolled), 0);
        Ok(())
    }
}
