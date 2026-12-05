//! Retain projected proxy silhouettes and their clipped page memberships for each view.
use super::*;
#[cfg(test)]
use crate::scene::regions::Proxy;
use crate::scene::regions::{ProxyBlock, ProxySet, cell_offset};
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
    owner: Arc<ProxyBlock>,
    shapes: Vec<(Id, Projected)>,
    bounds: [(IVec2, IVec2); LEVELS],
    excluded: Vec<usize>,
    origins: Option<[Option<IVec2>; LEVELS]>,
    casters: Vec<Caster>,
    bins: Vec<(usize, Bin)>,
}
impl CachedPage {
    fn project(
        owner: &Arc<ProxyBlock>,
        source: &ShadowCasters,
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
            owner: owner.clone(),
            shapes,
            bounds: std::array::from_fn(|l| {
                (
                    source.cfg.page_xy(bounds.0, l),
                    source.cfg.page_xy(bounds.1, l),
                )
            }),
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
fn append_bins(target: &mut PageBins, casters: &[Caster], parts: &[(usize, Bin)]) {
    let base = target.casters.len() as u32;
    target.casters.extend_from_slice(casters);
    for (slot, part) in parts {
        let bin = &mut target.pages[*slot];
        if bin.members.is_empty() {
            target.touched.push(*slot);
        }
        bin.revision = bin.revision.wrapping_add(part.revision);
        bin.members.extend(part.members.iter().map(|&i| i + base));
    }
}

#[derive(Default)]
pub(super) struct ProxyCache {
    #[expect(
        clippy::vec_box,
        reason = "splicing a changed range moves handles for the retained suffix instead of whole page caches"
    )]
    pages: Vec<Box<CachedPage>>,
    origins: Option<[IVec2; LEVELS]>,
    owners: Weak<Vec<Arc<ProxyBlock>>>,
    anchor: Option<[i64; 2]>,
    layout: Weak<()>,
    live: crate::scene::IdMap<()>,
}
impl ProxyCache {
    // Most publications replace only the animated tail or a short range of static pages.
    // Keep their projections in publication order and look up only the part that moved.
    fn sync_pages(
        &mut self,
        owners: &ProxySet,
        source: &ShadowCasters,
        anchor: [i64; 2],
        basis: Mat4,
    ) {
        let key = Arc::downgrade(owners);
        if self.owners.ptr_eq(&key) {
            return;
        }
        let prefix = self
            .pages
            .iter()
            .zip(owners.iter())
            .take_while(|(page, owner)| Arc::ptr_eq(&page.owner, owner))
            .count();
        let suffix = self.pages[prefix..]
            .iter()
            .rev()
            .zip(owners[prefix..].iter().rev())
            .take_while(|(page, owner)| Arc::ptr_eq(&page.owner, owner))
            .count();
        let old_end = self.pages.len() - suffix;
        let new_end = owners.len() - suffix;
        let mut moved: HashMap<_, _> = self
            .pages
            .drain(prefix..old_end)
            .map(|p| (Arc::as_ptr(&p.owner), p))
            .collect();
        self.pages.splice(
            prefix..prefix,
            owners[prefix..new_end].iter().map(|owner| {
                moved.remove(&Arc::as_ptr(owner)).unwrap_or_else(|| {
                    Box::new(CachedPage::project(
                        owner,
                        source,
                        cell_offset(owner.cell, anchor),
                        basis,
                    ))
                })
            }),
        );
        self.owners = key;
    }

    pub(super) fn append(
        &mut self,
        source: &ShadowCasters,
        s: &Snapshot,
        anchor: [i64; 2],
        basis: Mat4,
        bins: &mut PageBins,
        suppress_live: bool,
    ) -> usize {
        if self.anchor.replace(anchor) != Some(anchor) {
            self.pages.clear();
            self.origins = None;
            self.owners = Weak::new();
        }
        self.sync_pages(&s.region_proxies, source, anchor, basis);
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
        let scrolled = self.origins.replace(bins.origins) != Some(bins.origins);
        for page in &mut self.pages {
            if page.shapes.is_empty() {
                continue;
            }
            if changed || page.origins.is_none() {
                let excluded: Vec<_> = page
                    .shapes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (id, _))| {
                        (suppress_live && self.live.contains_key(id)).then_some(i)
                    })
                    .collect();
                if excluded != page.excluded {
                    page.excluded = excluded;
                    page.origins = None;
                }
            }
            if scrolled || page.origins.is_none() {
                let origins = std::array::from_fn(|l| {
                    let origin = bins.origins[l];
                    let (lo, hi) = page.bounds[l];
                    (hi.cmpge(origin).all() && lo.cmplt(origin + IVec2::splat(GRID as i32)).all())
                        .then_some(origin)
                });
                if page.origins != Some(origins) {
                    page.rebin(source.cfg, origins, bins.origins, &mut scratch);
                    rebuilt += 1;
                }
            }
            append_bins(bins, &page.casters, &page.bins);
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
        let source = ShadowCasters::new(
            cfg,
            [(1, mesh)].into(),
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
            ProxyBlock::new(
                [0; 2],
                [Proxy {
                    appearance: Default::default(),
                    id,
                    mesh: 1,
                    model: Mat4::from_translation(Vec3::X * x),
                    interest_cell: None,
                }],
            )
        };
        let fixed = page(10, 0.);
        let far = page(20, 22.);
        snap.region_proxies = Arc::new(vec![fixed.clone(), far.clone()]);
        let mut cache = ProxyCache::default();
        let mut cached = PageBins::new(cfg, Vec2::ZERO);
        let mut check = |s: &Snapshot, center: Vec2| {
            cached.reset(cfg, center);
            let rebuilt = cache.append(&source, s, [0; 2], basis, &mut cached, true);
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
        // Reordering, duplicate owners and removal of an earlier caster change later indices.
        let mut pages: Vec<_> = (0..75).map(|i| page(100 + i, (i % 9) as f32)).collect();
        pages[60] = pages[5].clone();
        snap.region_proxies = Arc::new(pages);
        assert!(check(&snap, Vec2::ZERO) > 0);
        Arc::make_mut(&mut snap.region_proxies)[0] = page(100, 400.);
        check(&snap, Vec2::ZERO);
        check(&snap, scrolled);
        assert_eq!(check(&snap, scrolled), 0);
        snap.region_proxies = Default::default();
        assert_eq!(check(&snap, scrolled), 0);
        Ok(())
    }
}
