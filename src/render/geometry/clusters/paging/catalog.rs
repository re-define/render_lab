//! Track visible archives, retain cold neighbors, and remap feedback units on membership changes.
use super::*;

impl ScenePagePool {
    pub(super) fn refresh_catalog(
        &mut self,
        paged_assets: &[Arc<VirtualPaging>],
        cfg: StreamBudgetConfig,
    ) -> Result<()> {
        if let Some(active) = &mut self.active {
            let previous = &mut active.visible;
            if active.cfg.cache_frames == cfg.cache_frames
                && previous
                    .next_expiry
                    .is_none_or(|expiry| self.frame < expiry)
                && previous.inputs.len() == paged_assets.len()
                && previous
                    .inputs
                    .iter()
                    .zip(paged_assets)
                    .all(|(a, b)| Arc::ptr_eq(a, b))
            {
                previous.last_frame = self.frame;
                return Ok(());
            }
        }
        let mut dedup: BTreeMap<Arc<Path>, Arc<VirtualPaging>> = BTreeMap::new();
        for p in paged_assets {
            dedup.entry(p.path.clone()).or_insert_with(|| {
                self.active
                    .as_ref()
                    .and_then(|old| old.assets.get(&p.path))
                    .map(|(existing, _)| existing)
                    .filter(|existing| Arc::ptr_eq(existing, p) || existing.same_source(p))
                    .cloned()
                    .unwrap_or_else(|| p.clone())
            });
        }
        let mut assets: HashMap<_, _> = dedup
            .iter()
            .map(|(k, v)| (k.clone(), (v.clone(), self.frame)))
            .collect();
        let mut units = dedup.values().map(|a| a.num_units()).sum::<usize>();
        let mut next_expiry = None;
        if let Some(old) = &self.active {
            let mut cold: Vec<_> = old
                .assets
                .iter()
                .filter_map(|(path, (asset, seen))| {
                    if assets.contains_key(path) {
                        return None;
                    }
                    let last = if old.visible.indices.contains_key(path) {
                        old.visible.last_frame
                    } else {
                        *seen
                    };
                    (self.frame.saturating_sub(last) <= cfg.cache_frames)
                        .then_some((last, path, asset))
                })
                .collect();
            cold.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
            for (seen, path, asset) in cold {
                if units + asset.num_units() <= crate::streaming::MAX_UNITS {
                    units += asset.num_units();
                    assets.insert(path.clone(), (asset.clone(), seen));
                    let expiry = seen.saturating_add(cfg.cache_frames).saturating_add(1);
                    next_expiry = Some(next_expiry.unwrap_or(expiry).min(expiry));
                }
            }
        }
        if assets.is_empty() {
            self.active = None;
            return Ok(());
        }
        let recreate = self.active.is_none();
        let rebuild = recreate
            || self.active.as_ref().is_some_and(|old| {
                old.assets.len() != assets.len()
                    || assets.iter().any(|(path, (asset, _))| {
                        old.assets
                            .get(path)
                            .is_none_or(|(last, _)| !Arc::ptr_eq(asset, last))
                    })
            });

        if rebuild {
            let mut packages = Vec::with_capacity(assets.len());
            let mut unit_bases = HashMap::with_capacity(assets.len());
            let mut parents = Vec::new();
            let mut cursor = 0u32;
            // Package order defines GPU feedback unit IDs. Keep it deterministic across processes.
            let mut ordered: Vec<_> = assets.iter().collect();
            ordered.sort_unstable_by(|a, b| a.0.cmp(b.0));
            for (path, (vp, _)) in ordered {
                unit_bases.insert(path.clone(), cursor);
                vp.meta.append_unit_parents(&mut parents);
                cursor = cursor
                    .checked_add(u32::try_from(vp.num_units())?)
                    .context("virtual cluster unit overflow")?;
                let old = self.active.as_ref().and_then(|a| {
                    a.assets
                        .get(path)
                        .filter(|(other, _)| Arc::ptr_eq(other, vp) || other.same_source(vp))
                        .map(|_| a.unit_bases[path] as usize)
                });
                packages.push((vp.package.as_ref(), old));
            }
            if recreate {
                let streamer = Streamer::for_refinements(
                    packages
                        .into_iter()
                        .map(|(p, _)| p.fresh_root_owners())
                        .collect(),
                    cfg,
                    self.policy,
                    parents,
                )?;
                self.active = Some(ActivePool {
                    visible: Default::default(),
                    assets,
                    cfg,
                    streamer,
                    unit_bases,
                });
            } else {
                let a = self.active.as_mut().unwrap();
                a.streamer.replace_refinements(&packages, parents)?;
                a.assets = assets;
                a.unit_bases = unit_bases;
            }
        } else {
            self.active.as_mut().unwrap().assets = assets;
        }

        let active = self.active.as_mut().unwrap();
        let indices = dedup
            .keys()
            .enumerate()
            .map(|(i, path)| (path.clone(), i))
            .collect();
        active.visible = VisibleCatalog {
            inputs: paged_assets.to_vec(),
            assets: dedup
                .into_iter()
                .map(|(path, asset)| (asset, active.unit_bases[&path]))
                .collect(),
            indices: Arc::new(indices),
            last_frame: self.frame,
            next_expiry,
        };
        Ok(())
    }
}
