//! Silver Wolf cooked motion-matching index loader delegating KD-tree/scan search to `crate::animation::runtime::search`.
use crate::animation::runtime::search::source_key_hash;
pub(super) use crate::animation::runtime::search::{
    CandidateClass as Candidate, Feature, MotionSearchIndex as Index, SearchMode as Mode,
};
use anyhow::Result;
use std::ops::Range;

fn source_key() -> &'static str {
    static KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    KEY.get_or_init(|| {
        source_key_hash(
            b"render-lab/motion-search/2\0",
            &[
                include_str!("../../../../tools/motion_index.py"),
                super::INDEX,
            ],
            super::DATA,
        )
    })
}

pub(super) fn load(raw: Vec<Feature>, clips: &[(Range<usize>, String)]) -> Result<Index> {
    Index::load_cooked(
        include_str!("../../../../assets/motion/search.json"),
        source_key(),
        raw,
        clips,
        &super::profile::DEFAULT.clips,
        super::LOOKAHEAD,
    )
}

#[cfg(test)]
mod asset_tests {
    use super::*;
    use crate::animation::runtime::search::read_cooked_tree;

    #[test]
    fn refuses_stale_or_corrupt_cooked_tree() {
        let data = include_str!("../../../../assets/motion/search.json");
        assert!(read_cooked_tree(data, source_key()).is_ok());
        assert!(read_cooked_tree(data, "different bank").is_err());
        let corrupt = data.replace("\"mean\":", "\"other\":");
        assert!(
            format!(
                "{:#}",
                read_cooked_tree(&corrupt, source_key()).err().unwrap()
            )
            .contains("damaged")
        );
    }
}
