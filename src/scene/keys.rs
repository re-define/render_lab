//! Canonical engine-wide ECS component keys owned by `scene` so core storage/indexing
//! never depends upward on `physics`, `movement`, or `render` just to name component slots.
use std::sync::{LazyLock, RwLock};

pub const COLLIDER: &str = "engine.physics.box";
pub const CAPSULE: &str = "engine.physics.capsule";
pub const HEIGHTFIELD: &str = "engine.physics.heightfield";
pub const ANGULAR_BODY: &str = "engine.physics.angular_body";
pub const TURNTABLE: &str = "lab.physics.turntable";
pub const SPRING: &str = "lab.physics.spring_plate";

pub const LINEAR_BODY: &str = "engine.motion.linear_body";
pub const CHARACTER_BODY: &str = "engine.character.body";

pub const RECEIVER_ONLY: &str = "engine.vsm.receiver_only";

const BUILTIN_LEAF_ALLOWED_KEYS: [&str; 7] = [
    super::MOTION_POLICY,
    LINEAR_BODY,
    ANGULAR_BODY,
    COLLIDER,
    RECEIVER_ONLY,
    super::regions::REGIONAL_HLOD,
    super::HIDDEN,
];

static EXTRA_LEAF_KEYS: LazyLock<RwLock<Vec<&'static str>>> = LazyLock::new(Default::default);

/// Register an additional component key that preserves plain-leaf fast-path eligibility.
pub fn register_leaf_allowed_key(key: &'static str) {
    let mut extra = EXTRA_LEAF_KEYS.write().unwrap();
    if !BUILTIN_LEAF_ALLOWED_KEYS.contains(&key) && !extra.contains(&key) {
        extra.push(key);
    }
}

/// Returns true if attaching `key` to an entity preserves plain-leaf fast-path extraction.
#[inline]
pub fn is_leaf_allowed_key(key: &str) -> bool {
    if BUILTIN_LEAF_ALLOWED_KEYS.contains(&key) {
        return true;
    }
    let extra = EXTRA_LEAF_KEYS.read().unwrap();
    extra.contains(&key)
}

/// Visit every built-in and dynamically registered leaf-allowed component key.
pub fn for_each_leaf_allowed_key(mut visit: impl FnMut(&'static str)) {
    for &key in &BUILTIN_LEAF_ALLOWED_KEYS {
        visit(key);
    }
    let extra = EXTRA_LEAF_KEYS.read().unwrap();
    for &key in extra.iter() {
        visit(key);
    }
}
