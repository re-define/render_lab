//! Canonical engine-wide ECS component keys owned by `scene` so core storage/indexing
//! never depends upward on `physics`, `movement`, or `render` just to name component slots.

pub const COLLIDER: &str = "engine.physics.box";
pub const CAPSULE: &str = "engine.physics.capsule";
pub const HEIGHTFIELD: &str = "engine.physics.heightfield";
pub const ANGULAR_BODY: &str = "engine.physics.angular_body";
pub const TURNTABLE: &str = "lab.physics.turntable";
pub const SPRING: &str = "lab.physics.spring_plate";
pub const GRAVITY_VOLUME: &str = "engine.physics.gravity_volume";

pub const LINEAR_BODY: &str = "engine.motion.linear_body";
pub const CHARACTER_BODY: &str = "engine.character.body";
pub const RAGDOLL_OWNER: &str = "animation.ragdoll_owner";
pub const WARP_STATE: &str = "engine.animation.warp_state";

pub const RECEIVER_ONLY: &str = "engine.vsm.receiver_only";

const BUILTIN_LEAF_ALLOWED_KEYS: [&str; 8] = [
    super::MOTION_POLICY,
    LINEAR_BODY,
    ANGULAR_BODY,
    COLLIDER,
    GRAVITY_VOLUME,
    RECEIVER_ONLY,
    super::regions::REGIONAL_HLOD,
    super::HIDDEN,
];

/// Returns true if attaching `key` to an entity preserves plain-leaf fast-path extraction.
#[inline]
pub fn is_leaf_allowed_key(key: &str) -> bool {
    BUILTIN_LEAF_ALLOWED_KEYS.contains(&key)
}

/// Visit every built-in leaf-allowed component key.
#[inline]
pub fn for_each_leaf_allowed_key(mut visit: impl FnMut(&'static str)) {
    for &key in &BUILTIN_LEAF_ALLOWED_KEYS {
        visit(key);
    }
}
