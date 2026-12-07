//! Re-export L0 `config::streaming` types so existing `crate::streaming::settings` callers
//! keep working while `config/streaming.json` lives cleanly in L0 `config`.
pub use crate::config::streaming::VSM_PHYSICAL_SLOTS;
pub(crate) use crate::config::streaming::{EMBEDDED, Settings, SharedLimits, view_range};
