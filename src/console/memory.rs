use crate::rhi::ManagedMemory;
use anyhow::{Context, Result, ensure};
use std::fmt::Write;

pub(super) fn describe(memory: Option<&ManagedMemory>, arg: &str) -> Result<String> {
    let (mode, filter) = arg.split_once(char::is_whitespace).unwrap_or((arg, ""));
    ensure!(
        matches!(mode, "" | "idle" | "alloc" | "driver"),
        "memory idle/alloc/driver [NAME or #OWNER]"
    );
    let filter = filter.trim().to_lowercase();
    let owner = filter
        .strip_prefix('#')
        .map(str::parse::<u64>)
        .transpose()
        .context("expected #OWNER")?;
    let Some(m) = memory else {
        return Ok("Waiting for first frame memory statistics".into());
    };
    let mut rows: Vec<_> = m
        .purposes
        .iter()
        .filter(|p| {
            if let Some(owner) = owner {
                p.owner == Some(owner)
            } else {
                p.name.to_lowercase().contains(&filter)
            }
        })
        .collect();
    rows.sort_by_key(|p| {
        std::cmp::Reverse(match mode {
            "alloc" => (p.frame_bindings.allocated_bytes, p.bindings.allocated_bytes),
            "driver" => (p.frame_driver.allocated_bytes, p.driver.allocated_bytes),
            _ => (p.unused_bytes, p.capacity_bytes),
        })
    });
    let mib = |n: u64| n as f64 / (1 << 20) as f64;
    let mut text = format!(
        "Submission {} · device-local {:.1} MiB · {} pool blocks · free in blocks {:.1} MiB",
        m.submission,
        mib(m.device_local.total()),
        m.pool_blocks,
        mib(m.device_local.pool_free + m.nonlocal.pool_free)
    );
    if rows.is_empty() {
        text.push_str("\nNo matching resource purposes");
    }
    for p in rows.into_iter().take(6) {
        write!(text, "\n{}", p.name)?;
        if let Some(id) = p.owner {
            write!(text, " #{id}")?;
        }
        if let Some(slot) = p.slot {
            write!(text, " slot {slot}")?;
        }
        write!(
            text,
            " {} heap {}",
            if p.device_local {
                "device-local"
            } else {
                "non-local"
            },
            p.heap_index
        )?;
        write!(
            text,
            " · used/cap/idle {:.2}/{:.2}/{:.2} MiB · last growth {} · frame bind {}/{:.2} MiB · driver {}/{:.2} MiB",
            mib(p.used_bytes),
            mib(p.capacity_bytes),
            mib(p.unused_bytes),
            p.last_growth_submission.unwrap_or_default(),
            p.frame_bindings.allocations,
            mib(p.frame_bindings.allocated_bytes),
            p.frame_driver.allocations,
            mib(p.frame_driver.allocated_bytes)
        )?;
        if mode == "alloc" || mode == "driver" {
            let total = if mode == "alloc" {
                &p.bindings
            } else {
                &p.driver
            };
            write!(
                text,
                " · total {} allocs/{:.2} MiB",
                total.allocations,
                mib(total.allocated_bytes)
            )?;
        }
    }
    Ok(text)
}
