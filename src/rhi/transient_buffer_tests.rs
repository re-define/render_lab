use super::*;

const ORIGINAL: usize = (256 << 10) + 4096;
const SMALLER: usize = (256 << 10) + 16;

fn probe(bytes: usize, append: bool, initial: &Arc<[u8]>, stamp: u32) -> Result<FrameSubmission> {
    let mut graph = Graph::new([4, 1]);
    let data = if append {
        graph.append_list("variable", bytes - 16)
    } else {
        graph.resource(
            "variable",
            Storage::Buffer {
                bytes,
                initial: Some(initial.clone()),
            },
        )
    };
    graph.prefer_local_buffer(data);
    let output = graph.local_buffer("probe", 16);
    let (shader, access, offset): (&[u8], _, _) = if append {
        // The append probe reads the defined header and writes the last logical word.
        (
            include_bytes!(concat!(env!("OUT_DIR"), "/retained_buffer_append.comp.spv")),
            Access::ComputeReadWrite,
            1,
        )
    } else {
        (
            include_bytes!(concat!(env!("OUT_DIR"), "/retained_buffer_probe.comp.spv")),
            Access::ComputeRead,
            bytes as u32 / 4 - 1,
        )
    };
    graph.pass(
        "Read descriptor length and initialized words",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings: vec![(data, access), (output, Access::ComputeWrite)],
                push: bytemuck::bytes_of(&[offset, stamp]).to_vec(),
            },
            groups: [1; 3],
        },
    );
    FrameSubmission::from_graph(graph, FrameResidency::default(), output)
}

fn without_buffer(stamp: u32) -> Result<FrameSubmission> {
    let mut graph = Graph::new([4, 1]);
    let output = graph.input("probe", stamp.to_ne_bytes().repeat(4));
    FrameSubmission::from_graph(graph, FrameResidency::default(), output)
}

fn read_words(backend: &mut Backend) -> Result<[u32; 4]> {
    let frame = backend.retire_next().expect("pending frame")?;
    Ok(bytemuck::pod_read_unaligned(&frame.pixels))
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn transient_ranges_preserve_logical_ranges_and_initialization_across_two_slots() -> Result<()> {
    let mut gpu = Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let initial = Arc::<[u8]>::from([3_u8, 0, 0, 0]);
    let mut addresses = [0; 2];
    for (stage, (bytes, append)) in [
        (ORIGINAL, true),
        (ORIGINAL, true),
        (SMALLER, false),
        (ORIGINAL, false),
        ((32 << 10) + 16, false),
        ((400 << 10) + 16, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut stamps = [0; 2];
        for (slot, stamp) in stamps.iter_mut().enumerate() {
            *stamp = (stage * 2 + slot + 1) as u32;
            assert!(
                gpu.enqueue(probe(bytes, append, &initial, *stamp)?, &workers, None)?
                    .is_none()
            );
            assert_eq!(gpu.pending.back().unwrap().slot, slot);
            addresses[slot] = gpu.slots[slot].resources[0].address();
            assert!(
                gpu.slots[slot].heap.slots[0]
                    == Some(HeapBinding::Buffer(addresses[slot], bytes as u64))
            );
        }
        assert_ne!(addresses[0], addresses[1]);
        for stamp in stamps {
            assert_eq!(
                read_words(&mut gpu)?,
                [bytes as u32 / 4, if append { 0 } else { 3 }, 0, stamp]
            );
        }
    }

    // Missing resources leave both slot layouts. Keep the second submission pending
    // while the first slot allocates under a budget which fits only the exact request.
    for slot in 0..2 {
        assert!(
            gpu.enqueue(without_buffer(90 + slot as u32)?, &workers, None)?
                .is_none()
        );
        assert_eq!(gpu.slots[slot].resources.len(), 1);
        assert_eq!(gpu.slots[slot].resources[0].buffer().size, 16);
    }
    assert_eq!(read_words(&mut gpu)?, [90; 4]);
    let live = gpu.gpu.allocator.lock().unwrap().stats.device_local.total();
    gpu.set_device_local_budget(Some(live + ORIGINAL as u64 + 4096))?;
    assert!(
        gpu.enqueue(probe(ORIGINAL, false, &initial, 92)?, &workers, None)?
            .is_none()
    );
    assert_eq!(gpu.slots[0].resources[0].buffer().size, ORIGINAL as u64);
    assert_eq!(read_words(&mut gpu)?, [91; 4]);
    assert_eq!(read_words(&mut gpu)?, [ORIGINAL as u32 / 4, 3, 0, 92]);
    let mut used = Vec::new();
    for stamp in 93..97 {
        assert!(
            gpu.enqueue(without_buffer(stamp)?, &workers, None)?
                .is_none()
        );
        used.push(gpu.pending.back().unwrap().slot);
        assert_eq!(read_words(&mut gpu)?, [stamp; 4]);
    }
    assert!(used.windows(2).all(|pair| pair[0] != pair[1]));

    Ok(())
}

#[test]
fn paged_table_growth_uploads_only_newly_added_and_dirty_records() {
    // Verify incremental upload ranges for regional model tables, material tables, and shadow silhouettes.
    let mut models = crate::rdg::rows::Rows::new(&vec![[1u32; 24]; 256]);
    let mut dst = vec![0u8; models.bytes() * 2];
    let initial_bytes = models.upload(None, &mut dst[..models.bytes()]);
    assert_eq!(initial_bytes, 256 * 96);

    let prev = models.clone();
    models.resize_records(320);
    for i in 256..320 {
        models.set(i, &[2u32; 24]);
    }
    models.set(10, &[9u32; 24]);
    let delta_bytes = models.upload(Some(&prev), &mut dst[..models.bytes()]);
    // Only the 1 modified record + 64 appended records are copied (65 * 96 B, not 320 * 96 B).
    assert_eq!(delta_bytes, 65 * 96);
    assert!(delta_bytes * 4 < models.bytes());
}

#[test]
#[ignore = "requires Vulkan"]
fn cross_slot_transient_heap_reduces_working_buffer_peak_over_dual_slot_dedicated() -> Result<()> {
    // Compare the same 7 working buffers (2 skin pools + 5 cluster work lists) across 2 alternating
    // frame slots: cross-slot TransientHeapPool (shared retired ranges) vs dual-slot dedicated buffers.
    let work_sizes: [u64; 7] = [
        12 << 20, // current skin pool
        12 << 20, // previous skin pool
        10 << 20, // cluster cull work
        8 << 20,  // cluster draw work
        6 << 20,  // brick work
        4 << 20,  // visibility list
        4 << 20,  // shading bins
    ];
    let dual_slot_dedicated_peak: u64 = work_sizes.iter().sum::<u64>() * 2;

    let mut cfg = crate::config::rhi()?;
    cfg.transient_heap_mib = 16;
    let gpu = device::Gpu::open(false, cfg)?;
    let mut heaps = transient_heap::TransientHeapPool::new(cfg);

    // Frame 0 occupies slot 0; Frame 0 retires before Frame 1 allocates on slot 1, reusing the exact
    // same cross-slot heap blocks without doubling peak working-buffer memory.
    let mut peak_bytes = 0u64;
    for frame in 0..4u64 {
        let mut live = Vec::with_capacity(work_sizes.len());
        for &bytes in &work_sizes {
            live.push(heaps.allocate(&gpu, bytes, frame, None)?);
        }
        peak_bytes = peak_bytes.max(gpu.allocator.lock().unwrap().stats.device_local.transient);
        drop(live);
    }
    let reduction = 1.0 - (peak_bytes as f64 / dual_slot_dedicated_peak as f64);
    eprintln!(
        "Working buffer peak: cross-slot TransientHeapPool = {:.1} MiB vs dual-slot dedicated = {:.1} MiB ({:.1}% reduction)",
        peak_bytes as f64 / (1024. * 1024.),
        dual_slot_dedicated_peak as f64 / (1024. * 1024.),
        reduction * 100.0
    );
    assert!(
        reduction >= 0.30,
        "expected >= 30% peak reduction, got {:.1}%",
        reduction * 100.0
    );
    Ok(())
}
