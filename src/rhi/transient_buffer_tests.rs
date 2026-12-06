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

#[test]
#[ignore = "requires Vulkan 1.4 mesh shaders and descriptor heaps"]
fn storage_image_write_rmw_and_mixed_sampled_descriptor_slots_work_on_gpu() -> Result<()> {
    let mut gpu = Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let extent = [4u32, 4u32];
    let pixels = (extent[0] * extent[1]) as usize;
    let first_vals: Vec<[f32; 4]> = vec![[0.25, 0.5, 0.75, 1.0]; pixels];
    let delta_vals: Vec<[f32; 4]> = vec![[0.125, 0.25, 0.125, 0.0]; pixels];

    let mut graph = Graph::new(extent);
    let img = graph.resource(
        "storage + sampled rgba32f",
        Storage::Image(ImageDesc::new(extent, ImageFormat::Rgba32Float)),
    );
    let src_a = graph.input("initial", bytemuck::cast_slice(&first_vals).to_vec());
    let src_b = graph.input("delta", bytemuck::cast_slice(&delta_vals).to_vec());
    let sampled_probe = graph.resource(
        "sampled probe",
        Storage::Buffer {
            bytes: 64,
            initial: None,
        },
    );
    let output = graph.resource(
        "image readback",
        Storage::Buffer {
            bytes: pixels * 16,
            initial: None,
        },
    );

    graph.pass(
        "Write storage image",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/storage_image_write.comp.spv"
                ))),
                bindings: vec![
                    (img, Access::ComputeImageWrite),
                    (src_a, Access::ComputeRead),
                ],
                push: bytemuck::bytes_of(&extent).to_vec(),
            },
            groups: [1, 1, 1],
        },
    );
    graph.pass(
        "Accumulate storage image",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/storage_image_accum.comp.spv"
                ))),
                bindings: vec![
                    (img, Access::ComputeImageReadWrite),
                    (src_b, Access::ComputeRead),
                ],
                push: bytemuck::bytes_of(&extent).to_vec(),
            },
            groups: [1, 1, 1],
        },
    );
    // Also bind the exact same image as a SAMPLED_IMAGE in the same frame,
    // exercising FrameSlot::storage_slots auxiliary heap descriptors + GENERAL -> SHADER_READ_ONLY_OPTIMAL barrier.
    graph.pass(
        "Sample same image",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/atlas_sample_probe.comp.spv"
                ))),
                bindings: vec![
                    (img, Access::ComputeSample),
                    (sampled_probe, Access::ComputeWrite),
                ],
                push: vec![],
            },
            groups: [1, 1, 1],
        },
    );
    graph.pass("Keep sample live", Op::HostRead(sampled_probe));
    graph.pass(
        "Readback image",
        Op::ReadPixels {
            image: img,
            buffer: output,
        },
    );

    let sub = FrameSubmission::from_graph(graph, FrameResidency::default(), output)?;
    assert!(sub.image_usage[img.0].descriptor_storage);
    assert!(sub.image_usage[img.0].descriptor_sampled);
    let frame = gpu.execute(sub, &workers)?;
    assert!(
        gpu.slots[0].storage_slots[img.0] as usize >= gpu.slots[0].resources.len(),
        "mixed storage+sampled image must receive an auxiliary storage descriptor slot"
    );
    let readback: &[[f32; 4]] = bytemuck::cast_slice(&frame.pixels);
    for (idx, px) in readback.iter().enumerate() {
        assert!(
            (px[0] - 0.375).abs() < 1e-5
                && (px[1] - 0.75).abs() < 1e-5
                && (px[2] - 0.875).abs() < 1e-5
                && (px[3] - 1.0).abs() < 1e-5,
            "pixel {idx} mismatch: {px:?}"
        );
    }
    Ok(())
}
