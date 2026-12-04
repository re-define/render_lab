use super::*;
use crate::render::FrameGraph;

const QUANTUM: u64 = 64 << 10;
const ORIGINAL: usize = (256 << 10) + 4096;
const SMALLER: usize = (256 << 10) + 16;

fn probe(bytes: usize, append: bool, initial: &Arc<[u8]>, stamp: u32) -> Result<FramePlan> {
    let mut graph = FrameGraph::new([4, 1]);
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
    graph.retain_buffer_capacity(data);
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
    graph.set_output(output);
    graph.compile()
}

fn without_buffer(stamp: u32) -> Result<FramePlan> {
    let mut graph = FrameGraph::new([4, 1]);
    let output = graph.input("probe", stamp.to_ne_bytes().repeat(4));
    graph.set_output(output);
    graph.compile()
}

fn read_words(backend: &mut Backend) -> Result<[u32; 4]> {
    let frame = backend.retire_next().expect("pending frame")?;
    Ok(bytemuck::pod_read_unaligned(&frame.pixels))
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn retained_buffers_preserve_logical_ranges_and_initialization_across_two_slots() -> Result<()> {
    let mut gpu = Backend::open()?;
    gpu.buffer_policy.transient_buffer_quantum_bytes = QUANTUM;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let initial = Arc::<[u8]>::from([3_u8, 0, 0, 0]);
    let mut addresses = [0; 2];
    let mut previous_capacity = 0;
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
            let buffer = gpu.slots[slot].resources[0].buffer();
            assert!(
                gpu.slots[slot].heap.slots[0]
                    == Some(HeapBinding::Buffer(buffer.address, bytes as u64))
            );
            assert_eq!(buffer.used_bytes(), bytes as u64);
            if (1..=3).contains(&stage) {
                assert_eq!(buffer.address, addresses[slot]);
                assert_eq!(buffer.size, previous_capacity);
            } else {
                let capacity =
                    slot::transient_capacity(bytes as u64, gpu.buffer_policy, u32::MAX.into());
                assert_eq!(buffer.size, capacity);
                if stage == 4 {
                    assert!(capacity < previous_capacity);
                }
                addresses[slot] = buffer.address;
            }
        }
        assert_ne!(addresses[0], addresses[1]);
        previous_capacity = gpu.slots[0].resources[0].buffer().size;
        for (slot, stamp) in stamps.into_iter().enumerate() {
            assert_eq!(
                read_words(&mut gpu)?,
                [bytes as u32 / 4, if append { 0 } else { 3 }, 0, stamp]
            );
            if stage == 2 {
                // The smaller ordinary input clears only its logical tail; the sentinel
                // from the previous append remains outside this frame's descriptor.
                let Physical::Buffer(b) = &mut gpu.slots[slot].resources[0] else {
                    unreachable!()
                };
                let sentinel =
                    b.mapped(|p| Ok(u32::from_ne_bytes(p[ORIGINAL - 4..ORIGINAL].try_into()?)))?;
                assert_eq!(sentinel, stamp - 2);
            }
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

    gpu.set_device_local_budget(None)?;
    let bytes = 12 << 20;
    gpu.execute(probe(bytes, true, &initial, 100)?, &workers)?;
    let address = gpu.slots[0].resources[0].buffer().address;
    let skipped = gpu.execute(without_buffer(101)?, &workers)?;
    assert!(
        skipped
            .memory
            .managed
            .purposes
            .iter()
            .any(|p| p.name.as_ref() == "variable"
                && p.slot == Some(0)
                && p.capacity_bytes >= bytes as u64
                && p.used_bytes == 0)
    );
    let resumed = gpu.execute(probe(bytes, true, &initial, 102)?, &workers)?;
    assert_eq!(gpu.slots[0].resources[0].buffer().address, address);
    assert_eq!(
        bytemuck::pod_read_unaligned::<[u32; 4]>(&resumed.pixels),
        [bytes as u32 / 4, 0, 0, 102]
    );
    for stamp in 103..106 {
        gpu.execute(without_buffer(stamp)?, &workers)?;
    }
    gpu.retired_buffers.drain()?;
    let memory = gpu.gpu.allocator.lock().unwrap().snapshot();
    assert!(
        memory
            .purposes
            .iter()
            .filter(|p| p.name.as_ref() == "variable" && p.slot == Some(0))
            .all(|p| p.capacity_bytes == 0)
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn retired_dedicated_buffer_respects_queue_limit_and_drains_its_ledger() -> Result<()> {
    let backend = Backend::open()?;
    let gpu = &backend.gpu;
    let baseline = gpu.allocator.lock().unwrap().stats.device_local.total();
    let mut resource = Physical::Buffer(Buffer::device(
        gpu,
        12 << 20,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        Class::Transient.named("retirement probe"),
    )?);
    let bytes = resource.buffer().allocation.allocated_bytes;
    assert!(!resource.buffer().allocation.pooled);
    let too_small = retired_buffers::RetiredBuffers::new(bytes - 1)?;
    assert_eq!(too_small.take(&mut resource)?, 0);
    let queue = retired_buffers::RetiredBuffers::new(bytes)?;
    assert_eq!(queue.take(&mut resource)?, bytes);
    assert!(matches!(resource, Physical::Vacant));
    queue.drain()?;
    assert_eq!(
        gpu.allocator.lock().unwrap().stats.device_local.total(),
        baseline
    );
    Ok(())
}
