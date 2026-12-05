//! Physical allocations owned by one timeline-retired frame slot.
use super::*;

#[derive(Hash, PartialEq, Eq)]
struct BindingKey {
    label: String,
    owner: Option<u64>,
    occurrence: usize,
}

pub(super) struct FrameSlot {
    gpu: Arc<Gpu>,
    // Drop command buffers before releasing the descriptor heap address.
    pub recorders: Vec<Recorder>,
    pub heap: Heap,
    pub query_pool: vk::QueryPool,
    query_capacity: u32,
    pub resources: Vec<Physical>,
    pub image_arenas: Vec<Arc<device::ImageArena>>,
    pub address_scratch: Vec<u64>,
    layout: Vec<BindingKey>,
}

impl FrameSlot {
    pub fn new(g: &Arc<Gpu>, index: usize) -> Result<Self> {
        Ok(Self {
            gpu: g.clone(),
            heap: Heap::new(g, 16, index)?,
            query_pool: vk::QueryPool::null(),
            query_capacity: 0,
            resources: Vec::new(),
            image_arenas: Vec::new(),
            recorders: Vec::new(),
            address_scratch: Vec::new(),
            layout: Vec::new(),
        })
    }

    pub fn prepare_queries(&mut self, steps: usize) -> Result<vk::QueryPool> {
        let needed = u32::try_from(steps.saturating_mul(2))?;
        if needed > self.query_capacity {
            let capacity = needed.max(64).next_power_of_two();
            unsafe {
                if !self.query_pool.is_null() {
                    self.gpu.dev.destroy_query_pool(self.query_pool, None);
                    self.query_pool = vk::QueryPool::null();
                    self.query_capacity = 0;
                }
                self.query_pool = self.gpu.dev.create_query_pool(
                    &vk::QueryPoolCreateInfo::builder()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(capacity),
                    None,
                )?;
            }
            self.query_capacity = capacity;
        }
        if needed > 0 {
            unsafe {
                self.gpu.dev.reset_query_pool(self.query_pool, 0, needed);
            }
        }
        Ok(self.query_pool)
    }

    pub fn clear(&mut self) {
        self.resources.clear();
        self.image_arenas.clear();
        self.layout.clear();
        self.heap.clear();
    }

    pub fn prepare_layout(&mut self, g: &Arc<Gpu>, graph: &Graph, index: usize) -> Result<()> {
        if self.heap.slots.len() < graph.resources.len() {
            // A descriptor heap reservation stays bound even after timeline retirement.
            // Release every recording, including passes absent from the new graph,
            // before the allocator can reuse the old heap's address for either self.
            for recorder in &self.recorders {
                unsafe {
                    g.dev
                        .reset_command_pool(recorder.pool, vk::CommandPoolResetFlags::empty())?;
                }
            }
            // Streaming changes the resource count near every upload. Grow in tiers so
            // adding one page does not replace the slot's hardware heap each time.
            let needed = graph.resources.len();
            let capacity = needed.checked_next_power_of_two().unwrap_or(needed);
            self.heap = Heap::new(g, capacity, index).or_else(|err| {
                if capacity == needed {
                    Err(err)
                } else {
                    Heap::new(g, needed, index)
                }
            })?;
        }
        self.bind_layout(graph);
        Ok(())
    }

    fn bind_layout(&mut self, graph: &Graph) {
        let bindings = graph.resources.iter().enumerate().map(|(i, (name, _))| {
            (
                name.as_str(),
                graph.scratch_owners.get(&Resource(i)).copied(),
            )
        });
        let prefix = self
            .layout
            .iter()
            .zip(bindings.clone())
            .take_while(|(key, (name, owner))| key.label == *name && key.owner == *owner)
            .count();
        if prefix == self.layout.len() && prefix == graph.resources.len() {
            return;
        }

        // An inserted pass may shift every following descriptor index. Rebind by identity
        // before checking Vulkan usage, storage shape, and byte range in Backend::prepare.
        let mut available: HashMap<_, _> = self
            .layout
            .drain(prefix..)
            .zip(self.resources.drain(prefix..))
            .collect();
        let mut occurrences = HashMap::new();
        // Count duplicate names in the retained prefix so suffix identities remain stable.
        for binding in bindings.clone().take(prefix) {
            *occurrences.entry(binding).or_insert(0) += 1;
        }
        for (name, owner) in bindings.skip(prefix) {
            let next = occurrences.entry((name, owner)).or_insert(0);
            let key = BindingKey {
                label: name.into(),
                owner,
                occurrence: *next,
            };
            *next += 1;
            let item = available.remove(&key).unwrap_or(Physical::Vacant);
            self.resources.push(item);
            self.layout.push(key);
        }
        self.heap.slots[prefix..].fill(None);
    }
}

impl Drop for FrameSlot {
    fn drop(&mut self) {
        if !self.query_pool.is_null() {
            unsafe {
                self.gpu.dev.destroy_query_pool(self.query_pool, None);
            }
        }
    }
}

pub(super) fn memory_pressure(error: &anyhow::Error) -> bool {
    error.is::<memory::BudgetExceeded>()
        || matches!(
            error.downcast_ref::<vk::ErrorCode>(),
            Some(&vk::ErrorCode::OUT_OF_DEVICE_MEMORY | &vk::ErrorCode::OUT_OF_HOST_MEMORY)
        )
}
