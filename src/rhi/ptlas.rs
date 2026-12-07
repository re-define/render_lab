//! Native `VK_NV_partitioned_acceleration_structure` (PTLAS) top-level acceleration structure.
//! Splits static world partitions from dynamic global instances and performs incremental in-place
//! updates using `WRITE_INSTANCE`, `UPDATE_INSTANCE`, and `WRITE_PARTITION_TRANSLATION`.
use super::*;
use vk::NvPartitionedAccelerationStructureExtensionDeviceCommands;

/// Logical descriptor of one instance slot tracked by a [`PartitionedTlas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PTLASInstance {
    pub transform: [f32; 12],
    pub instance_id: u32,
    pub mask: u8,
    pub partition: u32,
    pub blas_address: u64,
}

pub(super) struct PartitionedTlas {
    pub shape: AccelerationShape,
    pub address: u64,
    pub scratch_size: u64,
    pub scratch_alignment: u64,
    pub needs_build: bool,
    initialized: bool,
    use_src_for_next: bool,
    storage: Buffer,
    /// Host-visible staging buffer laid out as:
    /// `[u32 op_count | pad | IndirectCommand[2] | WriteInstanceData[cap] | UpdateInstanceData[cap]]`.
    staging: Buffer,
    cmd_offset: u64,
    write_offset: u64,
    update_offset: u64,
    max_instances: u32,
    partition_count: u32,
    max_per_partition: u32,
    max_global: u32,
    prior: Vec<PTLASInstance>,
}

const PTLAS_ALIGN: u64 = 256;

impl PartitionedTlas {
    pub fn new(g: &Arc<Gpu>, shape: AccelerationShape, tag: Purpose<'_>) -> Result<Self> {
        let AccelerationShape::PartitionedInstances {
            count,
            partitions,
            max_per_partition,
            max_global,
        } = shape
        else {
            unreachable!()
        };
        let ray = g
            .ray
            .as_ref()
            .context("PTLAS requires VK_KHR_acceleration_structure")?;
        let props = ray
            .partitioned
            .as_ref()
            .context("PTLAS requires VK_NV_partitioned_acceleration_structure")?;
        let partition_count = partitions.max(1).min(props.max_partition_count);
        let max_instances = count.max(1);
        let max_per_partition = max_per_partition.max(1).min(max_instances);
        let max_global = max_global.min(max_instances);

        let input = Self::make_input(
            max_instances,
            partition_count,
            max_per_partition,
            max_global,
        );
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            g.dev
                .get_partitioned_acceleration_structures_build_sizes_nv(&input, &mut sizes);
        }
        ensure!(
            sizes.acceleration_structure_size > 0,
            "driver returned empty PTLAS size"
        );
        let storage = Buffer::device(
            g,
            sizes
                .acceleration_structure_size
                .checked_add(PTLAS_ALIGN - 1)
                .context("PTLAS storage overflow")?,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            Purpose {
                class: Class::Acceleration,
                ..tag
            },
        )?;
        let address = storage.address.next_multiple_of(PTLAS_ALIGN);
        let scratch_alignment = u64::from(
            ray.acceleration
                .min_acceleration_structure_scratch_offset_alignment,
        )
        .max(PTLAS_ALIGN);
        let scratch_size = sizes
            .build_scratch_size
            .max(sizes.update_scratch_size)
            .max(256);

        let cmd_size =
            std::mem::size_of::<vk::BuildPartitionedAccelerationStructureIndirectCommandNV>()
                as u64;
        let write_size =
            std::mem::size_of::<vk::PartitionedAccelerationStructureWriteInstanceDataNV>() as u64;
        let update_size =
            std::mem::size_of::<vk::PartitionedAccelerationStructureUpdateInstanceDataNV>() as u64;

        let cmd_offset = 16u64;
        let write_offset = (cmd_offset + 2 * cmd_size).next_multiple_of(16);
        let update_offset =
            (write_offset + u64::from(max_instances) * write_size).next_multiple_of(16);
        let total_staging = update_offset + u64::from(max_instances) * update_size;
        let staging = Buffer::new(
            g,
            total_staging,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            false,
            Purpose {
                class: Class::Acceleration,
                ..tag
            },
        )?;

        Ok(Self {
            shape,
            address,
            scratch_size,
            scratch_alignment,
            needs_build: true,
            initialized: false,
            use_src_for_next: false,
            storage,
            staging,
            cmd_offset,
            write_offset,
            update_offset,
            max_instances,
            partition_count,
            max_per_partition,
            max_global,
            prior: Vec::new(),
        })
    }

    fn make_input(
        instance_count: u32,
        partition_count: u32,
        max_per_partition: u32,
        max_global: u32,
    ) -> vk::PartitionedAccelerationStructureInstancesInputNV {
        vk::PartitionedAccelerationStructureInstancesInputNV {
            flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
            instance_count,
            max_instance_per_partition_count: max_per_partition,
            partition_count,
            max_instance_in_global_partition_count: max_global,
            ..Default::default()
        }
    }

    /// Diff the new instance list against the prior PTLAS state and encode only the changed
    /// `WRITE_INSTANCE` / `UPDATE_INSTANCE` records into the staging buffer.
    pub fn prepare(&mut self, next: Vec<PTLASInstance>, blas_changed: &[bool]) -> Result<()> {
        ensure!(
            next.len() <= self.max_instances as usize,
            "PTLAS instance count {} exceeds capacity {}",
            next.len(),
            self.max_instances
        );
        let mut writes: Vec<vk::PartitionedAccelerationStructureWriteInstanceDataNV> = Vec::new();
        let mut updates: Vec<vk::PartitionedAccelerationStructureUpdateInstanceDataNV> = Vec::new();

        let make_write = |index: u32, inst: &PTLASInstance| {
            let mut matrix = [[0.0f32; 4]; 3];
            matrix[0].copy_from_slice(&inst.transform[0..4]);
            matrix[1].copy_from_slice(&inst.transform[4..8]);
            matrix[2].copy_from_slice(&inst.transform[8..12]);
            let part = if inst.partition == RayInstance::GLOBAL_PARTITION {
                vk::PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV
            } else {
                inst.partition.min(self.partition_count - 1)
            };
            vk::PartitionedAccelerationStructureWriteInstanceDataNV {
                transform: vk::TransformMatrixKHR { matrix },
                explicit_aabb: [0.0; 6],
                instance_id: inst.instance_id,
                instance_mask: u32::from(inst.mask),
                instance_contribution_to_hit_group_index: 0,
                instance_flags: vk::PartitionedAccelerationStructureInstanceFlagsNV::empty(),
                instance_index: index,
                partition_index: part,
                acceleration_structure: inst.blas_address,
            }
        };

        if !self.initialized {
            // Initial build populates every active slot and explicitly disables unused trailing slots.
            writes.reserve(self.max_instances as usize);
            for (i, inst) in next.iter().enumerate() {
                writes.push(make_write(i as u32, inst));
            }
            for i in next.len()..self.max_instances as usize {
                writes.push(vk::PartitionedAccelerationStructureWriteInstanceDataNV {
                    instance_index: i as u32,
                    partition_index:
                        vk::PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV,
                    acceleration_structure: 0,
                    ..Default::default()
                });
            }
        } else {
            let shared = self.prior.len().min(next.len());
            for (i, (prev, curr)) in self.prior.iter().zip(&next).enumerate() {
                let changed_blas = blas_changed.get(i).copied().unwrap_or(false);
                if prev.transform != curr.transform
                    || prev.instance_id != curr.instance_id
                    || prev.mask != curr.mask
                    || prev.partition != curr.partition
                {
                    writes.push(make_write(i as u32, curr));
                } else if changed_blas || prev.blas_address != curr.blas_address {
                    updates.push(vk::PartitionedAccelerationStructureUpdateInstanceDataNV {
                        instance_index: i as u32,
                        instance_contribution_to_hit_group_index: 0,
                        acceleration_structure: curr.blas_address,
                    });
                }
            }
            for (i, inst) in next.iter().enumerate().skip(shared) {
                writes.push(make_write(i as u32, inst));
            }
            for i in next.len()..self.prior.len() {
                // Disable retired instances by setting acceleration_structure = 0.
                writes.push(vk::PartitionedAccelerationStructureWriteInstanceDataNV {
                    instance_index: i as u32,
                    partition_index:
                        vk::PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV,
                    acceleration_structure: 0,
                    ..Default::default()
                });
            }
        }

        if writes.is_empty() && updates.is_empty() {
            self.needs_build = false;
            return Ok(());
        }

        let base = self.staging.address;
        let write_stride =
            std::mem::size_of::<vk::PartitionedAccelerationStructureWriteInstanceDataNV>() as u64;
        let update_stride =
            std::mem::size_of::<vk::PartitionedAccelerationStructureUpdateInstanceDataNV>() as u64;
        let mut cmds = [vk::BuildPartitionedAccelerationStructureIndirectCommandNV::default(); 2];
        let mut op_count = 0u32;
        if !writes.is_empty() {
            cmds[op_count as usize] = vk::BuildPartitionedAccelerationStructureIndirectCommandNV {
                op_type: vk::PartitionedAccelerationStructureOpTypeNV::WRITE_INSTANCE,
                arg_count: writes.len() as u32,
                arg_data: vk::StridedDeviceAddressNV {
                    start_address: base + self.write_offset,
                    stride_in_bytes: write_stride,
                },
            };
            op_count += 1;
        }
        if !updates.is_empty() {
            cmds[op_count as usize] = vk::BuildPartitionedAccelerationStructureIndirectCommandNV {
                op_type: vk::PartitionedAccelerationStructureOpTypeNV::UPDATE_INSTANCE,
                arg_count: updates.len() as u32,
                arg_data: vk::StridedDeviceAddressNV {
                    start_address: base + self.update_offset,
                    stride_in_bytes: update_stride,
                },
            };
            op_count += 1;
        }

        let cmd_bytes_len = op_count as usize
            * std::mem::size_of::<vk::BuildPartitionedAccelerationStructureIndirectCommandNV>();
        let write_bytes_len = writes.len() * write_stride as usize;
        let update_bytes_len = updates.len() * update_stride as usize;
        let cmd_off = self.cmd_offset as usize;
        let write_off = self.write_offset as usize;
        let update_off = self.update_offset as usize;
        self.staging.mapped(|dst| {
            dst[0..4].copy_from_slice(&op_count.to_ne_bytes());
            if cmd_bytes_len > 0 {
                let src = unsafe {
                    std::slice::from_raw_parts(cmds.as_ptr().cast::<u8>(), cmd_bytes_len)
                };
                dst[cmd_off..cmd_off + cmd_bytes_len].copy_from_slice(src);
            }
            if write_bytes_len > 0 {
                let src = unsafe {
                    std::slice::from_raw_parts(writes.as_ptr().cast::<u8>(), write_bytes_len)
                };
                dst[write_off..write_off + write_bytes_len].copy_from_slice(src);
            }
            if update_bytes_len > 0 {
                let src = unsafe {
                    std::slice::from_raw_parts(updates.as_ptr().cast::<u8>(), update_bytes_len)
                };
                dst[update_off..update_off + update_bytes_len].copy_from_slice(src);
            }
            Ok(())
        })?;

        self.prior = next;
        self.use_src_for_next = self.initialized;
        self.initialized = true;
        self.needs_build = true;
        Ok(())
    }

    pub fn is_update(&self) -> bool {
        self.use_src_for_next
    }

    pub unsafe fn record(&self, g: &Gpu, cmd: vk::CommandBuffer, scratch_address: u64) {
        if !self.needs_build {
            return;
        }
        let info = vk::BuildPartitionedAccelerationStructureInfoNV {
            input: Self::make_input(
                self.max_instances,
                self.partition_count,
                self.max_per_partition,
                self.max_global,
            ),
            src_acceleration_structure_data: if self.use_src_for_next {
                self.address
            } else {
                0
            },
            dst_acceleration_structure_data: self.address,
            scratch_data: scratch_address,
            src_infos: self.staging.address + self.cmd_offset,
            src_infos_count: self.staging.address,
            ..Default::default()
        };
        g.dev
            .cmd_build_partitioned_acceleration_structures_nv(cmd, &info);
    }

    pub fn allocations(&self) -> impl Iterator<Item = &AllocationInfo> {
        [&self.storage.allocation, &self.staging.allocation].into_iter()
    }
}
