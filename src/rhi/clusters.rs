//! Native `VK_NV_cluster_acceleration_structure` storage for triangle CLAS, cluster templates,
//! template instantiations, single/multi Cluster BLAS, and `MOVE_OBJECTS` compaction.
//! Build scratch is pooled per frame slot via `FrameSlot::as_scratch`.
use super::*;
use vk::NvClusterAccelerationStructureExtensionDeviceCommands;

pub(super) struct Allocation {
    pub shape: AccelerationShape,
    pub address: u64,
    pub versions: Option<Arc<Buffer>>,
    pub scratch_size: u64,
    pub scratch_alignment: u64,
    stride: u32,
    layout: Vec<std::sync::Weak<[u8]>>,
    generation: u32,
    frame_token: u32,
    storage: Buffer,
    destination: Option<Buffer>,
}

fn with_input<T>(
    shape: AccelerationShape,
    call: impl FnOnce(&vk::ClusterAccelerationStructureInputInfoNV) -> T,
) -> T {
    use vk::ClusterAccelerationStructureOpModeNV as Mode;
    use vk::ClusterAccelerationStructureOpTypeNV as Op;
    let mut triangles = vk::ClusterAccelerationStructureTriangleClusterInputNV::default();
    let mut bottom = vk::ClusterAccelerationStructureClustersBottomLevelInputNV::default();
    let mut info = vk::ClusterAccelerationStructureInputInfoNV {
        flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
        ..Default::default()
    };
    match shape {
        AccelerationShape::TriangleClusters {
            count,
            vertices,
            triangles: faces,
            options,
        } => {
            triangles.vertex_format = vk::Format::R32G32B32_SFLOAT;
            triangles.max_cluster_unique_geometry_count = 1;
            triangles.max_cluster_triangle_count = 64;
            triangles.max_cluster_vertex_count = 64;
            triangles.max_total_triangle_count = faces;
            triangles.max_total_vertex_count = vertices;
            triangles.min_position_truncate_bit_count = u32::from(options.position_truncate_bits);
            info.max_acceleration_structure_count = count;
            info.flags = if options.fast_build {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
            } else {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            };
            info.op_type = Op::BUILD_TRIANGLE_CLUSTER;
            info.op_mode = if options.implicit {
                Mode::IMPLICIT_DESTINATIONS
            } else {
                Mode::EXPLICIT_DESTINATIONS
            };
            info.op_input.triangle_clusters = &mut triangles;
        }
        AccelerationShape::TriangleClusterTemplates {
            count,
            vertices,
            triangles: faces,
            position_truncate_bits,
            implicit,
        } => {
            triangles.vertex_format = vk::Format::R32G32B32_SFLOAT;
            triangles.max_cluster_unique_geometry_count = 1;
            triangles.max_cluster_triangle_count = 64;
            triangles.max_cluster_vertex_count = 64;
            triangles.max_total_triangle_count = faces;
            triangles.max_total_vertex_count = vertices;
            triangles.min_position_truncate_bit_count = u32::from(position_truncate_bits);
            info.max_acceleration_structure_count = count;
            info.flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
            info.op_type = Op::BUILD_TRIANGLE_CLUSTER_TEMPLATE;
            info.op_mode = if implicit {
                Mode::IMPLICIT_DESTINATIONS
            } else {
                Mode::EXPLICIT_DESTINATIONS
            };
            info.op_input.triangle_clusters = &mut triangles;
        }
        AccelerationShape::InstantiatedClusters {
            count,
            vertices,
            triangles: faces,
            options,
        } => {
            triangles.vertex_format = vk::Format::R32G32B32_SFLOAT;
            triangles.max_cluster_unique_geometry_count = 1;
            triangles.max_cluster_triangle_count = 64;
            triangles.max_cluster_vertex_count = 64;
            triangles.max_total_triangle_count = faces;
            triangles.max_total_vertex_count = vertices;
            triangles.min_position_truncate_bit_count = u32::from(options.position_truncate_bits);
            info.max_acceleration_structure_count = count;
            info.flags = if options.fast_build {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
            } else {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            };
            info.op_type = Op::INSTANTIATE_TRIANGLE_CLUSTER;
            info.op_mode = if options.implicit {
                Mode::IMPLICIT_DESTINATIONS
            } else {
                Mode::EXPLICIT_DESTINATIONS
            };
            info.op_input.triangle_clusters = &mut triangles;
        }
        AccelerationShape::ClusterBottom {
            count,
            bottom_count,
            max_per_bottom,
            fast_build,
        } => {
            bottom.max_total_cluster_count = count;
            bottom.max_cluster_count_per_acceleration_structure = max_per_bottom;
            info.max_acceleration_structure_count = bottom_count;
            info.flags = if fast_build {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
            } else {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            };
            info.op_type = Op::BUILD_CLUSTERS_BOTTOM_LEVEL;
            info.op_mode = Mode::EXPLICIT_DESTINATIONS;
            info.op_input.clusters_bottom_level = &mut bottom;
        }
        _ => unreachable!(),
    }
    call(&info)
}

fn with_move_input<T>(
    shape: AccelerationShape,
    max_moved_bytes: u64,
    call: impl FnOnce(&vk::ClusterAccelerationStructureInputInfoNV) -> T,
) -> T {
    use vk::ClusterAccelerationStructureOpModeNV as Mode;
    use vk::ClusterAccelerationStructureOpTypeNV as Op;
    use vk::ClusterAccelerationStructureTypeNV as Kind;
    let (kind, count, implicit) = match shape {
        AccelerationShape::TriangleClusters { count, options, .. }
        | AccelerationShape::InstantiatedClusters { count, options, .. } => {
            (Kind::TRIANGLE_CLUSTER, count, options.implicit)
        }
        AccelerationShape::TriangleClusterTemplates {
            count, implicit, ..
        } => (Kind::TRIANGLE_CLUSTER_TEMPLATE, count, implicit),
        AccelerationShape::ClusterBottom { bottom_count, .. } => {
            (Kind::CLUSTERS_BOTTOM_LEVEL, bottom_count, false)
        }
        _ => unreachable!(),
    };
    let mut move_in = vk::ClusterAccelerationStructureMoveObjectsInputNV {
        type_: kind,
        no_move_overlap: vk::TRUE,
        max_moved_bytes,
        ..Default::default()
    };
    let mut info = vk::ClusterAccelerationStructureInputInfoNV {
        max_acceleration_structure_count: count,
        op_type: Op::MOVE_OBJECTS,
        op_mode: if implicit {
            Mode::IMPLICIT_DESTINATIONS
        } else {
            Mode::EXPLICIT_DESTINATIONS
        },
        ..Default::default()
    };
    info.op_input.move_objects = &mut move_in;
    call(&info)
}

pub(super) struct RecordArgs {
    pub active_shape: AccelerationShape,
    pub inputs: u64,
    pub count: u64,
    pub addresses: u64,
    pub scratch_address: u64,
}

impl Allocation {
    pub fn new(g: &Arc<Gpu>, shape: AccelerationShape, tag: Purpose<'_>) -> Result<Self> {
        let props = g
            .ray
            .as_ref()
            .and_then(|r| r.clusters.as_ref())
            .context("Mega Geometry requires VK_NV_cluster_acceleration_structure")?;
        ensure!(
            props.max_vertices_per_cluster >= 64 && props.max_triangles_per_cluster >= 64,
            "64-element meshlets exceed CLAS limits"
        );
        // Implicit triangle cluster templates / instantiations size storage by cluster count on
        // current drivers; size storage and scratch for the per-cluster 64v/64t upper bound so
        // drifting average vertex/triangle densities never force redundant reallocations while
        // `count` remains within capacity.
        let shape = match shape {
            AccelerationShape::TriangleClusterTemplates {
                count,
                vertices,
                triangles,
                position_truncate_bits,
                implicit: true,
            } => AccelerationShape::TriangleClusterTemplates {
                count,
                vertices: vertices.max(count.saturating_mul(64)),
                triangles: triangles.max(count.saturating_mul(64)),
                position_truncate_bits,
                implicit: true,
            },
            AccelerationShape::InstantiatedClusters {
                count,
                vertices,
                triangles,
                options,
            } if options.implicit => AccelerationShape::InstantiatedClusters {
                count,
                vertices: vertices.max(count.saturating_mul(64)),
                triangles: triangles.max(count.saturating_mul(64)),
                options,
            },
            other => other,
        };
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            with_input(shape, |input| {
                g.dev
                    .get_cluster_acceleration_structure_build_sizes_nv(input, &mut sizes)
            })
        };
        let align = u64::from(match shape {
            AccelerationShape::ClusterBottom { .. } => props.cluster_bottom_level_byte_alignment,
            AccelerationShape::TriangleClusterTemplates { .. } => {
                props.cluster_template_byte_alignment
            }
            _ => props.cluster_byte_alignment,
        })
        .max(1);
        let scratch_align = u64::from(props.cluster_scratch_byte_alignment).max(1);
        ensure!(
            sizes.acceleration_structure_size > 0,
            "driver returned empty cluster allocation"
        );
        let (result_bytes, stride, versions) = match shape {
            AccelerationShape::ClusterBottom {
                bottom_count,
                max_per_bottom,
                fast_build,
                ..
            } => {
                if bottom_count <= 1 {
                    (sizes.acceleration_structure_size, 0, None)
                } else {
                    let mut one = vk::AccelerationStructureBuildSizesInfoKHR::default();
                    unsafe {
                        with_input(
                            AccelerationShape::ClusterBottom {
                                count: max_per_bottom,
                                bottom_count: 1,
                                max_per_bottom,
                                fast_build,
                            },
                            |input| {
                                g.dev.get_cluster_acceleration_structure_build_sizes_nv(
                                    input, &mut one,
                                )
                            },
                        );
                    }
                    let stride =
                        u32::try_from(one.acceleration_structure_size.next_multiple_of(align))?;
                    ensure!(stride > 0, "driver returned an empty CBLAS stride");
                    (u64::from(stride) * u64::from(bottom_count), stride, None)
                }
            }
            _ if shape.is_implicit() => (sizes.acceleration_structure_size, 0, None),
            AccelerationShape::TriangleClusters { count, options, .. } => {
                // Explicit destinations must each accommodate a worst-case 64v/64t meshlet.
                let mut one = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe {
                    with_input(
                        AccelerationShape::TriangleClusters {
                            count: 1,
                            vertices: 64,
                            triangles: 64,
                            options,
                        },
                        |input| {
                            g.dev
                                .get_cluster_acceleration_structure_build_sizes_nv(input, &mut one)
                        },
                    );
                }
                let stride =
                    u32::try_from(one.acceleration_structure_size.next_multiple_of(align))?;
                ensure!(stride > 0, "driver returned an empty CLAS stride");
                let mut versions = Buffer::new(
                    g,
                    u64::from(count) * 32,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    true,
                    Purpose {
                        class: Class::Acceleration,
                        ..tag
                    },
                )?;
                versions.mapped(|p| {
                    p.fill(0);
                    Ok(())
                })?;
                (
                    u64::from(stride) * u64::from(count),
                    stride,
                    Some(Arc::new(versions)),
                )
            }
            AccelerationShape::TriangleClusterTemplates {
                count,
                position_truncate_bits,
                ..
            } => {
                let mut one = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe {
                    with_input(
                        AccelerationShape::TriangleClusterTemplates {
                            count: 1,
                            vertices: 64,
                            triangles: 64,
                            position_truncate_bits,
                            implicit: false,
                        },
                        |input| {
                            g.dev
                                .get_cluster_acceleration_structure_build_sizes_nv(input, &mut one)
                        },
                    );
                }
                let stride =
                    u32::try_from(one.acceleration_structure_size.next_multiple_of(align))?;
                ensure!(stride > 0, "driver returned an empty CLAS template stride");
                let mut versions = Buffer::new(
                    g,
                    u64::from(count) * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    true,
                    Purpose {
                        class: Class::Acceleration,
                        ..tag
                    },
                )?;
                versions.mapped(|p| {
                    p.fill(0);
                    Ok(())
                })?;
                (
                    u64::from(stride) * u64::from(count),
                    stride,
                    Some(Arc::new(versions)),
                )
            }
            AccelerationShape::InstantiatedClusters { count, options, .. } => {
                let mut one = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe {
                    with_input(
                        AccelerationShape::InstantiatedClusters {
                            count: 1,
                            vertices: 64,
                            triangles: 64,
                            options,
                        },
                        |input| {
                            g.dev
                                .get_cluster_acceleration_structure_build_sizes_nv(input, &mut one)
                        },
                    );
                }
                let stride =
                    u32::try_from(one.acceleration_structure_size.next_multiple_of(align))?;
                ensure!(
                    stride > 0,
                    "driver returned an empty instantiated CLAS stride"
                );
                (u64::from(stride) * u64::from(count), stride, None)
            }
            _ => unreachable!(),
        };
        let storage = Buffer::device(
            g,
            result_bytes
                .checked_add(align - 1)
                .context("CLAS storage overflow")?,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            Purpose {
                class: Class::Acceleration,
                ..tag
            },
        )?;
        let address = storage.address.next_multiple_of(align);
        let mut move_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            with_move_input(shape, result_bytes, |input| {
                g.dev
                    .get_cluster_acceleration_structure_build_sizes_nv(input, &mut move_sizes)
            });
        }
        let scratch_size = sizes
            .build_scratch_size
            .max(sizes.update_scratch_size)
            .max(move_sizes.update_scratch_size)
            .max(move_sizes.build_scratch_size)
            .max(16);
        let destination = match shape {
            AccelerationShape::ClusterBottom { bottom_count, .. } => {
                let n = bottom_count.max(1);
                let mut dst = Buffer::new(
                    g,
                    u64::from(n) * 8,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                    true,
                    Purpose {
                        class: Class::Acceleration,
                        ..tag
                    },
                )?;
                dst.mapped(|data| {
                    for i in 0..n {
                        let a = address + u64::from(i) * u64::from(stride);
                        let off = i as usize * 8;
                        data[off..off + 8].copy_from_slice(&a.to_ne_bytes());
                    }
                    Ok(())
                })?;
                Some(dst)
            }
            _ => None,
        };
        Ok(Self {
            shape,
            address,
            storage,
            scratch_size,
            scratch_alignment: scratch_align,
            destination,
            stride,
            versions,
            layout: Vec::new(),
            generation: 0,
            frame_token: 0,
        })
    }

    /// Deterministic device address for bottom-level CBLAS `index` (0 for single CBLAS).
    pub fn bottom_address(&self, index: u32) -> u64 {
        self.address + u64::from(index) * u64::from(self.stride)
    }

    /// A live weak identity prevents address reuse from passing as the same geometry.
    pub fn cache_parameters(&mut self, sources: &[Arc<[u8]>], force: bool) -> Result<[u32; 8]> {
        if force
            || self.generation == 0
            || self.layout.len() != sources.len()
            || self
                .layout
                .iter()
                .zip(sources)
                .any(|(a, b)| !a.ptr_eq(&Arc::downgrade(b)))
        {
            self.generation = self
                .generation
                .checked_add(1)
                .context("CLAS cache generation exhausted")?;
            self.layout = sources.iter().map(Arc::downgrade).collect();
        }
        let prev_token = self.frame_token;
        self.frame_token = self.frame_token.wrapping_add(1);
        if self.frame_token == 0 {
            self.frame_token = 1;
            self.generation = self
                .generation
                .checked_add(1)
                .context("CLAS cache generation exhausted")?;
        }
        Ok([
            self.address as u32,
            (self.address >> 32) as u32,
            self.stride,
            self.generation,
            self.frame_token,
            prev_token,
            0,
            0,
        ])
    }

    pub unsafe fn record(&self, g: &Gpu, cmd: vk::CommandBuffer, args: RecordArgs) {
        let RecordArgs {
            active_shape,
            inputs,
            count,
            addresses,
            scratch_address,
        } = args;
        let region = |device_address, stride, size| vk::StridedDeviceAddressRegionKHR {
            device_address,
            stride,
            size,
        };
        // Exact C ABI sizes per vulkan_core.h (vulkanalia-sys moves bitfields to the tail).
        let (rec_stride, n, dest, implicit_dst) = match active_shape {
            AccelerationShape::ClusterBottom { bottom_count, .. } => (
                16u64,
                u64::from(bottom_count.max(1)),
                self.destination.as_ref().unwrap().address,
                0,
            ),
            AccelerationShape::TriangleClusters {
                count: c, options, ..
            } => (
                64u64,
                u64::from(c),
                addresses,
                if options.implicit { self.address } else { 0 },
            ),
            AccelerationShape::TriangleClusterTemplates {
                count: c, implicit, ..
            } => (
                72u64,
                u64::from(c),
                addresses,
                if implicit { self.address } else { 0 },
            ),
            AccelerationShape::InstantiatedClusters {
                count: c, options, ..
            } => (
                32u64,
                u64::from(c),
                addresses,
                if options.implicit { self.address } else { 0 },
            ),
            _ => unreachable!(),
        };
        with_input(active_shape, |input| {
            g.dev.cmd_build_cluster_acceleration_structure_indirect_nv(
                cmd,
                &vk::ClusterAccelerationStructureCommandsInfoNV {
                    input: *input,
                    dst_implicit_data: implicit_dst,
                    scratch_data: scratch_address,
                    dst_addresses_array: region(dest, 8, 8 * n),
                    src_infos_array: region(inputs, rec_stride, rec_stride * n),
                    src_infos_count: count,
                    ..Default::default()
                },
            )
        });
    }

    pub unsafe fn record_move(&self, g: &Gpu, cmd: vk::CommandBuffer, args: RecordArgs) {
        let RecordArgs {
            active_shape,
            inputs,
            count,
            addresses,
            scratch_address,
        } = args;
        let region = |device_address, stride, size| vk::StridedDeviceAddressRegionKHR {
            device_address,
            stride,
            size,
        };
        let n = match active_shape {
            AccelerationShape::ClusterBottom { bottom_count, .. } => u64::from(bottom_count.max(1)),
            _ => u64::from(active_shape.count()),
        };
        let rec_stride =
            std::mem::size_of::<vk::ClusterAccelerationStructureMoveObjectsInfoNV>() as u64;
        let implicit_dst = if active_shape.is_implicit() {
            self.address
        } else {
            0
        };
        let dest = match &self.destination {
            Some(d) => d.address,
            None => addresses,
        };
        with_move_input(active_shape, self.storage.size, |input| {
            g.dev.cmd_build_cluster_acceleration_structure_indirect_nv(
                cmd,
                &vk::ClusterAccelerationStructureCommandsInfoNV {
                    input: *input,
                    dst_implicit_data: implicit_dst,
                    scratch_data: scratch_address,
                    dst_addresses_array: region(dest, 8, 8 * n),
                    src_infos_array: region(inputs, rec_stride, rec_stride * n),
                    src_infos_count: count,
                    ..Default::default()
                },
            )
        });
    }

    pub fn allocations(&self) -> impl Iterator<Item = &AllocationInfo> {
        std::iter::once(&self.storage.allocation)
            .chain(self.destination.iter().map(|b| &b.allocation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdg::{
        AccelerationShape, Access, ClusterBuildOptions, Dispatch, Graph, Op, PassPhase,
        RayInstance, Shader, Storage,
    };

    #[test]
    #[ignore = "requires VK_NV_cluster_acceleration_structure and VK_NV_partitioned_acceleration_structure"]
    fn hardware_templates_instantiate_move_multi_cblas_and_ptlas() -> Result<()> {
        let mut backend = Backend::open()?;
        let caps = backend.ray_capabilities();
        ensure!(
            caps.clusters && caps.partitioned_tlas,
            "GPU must expose VK_NV_cluster_acceleration_structure and VK_NV_partitioned_acceleration_structure"
        );
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;

        // Run two frames: frame 0 performs initial PTLAS WRITE_INSTANCE; frame 1 moves
        // instance 1 in GLOBAL_PARTITION to verify incremental PTLAS UPDATE/WRITE in-place.
        for frame in 0..2u32 {
            let mut g = Graph::new([24, 1]);
            // Single 2-triangle quad cluster template (4 vertices, 2 triangles).
            let desc: [u32; 8] = [0, 2, 4, 0, 0, 0, 0, 0];
            // Local 8-bit indices for tris (0,1,2) and (0,2,3) packed into 2 u32 words.
            let local_idx: [u32; 2] = [
                u32::from_le_bytes([0, 1, 2, 0]),
                u32::from_le_bytes([2, 3, 0, 0]),
            ];
            let remap: [u32; 4] = [0, 1, 2, 3];
            // 2 instantiated clusters -> 2 bottoms (1 cluster each).
            let jobs: [[u32; 4]; 2] = [[0, 0, 0, 0], [1, 0, 4, 0]];
            let bottoms: [[u32; 4]; 2] = [[0, 1, 0, 0], [1, 1, 0, 0]];
            // RayVertex = [float4 posU, float4 normV] (32 bytes per vertex).
            let quad_verts: [[f32; 8]; 4] = [
                [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
                [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            ];
            let v0 = g.input(
                "Quad vertices 0",
                bytemuck::cast_slice(&quad_verts).to_vec(),
            );
            let v1 = g.input(
                "Quad vertices 1",
                bytemuck::cast_slice(&quad_verts).to_vec(),
            );
            let descs_buf = g.input("Template descs", bytemuck::cast_slice(&desc).to_vec());
            let idx_buf = g.input(
                "Template indices",
                bytemuck::cast_slice(&local_idx).to_vec(),
            );
            let remap_buf = g.input("Vertex remap", bytemuck::cast_slice(&remap).to_vec());
            let jobs_buf = g.input("Instantiate jobs", bytemuck::cast_slice(&jobs).to_vec());
            let bottoms_buf = g.input("Bottom descs", bytemuck::cast_slice(&bottoms).to_vec());
            let one_buf = g.input("One count", 1u32.to_ne_bytes().to_vec());
            let two_buf = g.input("Two count", 2u32.to_ne_bytes().to_vec());
            let dummy_v = g.input("Dummy template verts", vec![0u8; 16]);

            let tpl_ptr = g.build_addresses(vec![idx_buf]);
            let tpl_records = g.local_buffer("Template records", 72);
            let tpl_addrs = g.local_buffer("Template addresses", 16);
            let templates = g.resource(
                "Test cluster templates",
                Storage::Acceleration(AccelerationShape::TriangleClusterTemplates {
                    count: 1,
                    vertices: 4,
                    triangles: 2,
                    position_truncate_bits: 8,
                    implicit: true,
                }),
            );
            g.pass_in(
                PassPhase::Lighting,
                "Prepare test templates",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(include_bytes!(concat!(
                            env!("OUT_DIR"),
                            "/skinned_templates.comp.spv"
                        ))),
                        bindings: vec![
                            (descs_buf, Access::ComputeRead),
                            (tpl_ptr, Access::ComputeRead),
                            (tpl_records, Access::ComputeWrite),
                        ],
                        push: 1u32.to_ne_bytes().to_vec(),
                    },
                    groups: [1, 1, 1],
                },
            );
            g.pass(
                "Build test templates",
                Op::BuildClusters {
                    records: tpl_records,
                    count: one_buf,
                    vertices: dummy_v,
                    indices: idx_buf,
                    addresses: tpl_addrs,
                    output: templates,
                    implicit: true,
                },
            );

            let surf_ptrs = g.address_slice_table(vec![v0.into(), v1.into()]);
            let inst_verts = g.local_buffer("Instantiated verts", 8 * 12);
            let inst_records = g.local_buffer("Instantiated records", 2 * 32);
            let inst_addrs = g.local_buffer("Instantiated addresses", 2 * 8);
            let moved_addrs = g.local_buffer("Moved addresses", 2 * 8);
            let bottom_records = g.local_buffer("Bottom records", 2 * 16);
            let build_ptr = g.build_addresses(vec![inst_verts, moved_addrs]);

            g.pass_in(
                PassPhase::Lighting,
                "Instantiate prep",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(include_bytes!(concat!(
                            env!("OUT_DIR"),
                            "/skinned_instantiate.comp.spv"
                        ))),
                        bindings: vec![
                            (descs_buf, Access::ComputeRead),
                            (remap_buf, Access::ComputeRead),
                            (jobs_buf, Access::ComputeRead),
                            (bottoms_buf, Access::ComputeRead),
                            (surf_ptrs, Access::ComputeRead),
                            (tpl_addrs, Access::ComputeRead),
                            (build_ptr, Access::ComputeRead),
                            (inst_verts, Access::ComputeWrite),
                            (inst_records, Access::ComputeWrite),
                            (bottom_records, Access::ComputeWrite),
                        ],
                        push: bytemuck::bytes_of(&[2u32, 2u32]).to_vec(),
                    },
                    groups: [1, 1, 1],
                },
            );

            let inst_shape = AccelerationShape::InstantiatedClusters {
                count: 2,
                vertices: 8,
                triangles: 4,
                options: ClusterBuildOptions {
                    position_truncate_bits: 8,
                    implicit: true,
                    fast_build: false,
                },
            };
            let instantiated =
                g.resource("Test instantiated CLAS", Storage::Acceleration(inst_shape));
            g.pass(
                "Instantiate test CLAS",
                Op::InstantiateClusters {
                    records: inst_records,
                    count: two_buf,
                    vertices: inst_verts,
                    templates,
                    addresses: inst_addrs,
                    output: instantiated,
                    implicit: true,
                },
            );

            // Exercise MOVE_OBJECTS from instantiated -> moved_clas using inst_addrs as 8-byte MoveObjectsInfoNV records.
            let moved = g.resource("Test moved CLAS", Storage::Acceleration(inst_shape));
            g.pass(
                "Move test CLAS",
                Op::MoveClusters {
                    records: inst_addrs,
                    count: two_buf,
                    src: instantiated,
                    addresses: moved_addrs,
                    output: moved,
                    implicit: true,
                },
            );

            // Build 2-bottom Multi-CBLAS from the moved cluster addresses.
            let cblas = g.resource(
                "Test multi CBLAS",
                Storage::Acceleration(AccelerationShape::multi_cluster_bottom(2, 2, 1, false)),
            );
            g.pass(
                "Build test multi CBLAS",
                Op::BuildClusterBottom {
                    record: bottom_records,
                    count: Some(two_buf),
                    addresses: moved_addrs,
                    clusters: moved,
                    extra_clusters: None,
                    output: cblas,
                },
            );

            // Build PartitionedInstances (PTLAS) referencing both bottoms across Partition 0 & Global Partition.
            let ptlas = g.resource(
                "Test PTLAS",
                Storage::Acceleration(AccelerationShape::PartitionedInstances {
                    count: 4,
                    partitions: 2,
                    max_per_partition: 2,
                    max_global: 4,
                }),
            );
            let mut inst0 = RayInstance::new(
                cblas,
                [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                0,
            );
            inst0.blas_index = 0;
            inst0.mask = 0x03;
            inst0.partition = 0;
            let x1 = 3.0 + frame as f32 * 4.0;
            let mut inst1 = RayInstance::new(
                cblas,
                [1.0, 0.0, 0.0, x1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                1,
            );
            inst1.blas_index = 1;
            inst1.mask = 0x03;
            inst1.partition = RayInstance::GLOBAL_PARTITION;
            g.pass(
                "Build test PTLAS",
                Op::BuildTlas {
                    instances: vec![inst0, inst1],
                    output: ptlas,
                },
            );

            // Trace live RayQuery shadows through PTLAS -> Multi-CBLAS -> Moved Instantiated CLAS:
            // pixel 0 at (0, 0, -2) is occluded by Partition 0 quad at (0, 0, 0);
            // pixel 1 at (x1, 0, -2) is occluded by Global Partition quad at (x1, 0, 0);
            // pixel 2 at (20, 0, -2) is unoccluded and must receive direct sunlight.
            let mut receivers = [0u32; 24 * 8];
            for (i, x) in [0.0f32, x1, 20.0].into_iter().enumerate() {
                receivers[i * 8] = x.to_bits();
                receivers[i * 8 + 1] = 0.0f32.to_bits();
                receivers[i * 8 + 2] = (-2.0f32).to_bits();
                receivers[i * 8 + 6] = 1.0f32.to_bits(); // +Z normal, lit surface
                receivers[i * 8 + 7] = (i + 1) as u32;
            }
            let surface_buf = g.input(
                "Test shadow receivers",
                bytemuck::cast_slice(&receivers).to_vec(),
            );
            let lamp = [
                f32::from_bits(1),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0, // direction toward +Z (quads sit at z=0 between z=-2 and sun)
                0.0,
                1.0,
                1.0,
                1.0,
                0.0,
            ];
            let lights_buf = g.input("Test sun", bytemuck::cast_slice(&lamp).to_vec());
            // Matches ReSTIR Uniform (224 bytes = 56 words): options=[Uniform(0), 1, 1, 1], viewport=[24, 1, 0, 0], controls=[1, 0, 1, 0].
            let mut cfg_words = [0u32; 56];
            cfg_words[4] = 0; // Sampling::Uniform
            cfg_words[5] = 1; // amount
            cfg_words[6] = 1; // candidates
            cfg_words[7] = 1; // reference_samples
            cfg_words[8] = 24; // width
            cfg_words[9] = 1; // height
            cfg_words[12] = 1.0f32.to_bits(); // exposure
            cfg_words[14] = 1.0f32.to_bits(); // normalization
            cfg_words[35] = (-1i32) as u32; // world_voxel_origin.w = -1 (no split primary sun)
            cfg_words[42] = (-5.0f32).to_bits(); // camera_eye.z = -5 (facing +Z receiver normal)
            cfg_words[43] = 1.0f32.to_bits();
            let config_buf = g.input(
                "Test ReSTIR controls",
                bytemuck::cast_slice(&cfg_words).to_vec(),
            );
            let clock_buf = g.input("Test clock", vec![0u8; 16]);
            let selected_buf = g.input("Test reservoirs", vec![0u8; 24 * 32]);
            let one_h = half::f16::from_f32(1.0).to_bits() as u32;
            let rough_h = half::f16::from_f32(0.8).to_bits() as u32;
            let mut mats = vec![0u32; 24 * 4];
            for i in 0..24 {
                mats[i * 4] = one_h | (one_h << 16);
                mats[i * 4 + 1] = one_h | (rough_h << 16);
            }
            let mats_buf = g.input("Test materials", bytemuck::cast_slice(&mats).to_vec());
            let meta_buf = g.input(
                "Test cluster metadata",
                bytemuck::cast_slice(&[0xffff0000u32, 0, 0, 0, 0xffff0000u32, 0, 0, 0]).to_vec(),
            );
            let view_buf = g.input("Test cluster view", vec![0u8; 256]);
            let sun_mask_buf = g.input("Test sun mask", 1.0f32.to_ne_bytes().to_vec());
            let raw_sun_out = g.resource(
                "Test raw sun shadow",
                Storage::Buffer {
                    bytes: 8,
                    initial: None,
                },
            );
            let raw_out = g.resource(
                "Test shadow output",
                Storage::Buffer {
                    bytes: 24 * 32,
                    initial: None,
                },
            );
            g.pass_in(
                PassPhase::Lighting,
                "Trace PTLAS cluster shadow rays",
                Op::TraceRays {
                    extent: [24, 1],
                    tlas: ptlas,
                    blases: vec![cblas],
                    program: Dispatch {
                        shader: Shader::ClusterRays(
                            include_bytes!(concat!(env!("OUT_DIR"), "/mega_shadow.rgen.spv")),
                            include_bytes!(concat!(env!("OUT_DIR"), "/mega_shadow.rmiss.spv")),
                            include_bytes!(concat!(env!("OUT_DIR"), "/mega_shadow.rahit.spv")),
                            include_bytes!(concat!(env!("OUT_DIR"), "/opaque_shadow.rchit.spv")),
                        ),
                        bindings: vec![
                            (surface_buf, Access::RayRead),
                            (lights_buf, Access::RayRead),
                            (config_buf, Access::RayRead),
                            (clock_buf, Access::RayRead),
                            (selected_buf, Access::RayRead),
                            (raw_out, Access::RayWrite),
                            (mats_buf, Access::RayRead),
                            (meta_buf, Access::RayRead),
                            (view_buf, Access::RayRead),
                            (sun_mask_buf, Access::RayRead),
                            (raw_sun_out, Access::RayWrite),
                        ],
                        // 11 bindings = 44 B; pad 4 B so TLAS u64 aligns to 8-byte offset 48.
                        push: vec![0u8; 4],
                    },
                },
            );
            let submission = FrameSubmission::from_graph(g, FrameResidency::default(), raw_out)?;
            let frame_res = backend.execute(submission, &pool)?;
            let rad = |pixel: usize| {
                let off = pixel * 32;
                f32::from_ne_bytes(frame_res.pixels[off..off + 4].try_into().unwrap())
            };
            ensure!(
                rad(0) == 0.0 && rad(1) == 0.0 && rad(2) > 0.2,
                "frame {frame}: expected pixels 0 & 1 occluded by PTLAS/Multi-CBLAS/Moved-CLAS and pixel 2 lit, got [{}, {}, {}]",
                rad(0),
                rad(1),
                rad(2)
            );
        }
        Ok(())
    }
}
