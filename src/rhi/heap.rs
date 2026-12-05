//! Per-slot VK_EXT_descriptor_heap allocation and cached resource descriptor writes.
use super::*;
use vulkanalia::vk::ExtDescriptorHeapExtensionDeviceCommands;

pub(super) struct Heap {
    pub(super) _buffer: Buffer,
    pub(super) bind: vk::BindHeapInfoEXT,
    pub(super) stride: u32,
    pub(super) slots: Vec<Option<HeapBinding>>,
    pending: Vec<usize>,
    base: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HeapBinding {
    Buffer(u64, u64),
    Image {
        raw: vk::Image,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_mip: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
        view_type: vk::ImageViewType,
        storage: bool,
    },
}

impl Heap {
    pub(super) fn new(g: &Arc<Gpu>, count: usize, slot: usize) -> Result<Self> {
        let h = g.heap;
        let descriptor_align = h
            .buffer_descriptor_alignment
            .max(h.image_descriptor_alignment);
        let align = h.resource_heap_alignment.max(descriptor_align);
        let stride = h
            .buffer_descriptor_size
            .max(h.image_descriptor_size)
            .next_multiple_of(descriptor_align);
        let reserved = (stride * count as u64).next_multiple_of(align);
        let size = reserved + h.min_resource_heap_reserved_range;
        ensure!(
            size <= h.max_resource_heap_size,
            "descriptor heap capacity exceeded"
        );
        let buffer = Buffer::new(
            g,
            size + align,
            vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT,
            true,
            Purpose {
                slot: Some(slot),
                ..Class::Infrastructure.named("Resource descriptor heap")
            },
        )?;
        let address = buffer.address.next_multiple_of(align);
        let base = (address - buffer.address) as usize;
        let bind = vk::BindHeapInfoEXT {
            heap_range: vk::DeviceAddressRangeEXT { address, size },
            reserved_range_offset: if h.min_resource_heap_reserved_range == 0 {
                0
            } else {
                reserved
            },
            reserved_range_size: h.min_resource_heap_reserved_range,
            ..Default::default()
        };
        Ok(Self {
            _buffer: buffer,
            bind,
            stride: stride.try_into()?,
            slots: vec![None; count],
            pending: Vec::new(),
            base,
        })
    }

    pub(super) fn clear(&mut self) {
        self.slots.fill(None);
        self.pending.clear();
    }

    pub(super) fn write(&mut self, r: usize, buf: &Buffer, bytes: u64) {
        debug_assert!(bytes <= buf.size);
        self.write_address_range(r, buf.address, bytes);
    }

    pub(super) fn write_address_range(&mut self, r: usize, address: u64, bytes: u64) {
        let binding = HeapBinding::Buffer(address, bytes);
        if self.slots[r] == Some(binding) {
            return;
        }
        self.slots[r] = Some(binding);
        self.pending.push(r);
    }
}

#[derive(Clone, Copy)]
pub(super) struct ImageViewDesc {
    pub raw: vk::Image,
    pub format: vk::Format,
    pub view_type: vk::ImageViewType,
    pub range: vk::ImageSubresourceRange,
}

impl Heap {
    pub(super) fn write_image(&mut self, r: usize, image: &Image, storage: bool) {
        self.write_image_view(
            r,
            ImageViewDesc {
                raw: image.raw,
                format: image.format,
                view_type: image.view_type,
                range: image.range,
            },
            storage,
        );
    }

    pub(super) fn write_image_view(&mut self, r: usize, desc: ImageViewDesc, storage: bool) {
        let binding = HeapBinding::Image {
            raw: desc.raw,
            format: desc.format,
            aspect: desc.range.aspect_mask,
            base_mip: desc.range.base_mip_level,
            level_count: desc.range.level_count,
            base_layer: desc.range.base_array_layer,
            layer_count: desc.range.layer_count,
            view_type: desc.view_type,
            storage,
        };
        if self.slots[r] == Some(binding) {
            return;
        }
        self.slots[r] = Some(binding);
        self.pending.push(r);
    }

    /// Flush all queued descriptor changes to the heap buffer in one batched Vulkan call.
    pub(super) fn flush(&mut self, g: &Gpu) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        self.pending.sort_unstable();
        self.pending.dedup();
        self.pending.retain(|&r| self.slots[r].is_some());
        if self.pending.is_empty() {
            return Ok(());
        }
        let mut buf_count = 0usize;
        let mut img_count = 0usize;
        for &r in &self.pending {
            match self.slots[r].unwrap() {
                HeapBinding::Buffer(..) => buf_count += 1,
                HeapBinding::Image { .. } => img_count += 1,
            }
        }
        let mut ranges = Vec::with_capacity(buf_count);
        let mut views = Vec::with_capacity(img_count);
        let mut images = Vec::with_capacity(img_count);
        for &r in &self.pending {
            match self.slots[r].unwrap() {
                HeapBinding::Buffer(address, size) => {
                    ranges.push(vk::DeviceAddressRangeEXT { address, size });
                }
                HeapBinding::Image {
                    raw,
                    format,
                    aspect,
                    base_mip,
                    level_count,
                    base_layer,
                    layer_count,
                    view_type,
                    ..
                } => {
                    views.push(
                        vk::ImageViewCreateInfo::builder()
                            .image(raw)
                            .view_type(view_type)
                            .format(format)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: aspect,
                                base_mip_level: base_mip,
                                level_count,
                                base_array_layer: base_layer,
                                layer_count,
                            })
                            .build(),
                    );
                }
            }
        }
        let mut view_idx = 0usize;
        for &r in &self.pending {
            if let HeapBinding::Image { storage, .. } = self.slots[r].unwrap() {
                let layout = if storage {
                    vk::ImageLayout::GENERAL
                } else {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                };
                images.push(vk::ImageDescriptorInfoEXT {
                    view: &views[view_idx],
                    layout,
                    ..Default::default()
                });
                view_idx += 1;
            }
        }
        let result = self._buffer.mapped(|data| {
            let mut descs = Vec::with_capacity(self.pending.len());
            let mut dsts = Vec::with_capacity(self.pending.len());
            let mut range_idx = 0usize;
            let mut image_idx = 0usize;
            for &r in &self.pending {
                let offset = self.base + r * self.stride as usize;
                match self.slots[r].unwrap() {
                    HeapBinding::Buffer(..) => {
                        descs.push(vk::ResourceDescriptorInfoEXT {
                            type_: vk::DescriptorType::STORAGE_BUFFER,
                            data: vk::ResourceDescriptorDataEXT {
                                address_range: &ranges[range_idx],
                            },
                            ..Default::default()
                        });
                        dsts.push(vk::HostAddressRangeEXT {
                            address: data[offset..].as_mut_ptr().cast(),
                            size: g.heap.buffer_descriptor_size as usize,
                        });
                        range_idx += 1;
                    }
                    HeapBinding::Image { storage, .. } => {
                        let ty = if storage {
                            vk::DescriptorType::STORAGE_IMAGE
                        } else {
                            vk::DescriptorType::SAMPLED_IMAGE
                        };
                        descs.push(vk::ResourceDescriptorInfoEXT {
                            type_: ty,
                            data: vk::ResourceDescriptorDataEXT {
                                image: &images[image_idx],
                            },
                            ..Default::default()
                        });
                        dsts.push(vk::HostAddressRangeEXT {
                            address: data[offset..].as_mut_ptr().cast(),
                            size: g.heap.image_descriptor_size as usize,
                        });
                        image_idx += 1;
                    }
                }
            }
            unsafe {
                g.dev.write_resource_descriptors_ext(&descs, &dsts)?;
            }
            Ok(())
        });
        if let Err(err) = result {
            for r in self.pending.drain(..) {
                self.slots[r] = None;
            }
            return Err(err);
        }
        self.pending.clear();
        Ok(())
    }
}
