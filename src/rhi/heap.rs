//! Per-slot VK_EXT_descriptor_heap allocation and cached resource descriptor writes.
use super::*;
use vulkanalia::vk::ExtDescriptorHeapExtensionDeviceCommands;

pub(super) struct Heap {
    pub(super) _buffer: Buffer,
    pub(super) bind: vk::BindHeapInfoEXT,
    pub(super) stride: u32,
    pub(super) slots: Vec<Option<HeapBinding>>,
    base: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HeapBinding {
    Buffer(u64, u64),
    Image(vk::Image),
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
            false,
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
            base,
        })
    }

    pub(super) fn write(&mut self, g: &Gpu, r: usize, buf: &Buffer, bytes: u64) -> Result<()> {
        debug_assert!(bytes <= buf.size);
        let binding = HeapBinding::Buffer(buf.address, bytes);
        if self.slots[r] == Some(binding) {
            return Ok(());
        }
        let range = vk::DeviceAddressRangeEXT {
            address: buf.address,
            size: bytes,
        };
        let desc = vk::ResourceDescriptorInfoEXT {
            type_: vk::DescriptorType::STORAGE_BUFFER,
            data: vk::ResourceDescriptorDataEXT {
                address_range: &range,
            },
            ..Default::default()
        };
        self.write_descriptor(g, r, binding, desc, g.heap.buffer_descriptor_size)
    }

    pub(super) fn write_image(&mut self, g: &Gpu, r: usize, image: &Image) -> Result<()> {
        let binding = HeapBinding::Image(image.raw);
        if self.slots[r] == Some(binding) {
            return Ok(());
        }
        let view = vk::ImageViewCreateInfo::builder()
            .image(image.raw)
            .view_type(vk::ImageViewType::_2D)
            .format(image.format)
            .subresource_range(image.range)
            .build();
        let image = vk::ImageDescriptorInfoEXT {
            view: &view,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ..Default::default()
        };
        self.write_descriptor(
            g,
            r,
            binding,
            vk::ResourceDescriptorInfoEXT {
                type_: vk::DescriptorType::SAMPLED_IMAGE,
                data: vk::ResourceDescriptorDataEXT { image: &image },
                ..Default::default()
            },
            g.heap.image_descriptor_size,
        )
    }

    fn write_descriptor(
        &mut self,
        g: &Gpu,
        r: usize,
        binding: HeapBinding,
        desc: vk::ResourceDescriptorInfoEXT,
        size: u64,
    ) -> Result<()> {
        self._buffer.mapped(|data| {
            let offset = self.base + r * self.stride as usize;
            let dst = vk::HostAddressRangeEXT {
                address: data[offset..].as_mut_ptr().cast(),
                size: size as usize,
            };
            unsafe {
                g.dev.write_resource_descriptors_ext(&[desc], &[dst])?;
            }
            Ok(())
        })?;
        self.slots[r] = Some(binding);
        Ok(())
    }
}
