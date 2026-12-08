use super::*;

/// A declaration is an upper bound. An unrestricted SSBO can still be read-only in a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Usage {
    pub read: bool,
    pub write: bool,
}

impl Default for Usage {
    fn default() -> Self {
        Self::BOTH
    }
}

impl Usage {
    pub const NONE: Self = Self {
        read: false,
        write: false,
    };
    const READ: Self = Self {
        read: true,
        write: false,
    };
    const WRITE: Self = Self {
        read: false,
        write: true,
    };
    const BOTH: Self = Self {
        read: true,
        write: true,
    };

    pub fn restrict(&mut self, decoration: u32) {
        if decoration == 24 {
            self.write = false
        } else {
            self.read = false
        }
    }

    pub fn merge(&mut self, other: Usage) {
        self.read |= other.read;
        self.write |= other.write;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    StorageBuffer,
    Image {
        sampled: bool,
        dim: u32,
        arrayed: bool,
        scalar: ScalarKind,
        format: u32,
    },
}

impl Kind {
    pub fn reflect(
        storage: u32,
        pointee: u32,
        types: &HashMap<u32, SpvType>,
        buffer_blocks: &HashSet<u32>,
    ) -> Result<Self> {
        match types.get(&pointee) {
            Some(SpvType::Struct { .. })
                if storage == STORAGE_STORAGE_BUFFER
                    || (storage == STORAGE_UNIFORM && buffer_blocks.contains(&pointee)) =>
            {
                Ok(Self::StorageBuffer)
            }
            Some(SpvType::Image {
                elem,
                dim: dim @ 1..=3,
                arrayed,
                multisampled: false,
                sampled: sampled @ (1 | 2),
                format,
            }) if storage == STORAGE_UNIFORM_CONSTANT => {
                let Some(SpvType::Scalar { kind, .. }) = types.get(elem) else {
                    bail!("invalid image scalar type")
                };
                Ok(Self::Image {
                    sampled: *sampled == 1,
                    dim: *dim,
                    arrayed: *arrayed,
                    scalar: *kind,
                    format: *format,
                })
            }
            _ => bail!(
                "the descriptor heap accepts storage buffers, sampled images (2D/2DArray/3D/Cube), and storage images"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Descriptor {
    pub kind: Kind,
    pub usage: Usage,
}

impl Descriptor {
    pub fn validate(
        self,
        model: u32,
        access: Access,
        resource: super::super::Resource,
        graph: &Graph,
    ) -> Result<()> {
        use Access::*;
        let stage_matches = match model {
            0 => matches!(access, Vertex),
            5267 | 5364 => matches!(access, Task | Mesh | MeshFragment),
            5268 | 5365 => matches!(access, Mesh | MeshFragment),
            4 => matches!(access, Fragment | MeshFragment | FragmentSample),
            5 => matches!(
                access,
                ComputeRead
                    | ComputeWrite
                    | ComputeDisjointWrite
                    | ComputeWriteThenRead
                    | ComputeReadWrite
                    | ComputeSample
                    | ComputeImageWrite
                    | ComputeImageReadWrite
            ),
            _ => matches!(access, RayRead | RayWrite | RayReadWrite),
        };
        ensure!(
            stage_matches,
            "stage {model} is outside the declared access {access:?}"
        );
        let type_matches = match self.kind {
            Kind::StorageBuffer => matches!(
                access,
                Vertex
                    | Task
                    | Mesh
                    | Fragment
                    | MeshFragment
                    | ComputeRead
                    | ComputeWrite
                    | ComputeDisjointWrite
                    | ComputeWriteThenRead
                    | ComputeReadWrite
                    | RayRead
                    | RayWrite
                    | RayReadWrite
            ),
            Kind::Image { sampled: true, .. } => {
                matches!(access, ComputeSample | FragmentSample)
            }
            Kind::Image { sampled: false, .. } => {
                matches!(access, ComputeImageWrite | ComputeImageReadWrite)
            }
        };
        ensure!(
            type_matches,
            "descriptor {:?} is incompatible with {access:?}",
            self.kind
        );
        ensure!(
            (!self.usage.read
                || access.reads()
                || (access == ComputeWriteThenRead && self.usage.write))
                && (!self.usage.write || access.writes()),
            "shader needs read={} write={}, pass declares {access:?}",
            self.usage.read,
            self.usage.write
        );
        match self.kind {
            Kind::StorageBuffer => ensure!(
                matches!(
                    graph.resources.get(resource.0),
                    Some((_, Storage::Buffer { .. }))
                ),
                "expected a graph buffer"
            ),
            Kind::Image {
                sampled,
                dim,
                arrayed,
                scalar,
                format,
            } => {
                let image = graph
                    .image_desc(resource)
                    .context("expected a graph image or image view")?;
                let dim_ok = match image.dimension {
                    ImageViewDimension::D2 => dim == 1 && !arrayed,
                    ImageViewDimension::D2Array => dim == 1 && arrayed,
                    ImageViewDimension::D3 => dim == 2 && !arrayed,
                    ImageViewDimension::Cube => dim == 3 && !arrayed,
                };
                ensure!(
                    dim_ok,
                    "shader image dimension (dim={dim}, arrayed={arrayed}) does not match graph image {:?}",
                    image.dimension
                );
                ensure!(
                    sampled || image.format != ImageFormat::Depth,
                    "depth images cannot be bound as storage images"
                );
                let (image_scalar, image_format) = match image.format {
                    ImageFormat::Visibility => (ScalarKind::Unsigned, 35), // Rg32ui
                    ImageFormat::Depth => (ScalarKind::Float, 0),
                    ImageFormat::Rgba8 => (ScalarKind::Float, 4),
                    ImageFormat::Rgba16Float => (ScalarKind::Float, 2),
                    ImageFormat::Rgba32Float => (ScalarKind::Float, 1),
                    ImageFormat::Rg16Float => (ScalarKind::Float, 7),
                    ImageFormat::R8Unorm => (ScalarKind::Float, 15),
                };
                ensure!(
                    scalar == image_scalar && (sampled || format == 0 || format == image_format),
                    "shader image type does not match graph format {:?}",
                    image.format
                );
            }
        }
        Ok(())
    }
}

// Trace descriptor pointers and image handles through the optimized module. Loading an image
// handle is distinct from reading its texels. Escaping pointers keep their declared permissions.
pub(super) fn narrow_access(words: &[u32], descriptors: &mut HashMap<u32, Descriptor>) {
    let mut roots: HashMap<u32, u32> = descriptors.keys().map(|&id| (id, id)).collect();
    let mut usage = HashMap::<u32, Usage>::new();
    let mut cursor = 5;
    while cursor < words.len() {
        let header = words[cursor];
        let next = cursor + (header >> 16) as usize;
        let args = &words[cursor + 1..next];
        cursor = next;
        let mut mark = |root, direction| usage.entry(root).or_insert(Usage::NONE).merge(direction);
        match (header as u16, args) {
            // Access chains, OpImageTexelPointer, OpCopyObject, OpImage and OpCopyLogical
            (60 | 65..=67 | 70 | 83 | 100 | 400, [_, result, base, ..]) => {
                if let Some(&root) = roots.get(base) {
                    roots.insert(*result, root);
                }
            }
            // OpLoad
            (61, [_, result, ptr, ..]) => {
                if let Some(&root) = roots.get(ptr) {
                    if let Kind::Image { .. } = descriptors[&root].kind {
                        roots.insert(*result, root);
                    } else {
                        mark(root, Usage::READ);
                    }
                }
            }
            // OpStore, OpAtomicStore / FlagClear, OpImageWrite
            (62 | 228 | 319 | 99, [ptr, ..]) => {
                if let Some(&root) = roots.get(ptr) {
                    mark(root, Usage::WRITE);
                }
                if header as u16 == 62
                    && let Some(root) = args.get(1).and_then(|id| roots.get(id))
                {
                    mark(*root, Usage::BOTH);
                }
            }
            (63 | 64, [dst, src, ..]) => {
                if let Some(&root) = roots.get(dst) {
                    mark(root, Usage::WRITE);
                }
                if let Some(&root) = roots.get(src) {
                    mark(root, Usage::READ);
                }
            }
            // Sample/fetch/read, sparse image reads, OpAtomicLoad.
            (87..=98 | 227 | 305..=315 | 320, [_, _, ptr, ..]) => {
                if let Some(&root) = roots.get(ptr) {
                    mark(root, Usage::READ);
                }
            }
            // Atomic read-modify-write operations, including EXT float atomics.
            (229..=242 | 318 | 5614 | 5615 | 6035, [_, _, ptr, ..]) => {
                if let Some(&root) = roots.get(ptr) {
                    mark(root, Usage::BOTH);
                }
            }
            // Pointer arguments, bitcasts, merges and returned pointers can escape the chain.
            (57 | 124 | 169 | 245, [_, _, operands @ ..]) | (254, operands) => {
                for id in operands {
                    if let Some(&root) = roots.get(id) {
                        mark(root, Usage::BOTH);
                    }
                }
            }
            _ => {}
        }
    }
    for (&id, descriptor) in descriptors {
        if matches!(descriptor.kind, Kind::Image { sampled: true, .. }) {
            descriptor.usage = Usage::READ;
        } else if let Some(actual) = usage.get(&id) {
            descriptor.usage.read &= actual.read;
            descriptor.usage.write &= actual.write;
        }
    }
}
