//! Pure-Rust SPIR-V reflection for push-data offsets and descriptor heap binding validation.
use super::{Access, Dispatch, Graph, ImageFormat, ImageViewDimension, Shader, Storage};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, LazyLock, RwLock};

mod descriptors;
use descriptors::{Descriptor, Kind, Usage};

const MAGIC: u32 = 0x0723_0203;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;

/// Element layout for a storage buffer whose sole member at offset 0 is a runtime array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeArrayLayout {
    pub stride: u32,
    pub components: u32,
    pub scalar_bytes: u32,
    pub scalar: ScalarKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageReflection {
    pub execution_model: u32,
    pub entry_point: String,
    descriptor_bindings: BTreeMap<(u32, u32), Descriptor>,
    pub color_output: Option<ScalarKind>,
    runtime_arrays: BTreeMap<(u32, u32), RuntimeArrayLayout>,
    pub push_constant_range: Option<(u32, u32)>,
}

impl StageReflection {
    pub fn descriptor_sets(&self) -> impl Iterator<Item = u32> + '_ {
        self.descriptor_bindings.keys().map(|&(set, _)| set)
    }

    pub fn runtime_array_layout(&self, set: u32, binding: u32) -> Option<RuntimeArrayLayout> {
        self.runtime_arrays.get(&(set, binding)).copied()
    }
}

#[derive(Clone)]
enum SpvType {
    Scalar {
        bytes: u32,
        kind: ScalarKind,
    },
    Vector {
        elem: u32,
        count: u32,
    },
    Matrix {
        col_vec: u32,
        cols: u32,
    },
    Array {
        elem: u32,
        len_id: u32,
    },
    Struct {
        members: Vec<u32>,
    },
    Pointer {
        storage_class: u32,
        pointee: u32,
    },
    Image {
        elem: u32,
        dim: u32,
        arrayed: bool,
        multisampled: bool,
        sampled: u32,
        format: u32,
    },
    Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarKind {
    Float,
    Unsigned,
    Signed,
}

pub fn reflect_spirv(bytes: &[u8]) -> Result<StageReflection> {
    ensure!(
        bytes.len() >= 20 && bytes.len().is_multiple_of(4),
        "SPIR-V binary length {} is invalid",
        bytes.len()
    );
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    ensure!(words[0] == MAGIC, "invalid SPIR-V magic 0x{:08x}", words[0]);
    let version = words[1];

    let mut execution_model = None;
    let mut entry_point = String::new();
    let mut entry_interface = HashSet::new();
    let mut block_structs = HashSet::new();
    let mut buffer_blocks = HashSet::new();
    let mut restrictions = HashMap::<u32, Usage>::new();
    let mut member_restrictions = HashMap::<(u32, u32), Usage>::new();
    let mut array_strides = HashMap::new();
    let mut var_bindings = HashMap::new();
    let mut color_variables = HashSet::new();
    let mut color_members = HashSet::new();
    let mut var_sets = HashMap::new();
    let mut row_major = HashSet::new();
    let mut matrix_strides = HashMap::new();
    let mut member_offsets = HashMap::new();
    let mut types = HashMap::new();
    let mut runtime_arrays = HashMap::new();
    let mut consts = HashMap::new();
    let mut variables = Vec::new();

    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        ensure!(
            wc > 0 && i + wc <= words.len(),
            "corrupt SPIR-V instruction stream"
        );
        let args = &words[i + 1..i + wc];
        match op {
            // OpEntryPoint
            15 => {
                ensure!(args.len() >= 3, "truncated OpEntryPoint");
                if execution_model.is_none() {
                    execution_model = Some(args[0]);
                    let (name, used_words) = decode_literal_string(&args[2..])?;
                    entry_point = name;
                    for &id in &args[2 + used_words..] {
                        entry_interface.insert(id);
                    }
                }
            }
            // OpDecorate
            71 if args.len() >= 2 => {
                let target = args[0];
                match args[1] {
                    2 => {
                        block_structs.insert(target);
                    }
                    3 => {
                        buffer_blocks.insert(target);
                    }
                    24 | 25 => {
                        restrictions.entry(target).or_default().restrict(args[1]);
                    }
                    6 if args.len() >= 3 => {
                        array_strides.insert(target, args[2]);
                    }
                    30 if args.get(2) == Some(&0) => {
                        // Location 0
                        color_variables.insert(target);
                    }
                    33 if args.len() >= 3 => {
                        var_bindings.insert(target, args[2]);
                    }
                    34 if args.len() >= 3 => {
                        var_sets.insert(target, args[2]);
                    }
                    _ => {}
                }
            }
            // OpMemberDecorate
            72 if args.len() >= 3 => {
                let key = (args[0], args[1]);
                match args[2] {
                    24 | 25 => {
                        member_restrictions
                            .entry(key)
                            .or_default()
                            .restrict(args[2]);
                    }
                    4 => {
                        row_major.insert(key);
                    }
                    30 if args.get(3) == Some(&0) => {
                        color_members.insert(key);
                    }
                    7 if args.len() >= 4 => {
                        matrix_strides.insert(key, args[3]);
                    }
                    35 if args.len() >= 4 => {
                        member_offsets.insert(key, args[3]);
                    }
                    _ => {}
                }
            }
            // OpTypeInt / OpTypeFloat
            21 | 22 if args.len() >= 2 => {
                let kind = if op == 22 {
                    ScalarKind::Float
                } else if args.get(2) == Some(&0) {
                    ScalarKind::Unsigned
                } else {
                    ScalarKind::Signed
                };
                types.insert(
                    args[0],
                    SpvType::Scalar {
                        bytes: args[1] / 8,
                        kind,
                    },
                );
            }
            // OpTypeImage
            25 if args.len() >= 8 => {
                types.insert(
                    args[0],
                    SpvType::Image {
                        elem: args[1],
                        dim: args[2],
                        arrayed: args[4] != 0,
                        multisampled: args[5] != 0,
                        sampled: args[6],
                        format: args[7],
                    },
                );
            }
            // OpTypeSampler
            26 if !args.is_empty() => {
                types.insert(args[0], SpvType::Sampler);
            }
            // OpTypeVector
            23 if args.len() >= 3 => {
                types.insert(
                    args[0],
                    SpvType::Vector {
                        elem: args[1],
                        count: args[2],
                    },
                );
            }
            // OpTypeMatrix
            24 if args.len() >= 3 => {
                types.insert(
                    args[0],
                    SpvType::Matrix {
                        col_vec: args[1],
                        cols: args[2],
                    },
                );
            }
            // OpTypeArray
            28 if args.len() >= 3 => {
                types.insert(
                    args[0],
                    SpvType::Array {
                        elem: args[1],
                        len_id: args[2],
                    },
                );
            }
            // OpTypeRuntimeArray
            29 if args.len() >= 2 => {
                runtime_arrays.insert(args[0], args[1]);
            }
            // OpTypeStruct
            30 if !args.is_empty() => {
                types.insert(
                    args[0],
                    SpvType::Struct {
                        members: args[1..].to_vec(),
                    },
                );
            }
            // OpTypePointer
            32 if args.len() >= 3 => {
                types.insert(
                    args[0],
                    SpvType::Pointer {
                        storage_class: args[1],
                        pointee: args[2],
                    },
                );
            }
            // OpConstant
            43 if args.len() >= 3 => {
                let val = if args.len() >= 4 {
                    u64::from(args[2]) | (u64::from(args[3]) << 32)
                } else {
                    u64::from(args[2])
                };
                consts.insert(args[1], val);
            }
            // OpVariable
            59 if args.len() >= 3 => {
                variables.push((args[0], args[1], args[2]));
            }
            _ => {}
        }
        i += wc;
    }

    let execution_model =
        execution_model.ok_or_else(|| anyhow::anyhow!("SPIR-V missing OpEntryPoint"))?;
    let mut descriptors = HashMap::new();
    let mut slots = HashMap::new();
    let mut color_output = None;
    let mut reflected_runtime_arrays = BTreeMap::new();
    let mut push_constant_range: Option<(u32, u32)> = None;

    for (ptr_type, var_id, storage_class) in variables {
        let active = if version >= 0x0001_0400 {
            entry_interface.contains(&var_id)
        } else {
            true
        };
        if !active {
            continue;
        }
        if storage_class == 3 && execution_model == 4 {
            // Fragment output
            let Some(SpvType::Pointer { pointee, .. }) = types.get(&ptr_type) else {
                bail!("invalid fragment output pointer");
            };
            let ty = if color_variables.contains(&var_id) {
                Some(*pointee)
            } else if let Some(SpvType::Struct { members }) = types.get(pointee) {
                members.iter().enumerate().find_map(|(i, &ty)| {
                    color_members.contains(&(*pointee, i as u32)).then_some(ty)
                })
            } else {
                None
            };
            if let Some(ty) = ty {
                let elem = match types.get(&ty) {
                    Some(SpvType::Vector { elem, .. }) => *elem,
                    _ => ty,
                };
                if let Some(SpvType::Scalar { kind, .. }) = types.get(&elem) {
                    color_output = Some(*kind);
                }
            }
        } else if storage_class == STORAGE_PUSH_CONSTANT {
            let Some(SpvType::Pointer {
                storage_class: STORAGE_PUSH_CONSTANT,
                pointee,
            }) = types.get(&ptr_type)
            else {
                bail!("invalid PushConstant pointer type in SPIR-V");
            };
            ensure!(
                block_structs.contains(pointee),
                "PushConstant struct missing Block decoration"
            );
            let Some(SpvType::Struct { members }) = types.get(pointee) else {
                bail!("PushConstant pointee is not a struct");
            };
            ensure!(!members.is_empty(), "empty PushConstant struct");
            let tables = LayoutTables {
                types: &types,
                consts: &consts,
                array_strides: &array_strides,
                member_offsets: &member_offsets,
                matrix_strides: &matrix_strides,
                row_major: &row_major,
            };
            let mut min_off = u32::MAX;
            let mut max_end = 0u32;
            for (idx, &member_ty) in members.iter().enumerate() {
                let m = idx as u32;
                let offset = *member_offsets
                    .get(&(*pointee, m))
                    .ok_or_else(|| anyhow::anyhow!("PushConstant member {m} missing Offset"))?;
                let size = member_size(*pointee, m, member_ty, &tables)?;
                min_off = min_off.min(offset);
                max_end = max_end.max(offset + size);
            }
            push_constant_range = Some(match push_constant_range {
                Some((lo, hi)) => (lo.min(min_off), hi.max(max_end)),
                None => (min_off, max_end),
            });
        } else if let Some(&binding) = var_bindings.get(&var_id)
            && matches!(
                storage_class,
                STORAGE_UNIFORM_CONSTANT | STORAGE_UNIFORM | STORAGE_STORAGE_BUFFER
            )
        {
            let set = var_sets.get(&var_id).copied().unwrap_or(0);
            let Some(SpvType::Pointer { pointee, .. }) = types.get(&ptr_type) else {
                bail!("invalid SPIR-V descriptor pointer at binding {binding}");
            };
            if set == 1
                && binding == 0
                && storage_class == STORAGE_UNIFORM_CONSTANT
                && matches!(types.get(pointee), Some(SpvType::Sampler))
            {
                // Pipeline-embedded immutable trilinear clamp-to-edge sampler (zero RDG slot).
                continue;
            }
            if storage_class == STORAGE_STORAGE_BUFFER
                && let Some(SpvType::Struct { members }) = types.get(pointee)
                && let [array] = members.as_slice()
                && member_offsets.get(&(*pointee, 0)) == Some(&0)
                && let Some(&stride) = array_strides.get(array)
                && let Some(elem_ty) = runtime_arrays.get(array)
            {
                let layout = match types.get(elem_ty) {
                    Some(SpvType::Vector { elem, count }) => {
                        types.get(elem).and_then(|s| match s {
                            SpvType::Scalar { bytes, kind } => Some(RuntimeArrayLayout {
                                stride,
                                components: *count,
                                scalar_bytes: *bytes,
                                scalar: *kind,
                            }),
                            _ => None,
                        })
                    }
                    Some(SpvType::Scalar { bytes, kind }) => Some(RuntimeArrayLayout {
                        stride,
                        components: 1,
                        scalar_bytes: *bytes,
                        scalar: *kind,
                    }),
                    _ => None,
                };
                if let Some(layout) = layout {
                    reflected_runtime_arrays.insert((set, binding), layout);
                }
            }

            let kind = Kind::reflect(storage_class, *pointee, &types, &buffer_blocks)
                .with_context(|| {
                    format!("unsupported descriptor at set {set} binding {binding}")
                })?;
            let mut permitted = restrictions.get(&var_id).copied().unwrap_or_default();
            if let Some(SpvType::Struct { members }) = types.get(pointee) {
                let mut any_member = Usage::NONE;
                for i in 0..members.len() {
                    any_member.merge(
                        member_restrictions
                            .get(&(*pointee, i as u32))
                            .copied()
                            .unwrap_or_default(),
                    );
                }
                permitted.read &= any_member.read;
                permitted.write &= any_member.write;
            }
            descriptors.insert(
                var_id,
                Descriptor {
                    kind,
                    usage: permitted,
                },
            );
            slots.insert(var_id, (set, binding));
        }
    }

    descriptors::narrow_access(&words, &mut descriptors);
    let mut descriptor_bindings = BTreeMap::new();
    for (var, descriptor) in descriptors {
        let slot = slots[&var];
        let existing = descriptor_bindings.entry(slot).or_insert(descriptor);
        ensure!(
            existing.kind == descriptor.kind,
            "incompatible descriptor aliases at set {} binding {}",
            slot.0,
            slot.1
        );
        existing.usage.merge(descriptor.usage);
    }
    Ok(StageReflection {
        execution_model,
        entry_point,
        descriptor_bindings,
        color_output,
        runtime_arrays: reflected_runtime_arrays,
        push_constant_range,
    })
}

fn decode_literal_string(words: &[u32]) -> Result<(String, usize)> {
    let mut raw = Vec::new();
    for (idx, &w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return Ok((String::from_utf8(raw)?, idx + 1));
            }
            raw.push(b);
        }
    }
    bail!("unterminated string literal in SPIR-V")
}

struct LayoutTables<'a> {
    types: &'a HashMap<u32, SpvType>,
    consts: &'a HashMap<u32, u64>,
    array_strides: &'a HashMap<u32, u32>,
    member_offsets: &'a HashMap<(u32, u32), u32>,
    matrix_strides: &'a HashMap<(u32, u32), u32>,
    row_major: &'a HashSet<(u32, u32)>,
}

fn member_size(
    struct_id: u32,
    member_idx: u32,
    ty_id: u32,
    tables: &LayoutTables<'_>,
) -> Result<u32> {
    if let Some(&SpvType::Matrix { col_vec, cols }) = tables.types.get(&ty_id)
        && let Some(&stride) = tables.matrix_strides.get(&(struct_id, member_idx))
    {
        let Some(&SpvType::Vector { elem, count: rows }) = tables.types.get(&col_vec) else {
            bail!("matrix column is not a vector");
        };
        let scalar = type_size(elem, tables)?;
        return Ok(if tables.row_major.contains(&(struct_id, member_idx)) {
            (rows - 1) * stride + cols * scalar
        } else {
            (cols - 1) * stride + rows * scalar
        });
    }
    type_size(ty_id, tables)
}

fn type_size(ty_id: u32, tables: &LayoutTables<'_>) -> Result<u32> {
    let ty = tables
        .types
        .get(&ty_id)
        .ok_or_else(|| anyhow::anyhow!("unknown SPIR-V type id {ty_id}"))?;
    Ok(match ty {
        SpvType::Scalar { bytes, .. } => *bytes,
        SpvType::Vector { elem, count } => count * type_size(*elem, tables)?,
        SpvType::Matrix { col_vec, cols } => cols * type_size(*col_vec, tables)?,
        SpvType::Array { elem, len_id } => {
            let elem_sz = type_size(*elem, tables)?;
            let len =
                *tables.consts.get(len_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown SPIR-V array length constant {len_id}")
                })? as u32;
            if len == 0 {
                0
            } else {
                let stride = tables.array_strides.get(&ty_id).copied().unwrap_or(elem_sz);
                (len - 1) * stride + elem_sz
            }
        }
        SpvType::Struct { members } => {
            let mut end = 0u32;
            for (idx, &m_ty) in members.iter().enumerate() {
                let m = idx as u32;
                let offset = *tables
                    .member_offsets
                    .get(&(ty_id, m))
                    .ok_or_else(|| anyhow::anyhow!("nested struct member {m} missing Offset"))?;
                let sz = member_size(ty_id, m, m_ty, tables)?;
                end = end.max(offset + sz);
            }
            end
        }
        SpvType::Pointer { .. } => 8,
        SpvType::Image { .. } | SpvType::Sampler => {
            bail!("image or sampler in push constant layout")
        }
    })
}

impl Shader {
    fn stages(self) -> Vec<(u32, &'static [u8])> {
        match self {
            Shader::Compute(cs) => vec![(5, cs)],
            Shader::VertexFragment(vs, fs) => vec![(0, vs), (4, fs)],
            Shader::TaskMesh(ts, ms, fs) => vec![(5364, ts), (5365, ms), (4, fs)],
            Shader::Mesh(ms, fs) => vec![(5365, ms), (4, fs)],
            Shader::ClusterShadows(rgen, rmiss, rahit) => {
                vec![(5313, rgen), (5317, rmiss), (5315, rahit)]
            }
            Shader::ClusterRays(rgen, rmiss, rahit, rchit) => {
                vec![(5313, rgen), (5317, rmiss), (5315, rahit), (5316, rchit)]
            }
            Shader::RayTracing(rgen, rmiss, rchit) => {
                vec![(5313, rgen), (5317, rmiss), (5316, rchit)]
            }
        }
    }
    /// Number of heap indices up to the last active binding across all stages.
    pub(crate) fn reflected_binding_count(self) -> Result<usize> {
        let mut count = 0;
        for (model, code) in self.stages() {
            for &(_, binding) in checked_stage(model, code)?.descriptor_bindings.keys() {
                count = count.max(binding as usize + 1);
            }
        }
        Ok(count)
    }
}

fn cached_reflection(code: &'static [u8]) -> Result<Arc<StageReflection>> {
    type Cache = RwLock<HashMap<(usize, usize), Arc<StageReflection>>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(Default::default);
    let key = (code.as_ptr() as usize, code.len());
    if let Some(existing) = CACHE.read().unwrap().get(&key) {
        return Ok(existing.clone());
    }
    let info = Arc::new(reflect_spirv(code)?);
    Ok(CACHE.write().unwrap().entry(key).or_insert(info).clone())
}

fn checked_stage(model: u32, code: &'static [u8]) -> Result<Arc<StageReflection>> {
    let info = cached_reflection(code)?;
    // Accept both EXT and NV task/mesh execution models.
    let model_ok = info.execution_model == model
        || (model == 5365 && info.execution_model == 5268)
        || (model == 5364 && info.execution_model == 5267);
    ensure!(
        model_ok && info.entry_point == "main",
        "SPIR-V stage model {} / entry '{}' does not match expected model {model}",
        info.execution_model,
        info.entry_point
    );
    ensure!(
        info.descriptor_bindings.keys().all(|&(set, _)| set == 0),
        "SPIR-V uses a descriptor set other than set 0"
    );
    Ok(info)
}

pub(super) fn fragment_color_output(shader: Shader) -> Result<Option<ScalarKind>> {
    let stages = shader.stages();
    if stages.iter().all(|(_, code)| code.is_empty()) {
        return Ok(None);
    }
    for (model, code) in stages {
        if model == 4 && !code.is_empty() {
            return Ok(checked_stage(model, code)?.color_output);
        }
    }
    Ok(None)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BindingStorageSig {
    Buffer,
    Image(ImageFormat, ImageViewDimension),
    Other,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ValidationCacheKey {
    shader: Shader,
    bindings: Vec<(BindingStorageSig, Access)>,
    push_len: usize,
    ray_bytes: usize,
}

pub(super) fn validate_bindings(program: &Dispatch, ray_bytes: usize, graph: &Graph) -> Result<()> {
    let stages = program.shader.stages();
    if stages.iter().all(|(_, code)| code.is_empty()) {
        return Ok(());
    }
    static VALIDATED: LazyLock<RwLock<HashSet<ValidationCacheKey>>> =
        LazyLock::new(Default::default);
    let cache_key = ValidationCacheKey {
        shader: program.shader,
        bindings: program
            .bindings
            .iter()
            .map(|&(resource, access)| {
                let sig = if let Some(img) = graph.image_desc(resource) {
                    BindingStorageSig::Image(img.format, img.dimension)
                } else if matches!(
                    graph.resources.get(resource.0),
                    Some((_, Storage::Buffer { .. }))
                ) {
                    BindingStorageSig::Buffer
                } else {
                    BindingStorageSig::Other
                };
                (sig, access)
            })
            .collect(),
        push_len: program.push.len(),
        ray_bytes,
    };
    if VALIDATED.read().unwrap().contains(&cache_key) {
        return Ok(());
    }
    let mut union_push: Option<(u32, u32)> = None;
    for (expected_model, code) in stages {
        let info = checked_stage(expected_model, code)?;
        for (&(set, binding), &descriptor) in &info.descriptor_bindings {
            ensure!(
                (binding as usize) < program.bindings.len(),
                "SPIR-V references descriptor (set={set}, binding={binding}), but pass binds {} resources",
                program.bindings.len()
            );
            let (resource, access) = program.bindings[binding as usize];
            descriptor
                .validate(info.execution_model, access, resource, graph)
                .with_context(|| format!("SPIR-V binding {binding}"))?;
        }
        if let Some((lo, hi)) = info.push_constant_range {
            union_push = Some(match union_push {
                Some((ulo, uhi)) => (ulo.min(lo), uhi.max(hi)),
                None => (lo, hi),
            });
        }
    }
    let heap_index_bytes = 4 * program.bindings.len();
    let total_pushed = heap_index_bytes + program.push.len() + ray_bytes;
    if let Some((min_off, max_end)) = union_push {
        ensure!(
            (min_off as usize) >= heap_index_bytes,
            "SPIR-V push_constant offset {min_off} overlaps descriptor heap indices [0..{heap_index_bytes})"
        );
        ensure!(
            max_end as usize == total_pushed,
            "SPIR-V push_constant end {max_end} mismatches pushed byte count {total_pushed} (bindings={heap_index_bytes}, push={}, ray={ray_bytes})",
            program.push.len()
        );
    } else {
        ensure!(
            program.push.len() + ray_bytes == 0,
            "pass pushes {} parameter bytes, but SPIR-V declares no push_constant block",
            program.push.len() + ray_bytes
        );
    }
    let mut guard = VALIDATED.write().unwrap();
    if guard.len() > 8192 {
        guard.clear();
    }
    guard.insert(cache_key);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdg::{Access, ImageDesc, Op, Resource};

    #[test]
    fn reflects_all_compiled_workspace_shaders() -> Result<()> {
        let out_dir = std::path::Path::new(env!("OUT_DIR"));
        let mut count = 0usize;
        for entry in std::fs::read_dir(out_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("spv") {
                continue;
            }
            let bytes = std::fs::read(&path)?;
            let info = reflect_spirv(&bytes)?;
            assert_eq!(
                info.entry_point,
                "main",
                "unexpected entry in {}",
                path.display()
            );
            assert!(
                info.descriptor_bindings.keys().all(|&(set, _)| set == 0),
                "non-zero descriptor set in {}",
                path.display()
            );
            if let (Some((min_off, max_end)), Some(&(_, max_binding))) = (
                info.push_constant_range,
                info.descriptor_bindings.keys().next_back(),
            ) {
                assert!(
                    min_off >= (max_binding + 1) * 4,
                    "{}: push_constant min_off {min_off} overlaps binding {max_binding}",
                    path.display()
                );
                assert!(max_end > min_off);
            }
            count += 1;
        }
        assert!(
            count >= 156,
            "expected >= 156 compiled Slang SPIR-V shaders, found {count}"
        );
        Ok(())
    }

    #[test]
    fn detects_binding_and_push_constant_mismatches() {
        let pbr = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.comp.spv"));
        let info = reflect_spirv(pbr).expect("valid pbr SPIR-V");
        assert_eq!(info.push_constant_range, Some((60, 68)));

        let mut graph = Graph::new([1, 1]);
        let buffer = graph.input("buffer", vec![0; 32]);
        let ids = graph.resource("visibility", Storage::Color);
        let cube = graph.resource(
            "env_cube",
            Storage::Image(
                ImageDesc::new([1, 1], ImageFormat::Rgba16Float)
                    .with_dimension(ImageViewDimension::Cube),
            ),
        );
        let mut ok = Dispatch {
            shader: Shader::Compute(pbr),
            bindings: vec![(buffer, Access::ComputeRead); 15],
            push: vec![0u8; 8],
        };
        ok.bindings[0] = (ids, Access::ComputeSample);
        ok.bindings[6].1 = Access::ComputeReadWrite;
        ok.bindings[8] = (cube, Access::ComputeSample);
        assert_eq!(ok.shader.reflected_binding_count().unwrap(), 15);
        validate_bindings(&ok, 0, &graph).expect("matching layout validates");

        let mut too_few_bindings = ok.clone();
        too_few_bindings.bindings.pop();
        assert!(validate_bindings(&too_few_bindings, 0, &graph).is_err());

        let mut overlap = ok.clone();
        overlap.bindings.push((Resource(0), Access::ComputeRead));
        overlap.push.clear();
        assert!(validate_bindings(&overlap, 0, &graph).is_err());

        let mut wrong_push_size = ok;
        wrong_push_size.push.resize(12, 0);
        assert!(validate_bindings(&wrong_push_size, 0, &graph).is_err());
    }

    #[test]
    fn descriptor_access_covers_atomic_or_mixed_use_and_the_bound_resource() -> Result<()> {
        use Access::{
            ComputeRead as R, ComputeReadWrite as RW, ComputeSample as S, ComputeWrite as W,
        };
        let mut graph = Graph::new([4, 4]);
        let buffer = graph.input("buffer", vec![0; 32]);
        let depth = graph.resource("depth", Storage::Depth);
        let ids = graph.resource("visibility", Storage::Color);
        let mut program = Dispatch {
            shader: Shader::Compute(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/allocate.comp.spv"
            ))),
            bindings: vec![(buffer, RW), (buffer, W)],
            push: vec![0; 4],
        };
        validate_bindings(&program, 0, &graph)?;
        for missing_direction in [R, W] {
            program.bindings[0].1 = missing_direction;
            assert!(validate_bindings(&program, 0, &graph).is_err());
        }
        // An unqualified storage block can be overwritten without loading its old contents.
        program.shader = Shader::Compute(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/vsm_clear.comp.spv"
        )));
        program.bindings = vec![(buffer, R), (buffer, R), (buffer, W)];
        program.push.clear();
        validate_bindings(&program, 0, &graph)?;
        program.bindings[2].1 = R;
        assert!(validate_bindings(&program, 0, &graph).is_err());

        // A single atomicAdd both consumes and publishes the bin counter.
        program.shader = Shader::Compute(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/classify.comp.spv"
        )));
        program.bindings = vec![(ids, S), (buffer, R), (buffer, RW), (buffer, W)];
        program.push.resize(12, 0);
        validate_bindings(&program, 0, &graph)?;
        program.bindings[2].1 = W;
        assert!(validate_bindings(&program, 0, &graph).is_err());

        program.shader = Shader::Compute(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/brick_seed.comp.spv"
        )));
        program.bindings = vec![(depth, S), (buffer, RW)];
        program.push.clear();
        validate_bindings(&program, 0, &graph)?;
        for wrong in [(ids, S), (buffer, S), (buffer, R)] {
            program.bindings[0] = wrong;
            assert!(validate_bindings(&program, 0, &graph).is_err());
        }
        program.bindings[0] = (depth, S);
        program.bindings[1] = (depth, W);
        assert!(validate_bindings(&program, 0, &graph).is_err());
        program.bindings[1] = (buffer, R);
        assert!(validate_bindings(&program, 0, &graph).is_err());
        Ok(())
    }

    #[test]
    fn storage_image_validation_scopes_and_custom_validators() -> Result<()> {
        let write_spv = include_bytes!(concat!(env!("OUT_DIR"), "/storage_image_write.comp.spv"));
        let accum_spv = include_bytes!(concat!(env!("OUT_DIR"), "/storage_image_accum.comp.spv"));
        let mut g = Graph::new([8, 8]);
        let img = g.resource(
            "rgba32f",
            Storage::Image(ImageDesc::new([8, 8], ImageFormat::Rgba32Float)),
        );
        let depth = g.resource("depth", Storage::Depth);
        let src = g.input("src", vec![0; 8 * 8 * 16]);
        let out = g.local_buffer("out", 8 * 8 * 16);

        // ComputeImageWrite matches write-only storage image shader.
        let ok_write = Dispatch {
            shader: Shader::Compute(write_spv),
            bindings: vec![(img, Access::ComputeImageWrite), (src, Access::ComputeRead)],
            push: bytemuck::bytes_of(&[8u32, 8u32]).to_vec(),
        };
        validate_bindings(&ok_write, 0, &g)?;

        // Read-modify-write storage image shader requires ComputeImageReadWrite (rejects write-only).
        let mut accum = Dispatch {
            shader: Shader::Compute(accum_spv),
            bindings: vec![(img, Access::ComputeImageWrite), (src, Access::ComputeRead)],
            push: bytemuck::bytes_of(&[8u32, 8u32]).to_vec(),
        };
        assert!(validate_bindings(&accum, 0, &g).is_err());
        accum.bindings[0].1 = Access::ComputeImageReadWrite;
        validate_bindings(&accum, 0, &g)?;

        // Depth images cannot be bound as storage images.
        let mut bad_depth = ok_write.clone();
        bad_depth.bindings[0] = (depth, Access::ComputeImageWrite);
        assert!(validate_bindings(&bad_depth, 0, &g).is_err());

        // Scopes, resource_meta, and custom GraphValidator hooks work end to end.
        g.begin_scope("post.storage_test");
        let p0 = g.pass(
            "write",
            Op::Compute {
                program: ok_write,
                groups: [1, 1, 1],
            },
        );
        let p1 = g.pass(
            "accum",
            Op::Compute {
                program: accum,
                groups: [1, 1, 1],
            },
        );
        g.end_scope();
        g.pass(
            "readback",
            Op::ReadPixels {
                image: img,
                buffer: out,
            },
        );
        assert_eq!(g.passes[p0].scope, vec!["post.storage_test"]);
        assert_eq!(g.passes[p1].scope, vec!["post.storage_test"]);
        assert!(g.resource_meta(out).unwrap().flags.prefer_local);
        assert_ne!(g.id(), 0);
        g.add_validator(|graph| {
            ensure!(graph.passes.len() >= 3, "custom hook");
            Ok(())
        });
        let plan = g.compile()?;
        assert!(plan.image_usage[img.0].descriptor_storage);
        assert!(plan.image_usage[img.0].storage);
        Ok(())
    }
}
