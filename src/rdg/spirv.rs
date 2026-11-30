//! Pure-Rust SPIR-V reflection for push-data offsets and descriptor heap binding validation.
use super::{Dispatch, Shader};
use anyhow::{Result, bail, ensure};
use std::collections::{BTreeSet, HashMap, HashSet};

const MAGIC: u32 = 0x0723_0203;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StageReflection {
    pub execution_model: u32,
    pub entry_point: String,
    pub descriptor_bindings: BTreeSet<(u32, u32)>,
    pub push_constant_range: Option<(u32, u32)>,
}

#[derive(Clone)]
enum SpvType {
    Scalar { bytes: u32 },
    Vector { elem: u32, count: u32 },
    Matrix { col_vec: u32, cols: u32 },
    Array { elem: u32, len_id: u32 },
    Struct { members: Vec<u32> },
    Pointer { storage_class: u32, pointee: u32 },
}

pub(super) fn reflect_spirv(bytes: &[u8]) -> Result<StageReflection> {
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
    let mut array_strides = HashMap::new();
    let mut var_bindings = HashMap::new();
    let mut var_sets = HashMap::new();
    let mut row_major = HashSet::new();
    let mut matrix_strides = HashMap::new();
    let mut member_offsets = HashMap::new();
    let mut types = HashMap::new();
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
                    6 if args.len() >= 3 => {
                        array_strides.insert(target, args[2]);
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
                    4 => {
                        row_major.insert(key);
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
                types.insert(args[0], SpvType::Scalar { bytes: args[1] / 8 });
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
    let mut descriptor_bindings = BTreeSet::new();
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
        if storage_class == STORAGE_PUSH_CONSTANT {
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
            descriptor_bindings.insert((set, binding));
        }
    }

    Ok(StageReflection {
        execution_model,
        entry_point,
        descriptor_bindings,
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
        SpvType::Scalar { bytes } => *bytes,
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
    })
}

pub(crate) fn validate_material_spirv(bytes: &[u8]) -> Result<()> {
    let stage = reflect_spirv(bytes)?;
    ensure!(
        stage.execution_model == 5 && stage.entry_point == "main",
        "material SPIR-V must be GLCompute with entry point main"
    );
    ensure!(
        stage.descriptor_bindings.iter().all(|&(set, _)| set == 0),
        "material SPIR-V must only use descriptor set 0"
    );
    Ok(())
}

pub(crate) fn validate_dispatch(program: &Dispatch, ray_bytes: usize) -> Result<()> {
    let stages: Vec<(u32, &[u8])> = match program.shader {
        Shader::Compute(cs) => vec![(5, cs)],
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
    };
    if stages.iter().all(|(_, code)| code.is_empty()) {
        return Ok(());
    }
    let mut union_push: Option<(u32, u32)> = None;
    for (expected_model, code) in stages {
        let info = reflect_spirv(code)?;
        // Accept both MeshEXT (5364) and MeshNV (5268) just in case
        let model_ok = info.execution_model == expected_model
            || (expected_model == 5365 && info.execution_model == 5268);
        ensure!(
            model_ok && info.entry_point == "main",
            "SPIR-V stage model {} / entry '{}' does not match expected model {}",
            info.execution_model,
            info.entry_point,
            expected_model
        );
        for &(set, binding) in &info.descriptor_bindings {
            ensure!(
                set == 0 && (binding as usize) < program.bindings.len(),
                "SPIR-V references descriptor (set={set}, binding={binding}), but pass binds {} resources",
                program.bindings.len()
            );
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdg::{Access, Resource};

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
                info.descriptor_bindings.iter().all(|&(set, _)| set == 0),
                "non-zero descriptor set in {}",
                path.display()
            );
            if let (Some((min_off, max_end)), Some(&(_, max_binding))) = (
                info.push_constant_range,
                info.descriptor_bindings.iter().next_back(),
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
            count >= 200,
            "expected >= 200 compiled SPIR-V shaders, found {count}"
        );
        Ok(())
    }

    #[test]
    fn detects_binding_and_push_constant_mismatches() {
        let pbr = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.comp.spv"));
        let info = reflect_spirv(pbr).expect("valid pbr SPIR-V");
        assert_eq!(info.push_constant_range, Some((32, 36)));

        let ok = Dispatch {
            shader: Shader::Compute(pbr),
            bindings: vec![(Resource(0), Access::ComputeRead); 8],
            push: vec![0u8; 4],
        };
        validate_dispatch(&ok, 0).expect("matching layout validates");

        let too_few_bindings = Dispatch {
            shader: Shader::Compute(pbr),
            bindings: vec![(Resource(0), Access::ComputeRead); 7],
            push: vec![0u8; 8],
        };
        assert!(validate_dispatch(&too_few_bindings, 0).is_err());

        let overlap = Dispatch {
            shader: Shader::Compute(pbr),
            bindings: vec![(Resource(0), Access::ComputeRead); 9],
            push: vec![],
        };
        assert!(validate_dispatch(&overlap, 0).is_err());

        let wrong_push_size = Dispatch {
            shader: Shader::Compute(pbr),
            bindings: vec![(Resource(0), Access::ComputeRead); 8],
            push: vec![0u8; 8],
        };
        assert!(validate_dispatch(&wrong_push_size, 0).is_err());
    }
}
