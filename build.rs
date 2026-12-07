use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

struct ShaderTarget {
    out: String,
    source: String,
    stage: String,
    defines: Vec<String>,
    per_primitive_locations: Vec<u32>,
}

fn main() {
    build_storage();
    build_ngx();
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rerun-if-changed=windows.manifest");
        println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:windows.manifest");
    }
    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-env-changed=RENDER_LAB_SPV_CACHE");
    println!("cargo:rerun-if-changed=shaders/manifest.toml");

    register_shader_watches(Path::new("shaders"));

    let manifest_raw = fs::read_to_string("shaders/manifest.toml")
        .expect("read shaders/manifest.toml shader build manifest");
    let targets = parse_shader_manifest(&manifest_raw);

    let compiler = env::var_os("SLANGC").unwrap_or_else(|| "slangc".into());
    let compiler_id = Command::new(&compiler)
        .arg("-v")
        .output()
        .map(|out| {
            let mut id = out.stdout;
            id.extend_from_slice(&out.stderr);
            id
        })
        .expect("install Vulkan SDK slangc or set SLANGC");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let shared_cache = shared_spv_cache_dir();

    let jobs: Vec<ShaderJob<'_>> = targets
        .iter()
        .map(|t| ShaderJob {
            out_name: format!("{}.spv", t.out),
            out_stem: t.out.as_str(),
            source: t.source.as_str(),
            stage: t.stage.as_str(),
            defines: t.defines.as_slice(),
            per_primitive_locations: t.per_primitive_locations.as_slice(),
        })
        .collect();

    // Prune stale .spv/.meta files left over from removed shaders so OUT_DIR stays exact.
    let expected: HashSet<&str> = jobs.iter().map(|j| j.out_name.as_str()).collect();
    if let Ok(entries) = fs::read_dir(&out_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("spv")
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && !expected.contains(name)
            {
                let _ = fs::remove_file(&path);
                let _ = fs::remove_file(out_dir.join(format!("{name}.meta")));
            }
        }
    }

    let file_cache = LazyFileCache::default();
    compile_shaders_parallel(
        &compiler,
        &compiler_id,
        &out_dir,
        shared_cache.as_deref(),
        &file_cache,
        &jobs,
    );
    write_shader_constants(&out_dir, &jobs);
}

struct ShaderJob<'a> {
    out_name: String,
    out_stem: &'a str,
    source: &'a str,
    stage: &'a str,
    defines: &'a [String],
    per_primitive_locations: &'a [u32],
}

/// Zero-dependency parser for `shaders/manifest.toml` (`[[shader]]` entries).
fn parse_shader_manifest(raw: &str) -> Vec<ShaderTarget> {
    let mut targets = Vec::new();
    let mut current: Option<ShaderTarget> = None;
    let flush = |slot: &mut Option<ShaderTarget>, out: &mut Vec<ShaderTarget>, line_no: usize| {
        if let Some(t) = slot.take() {
            assert!(
                !t.out.is_empty() && !t.source.is_empty() && !t.stage.is_empty(),
                "shaders/manifest.toml: incomplete [[shader]] block before line {line_no}"
            );
            out.push(t);
        }
    };
    for (idx, raw_line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[shader]]" {
            flush(&mut current, &mut targets, line_no);
            current = Some(ShaderTarget {
                out: String::new(),
                source: String::new(),
                stage: String::new(),
                defines: Vec::new(),
                per_primitive_locations: Vec::new(),
            });
            continue;
        }
        let target = current.as_mut().unwrap_or_else(|| {
            panic!("shaders/manifest.toml:{line_no}: key-value outside [[shader]]")
        });
        let (key, val) = line.split_once('=').unwrap_or_else(|| {
            panic!("shaders/manifest.toml:{line_no}: expected key = value, got '{line}'")
        });
        let key = key.trim();
        let val = val.trim();
        match key {
            "out" => target.out = parse_toml_string(val, line_no),
            "source" => target.source = parse_toml_string(val, line_no),
            "stage" => target.stage = parse_toml_string(val, line_no),
            "defines" => target.defines = parse_toml_string_array(val, line_no),
            "per_primitive_locations" => {
                target.per_primitive_locations = parse_toml_u32_array(val, line_no);
            }
            other => panic!("shaders/manifest.toml:{line_no}: unknown key '{other}'"),
        }
    }
    flush(&mut current, &mut targets, raw.lines().count() + 1);
    assert!(
        !targets.is_empty(),
        "shaders/manifest.toml contains no [[shader]] targets"
    );
    targets
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..i];
        }
    }
    line
}

fn parse_toml_string(val: &str, line_no: usize) -> String {
    let inner = val
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or_else(|| {
            panic!("shaders/manifest.toml:{line_no}: expected quoted string, got '{val}'")
        });
    inner.replace("\\\"", "\"").replace("\\\\", "\\")
}

fn parse_toml_string_array(val: &str, line_no: usize) -> Vec<String> {
    let inner = val
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| panic!("shaders/manifest.toml:{line_no}: expected array, got '{val}'"))
        .trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|part| parse_toml_string(part.trim(), line_no))
        .collect()
}

fn parse_toml_u32_array(val: &str, line_no: usize) -> Vec<u32> {
    let inner = val
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| {
            panic!("shaders/manifest.toml:{line_no}: expected u32 array, got '{val}'")
        })
        .trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|part| {
            part.trim().parse::<u32>().unwrap_or_else(|e| {
                panic!("shaders/manifest.toml:{line_no}: invalid u32 '{part}': {e}")
            })
        })
        .collect()
}

/// Emit typed `OUT_DIR/shaders.rs` constants for all manifest entries (only rewriting on change).
fn write_shader_constants(out_dir: &Path, jobs: &[ShaderJob<'_>]) {
    let mut code = String::from("// Auto-generated from shaders/manifest.toml by build.rs.\n");
    for job in jobs {
        let ident: String = job
            .out_stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_uppercase()
                } else {
                    '_'
                }
            })
            .collect();
        code.push_str(&format!(
            "#[allow(dead_code)]\npub const {ident}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{}\"));\n",
            job.out_name
        ));
    }
    let path = out_dir.join("shaders.rs");
    if fs::read_to_string(&path).ok().as_deref() != Some(code.as_str()) {
        fs::write(&path, code).expect("write generated OUT_DIR/shaders.rs");
    }
}

/// Cross-profile shared content-addressed SPIR-V cache directory (never writes into `target/`).
fn shared_spv_cache_dir() -> Option<PathBuf> {
    let dir = env::var_os("RENDER_LAB_SPV_CACHE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| env::temp_dir().join("render-lab-spv-cache-v3"));
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Lazy thread-safe `.slang` file reader: only loads source files referenced by active targets.
#[derive(Default)]
struct LazyFileCache {
    files: RwLock<HashMap<String, Option<Vec<u8>>>>,
}

impl LazyFileCache {
    fn read(&self, normalized: &str) -> Option<Vec<u8>> {
        if let Some(entry) = self.files.read().unwrap().get(normalized) {
            return entry.clone();
        }
        let bytes = fs::read(normalized).ok();
        self.files
            .write()
            .unwrap()
            .insert(normalized.to_owned(), bytes.clone());
        bytes
    }
}

fn normalize_shader_path(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    let text = text.strip_prefix("./").unwrap_or(&text);
    if let Ok(cwd) = env::current_dir() {
        let cwd_norm = cwd.to_string_lossy().replace('\\', "/");
        let prefix = format!("{}/", cwd_norm.trim_end_matches('/'));
        if let Some(rel) = text.strip_prefix(&prefix) {
            return rel.to_owned();
        }
        if text.len() > prefix.len() && text[..prefix.len()].eq_ignore_ascii_case(&prefix) {
            return text[prefix.len()..].to_owned();
        }
    }
    text.to_owned()
}

/// Emit `cargo:rerun-if-changed` without eagerly reading every `.slang` file from disk.
fn register_shader_watches(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<_> = fs::read_dir(dir)
        .expect("read shader directory")
        .map(|entry| entry.expect("shader directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            register_shader_watches(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn digest_shader_job(
    compiler_id: &[u8],
    job: &ShaderJob<'_>,
    deps: &[String],
    files: &LazyFileCache,
) -> Option<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"render-lab-slang-spv-v3\0");
    hasher.update((compiler_id.len() as u64).to_le_bytes());
    hasher.update(compiler_id);
    hasher.update(job.stage.as_bytes());
    hasher.update((job.per_primitive_locations.len() as u64).to_le_bytes());
    for &loc in job.per_primitive_locations {
        hasher.update(loc.to_le_bytes());
    }
    hasher.update((job.defines.len() as u64).to_le_bytes());
    for def in job.defines {
        hasher.update((def.len() as u64).to_le_bytes());
        hasher.update(def.as_bytes());
    }
    hasher.update((deps.len() as u64).to_le_bytes());
    for dep in deps {
        hasher.update((dep.len() as u64).to_le_bytes());
        hasher.update(dep.as_bytes());
        let bytes = files.read(dep)?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Some(hex)
}

fn parse_depfile(raw: &str) -> Vec<String> {
    let joined = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let bytes = joined.as_bytes();
    let mut body_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b':' {
            body_start = i + 1;
            break;
        }
        i += 1;
    }
    let body = &joined[body_start..];
    let mut deps = Vec::new();
    let mut token = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next) = chars.peek()
                && matches!(next, ' ' | ':' | '\\')
            {
                token.push(chars.next().unwrap());
                continue;
            }
            token.push(c);
        } else if c.is_whitespace() {
            if !token.is_empty() {
                let norm = normalize_shader_path(Path::new(&token));
                if !deps.contains(&norm) {
                    deps.push(norm);
                }
                token.clear();
            }
        } else {
            token.push(c);
        }
    }
    if !token.is_empty() {
        let norm = normalize_shader_path(Path::new(&token));
        if !deps.contains(&norm) {
            deps.push(norm);
        }
    }
    deps
}

fn parse_meta(meta_path: &Path) -> Option<(String, Vec<String>)> {
    let meta_text = fs::read_to_string(meta_path).ok()?;
    let mut lines = meta_text.lines();
    let saved_hash = lines.next()?.to_owned();
    let deps: Vec<String> = lines.filter(|l| !l.is_empty()).map(str::to_owned).collect();
    (!deps.is_empty()).then_some((saved_hash, deps))
}

fn shader_cache_valid(
    out_dir: &Path,
    shared_cache: Option<&Path>,
    compiler_id: &[u8],
    job: &ShaderJob<'_>,
    files: &LazyFileCache,
) -> bool {
    let spv_path = out_dir.join(&job.out_name);
    let meta_path = out_dir.join(format!("{}.meta", job.out_name));
    if let Ok(meta_stat) = fs::metadata(&spv_path)
        && meta_stat.len() >= 20
        && meta_stat.len().is_multiple_of(4)
        && let Some((saved_hash, deps)) = parse_meta(&meta_path)
        && digest_shader_job(compiler_id, job, &deps, files).as_deref() == Some(saved_hash.as_str())
    {
        return true;
    }

    // Try cross-profile content-addressed shared cache before invoking `slangc`.
    if let Some(cache_dir) = shared_cache {
        let shared_meta = cache_dir.join(format!("{}.meta", job.out_name));
        if let Some((saved_hash, deps)) = parse_meta(&shared_meta)
            && digest_shader_job(compiler_id, job, &deps, files).as_deref()
                == Some(saved_hash.as_str())
        {
            let shared_spv = cache_dir.join(format!("{saved_hash}.spv"));
            if let Ok(stat) = fs::metadata(&shared_spv)
                && stat.len() >= 20
                && stat.len().is_multiple_of(4)
                && fs::copy(&shared_spv, &spv_path).is_ok()
                && fs::copy(&shared_meta, &meta_path).is_ok()
            {
                return true;
            }
        }
    }
    false
}

/// Inject `OpCapability MeshShadingEXT`, `OpExtension "SPV_EXT_mesh_shader"`, and
/// `OpDecorate %inVar PerPrimitiveEXT` on fragment shader inputs whose `Location`
/// is listed in `locations` (required by Slang 2026.17 for mesh-paired fragment inputs).
fn inject_per_primitive_ext(bytes: &[u8], locations: &[u32]) -> Result<Vec<u8>, String> {
    if locations.is_empty() {
        return Ok(bytes.to_vec());
    }
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err("invalid SPIR-V byte length".into());
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if words[0] != 0x0723_0203 {
        return Err("invalid SPIR-V magic".into());
    }
    const OP_CAPABILITY: u16 = 17;
    const OP_EXTENSION: u16 = 10;
    const OP_EXT_INST_IMPORT: u16 = 11;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_DECORATE: u16 = 71;
    const OP_VARIABLE: u16 = 59;
    const CAP_MESH_SHADING_EXT: u32 = 5283;
    const DEC_LOCATION: u32 = 30;
    const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
    const STORAGE_INPUT: u32 = 1;

    let mut has_cap = false;
    let mut has_ext = false;
    let mut input_vars = HashSet::new();
    let mut var_location = HashMap::<u32, u32>::new();
    let mut already_per_prim = HashSet::new();

    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err("corrupt SPIR-V stream".into());
        }
        let args = &words[i + 1..i + wc];
        match op {
            OP_CAPABILITY if args.first() == Some(&CAP_MESH_SHADING_EXT) => has_cap = true,
            OP_EXTENSION => {
                let mut raw = Vec::new();
                'ext: for &w in args {
                    for b in w.to_le_bytes() {
                        if b == 0 {
                            break 'ext;
                        }
                        raw.push(b);
                    }
                }
                if raw == b"SPV_EXT_mesh_shader" {
                    has_ext = true;
                }
            }
            OP_VARIABLE if args.len() >= 3 && args[2] == STORAGE_INPUT => {
                input_vars.insert(args[1]);
            }
            OP_DECORATE if args.len() >= 3 && args[1] == DEC_LOCATION => {
                var_location.insert(args[0], args[2]);
            }
            OP_DECORATE if args.len() >= 2 && args[1] == DEC_PER_PRIMITIVE_EXT => {
                already_per_prim.insert(args[0]);
            }
            _ => {}
        }
        i += wc;
    }

    let mut targets: Vec<u32> = input_vars
        .into_iter()
        .filter(|id| {
            var_location
                .get(id)
                .is_some_and(|loc| locations.contains(loc))
                && !already_per_prim.contains(id)
        })
        .collect();
    targets.sort_unstable();
    if targets.is_empty() {
        return Ok(bytes.to_vec());
    }

    let mut out = Vec::with_capacity(words.len() + 16 + targets.len() * 3);
    out.extend_from_slice(&words[..5]);
    let mut cap_emitted = has_cap;
    let mut ext_emitted = has_ext;
    let mut dec_emitted = false;
    let emit_ext = |dst: &mut Vec<u32>| {
        let name = b"SPV_EXT_mesh_shader\0";
        let word_len = name.len().div_ceil(4);
        dst.push((((1 + word_len) as u32) << 16) | u32::from(OP_EXTENSION));
        for chunk in name.chunks(4) {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            dst.push(u32::from_le_bytes(buf));
        }
    };

    i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if !cap_emitted && op != OP_CAPABILITY {
            out.push((2u32 << 16) | u32::from(OP_CAPABILITY));
            out.push(CAP_MESH_SHADING_EXT);
            cap_emitted = true;
        }
        if !ext_emitted && matches!(op, OP_EXT_INST_IMPORT | OP_MEMORY_MODEL) {
            emit_ext(&mut out);
            ext_emitted = true;
        }
        if !dec_emitted && op == OP_DECORATE {
            for &id in &targets {
                out.push((3u32 << 16) | u32::from(OP_DECORATE));
                out.push(id);
                out.push(DEC_PER_PRIMITIVE_EXT);
            }
            dec_emitted = true;
        }
        out.extend_from_slice(&words[i..i + wc]);
        i += wc;
    }
    if !dec_emitted {
        return Err("SPIR-V missing OpDecorate section for PerPrimitiveEXT".into());
    }
    let mut patched = Vec::with_capacity(out.len() * 4);
    for w in out {
        patched.extend_from_slice(&w.to_le_bytes());
    }
    Ok(patched)
}

fn compile_shaders_parallel(
    compiler: &std::ffi::OsStr,
    compiler_id: &[u8],
    out_dir: &Path,
    shared_cache: Option<&Path>,
    files: &LazyFileCache,
    jobs: &[ShaderJob<'_>],
) {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(jobs.len().max(1));
    let next = AtomicUsize::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    if !errors.lock().unwrap().is_empty() {
                        break;
                    }
                    let job = &jobs[idx];
                    if shader_cache_valid(out_dir, shared_cache, compiler_id, job, files) {
                        continue;
                    }
                    let spv_path = out_dir.join(&job.out_name);
                    let tmp_spv = out_dir.join(format!("{}.tmp.spv", job.out_name));
                    let dep_path = out_dir.join(format!("{}.d", job.out_name));
                    let meta_path = out_dir.join(format!("{}.meta", job.out_name));
                    let output = Command::new(compiler)
                        .arg(Path::new("shaders").join(job.source))
                        .args([
                            "-target",
                            "spirv",
                            "-profile",
                            "spirv_1_5",
                            "-entry",
                            "main",
                            "-stage",
                            job.stage,
                            "-fvk-use-entrypoint-name",
                            "-matrix-layout-column-major",
                            "-I",
                            "shaders",
                            "-O3",
                        ])
                        .args(job.defines)
                        .arg("-depfile")
                        .arg(&dep_path)
                        .arg("-o")
                        .arg(&tmp_spv)
                        .output();
                    match output {
                        Ok(out) if out.status.success() => {
                            let dep_raw = fs::read_to_string(&dep_path).unwrap_or_default();
                            let _ = fs::remove_file(&dep_path);
                            let mut deps = parse_depfile(&dep_raw);
                            if deps.is_empty() {
                                deps.push(normalize_shader_path(
                                    &Path::new("shaders").join(job.source),
                                ));
                            }
                            if !job.per_primitive_locations.is_empty() {
                                match fs::read(&tmp_spv).map_err(|e| e.to_string()).and_then(
                                    |raw| {
                                        inject_per_primitive_ext(&raw, job.per_primitive_locations)
                                    },
                                ) {
                                    Ok(patched) => {
                                        if let Err(err) = fs::write(&tmp_spv, patched) {
                                            errors.lock().unwrap().push(format!(
                                                "failed to write patched {}: {err}",
                                                job.out_name
                                            ));
                                            continue;
                                        }
                                    }
                                    Err(err) => {
                                        let _ = fs::remove_file(&tmp_spv);
                                        errors.lock().unwrap().push(format!(
                                            "failed to patch PerPrimitiveEXT for {}: {err}",
                                            job.out_name
                                        ));
                                        continue;
                                    }
                                }
                            }
                            if let Err(err) = fs::rename(&tmp_spv, &spv_path) {
                                errors
                                    .lock()
                                    .unwrap()
                                    .push(format!("failed to finalize {}: {err}", job.out_name));
                                continue;
                            }
                            if let Some(hash) = digest_shader_job(compiler_id, job, &deps, files) {
                                let mut meta = hash.clone();
                                for d in &deps {
                                    meta.push('\n');
                                    meta.push_str(d);
                                }
                                let _ = fs::write(&meta_path, &meta);
                                if let Some(cache_dir) = shared_cache {
                                    let shared_spv = cache_dir.join(format!("{hash}.spv"));
                                    if !shared_spv.exists() {
                                        let tmp_shared =
                                            cache_dir.join(format!("{hash}.{}.tmp", job.out_name));
                                        if fs::copy(&spv_path, &tmp_shared).is_ok() {
                                            let _ = fs::rename(&tmp_shared, &shared_spv);
                                        }
                                    }
                                    let _ = fs::write(
                                        cache_dir.join(format!("{}.meta", job.out_name)),
                                        &meta,
                                    );
                                }
                            }
                        }
                        Ok(out) => {
                            let _ = fs::remove_file(&tmp_spv);
                            let _ = fs::remove_file(&dep_path);
                            errors.lock().unwrap().push(format!(
                                "Slang compilation failed for {}:\n{}{}",
                                job.out_name,
                                String::from_utf8_lossy(&out.stdout),
                                String::from_utf8_lossy(&out.stderr)
                            ));
                        }
                        Err(err) => {
                            errors.lock().unwrap().push(format!(
                                "failed to invoke slangc for {}: {err}",
                                job.out_name
                            ));
                        }
                    }
                }
            });
        }
    });
    let errs = errors.into_inner().unwrap();
    assert!(errs.is_empty(), "{}", errs.join("\n"));
}

fn build_ngx() {
    println!("cargo:rustc-check-cfg=cfg(render_lab_ngx)");
    println!("cargo:rerun-if-env-changed=RENDER_LAB_NGX_SDK");
    let Some(sdk) = env::var_os("RENDER_LAB_NGX_SDK").map(PathBuf::from) else {
        return;
    };
    assert_eq!(
        env::var("TARGET").as_deref(),
        Ok("x86_64-pc-windows-msvc"),
        "the NGX SDK bridge is built for x64 MSVC"
    );
    println!("cargo:rerun-if-env-changed=RENDER_LAB_VULKAN_INCLUDE");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let vulkan_headers = env::var_os("RENDER_LAB_VULKAN_INCLUDE")
        .map(PathBuf::from)
        .or_else(|| env::var_os("VULKAN_SDK").map(|p| PathBuf::from(p).join("Include")))
        .expect("set VULKAN_SDK or RENDER_LAB_VULKAN_INCLUDE for the NGX bridge");
    let include = sdk.join("include");
    let libraries = sdk.join("lib/Windows_x86_64/x64");
    let bridge = "src/rhi/ngx_bridge.cpp";
    println!("cargo:rerun-if-changed={bridge}");
    println!("cargo:rerun-if-changed={}", include.display());
    println!(
        "cargo:rerun-if-changed={}",
        libraries.join("nvsdk_ngx_d.lib").display()
    );
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .include(vulkan_headers)
        .file(bridge)
        .compile("render_lab_ngx");
    println!("cargo:rustc-link-search=native={}", libraries.display());
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    println!("cargo:rustc-link-lib=advapi32");
    println!("cargo:rustc-link-lib=user32");
    println!("cargo:rustc-cfg=render_lab_ngx");
}

fn build_storage() {
    println!("cargo:rustc-check-cfg=cfg(lab_directstorage)");
    println!("cargo:rerun-if-env-changed=RENDER_LAB_DSTORAGE_SDK");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-changed=src/rhi/storage_bridge.cpp");
    let Some(root) = env::var_os("RENDER_LAB_DSTORAGE_SDK").map(PathBuf::from) else {
        return;
    };
    assert!(
        env::var("TARGET").is_ok_and(|s| s == "x86_64-pc-windows-msvc"),
        "DirectStorage bridge requires x64 MSVC"
    );
    let bin_dir = root.join("bin/x64");
    for name in ["dstorage.dll", "dstoragecore.dll"] {
        let source = bin_dir.join(name);
        println!("cargo:rerun-if-changed={}", source.display());
    }
    // Keep all build-script writes strictly inside OUT_DIR (never mutate parent target dirs).
    // Expose the runtime DLL directory via link search + env for runtime dynamic loading.
    println!("cargo:rustc-link-search=native={}", bin_dir.display());
    println!(
        "cargo:rustc-env=RENDER_LAB_DSTORAGE_BIN={}",
        bin_dir.display()
    );
    let vk = PathBuf::from(env::var_os("VULKAN_SDK").expect("Vulkan SDK required"));
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("src/rhi/storage_bridge.cpp")
        .include(root.join("include"))
        .include(vk.join("Include"))
        .compile("lab_storage");
    println!(
        "cargo:rustc-link-search=native={}",
        vk.join("Lib").display()
    );
    for lib in ["d3d12", "dxgi", "vulkan-1"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-cfg=lab_directstorage");
}
