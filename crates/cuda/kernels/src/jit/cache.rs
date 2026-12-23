//! NVRTC and immutable CUBIN storage shared by devices.

use super::{module::GateStaticSpec, E};
use prover_core::ir::program::{Program, ProgramId};
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, CString},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    ptr,
    sync::{Arc, Mutex},
};

// Fully inlined readers increase NVRTC's peak working set per compiler.
const COMPILE_WIDTH: usize = 4;
// Bump when the host/kernel parameter ABI changes.
const CUBIN_CACHE_ABI: &str = "zkdtvm-gates-cubin";
pub(super) const CUBIN_CACHE_VERSION: u32 = 1;
#[repr(C)]
struct NvrtcProgramOpaque {
    _unused: [u8; 0],
}
type NvrtcProgram = *mut NvrtcProgramOpaque;
type NvrtcResult = c_int;

unsafe extern "C" {
    fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> NvrtcResult;
    fn nvrtcCreateProgram(
        prog: *mut NvrtcProgram,
        src: *const c_char,
        name: *const c_char,
        num_headers: c_int,
        headers: *const *const c_char,
        include_names: *const *const c_char,
    ) -> NvrtcResult;
    fn nvrtcDestroyProgram(prog: *mut NvrtcProgram) -> NvrtcResult;
    fn nvrtcCompileProgram(
        prog: NvrtcProgram,
        num_options: c_int,
        options: *const *const c_char,
    ) -> NvrtcResult;
    fn nvrtcGetCUBINSize(prog: NvrtcProgram, cubin_size_ret: *mut usize) -> NvrtcResult;
    fn nvrtcGetCUBIN(prog: NvrtcProgram, cubin: *mut c_char) -> NvrtcResult;
    fn nvrtcGetProgramLogSize(prog: NvrtcProgram, log_size_ret: *mut usize) -> NvrtcResult;
    fn nvrtcGetProgramLog(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult;

}

pub(super) struct GateSource<'a> {
    pub(super) program: &'a Program<E>,
    pub(super) spec: GateStaticSpec,
    pub(super) source: String,
    pub(super) key: CubinKey,
    pub(super) aliases: Vec<(ProgramId, bool)>,
}

pub(super) struct GateCompileJob<'a> {
    pub(super) gate: GateSource<'a>,
    pub(super) cache_path: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct CubinKey {
    pub(super) source: blake3::Hash,
    pub(super) placed: bool,
}

#[derive(Default)]
pub struct CubinCache {
    pub(super) images: Mutex<HashMap<CubinKey, Arc<[u8]>>>,
}

pub(super) struct GateCompiler {
    cache: Option<PathBuf>,
    pub(super) identity: blake3::Hasher,
    options: [CString; 2],
}

impl GateCompiler {
    pub(super) fn new(sm_major: i32, sm_minor: i32) -> Result<Self, &'static str> {
        let mut major = 0;
        let mut minor = 0;
        if unsafe { nvrtcVersion(&mut major, &mut minor) } != 0 {
            return Err("NVRTC version query failed");
        }
        let options = [
            CString::new(format!("--gpu-architecture=sm_{sm_major}{sm_minor}"))
                .map_err(|_| "CUDA JIT architecture option NUL byte")?,
            c"--std=c++17".to_owned(),
        ];
        let mut identity = blake3::Hasher::new_derive_key(CUBIN_CACHE_ABI);
        identity.update(&CUBIN_CACHE_VERSION.to_le_bytes());
        identity.update(&major.to_le_bytes());
        identity.update(&minor.to_le_bytes());
        for option in &options {
            identity.update(option.as_bytes_with_nul());
        }
        let cache =
            std::env::var_os("ZKDTVM_CUDA_CACHE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
        if let Some(dir) = &cache {
            fs::create_dir_all(dir).map_err(|_| "create CUDA gate CUBIN cache")?;
        }
        Ok(Self { cache, identity, options })
    }

    pub(super) fn cache_path(&self, key: blake3::Hash) -> Option<PathBuf> {
        self.cache.as_ref().map(|dir| dir.join(format!("{key}.cubin")))
    }

    pub(super) fn read_cached(&self, path: Option<&Path>) -> Result<Option<Vec<u8>>, &'static str> {
        let Some(path) = path else { return Ok(None) };
        match fs::read(path) {
            Ok(image) => Ok(Some(image)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err("read CUDA gate CUBIN cache"),
        }
    }

    pub(super) fn compile_pending<'a>(
        &self,
        mut pending: Vec<GateCompileJob<'a>>,
    ) -> Result<Vec<(GateSource<'a>, Vec<u8>)>, &'static str> {
        if pending.is_empty() {
            return Ok(Vec::new());
        }
        // Bound NVRTC concurrency across clients. Each worker takes the next largest
        // source as soon as it finishes, so a slow compile cannot stall the queue.
        static COMPILE_QUEUE: Mutex<()> = Mutex::new(());
        let _compile = COMPILE_QUEUE.lock().unwrap();
        pending.sort_unstable_by_key(|job| job.gate.source.len());
        let workers = pending.len().min(COMPILE_WIDTH);
        let queue = Mutex::new(pending);
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..workers)
                .map(|_| {
                    let queue = &queue;
                    scope.spawn(move || {
                        let mut compiled = Vec::new();
                        loop {
                            let job = queue.lock().unwrap().pop();
                            let Some(GateCompileJob { gate, cache_path }) = job else { break };
                            // Another client may have published this while we waited.
                            let image = match self.read_cached(cache_path.as_deref())? {
                                Some(image) => image,
                                None => self.compile(&gate, cache_path.as_deref())?,
                            };
                            compiled.push((gate, image));
                        }
                        Ok(compiled)
                    })
                })
                .collect();
            let mut compiled = Vec::new();
            for worker in workers {
                compiled.extend(worker.join().unwrap()?);
            }
            Ok(compiled)
        })
    }

    fn compile(&self, job: &GateSource<'_>, path: Option<&Path>) -> Result<Vec<u8>, &'static str> {
        let started = std::time::Instant::now();
        let program = job.program;
        let lines = prover_core::diag_enabled().then(|| job.source.lines().count());
        if let Some(lines) = lines {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_NVRTC_COMPILE main_w={} prep_w={} gates={} nodes={} groups={} lines={lines}",
                program.main_width, program.prep_width, program.gates.len(), program.nodes.len(), job.spec.num_groups);
        }
        let image = nvrtc_compile(&job.source, &self.options)?;
        let ms = started.elapsed().as_millis();
        if let Some(lines) = lines.filter(|_| ms >= 100) {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_NVRTC_COMPILE_SLOW main_w={} prep_w={} gates={} nodes={} groups={} lines={lines} cubin_bytes={} ms={ms}",
                program.main_width, program.prep_width, program.gates.len(),
                program.nodes.len(), job.spec.num_groups, image.len(),
            );
        }
        if let Some(path) = path {
            write_cubin(path, &image).map_err(|_| "publish CUDA gate CUBIN cache")?;
        }
        Ok(image)
    }
}

#[test]
fn concurrent_publication_keeps_one_complete_image() {
    let cache = tempfile::tempdir().unwrap();
    let path = cache.path().join("gate.cubin");
    let image = [7u8; 4096];
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| write_cubin(&path, &image).unwrap());
        }
    });
    assert_eq!(fs::read(&path).unwrap(), image);
    assert_eq!(fs::read_dir(cache.path()).unwrap().count(), 1);
}

fn write_cubin(path: &Path, image: &[u8]) -> io::Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    file.write_all(image)?;
    match file.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(err) if err.error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(err) => Err(err.error),
    }
}

fn nvrtc_compile(source: &str, options: &[CString; 2]) -> Result<Vec<u8>, &'static str> {
    let c_src = CString::new(source).map_err(|_| "CUDA JIT source NUL byte")?;
    let mut prog: NvrtcProgram = ptr::null_mut();
    unsafe {
        if nvrtcCreateProgram(
            &mut prog,
            c_src.as_ptr(),
            c"gate_jit.cu".as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        ) != 0
        {
            return Err("NVRTC create program failed");
        }
    }
    let opts = [options[0].as_ptr(), options[1].as_ptr()];
    let status = unsafe { nvrtcCompileProgram(prog, opts.len() as c_int, opts.as_ptr()) };
    if status != 0 {
        let mut log_size = 0usize;
        unsafe {
            let _ = nvrtcGetProgramLogSize(prog, &mut log_size);
        }
        let mut log = vec![0u8; log_size.max(1)];
        unsafe {
            let _ = nvrtcGetProgramLog(prog, log.as_mut_ptr().cast());
            let _ = nvrtcDestroyProgram(&mut prog);
        }
        let msg = String::from_utf8_lossy(&log);
        tracing::error!("NVRTC_GATE_COMPILE_ERROR status={status}\n{msg}");
        return Err("NVRTC gate compilation failed");
    }
    let mut cubin_size = 0usize;
    if unsafe { nvrtcGetCUBINSize(prog, &mut cubin_size) } != 0 || cubin_size == 0 {
        unsafe { nvrtcDestroyProgram(&mut prog) };
        return Err("NVRTC get CUBIN size failed");
    }
    let mut image = vec![0u8; cubin_size];
    let status = unsafe { nvrtcGetCUBIN(prog, image.as_mut_ptr().cast()) };
    unsafe { nvrtcDestroyProgram(&mut prog) };
    if status != 0 {
        return Err("NVRTC get CUBIN failed");
    }
    Ok(image)
}
