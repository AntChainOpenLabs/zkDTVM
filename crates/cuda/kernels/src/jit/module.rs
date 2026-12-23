//! Device-owned modules, launch parameters, and prepared-program index.

use super::{
    cache::{CubinCache, CubinKey, GateCompileJob, GateCompiler, GateSource},
    codegen::generate_cuda_source,
    E, F,
};
use crate::cudart::{
    binding::{
        cudaDeviceAttr_cudaDevAttrComputeCapabilityMajor,
        cudaDeviceAttr_cudaDevAttrComputeCapabilityMinor, cudaDeviceGetAttribute, cudaStream_t,
    },
    error::cuda_check,
    resource::CudaDeviceScope,
    stream::CudaStream,
};
use prover_core::ir::program::{Known, Node, Program, ProgramId, RowVar};
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, c_uint, c_void},
    ptr,
    sync::{Arc, Mutex},
};

const BLOCK_THREADS: u32 = 256;
pub const SUBWARP_PAIRS: usize = 8;

#[repr(C)]
struct CuModOpaque {
    _unused: [u8; 0],
}
#[repr(C)]
struct CuFuncOpaque {
    _unused: [u8; 0],
}
type CUmodule = *mut CuModOpaque;
type CUfunction = *mut CuFuncOpaque;
type CUresult = c_int;

// The unsuffixed driver entry point takes CUDA_KERNEL_NODE_PARAMS_v1.
#[repr(C)]
struct KernelNode {
    function: CUfunction,
    grid: [u32; 3],
    block: [u32; 3],
    shared_bytes: u32,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
}

pub struct GateBatch(*mut c_void);

impl GateBatch {
    pub fn new() -> Result<Self, &'static str> {
        let mut graph = ptr::null_mut();
        if unsafe { cuGraphCreate(&mut graph, 0) } != 0 {
            return Err("CUDA gate batch creation");
        }
        Ok(Self(graph))
    }

    pub fn launch(self, stream: &CudaStream) -> Result<(), &'static str> {
        let mut executable = ptr::null_mut();
        if unsafe { cuGraphInstantiateWithFlags(&mut executable, self.0, 0) } != 0 {
            return Err("CUDA gate batch instantiation");
        }
        let result = unsafe { cuGraphLaunch(executable, stream.as_raw()) };
        let retired = unsafe { cuGraphExecDestroy(executable) };
        if result != 0 || retired != 0 {
            return Err("CUDA gate batch submission");
        }
        Ok(())
    }
}

impl Drop for GateBatch {
    fn drop(&mut self) {
        unsafe {
            cuGraphDestroy(self.0);
        }
    }
}

pub enum GateTarget<'a> {
    Stream(cudaStream_t),
    Batch(&'a GateBatch),
}

impl GateTarget<'_> {
    unsafe fn submit(
        self,
        function: CUfunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: *mut *mut c_void,
    ) -> CUresult {
        match self {
            Self::Stream(stream) => cuLaunchKernel(
                function,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_bytes,
                stream,
                params,
                ptr::null_mut(),
            ),
            Self::Batch(batch) => {
                let mut node = ptr::null_mut();
                let spec = KernelNode {
                    function,
                    grid,
                    block,
                    params,
                    shared_bytes,
                    extra: ptr::null_mut(),
                };
                cuGraphAddKernelNode(&mut node, batch.0, ptr::null(), 0, &spec)
            }
        }
    }
}

unsafe extern "C" {
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleUnload(hmod: CUmodule) -> CUresult;
    fn cuModuleGetFunction(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char)
        -> CUresult;
    fn cuFuncSetAttribute(function: CUfunction, attribute: c_int, value: c_int) -> CUresult;
    fn cuFuncGetAttribute(value: *mut c_int, attribute: c_int, function: CUfunction) -> CUresult;
    fn cuGraphCreate(graph: *mut *mut c_void, flags: u32) -> CUresult;
    fn cuGraphAddKernelNode(
        node: *mut *mut c_void,
        graph: *mut c_void,
        dependencies: *const *mut c_void,
        count: usize,
        spec: *const KernelNode,
    ) -> CUresult;
    fn cuGraphInstantiateWithFlags(
        exec: *mut *mut c_void,
        graph: *mut c_void,
        flags: u64,
    ) -> CUresult;
    fn cuGraphLaunch(exec: *mut c_void, stream: cudaStream_t) -> CUresult;
    fn cuGraphExecDestroy(exec: *mut c_void) -> CUresult;
    fn cuGraphDestroy(graph: *mut c_void) -> CUresult;
    fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        h_stream: cudaStream_t,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
}

// --- Shared Kernel ABI Structs (match CUDA prelude byte-for-byte) ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawView {
    pub ptr: *const c_void,
    pub packed: *const c_void,
    pub stride: u32,
    pub active_rows: u32,
    pub replay: *const F,
    pub replay_pairs: u32,
    pub replay_width: u32,
}

cuda_layout!(
    RawView, 40, 8,
    ptr: 0, packed: 8, stride: 16, active_rows: 20, replay: 24, replay_pairs: 32,
    replay_width: 36,
);
cuda_layout!(FoldedView, 48, 8, ptr: 0, stride: 8, active_rows: 12, padded: 16, boolean: 24);
impl RawView {
    pub const EMPTY: Self = Self {
        ptr: ptr::null(),
        packed: ptr::null(),
        stride: 0,
        active_rows: 0,
        replay: ptr::null(),
        replay_pairs: 0,
        replay_width: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FoldedView {
    pub ptr: *const c_void,
    pub stride: u32,
    pub active_rows: u32,
    pub padded: u32,
    pub boolean: crate::ops::terminal::BooleanFoldView,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PositionalArgs {
    pub total_pairs: u32,
    pub round_k: u32,
    pub first_scale: E,
    pub last_scale: E,
    pub index_offset: E,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateReplayArgs {
    pub count: u32,
    pub lagrange: [[E; 5]; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateRawLaunchArgs {
    pub main_raw: RawView,
    pub prep_raw: RawView,
    pub extra_raw: RawView,
    pub const_base: *const c_void,
    pub const_ext: *const c_void,
    pub weights: *const c_void,
    pub eq: *const c_void,
    pub partial: *mut c_void,
    pub total_pairs: u32,
    pub work_pairs: u32,
    pub has_pad: u32,
    pub has_last_pair: u32,
    pub pad_eq_mass: E,
    pub points: u32,
    pub point_start: u32,
    pub skip: u32,
    pub replay: GateReplayArgs,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateExtLaunchArgs {
    pub orig: FoldedView,
    pub const_base: *const c_void,
    pub const_ext: *const c_void,
    pub weights: *const c_void,
    pub eq: *const c_void,
    pub partial: *mut c_void,
    pub pos: PositionalArgs,
    pub work_pairs: u32,
    pub has_pad: u32,
    pub has_last_pair: u32,
    pub cubic_coefficient: u32,
    pub pad_eq_mass: E,
    pub points: u32,
    pub point_start: u32,
    pub skip: u32,
}

// --- Static Metadata Describing Runtime Bindings for a Compiled Gate Program ---

#[derive(Clone)]
pub struct GateStaticSpec {
    pub num_groups: usize,
    pub unique_roots: Vec<usize>,
    /// `(gate_index_in_program_gates, unique_root_slot)`
    pub gate_to_root: Vec<(usize, usize)>,
    /// Node indices evaluated as dynamic base row constants (`row_degree == 0`, structurally base).
    pub const_base_nodes: Vec<usize>,
    /// Node indices evaluated as dynamic ext row constants (`row_degree == 0`, non-base).
    pub const_ext_nodes: Vec<usize>,
    /// Positional `RowVar`s that must be materialized in `extra_raw` / appended to `SourceBasis`
    /// (empty unless `placed == true` or `IndexLimb` / `Scope` is used).
    pub extra_vars: Vec<RowVar>,
    pub uses_first: bool,
    pub uses_last: bool,
    pub uses_varying_position: bool,
    pub base_gates: bool,
    pub degree: usize,
    pub first_split: bool,
    /// Number of (group, interpolation node) pairs in the two-point R1 kernel.
    pub r1_samples: usize,
    pub raw_tiles: u32,
    pub(super) affine_pair: bool,
    pub(super) full_cubic: bool,
    pub(super) cubic_bytes: u32,
    pub(super) parallel_points: bool,
    pub subwarp_points: bool,
}

struct CompiledModule {
    spec: GateStaticSpec,
    _module: DeviceModule,
    raw_fn: CUfunction,
    first_split_fn: Option<CUfunction>,
    r1_pair_fn: Option<CUfunction>,
    ext_fn: CUfunction,
    ext_pair_fn: Option<CUfunction>,
    full_ext_pair_fn: Option<CUfunction>,
    cubic_fn: Option<CUfunction>,
}

// CUmodule / CUfunction handles are valid across host threads within the device's primary context.
unsafe impl Send for CompiledModule {}
unsafe impl Sync for CompiledModule {}

struct DeviceModule {
    device: usize,
    handle: CUmodule,
}

impl Drop for DeviceModule {
    fn drop(&mut self) {
        if let Ok(_scope) = CudaDeviceScope::new(self.device) {
            unsafe {
                let _ = cuModuleUnload(self.handle);
            }
        }
    }
}

pub struct CompiledGateKernel {
    inner: Arc<CompiledModule>,
}

impl Clone for CompiledGateKernel {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

impl CompiledGateKernel {
    pub fn spec(&self) -> &GateStaticSpec {
        &self.inner.spec
    }

    pub fn pairs_per_tile(
        &self,
        round: usize,
        bit: usize,
        start: usize,
        points: usize,
    ) -> Option<usize> {
        ((2..=5).contains(&round)
            && bit >= 15
            && self.inner.ext_pair_fn.is_some()
            && matches!((start, points), (0, 3) | (2, 2)))
        .then_some(2048)
    }

    pub fn num_groups(&self) -> usize {
        self.inner.spec.num_groups
    }

    pub fn uses_cubic_coefficient(&self, round: usize, bit: usize, work_pairs: usize) -> bool {
        self.inner.cubic_fn.is_some()
            && ((2..=4).contains(&round) || (self.tiled_cubic() && (5..=7).contains(&round)))
            && bit >= 15
            && work_pairs == 1 << bit
    }

    pub fn tiled_cubic(&self) -> bool {
        self.inner.spec.cubic_bytes != 0
    }

    /// Submit the raw (round 0 / delayed-lift round 1) gate kernel to `target`.
    /// # Safety
    /// All device pointers inside `args` must remain valid through execution on `target`.
    pub unsafe fn launch_raw(
        &self,
        args: &GateRawLaunchArgs,
        blocks_x: u32,
        mut split_pad_odd: Option<E>,
        mut bucket_bits: u32,
        target: GateTarget<'_>,
    ) -> Result<(), &'static str> {
        if blocks_x == 0 || self.inner.spec.num_groups == 0 {
            return Ok(());
        }
        let mut arg_copy = *args;
        let mut params =
            [(&mut arg_copy as *mut GateRawLaunchArgs).cast(), ptr::null_mut(), ptr::null_mut()];
        let paired = args.replay.count == 4
            && args.point_start == 2
            && args.points == 2
            && self.inner.r1_pair_fn.is_some();
        let first_pair = split_pad_odd.is_some() && self.inner.r1_pair_fn.is_some();
        let tiled = (first_pair || paired) && self.inner.spec.raw_tiles != 0;
        let function = if let Some(pad_odd) = split_pad_odd.as_mut() {
            params[1] = (pad_odd as *mut E).cast();
            self.inner.first_split_fn.ok_or("missing CUDA first split kernel")?
        } else if paired {
            self.inner.r1_pair_fn.unwrap()
        } else {
            self.inner.raw_fn
        };
        if tiled {
            params[1 + usize::from(first_pair)] = (&mut bucket_bits as *mut u32).cast();
        }
        let res = target.submit(
            function,
            [
                if tiled {
                    self.inner.spec.raw_tiles
                } else if first_pair {
                    self.inner.spec.num_groups as u32
                } else if paired {
                    self.inner.spec.r1_samples as u32
                } else {
                    self.inner.spec.num_groups as u32 * args.points * args.replay.count.max(1)
                },
                blocks_x,
                if tiled && paired { 4 } else { 1 },
            ],
            [BLOCK_THREADS, 1, 1],
            0,
            params.as_mut_ptr(),
        );
        if res != 0 {
            return Err("CUDA JIT raw gate kernel launch failed");
        }
        Ok(())
    }

    /// Submit the folded-ext (rounds >= 1) gate kernel to `target`.
    /// # Safety
    /// All device pointers inside `args` must remain valid through execution on `target`.
    pub unsafe fn launch_ext(
        &self,
        args: &GateExtLaunchArgs,
        blocks_x: u32,
        parallel_points: bool,
        subwarp_points: bool,
        mut bucket_bits: u32,
        target: GateTarget<'_>,
    ) -> Result<(), &'static str> {
        if blocks_x == 0 || self.inner.spec.num_groups == 0 {
            return Ok(());
        }
        let full_ext_pair = self.inner.full_ext_pair_fn.filter(|_| args.has_pad == 0);
        let affine_pair = full_ext_pair.or(self.inner.ext_pair_fn).filter(|_| {
            args.pos.total_pairs >= 1 << 15
                && ((args.point_start == 0 && args.points == 3 && args.skip <= 1)
                    || (args.point_start == 2 && args.points == 2))
        });
        let pair_threads =
            if affine_pair.is_some() && affine_pair == full_ext_pair { 128 } else { BLOCK_THREADS };
        let groups = self.inner.spec.num_groups as u32;
        let mut arg_copy = *args;
        let mut params: [*mut c_void; 2] = [
            (&mut arg_copy as *mut GateExtLaunchArgs).cast(),
            (&mut bucket_bits as *mut u32).cast(),
        ];
        if args.cubic_coefficient != 0 {
            let kernel = self.inner.cubic_fn.ok_or("CUDA cubic gate kernel unavailable")?;
            let shared_bytes = self.inner.spec.cubic_bytes;
            let (grid_x, threads) = if shared_bytes == 0 { (groups, 128) } else { (1, 256) };
            let result = target.submit(
                kernel,
                [grid_x, blocks_x, args.points],
                [threads, 1, 1],
                shared_bytes,
                params.as_mut_ptr(),
            );
            return if result == 0 { Ok(()) } else { Err("CUDA cubic gate kernel launch failed") };
        }
        let res = target.submit(
            affine_pair.unwrap_or(self.inner.ext_fn),
            [
                if affine_pair.is_some() { groups } else { blocks_x },
                if affine_pair.is_some() { blocks_x } else { groups },
                if affine_pair.is_some() {
                    1 + u32::from(args.points == 3)
                } else if parallel_points && self.inner.spec.parallel_points && !subwarp_points {
                    args.points
                } else {
                    1
                },
            ],
            [
                if subwarp_points { SUBWARP_PAIRS as u32 } else { pair_threads },
                if subwarp_points { 32 / SUBWARP_PAIRS as u32 } else { 1 },
                1,
            ],
            0,
            params.as_mut_ptr(),
        );
        if res != 0 {
            return Err("CUDA JIT ext gate kernel launch failed");
        }
        Ok(())
    }
}

struct PreparedGate {
    // Keep the Arc behind graph_id alive for as long as its index is published.
    _program: Program<E>,
    kernel: Option<CompiledGateKernel>,
}

/// Module handles are local to a device. A pair can share immutable binaries.
pub struct GateModules {
    device: usize,
    stream: Arc<CudaStream>,
    preparation: Mutex<()>,
    programs: Mutex<HashMap<(ProgramId, bool), PreparedGate>>,
    cubins: Arc<CubinCache>,
}

impl GateModules {
    pub fn new(device: usize, stream: Arc<CudaStream>, cubins: Arc<CubinCache>) -> Self {
        Self { device, stream, preparation: Mutex::default(), programs: Mutex::default(), cubins }
    }

    pub fn cubin_cache(&self) -> &Arc<CubinCache> {
        &self.cubins
    }

    pub fn prepare(&self, programs: &[(&Program<E>, bool)]) -> Result<(), &'static str> {
        let _preparation = self.preparation.lock().unwrap();
        let _scope =
            CudaDeviceScope::new(self.device).map_err(|_| "select CUDA device for JIT prep")?;
        let (major, minor) = device_arch(self.device as i32)?;
        let compiler = GateCompiler::new(major, minor)?;
        let started = std::time::Instant::now();
        let mut sources = Vec::<GateSource<'_>>::new();
        let mut pending_graphs = HashMap::<(ProgramId, bool), usize>::new();
        let mut staged = self.programs.lock().unwrap();
        log_prepare_memory("ZKDTVM_CUDA_GATE_JIT_BEGIN");
        for &(program, placed) in programs {
            let key = (program.graph_id(), placed);
            if staged.contains_key(&key) {
                continue;
            }
            if !has_nonlinear_gates(program) {
                staged.insert(key, PreparedGate { _program: program.clone(), kernel: None });
                continue;
            }
            let effective = effective_placed(program, placed);
            let graph = (program.graph_id(), effective);
            if let Some(entry) = staged.get(&graph) {
                let entry =
                    PreparedGate { _program: program.clone(), kernel: entry.kernel.clone() };
                staged.insert(key, entry);
                continue;
            }
            if let Some(&i) = pending_graphs.get(&graph) {
                if !sources[i].aliases.contains(&key) {
                    sources[i].aliases.push(key);
                }
                continue;
            }
            pending_graphs.insert(graph, sources.len());
            let (spec, source) = generate_cuda_source(program, effective);
            let key_image = CubinKey {
                source: compiler.identity.clone().update(source.as_bytes()).finalize(),
                placed: effective,
            };
            sources.push(GateSource { program, spec, source, key: key_image, aliases: vec![key] });
        }
        drop(staged);

        let mut prepared = Vec::new();
        let mut pending = Vec::new();
        let mut memory_hits = 0;
        for gate in sources {
            let cached = self.cubins.images.lock().unwrap().get(&gate.key).cloned();
            if let Some(image) = cached {
                memory_hits += 1;
                prepared.extend(self.load(gate, &image)?);
                continue;
            }
            let cache_path = compiler.cache_path(gate.key.source);
            match compiler.read_cached(cache_path.as_deref())? {
                Some(image) => {
                    let image: Arc<[u8]> = image.into();
                    self.cubins.images.lock().unwrap().insert(gate.key, image.clone());
                    prepared.extend(self.load(gate, &image)?);
                }
                None => pending.push(GateCompileJob { gate, cache_path }),
            }
        }
        let misses = pending.len();
        for (gate, image) in compiler.compile_pending(pending)? {
            let image: Arc<[u8]> = image.into();
            self.cubins.images.lock().unwrap().insert(gate.key, image.clone());
            prepared.extend(self.load(gate, &image)?);
        }
        self.programs.lock().unwrap().extend(prepared);
        log_prepare_memory("ZKDTVM_CUDA_GATE_JIT_END");
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GATE_PREPARED device={} programs={} cache_shared_hits={memory_hits} cache_misses={misses} ms={}",
                self.device, programs.len(), started.elapsed().as_millis());
        }
        Ok(())
    }

    fn load<'a>(
        &self,
        gate: GateSource<'a>,
        image: &[u8],
    ) -> Result<impl Iterator<Item = ((ProgramId, bool), PreparedGate)> + use<'a>, &'static str>
    {
        let GateSource { program, spec, aliases, .. } = gate;
        let kernel = load_module(self.device, program, spec, image)?;
        Ok(aliases.into_iter().map(move |key| {
            (key, PreparedGate { _program: program.clone(), kernel: Some(kernel.clone()) })
        }))
    }

    pub fn get(
        &self,
        program: &Program<E>,
        placed: bool,
    ) -> Result<Option<CompiledGateKernel>, &'static str> {
        self.programs
            .lock()
            .unwrap()
            .get(&(program.graph_id(), placed))
            .map(|entry| entry.kernel.clone())
            .ok_or("CUDA gate program missing from prepared client")
    }
}

impl Drop for GateModules {
    fn drop(&mut self) {
        let programs = self.programs.get_mut().unwrap_or_else(|err| err.into_inner());
        if programs.is_empty() {
            return;
        }
        if let Ok(_scope) = CudaDeviceScope::new(self.device) {
            if self.stream.synchronize().is_ok() {
                programs.clear();
                return;
            }
        }
        // Keep module handles alive if the device could still be reading them.
        std::mem::forget(std::mem::take(programs));
    }
}

fn log_prepare_memory(label: &str) {
    if !prover_core::diag_enabled() {
        return;
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let rss =
            status.lines().filter(|line| line.starts_with("VmRSS:") || line.starts_with("VmHWM:"));
        tracing::debug!(target: "zkdtvm::diagnostics", "{label} {}", rss.collect::<Vec<_>>().join(" "));
    }
}

fn has_nonlinear_gates(program: &Program<E>) -> bool {
    program.gates.iter().any(|&g| program.info[g].row_degree > 1)
}

fn device_arch(device: i32) -> Result<(i32, i32), &'static str> {
    let mut major = 0i32;
    let mut minor = 0i32;
    cuda_check(unsafe {
        cudaDeviceGetAttribute(&mut major, cudaDeviceAttr_cudaDevAttrComputeCapabilityMajor, device)
    })
    .map_err(|_| "CUDA gate JIT compute major")?;
    cuda_check(unsafe {
        cudaDeviceGetAttribute(&mut minor, cudaDeviceAttr_cudaDevAttrComputeCapabilityMinor, device)
    })
    .map_err(|_| "CUDA gate JIT compute minor")?;
    Ok((major, minor))
}

/// Returns `true` only when `placed` actually alters the nonlinear gate DAG
/// (i.e. a nonlinear gate reaches `First`, `Last`, or `Index`).
fn effective_placed(program: &Program<E>, placed: bool) -> bool {
    if !placed {
        return false;
    }
    let mut reachable = vec![false; program.nodes.len()];
    for &node_id in &program.gates {
        if program.info[node_id].row_degree > 1 {
            reachable[node_id] = true;
        }
    }
    for i in (0..program.nodes.len()).rev() {
        if !reachable[i] || program.info[i].row_degree == 0 {
            continue;
        }
        match program.nodes[i] {
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => {
                reachable[a] = true;
                reachable[b] = true;
            }
            Node::Neg(a) => reachable[a] = true,
            Node::Known(Known::First | Known::Last | Known::Index) => return true,
            _ => {}
        }
    }
    false
}

fn load_module(
    device: usize,
    program: &Program<E>,
    spec: GateStaticSpec,
    image: &[u8],
) -> Result<CompiledGateKernel, &'static str> {
    const LOCAL_SIZE_BYTES: c_int = 3;
    const NUM_REGS: c_int = 4;
    const MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

    let mut module: CUmodule = ptr::null_mut();
    let res = unsafe { cuModuleLoadData(&mut module, image.as_ptr().cast()) };
    if res != 0 {
        return Err("CUDA JIT cuModuleLoadData failed");
    }
    let owner = DeviceModule { device, handle: module };
    let mut raw_fn: CUfunction = ptr::null_mut();
    let mut ext_fn: CUfunction = ptr::null_mut();
    unsafe {
        if cuModuleGetFunction(&mut raw_fn, module, c"gate_raw_kernel".as_ptr()) != 0
            || cuModuleGetFunction(&mut ext_fn, module, c"gate_ext_kernel".as_ptr()) != 0
        {
            return Err("CUDA JIT cuModuleGetFunction failed");
        }
    }
    let first_split_fn = if spec.first_split {
        let mut function = ptr::null_mut();
        unsafe {
            if cuModuleGetFunction(&mut function, module, c"gate_raw_first_split_kernel".as_ptr())
                != 0
            {
                return Err("CUDA JIT first split kernel load failed");
            }
        }
        Some(function)
    } else {
        None
    };
    let r1_pair_fn = if spec.r1_samples != 0 {
        let mut function = ptr::null_mut();
        unsafe {
            if cuModuleGetFunction(&mut function, module, c"gate_raw_r1_pair".as_ptr()) != 0 {
                return Err("CUDA JIT paired R1 kernel load failed");
            }
        }
        Some(function)
    } else {
        None
    };
    let attr = |function, code| {
        let mut value = 0;
        (unsafe { cuFuncGetAttribute(&mut value, code, function) } == 0).then_some(value)
    };
    let full_ext_pair_fn = if spec.full_cubic {
        let mut function = ptr::null_mut();
        if unsafe {
            cuModuleGetFunction(&mut function, module, c"gate_ext_affine_pair_full".as_ptr())
        } != 0
        {
            return Err("CUDA JIT full affine pair kernel load failed");
        }
        let local = attr(function, LOCAL_SIZE_BYTES);
        let regs = attr(function, NUM_REGS);
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GATE_FULL_AFFINE_PAIR local={local:?} regs={regs:?}");
        }
        (local == Some(0) && regs.is_some_and(|r| r <= 255)).then_some(function)
    } else {
        None
    };
    let cubic_fn = if spec.full_cubic {
        let mut function = ptr::null_mut();
        if unsafe { cuModuleGetFunction(&mut function, module, c"gate_ext_cubic_full".as_ptr()) }
            != 0
        {
            return Err("CUDA cubic gate kernel load failed");
        }
        let local = attr(function, LOCAL_SIZE_BYTES);
        let regs = attr(function, NUM_REGS);
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GATE_CUBIC_FULL local={local:?} regs={regs:?}");
        }
        let shared_memory_available = spec.cubic_bytes == 0
            || unsafe {
                cuFuncSetAttribute(
                    function,
                    MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    spec.cubic_bytes as c_int,
                ) == 0
            };
        (shared_memory_available && local == Some(0) && regs.is_some_and(|r| r <= 255))
            .then_some(function)
    } else {
        None
    };
    let ext_pair_fn = if spec.affine_pair {
        let mut function = ptr::null_mut();
        unsafe {
            if cuModuleGetFunction(&mut function, module, c"gate_ext_affine_pair_kernel".as_ptr())
                != 0
            {
                return Err("CUDA JIT affine pair kernel load failed");
            }
        }
        let local = attr(function, LOCAL_SIZE_BYTES);
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_GATE_AFFINE_PAIR main_w={} gates={} local={local:?} regs={:?}",
                program.main_width,
                program.gates.len(),
                attr(function, NUM_REGS)
            );
        }
        (local == Some(0)).then_some(function)
    } else {
        None
    };
    if spec.num_groups > 4 && prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GATE_STORAGE main_w={} gates={} groups={} r1_pair={} affine_pair={} raw_local={:?} ext_local={:?} raw_regs={:?} ext_regs={:?}",
            program.main_width, program.gates.len(), spec.num_groups, r1_pair_fn.is_some(), ext_pair_fn.is_some(),
            attr(raw_fn, LOCAL_SIZE_BYTES), attr(ext_fn, LOCAL_SIZE_BYTES),
            attr(raw_fn, NUM_REGS), attr(ext_fn, NUM_REGS));
    }
    Ok(CompiledGateKernel {
        inner: Arc::new(CompiledModule {
            spec,
            _module: owner,
            raw_fn,
            first_split_fn,
            r1_pair_fn,
            ext_fn,
            ext_pair_fn,
            full_ext_pair_fn,
            cubic_fn,
        }),
    })
}
