//! Local, content-bound recovery and progress. Runtime paths and elapsed times
//! never enter mathematical identities or published numerical payloads.
use anyhow::{bail, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::PathBuf,
    sync::mpsc,
    time::Instant,
};
use xc_cache::ContentDigest;

/// Largest serialized research input a capture admits: prepared external
/// inputs, finite-diagnostic and energy requests, and retained trial
/// components. A fixed constant, so admission never changes an identity; the
/// declared working budget separately decides whether the work may run, and
/// work over that budget is reported as unavailable instead of truncated.
pub const RESEARCH_INPUT_MAXIMUM_BYTES: u64 = 4 << 30;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureResourcePolicy {
    pub maximum_working_bytes: u64,
    pub maximum_output_bytes: u64,
    pub maximum_checkpoint_bytes: u64,
    pub root_block_rows: usize,
}
impl Default for CaptureResourcePolicy {
    fn default() -> Self {
        Self {
            maximum_working_bytes: 8 << 30,
            maximum_output_bytes: 8 << 30,
            maximum_checkpoint_bytes: 8 << 30,
            root_block_rows: 128,
        }
    }
}
impl CaptureResourcePolicy {
    /// Explicit limits; no assumption that every process owns all host memory.
    pub fn from_environment() -> Result<Self> {
        let mut p = Self::default();
        for (name, value) in [
            ("XC_RESEARCH_WORKING_BYTES", &mut p.maximum_working_bytes),
            ("XC_RESEARCH_OUTPUT_BYTES", &mut p.maximum_output_bytes),
            (
                "XC_RESEARCH_CHECKPOINT_BYTES",
                &mut p.maximum_checkpoint_bytes,
            ),
        ] {
            if let Ok(s) = std::env::var(name) {
                *value = s.parse().with_context(|| name)?;
            }
            if *value == 0 {
                bail!("{name} must be positive");
            }
        }
        if let Ok(s) = std::env::var("XC_RESEARCH_ROOT_BLOCK_ROWS") {
            p.root_block_rows = s.parse()?;
        }
        if p.root_block_rows == 0 || p.root_block_rows > 4096 {
            bail!("root block size must be 1..4096");
        }
        // A supplied run owner is authoritative across every adapter. Falling
        // back to the standalone environment here would silently clip a larger
        // explicitly admitted run at nested capture/preparation boundaries.
        if let Some(resources) = xc_core::RunResources::current() {
            p.maximum_working_bytes = resources.maximum_bytes();
        }
        Ok(p)
    }
}

/// Only automatically created numerical ledgers read this setting. A caller's
/// explicit ledger takes precedence, including inside helper threads.
fn advisory_policy(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("strict") => Ok(false),
        Some("advisory") => Ok(true),
        _ => bail!("XC_RESEARCH_MEMORY_POLICY must be strict or advisory"),
    }
}

fn advisory_from_environment() -> Result<bool> {
    let value = std::env::var_os("XC_RESEARCH_MEMORY_POLICY");
    advisory_policy(value.as_deref().map(|s| s.to_str().unwrap_or("")))
}

pub(crate) fn research_resources(bytes: u64, workers: usize) -> Result<xc_core::RunResources> {
    Ok(xc_core::RunResources::with_memory_policy(
        bytes,
        workers,
        advisory_from_environment()?,
    )?)
}

/// For numerical projections checked before a reservation. This never relaxes
/// file/input limits, precision limits, worker counts or checked arithmetic.
pub(crate) fn reject_projection(stage: &str, bytes: u128, maximum: u128) -> bool {
    if bytes <= maximum {
        return false;
    }
    let advisory = xc_core::RunResources::current().map_or_else(
        || advisory_from_environment().unwrap_or(false),
        |run| run.estimates_are_advisory(),
    );
    if !advisory || bytes > u128::from(u64::MAX) {
        return true;
    }
    xc_core::progress_message!(
        "warning: {stage} estimated workspace {bytes} bytes exceeds budget {maximum}; continuing under external memory limit"
    );
    false
}

pub(crate) struct Stage {
    stop: mpsc::Sender<()>,
    thread: Option<std::thread::JoinHandle<()>>,
    label: String,
    start: Instant,
    resources: Option<xc_core::RunResources>,
}
impl Stage {
    pub(crate) fn new(label: impl Into<String>) -> Self {
        let label = label.into();
        xc_core::progress_message!("research stage {label}: started");
        let (stop, rx) = mpsc::channel();
        let name = label.clone();
        // Heartbeats join any message capture of the stage's own thread.
        let capture = xc_core::current_message_capture();
        let thread = std::thread::spawn(move || {
            xc_core::with_message_capture(capture, || {
                let start = Instant::now();
                while rx
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .is_err_and(|e| e == mpsc::RecvTimeoutError::Timeout)
                {
                    xc_core::progress_message!(
                        "research stage {name}: active, {:.1}s elapsed",
                        start.elapsed().as_secs_f64()
                    );
                }
            })
        });
        Self {
            stop,
            thread: Some(thread),
            label,
            start: Instant::now(),
            resources: xc_core::RunResources::current(),
        }
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        if let Some(resources) = &self.resources {
            let used = resources.usage();
            let worker_cap = match resources.worker_limit() {
                usize::MAX => "no additional cap".to_owned(),
                limit => limit.to_string(),
            };
            xc_core::progress_message!(
                "research stage {}: run memory reservations (not measured RSS) retained={} working={} peak={} bytes; numerical-worker admission cap={}",
                self.label,
                used.retained_bytes,
                used.working_bytes,
                used.peak_bytes,
                worker_cap
            );
        }
        xc_core::progress_message!(
            "research stage {}: ended after {:.3}s",
            self.label,
            self.start.elapsed().as_secs_f64()
        );
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema_version: u32,
    identity: ContentDigest,
    payload: ContentDigest,
    bytes: u64,
}

// Checkpoint keys may contain full-precision coordinates. Keep progress readable
// without changing the exact key used for storage and validation.
fn checkpoint_label(label: &str) -> String {
    if label.len() <= 96 && !label.chars().any(char::is_control) {
        label.to_owned()
    } else {
        format!("sha256:{}", ContentDigest::sha256(label.as_bytes()).0)
    }
}

// Stage heartbeats remain visible. Individual checkpoint I/O is diagnostic
// detail; enabling it never changes checkpoint identity or validation.
fn checkpoint_logging() -> bool {
    std::env::var("XC_RESEARCH_CHECKPOINT_LOG").is_ok_and(|v| v == "detail")
}

fn identity_digest<T: Serialize>(value: &T) -> Result<ContentDigest> {
    identity_for_build(value, env!("XC_CHECKPOINT_BUILD_ID"))
}
fn identity_for_build<T: Serialize>(value: &T, build: &str) -> Result<ContentDigest> {
    struct HashWriter(Sha256);
    impl Write for HashWriter {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.update(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut w = HashWriter(Sha256::new());
    serde_json::to_writer(
        &mut w,
        &(
            env!("CARGO_PKG_VERSION"),
            build,
            cfg!(feature = "arb"),
            value,
        ),
    )?;
    Ok(ContentDigest(xc_core::hex_lower(&w.0.finalize())))
}
mod resume;
pub(crate) use resume::{PinnedInput, PinnedStage};

/// Checkpoints are trusted local execution data, integrity-checked on reuse.
/// They are not portable mathematical certificates. Source digests bind every key.
pub(crate) struct Checkpoints {
    directory: Option<PathBuf>,
    identity: ContentDigest,
    max_bytes: u64,
    verbose: bool,
    shared_directory: bool,
    // Independently retained digest of the immutable completion block written by this handle.
    completion_digest: std::sync::Arc<std::sync::OnceLock<ContentDigest>>,
}
impl Checkpoints {
    pub(crate) fn new<T: Serialize>(identity: &T) -> Result<Self> {
        let policy = CaptureResourcePolicy::from_environment()?;
        Ok(Self {
            directory: std::env::var_os("XC_RESEARCH_CHECKPOINT_DIR")
                .map(PathBuf::from)
                .or_else(|| {
                    xc_cache::ManagedArtifactCacheConfig::from_environment()
                        .ok()
                        .flatten()
                        .map(|c| c.cache_root.join("research-checkpoints"))
                }),
            identity: identity_digest(identity)?,
            max_bytes: policy.maximum_checkpoint_bytes,
            verbose: checkpoint_logging(),
            shared_directory: true,
            completion_digest: Default::default(),
        })
    }
    pub(crate) fn enabled(&self) -> bool {
        self.directory.is_some()
    }
    /// Tighten one caller's read/write admission without changing its identity.
    /// Oversized existing checkpoints are rejected before deserialization.
    pub(crate) fn limited_bytes(&self, maximum: u64) -> Self {
        Self {
            directory: self.directory.clone(),
            identity: self.identity.clone(),
            max_bytes: self.max_bytes.min(maximum),
            verbose: self.verbose,
            shared_directory: self.shared_directory,
            completion_digest: self.completion_digest.clone(),
        }
    }
    /// A caller-owned directory isolated from overlapping managed executions.
    /// This also backs spill files created and consumed within the same operation.
    pub(crate) fn local<T: Serialize>(identity: &T, directory: PathBuf) -> Result<Self> {
        Ok(Self {
            directory: Some(directory),
            identity: identity_digest(identity)?,
            max_bytes: CaptureResourcePolicy::from_environment()?.maximum_checkpoint_bytes,
            verbose: checkpoint_logging(),
            shared_directory: false,
            completion_digest: Default::default(),
        })
    }
    fn path(&self, label: &str) -> Option<PathBuf> {
        self.directory.as_ref().map(|d| {
            d.join(&self.identity.0)
                .join(ContentDigest::sha256(label.as_bytes()).0)
        })
    }
    pub(crate) fn load_completion<T: DeserializeOwned>(&self, label: &str) -> Result<Option<T>> {
        let Some(expected) = self.completion_digest.get() else {
            return Ok(None);
        };
        self.load_bound(label, Some(expected))
    }
    pub(crate) fn save_completion<T: Serialize>(&self, label: &str, value: &T) -> Result<()> {
        if let Some(digest) = self.save_with_digest(label, value)? {
            if self.completion_digest.get_or_init(|| digest.clone()) != &digest {
                bail!("completion block changed during one execution");
            }
        }
        Ok(())
    }
    pub(crate) fn load<T: DeserializeOwned>(&self, label: &str) -> Result<Option<T>> {
        self.load_bound(label, None)
    }

    /// An exact digest from a write in this execution permits reading its own
    /// spill even when a refresh suppresses reuse of earlier checkpoints.
    pub(crate) fn load_bound<T: DeserializeOwned>(
        &self,
        label: &str,
        written: Option<&ContentDigest>,
    ) -> Result<Option<T>> {
        if written.is_none()
            && self.shared_directory
            && !xc_core::execution_checkpoint_reads_enabled()
        {
            return Ok(None);
        }
        let Some(path) = self.path(label) else {
            return Ok(None);
        };
        self.read_sealed(path, &checkpoint_label(label), written)
    }

    fn read_sealed<T: DeserializeOwned>(
        &self,
        path: PathBuf,
        display_label: &str,
        written: Option<&ContentDigest>,
    ) -> Result<Option<T>> {
        let seal_path = path.with_extension("seal.json");
        if !path.exists() || !seal_path.exists() {
            return Ok(None);
        }
        let result = (|| -> Result<T> {
            if fs::metadata(&seal_path)?.len() > 4096 {
                bail!("checkpoint seal oversized");
            }
            let seal: Seal = serde_json::from_reader(BufReader::new(File::open(&seal_path)?))?;
            if seal.schema_version != 1
                || seal.identity != self.identity
                || written.is_some_and(|digest| digest != &seal.payload)
                || seal.bytes > self.max_bytes
                || fs::metadata(&path)?.len() != seal.bytes
            {
                bail!("checkpoint binding or size mismatch");
            }
            let _stage = self
                .verbose
                .then(|| Stage::new(format!("checkpoint read/validation {display_label}")));
            let mut reader = BufReader::with_capacity(
                1024 * 1024,
                DigestReader {
                    reader: File::open(&path)?,
                    digest: Sha256::new(),
                    bytes: 0,
                    maximum: seal.bytes,
                },
            );
            let value = serde_json::from_reader(&mut reader)?;
            let reader = reader.into_inner();
            if reader.bytes != seal.bytes
                || xc_core::hex_lower(&reader.digest.finalize()) != seal.payload.0
            {
                bail!("checkpoint hash mismatch");
            }
            Ok(value)
        })();
        match result {
            Ok(value) => {
                if self.verbose {
                    xc_core::progress_message!("research checkpoint {display_label}: reused");
                }
                Ok(Some(value))
            }
            Err(e) => {
                xc_core::progress_message!(
                    "research checkpoint {display_label}: rejected ({e}); recomputing diagnostic stage"
                );
                Ok(None)
            }
        }
    }
    pub(crate) fn save<T: Serialize>(&self, label: &str, value: &T) -> Result<()> {
        self.save_with_digest(label, value).map(|_| ())
    }

    pub(crate) fn save_with_digest<T: Serialize>(
        &self,
        label: &str,
        value: &T,
    ) -> Result<Option<ContentDigest>> {
        let Some(path) = self.path(label) else {
            return Ok(None);
        };
        fs::create_dir_all(path.parent().expect("checkpoint parent"))?;
        // Unique temporary names also allow independent diagnostics/processes.
        let suffix = format!(
            "{}.{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        );
        let temp = path.with_extension(format!("{suffix}.tmp"));
        let _stage = self
            .verbose
            .then(|| Stage::new(format!("checkpoint write {}", checkpoint_label(label))));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        let mut writer = DigestWriter {
            writer: BufWriter::new(file),
            digest: Sha256::new(),
            bytes: 0,
            max: self.max_bytes,
        };
        let result = serde_json::to_writer(&mut writer, value);
        if let Err(e) = result {
            drop(writer);
            let _ = fs::remove_file(&temp);
            return Err(e.into());
        }
        writer.flush()?;
        writer.writer.get_ref().sync_all()?;
        let seal = Seal {
            schema_version: 1,
            identity: self.identity.clone(),
            payload: ContentDigest(xc_core::hex_lower(&writer.digest.finalize())),
            bytes: writer.bytes,
        };
        drop(writer.writer);
        // The newly computed checkpoint replaces the old one. An interrupted
        // replacement has no matching seal and is rejected by the reader.
        if let Err(error) = xc_core::rename_replacement(&temp, &path) {
            let _ = fs::remove_file(&temp);
            return Err(error.into());
        }
        xc_cache::atomic_replace_cache_file(
            &path.with_extension("seal.json"),
            &serde_json::to_vec(&seal)?,
        )?;
        Ok(Some(seal.payload))
    }
}
struct DigestReader<R> {
    reader: R,
    digest: Sha256,
    bytes: u64,
    maximum: u64,
}
impl<R: Read> Read for DigestReader<R> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let n = self.reader.read(b)?;
        self.bytes = self.bytes.saturating_add(n as u64);
        if self.bytes > self.maximum {
            return Err(std::io::Error::other("checkpoint grew while reading"));
        }
        self.digest.update(&b[..n]);
        Ok(n)
    }
}
struct DigestWriter<W> {
    writer: W,
    digest: Sha256,
    bytes: u64,
    max: u64,
}
impl<W: Write> Write for DigestWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.bytes.saturating_add(bytes.len() as u64) > self.max {
            return Err(std::io::Error::other("checkpoint byte budget exceeded"));
        }
        let n = self.writer.write(bytes)?;
        self.digest.update(&bytes[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

pub(crate) fn row_blocks<F>(
    store: &Checkpoints,
    count: usize,
    compute: F,
) -> Result<Vec<super::extended_research::AnalysisRow>>
where
    F: Fn(usize) -> Result<super::extended_research::AnalysisRow> + Sync,
{
    use rayon::prelude::*;
    let block = CaptureResourcePolicy::from_environment()?.root_block_rows;
    let mut result = Vec::with_capacity(count);
    for start in (0..count).step_by(block) {
        let end = (start + block).min(count);
        let key = format!("rows-{start}-{end}");
        let rows = if let Some(rows) = store
            .load::<Vec<super::extended_research::AnalysisRow>>(&key)?
            .filter(|rows| rows.len() == end - start)
        {
            rows
        } else {
            let _stage = Stage::new(format!("compute {key}/{count}"));
            let rows = (start..end)
                .into_par_iter()
                .map(&compute)
                .collect::<Result<Vec<_>>>()?;
            if let Err(e) = store.save(&key, &rows) {
                xc_core::progress_message!(
                    "research checkpoint unavailable: {e}; numerical result retained"
                );
            }
            rows
        };
        result.extend(rows);
    }
    Ok(result)
}

type LookAheadJob<T> = Box<dyn FnOnce() -> T + Send>;
type LookAheadOutcome<T> = std::thread::Result<(T, Vec<String>)>;

enum LookAheadSlot<T> {
    Queued(LookAheadJob<T>),
    Running,
    Done(LookAheadOutcome<T>, Option<xc_core::MemoryReservation>),
    DiscardRunning,
    /// Taken, released to its owner, or never runnable here.
    Closed,
}

struct LookAheadState<K, T> {
    slots: Vec<(String, K, LookAheadSlot<T>)>,
    stopped: bool,
}

struct LookAheadShared<K, T> {
    state: std::sync::Mutex<LookAheadState<K, T>>,
    changed: std::sync::Condvar,
}

impl<K, T> LookAheadShared<K, T> {
    fn lock(&self) -> std::sync::MutexGuard<'_, LookAheadState<K, T>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
std::thread_local! {
    static LOOKAHEAD_RESULTS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Pure computations started ahead of their turn on one background thread,
/// in the order given. A job must be a deterministic function of the inputs
/// recorded in its key, read no cache and write no file. Its owner claims the
/// result where the serial code would compute it, after checking that the
/// key equals the inputs it would use there; on any mismatch, or for a job
/// that has not started, the owner computes inline as before. Everything
/// observable stays with the owner: cache access, staging and errors happen
/// at the serial position, and the job's progress messages are held and
/// delivered there in order. A job's panic resumes on the owner's thread when
/// it claims that job.
///
/// Jobs run in the configuration of their owner: on the global Rayon pool,
/// and decline prefetch inside a run-owned memory budget or another pool.
/// Budgeted captures compute inline so optional inputs and completed results
/// cannot displace required work. This trades cold overlap for coverage under
/// the same total budget. At most one finished
/// result is retained. An active full-parallel HP policy is installed; a job
/// runs only where the MPFR exponent range equals the owner's. The lane does
/// not start under a safe-capped policy. Arb/FLINT keep per-thread constant
/// caches, so jobs must not reach Arb.
pub(crate) struct LookAhead<K, T> {
    shared: std::sync::Arc<LookAheadShared<K, T>>,
    range: (i32, i32),
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<K: Send + 'static, T: Send + 'static> LookAhead<K, T> {
    #[cfg(test)]
    pub(crate) fn start(jobs: Vec<(String, K, LookAheadJob<T>)>) -> Option<Self> {
        Self::start_reserved(jobs, None, |_| Some(std::mem::size_of::<T>() as u64))
    }

    pub(crate) fn start_reserved(
        jobs: Vec<(String, K, LookAheadJob<T>)>,
        inputs: Option<xc_core::MemoryReservation>,
        retained_bytes: impl Fn(&T) -> Option<u64> + Send + 'static,
    ) -> Option<Self> {
        if jobs.is_empty() || xc_core::RunResources::current().is_some() {
            return None;
        }
        let policy = xc_numerics::hp_runtime::active_policy();
        if policy
            .as_ref()
            .is_some_and(|p| p.mode != xc_numerics::hp_runtime::HpRuntimeMode::FullParallel)
        {
            return None;
        }
        // A waiting owner must never occupy a worker required by this lane.
        // Decline prefetch inside custom pools instead of multiplying workers.
        if rayon::current_thread_index().is_some() {
            return None;
        }
        let resources = xc_core::RunResources::current();
        if resources
            .as_ref()
            .is_some_and(|r| rayon::current_num_threads() > r.worker_limit())
        {
            return None;
        }
        let range = (rug::float::exp_min(), rug::float::exp_max());
        let shared = std::sync::Arc::new(LookAheadShared {
            state: std::sync::Mutex::new(LookAheadState {
                slots: jobs
                    .into_iter()
                    .map(|(id, key, job)| (id, key, LookAheadSlot::Queued(job)))
                    .collect(),
                stopped: false,
            }),
            changed: std::sync::Condvar::new(),
        });
        let worker = std::sync::Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("xc-capture-lookahead".into())
            .stack_size(64 << 20)
            .spawn(move || {
                let _inputs = inputs;
                let _resources = resources.as_ref().map(|r| r.enter());
                // One job with held messages, under the owner's policy and
                // exponent range; `None` releases it to the owner.
                let execute = |job: LookAheadJob<T>, capture: &xc_core::MessageCapture| {
                    xc_core::with_message_capture(Some(capture.clone()), || {
                        if (rug::float::exp_min(), rug::float::exp_max()) != range {
                            return None;
                        }
                        match &policy {
                            Some(policy) => {
                                xc_numerics::hp_runtime::run_hp_with_policy(policy, job).ok()
                            }
                            None => Some(job()),
                        }
                    })
                };
                loop {
                    let job = {
                        let mut state = worker.lock();
                        while !state.stopped
                            && state
                                .slots
                                .iter()
                                .any(|(_, _, slot)| matches!(slot, LookAheadSlot::Done(..)))
                        {
                            state = worker
                                .changed
                                .wait(state)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        let runnable = !state.stopped;
                        let next = state
                            .slots
                            .iter_mut()
                            .find(|(_, _, slot)| matches!(slot, LookAheadSlot::Queued(_)));
                        match next {
                            Some((_, _, slot)) if runnable => {
                                match std::mem::replace(slot, LookAheadSlot::Running) {
                                    LookAheadSlot::Queued(job) => job,
                                    _ => unreachable!("selected a queued job"),
                                }
                            }
                            _ => {
                                for (_, _, slot) in &mut state.slots {
                                    if matches!(slot, LookAheadSlot::Queued(_)) {
                                        *slot = LookAheadSlot::Closed;
                                    }
                                }
                                worker.changed.notify_all();
                                return;
                            }
                        }
                    };
                    let capture = xc_core::MessageCapture::default();
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        execute(job, &capture)
                    }));
                    let mut reservation = None;
                    let outcome = match outcome {
                        Ok(Some(value)) => {
                            let messages = capture.take();
                            let bytes = retained_bytes(&value).and_then(|n| {
                                messages
                                    .iter()
                                    .try_fold(n, |n, m| n.checked_add(m.capacity() as u64 + 32))
                            });
                            let admitted = bytes.and_then(|bytes| match &resources {
                                Some(r) => r.try_reserve_retained(bytes).ok().map(Some),
                                None => Some(None),
                            });
                            match admitted {
                                Some(guard) => {
                                    reservation = guard;
                                    Some(Ok((value, messages)))
                                }
                                None => None, // Retry inline; never retain a budget stop.
                            }
                        }
                        Ok(None) => None,
                        Err(panic) => Some(Err(panic)),
                    };
                    let mut state = worker.lock();
                    if let Some((_, _, slot)) = state.slots.iter_mut().find(|(_, _, slot)| {
                        matches!(slot, LookAheadSlot::Running | LookAheadSlot::DiscardRunning)
                    }) {
                        *slot = if matches!(slot, LookAheadSlot::DiscardRunning) {
                            LookAheadSlot::Closed
                        } else {
                            match outcome {
                                Some(value) => LookAheadSlot::Done(value, reservation),
                                None => LookAheadSlot::Closed,
                            }
                        };
                    }
                    worker.changed.notify_all();
                }
            })
            .ok()?;
        Some(Self {
            shared,
            range,
            thread: Some(thread),
        })
    }

    /// Take the result of `id` when `matches` accepts the inputs it was
    /// computed from, waiting while it runs; deliver its held messages here.
    /// `None` means compute inline. A job not yet started is withdrawn.
    pub(crate) fn claim(&self, id: &str, matches: impl FnOnce(&K) -> bool) -> Option<T>
    where
        K: Clone,
    {
        let usable = (rug::float::exp_min(), rug::float::exp_max()) == self.range;
        // Compare inputs outside the lock; a key never changes.
        let key = self
            .shared
            .lock()
            .slots
            .iter()
            .find(|(name, _, _)| name == id)
            .map(|(_, key, _)| key.clone())?;
        let accepted = usable && matches(&key);
        let mut state = self.shared.lock();
        let outcome = loop {
            let (_, _, slot) = state.slots.iter_mut().find(|(name, _, _)| name == id)?;
            if !accepted {
                *slot = if matches!(slot, LookAheadSlot::Running | LookAheadSlot::DiscardRunning) {
                    LookAheadSlot::DiscardRunning
                } else {
                    LookAheadSlot::Closed
                };
                self.shared.changed.notify_all();
                return None;
            }
            match std::mem::replace(slot, LookAheadSlot::Closed) {
                LookAheadSlot::Running => {
                    *slot = LookAheadSlot::Running;
                    state = self
                        .shared
                        .changed
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                LookAheadSlot::Done(outcome, _reservation) => break outcome,
                LookAheadSlot::Queued(_)
                | LookAheadSlot::Closed
                | LookAheadSlot::DiscardRunning => {
                    self.shared.changed.notify_all();
                    return None;
                }
            }
        };
        self.shared.changed.notify_all();
        drop(state);
        match outcome {
            Ok((value, messages)) => {
                for message in messages {
                    xc_core::emit_message(message);
                }
                #[cfg(test)]
                LOOKAHEAD_RESULTS_TAKEN.with(|taken| taken.set(taken.get() + 1));
                Some(value)
            }
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

#[cfg(test)]
impl<K, T> LookAhead<K, T> {
    /// Wait until the bounded lane has a result or has exhausted its jobs.
    pub(crate) fn wait_idle(&self) {
        let mut state = self.shared.lock();
        while !state
            .slots
            .iter()
            .any(|(_, _, slot)| matches!(slot, LookAheadSlot::Done(..)))
            && state.slots.iter().any(|(_, _, slot)| {
                matches!(slot, LookAheadSlot::Queued(_) | LookAheadSlot::Running)
            })
        {
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl<K, T> Drop for LookAhead<K, T> {
    fn drop(&mut self) {
        self.shared.lock().stopped = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Results taken from look-ahead lanes on this thread (tests only).
#[cfg(test)]
pub(crate) fn lookahead_results_taken() -> usize {
    LOOKAHEAD_RESULTS_TAKEN.with(std::cell::Cell::get)
}

/// Count compact JSON bytes without allocating a second serialized report.
pub(crate) fn serialized_json_bytes(value: &impl serde::Serialize) -> anyhow::Result<u64> {
    struct Counter(u64);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len() as u64)
                .ok_or_else(|| std::io::Error::other("retained size overflow"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Counter(0);
    serde_json::to_writer(&mut count, value)?;
    Ok(count.0)
}

/// Conservative heap allowance from streamed JSON size; no materialized JSON tree.
/// Includes a per-byte factor for Rust containers, scalar storage, and allocation slack.
pub(crate) fn retained_json_bytes(value: &impl serde::Serialize) -> anyhow::Result<u64> {
    serialized_json_bytes(value)?
        .checked_mul(64)
        .and_then(|n| n.checked_add(4096))
        .ok_or_else(|| anyhow::anyhow!("retained size overflow"))
}

pub(crate) fn reserve_working(bytes: u128) -> anyhow::Result<Option<xc_core::MemoryReservation>> {
    let bytes = u64::try_from(bytes)
        .map_err(|_| anyhow::anyhow!("run memory budget exceeded: workspace size overflow"))?;
    let Some(resources) = xc_core::RunResources::current() else {
        return Ok(None);
    };
    match resources.reserve_working(bytes) {
        Ok(guard) => Ok(Some(guard)),
        Err(first) => {
            // Retention is optional; release memo-only allocations before
            // reporting that required numerical work exceeds the run budget.
            if let Some(memo) = xc_cache::ValidatedValueMemo::current() {
                memo.clear();
                Ok(Some(resources.reserve_working(bytes)?))
            } else {
                Err(first.into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn advisory_estimates_respect_explicit_owners_and_overflow() {
        assert!(!advisory_policy(None).unwrap());
        assert!(!advisory_policy(Some("strict")).unwrap());
        assert!(advisory_policy(Some("advisory")).unwrap());
        assert!(advisory_policy(Some("warn")).is_err());
        let _outer = xc_core::RunResources::with_memory_policy(16, 1, true)
            .unwrap()
            .enter();
        assert!(!reject_projection("test", 17, 16));
        assert!(reject_projection("test", u128::MAX, 16));
        assert!(reserve_working(u128::MAX).is_err());
        let _inner = xc_core::RunResources::new(16).unwrap().enter();
        assert!(reject_projection("test", 17, 16));
        assert!(reserve_working(17).is_err());
    }

    #[test]
    fn capture_policy_uses_nested_owner_budget_and_restores_environment() {
        let baseline = CaptureResourcePolicy::from_environment().unwrap();
        let outer = xc_core::RunResources::new(128u64 << 30).unwrap();
        {
            let _scope = outer.enter();
            let expected = CaptureResourcePolicy {
                maximum_working_bytes: 128u64 << 30,
                ..baseline.clone()
            };
            assert_eq!(CaptureResourcePolicy::from_environment().unwrap(), expected);
            {
                let nested = xc_core::RunResources::new(64 << 10).unwrap();
                let _scope = nested.enter();
                assert_eq!(
                    CaptureResourcePolicy::from_environment().unwrap(),
                    CaptureResourcePolicy {
                        maximum_working_bytes: 64 << 10,
                        ..baseline.clone()
                    }
                );
            }
            assert_eq!(CaptureResourcePolicy::from_environment().unwrap(), expected);
        }
        assert_eq!(CaptureResourcePolicy::from_environment().unwrap(), baseline);
        assert_eq!(outer.usage().peak_bytes, 0);
    }

    type Jobs<T> = Vec<(String, u32, LookAheadJob<T>)>;

    // A job that reports its start, then waits for the test to release it.
    fn gated<T: Send + 'static>(
        value: impl FnOnce() -> T + Send + 'static,
    ) -> (LookAheadJob<T>, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (started, on_start) = mpsc::channel();
        let (release, gate) = mpsc::channel::<()>();
        let gate = Mutex::new(gate);
        let job: LookAheadJob<T> = Box::new(move || {
            started.send(()).unwrap();
            gate.lock().unwrap().recv().unwrap();
            value()
        });
        (job, on_start, release)
    }

    #[test]
    fn lookahead_delivers_results_and_messages_at_the_claim_in_order() {
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (first, started, release) = gated(|| {
            xc_core::progress_message!("first job message");
            let _stage = Stage::new("lookahead test stage");
            10
        });
        let counted = |value| -> LookAheadJob<u32> {
            let ran = Arc::clone(&ran);
            Box::new(move || {
                ran.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                value
            })
        };
        let jobs: Jobs<u32> = vec![
            ("a".into(), 1, first),
            ("b".into(), 2, counted(20)),
            ("c".into(), 3, counted(30)),
        ];
        let lane = LookAhead::start(jobs).unwrap();
        started.recv().unwrap();
        // Not started: withdrawn and computed inline by the owner.
        assert_eq!(lane.claim("c", |key| *key == 3), None);
        // Inputs differ from the recorded key: withdrawn as well.
        assert_eq!(lane.claim("b", |key| *key == 99), None);
        assert_eq!(lane.claim("unknown", |_| true), None);
        // The owner waits for a running job, which is released meanwhile.
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            release.send(()).unwrap();
        });
        let capture = xc_core::MessageCapture::default();
        let taken = lookahead_results_taken();
        let first = xc_core::with_message_capture(Some(capture.clone()), || {
            lane.claim("a", |key| *key == 1)
        });
        releaser.join().unwrap();
        assert_eq!(first, Some(10));
        assert_eq!(lookahead_results_taken(), taken + 1);
        let messages = capture.take();
        assert_eq!(messages.len(), 3, "{messages:?}");
        assert_eq!(messages[0], "first job message");
        assert_eq!(messages[1], "research stage lookahead test stage: started");
        assert!(messages[2].starts_with("research stage lookahead test stage: ended after "));
        // A taken result is gone, and withdrawn jobs never ran.
        assert_eq!(lane.claim("a", |_| true), None);
        drop(lane);
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn lookahead_panics_resume_at_the_claim_and_jobs_keep_the_owner_configuration() {
        let (job, started, release) = gated(|| -> u32 { panic!("look-ahead job failure") });
        let lane = LookAhead::start(vec![("p".to_owned(), 0, job)]).unwrap();
        started.recv().unwrap();
        release.send(()).unwrap();
        let panic =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lane.claim("p", |_| true)))
                .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"look-ahead job failure")
        );
        // Started run to completion and claimed: (workers, policy, held message).
        let observe = || {
            let (job, started, release) = gated(|| {
                xc_core::progress_message!("from the job");
                (
                    rayon::current_num_threads(),
                    xc_numerics::hp_runtime::active_policy(),
                )
            });
            let lane = LookAhead::start(vec![("o".to_owned(), 0, job)])?;
            started.recv().unwrap();
            release.send(()).unwrap();
            let capture = xc_core::MessageCapture::default();
            let observed =
                xc_core::with_message_capture(Some(capture.clone()), || lane.claim("o", |_| true));
            assert_eq!(capture.take(), ["from the job"]);
            observed
        };
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(pool.install(observe), None);
        }
        let full = xc_numerics::hp_runtime::HpRuntimePolicy::default();
        let observed = xc_numerics::hp_runtime::run_hp_with_policy(&full, observe).unwrap();
        assert_eq!(observed.map(|(_, policy)| policy), Some(Some(full)));
        let safe =
            xc_numerics::hp_runtime::HpRuntimePolicy::safe_capped(2, 8 << 20, "test").unwrap();
        xc_numerics::hp_runtime::run_hp_with_policy(&safe, || {
            let jobs: Jobs<u32> = vec![("x".into(), 0, Box::new(|| 1))];
            assert!(LookAhead::start(jobs).is_none());
        })
        .unwrap();
    }

    #[test]
    fn lookahead_bounds_completed_results_and_releases_rejected_values() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Value {
            bytes: Vec<u8>,
            dropped: Arc<AtomicUsize>,
        }
        impl Drop for Value {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        let ran = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let jobs: Jobs<Value> = (0..3)
            .map(|i| {
                let ran = ran.clone();
                let dropped = dropped.clone();
                (
                    i.to_string(),
                    i,
                    Box::new(move || {
                        ran.fetch_add(1, Ordering::SeqCst);
                        Value {
                            bytes: vec![0u8; 40],
                            dropped,
                        }
                    }) as LookAheadJob<_>,
                )
            })
            .collect();
        let lane =
            LookAhead::start_reserved(jobs, None, |v| Some(v.bytes.capacity() as u64)).unwrap();
        lane.wait_idle();
        assert_eq!(
            ran.load(Ordering::SeqCst),
            1,
            "only one completed result may wait"
        );
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        assert!(lane.claim("0", |_| false).is_none());
        lane.wait_idle();
        assert_eq!(
            ran.load(Ordering::SeqCst),
            2,
            "rejecting a completed result unblocks the lane"
        );
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        let claimed = lane.claim("1", |_| true).unwrap();
        assert_eq!(claimed.bytes.len(), 40);
        drop(claimed);
        lane.wait_idle();
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
        drop(lane);
        assert_eq!(dropped.load(Ordering::SeqCst), 3);
        let jobs: Jobs<Vec<u8>> = vec![("unaccountable".into(), 0, Box::new(|| vec![0; 101]))];
        let lane = LookAhead::start_reserved(jobs, None, |_| None).unwrap();
        lane.wait_idle();
        assert!(lane.claim("unaccountable", |_| true).is_none());
    }

    #[test]
    fn budgeted_lookahead_declines_before_jobs_and_releases_optional_inputs_for_inline_work() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let resources = xc_core::RunResources::new(100).unwrap();
        let _scope = resources.enter();
        let retained = resources.try_reserve_retained(60).unwrap();
        let optional_inputs = resources.try_reserve_retained(20).unwrap();
        // The same required work fits without speculative inputs. Under the
        // previous scheduling policy those inputs could block its admission.
        assert!(resources.try_reserve_working(40).is_err());
        let ran = Arc::new(AtomicUsize::new(0));
        let counted = ran.clone();
        let jobs: Jobs<Vec<u8>> = vec![(
            "optional".into(),
            0,
            Box::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
                vec![0; 20]
            }),
        )];
        assert!(LookAhead::start_reserved(jobs, Some(optional_inputs), |v| {
            Some(v.capacity() as u64)
        })
        .is_none());
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        assert_eq!(resources.usage().retained_bytes, 60);
        let work = reserve_working(40).unwrap().unwrap();
        assert_eq!(resources.usage().working_bytes, 40);
        assert_eq!(resources.usage().peak_bytes, 100);
        drop(work);
        assert!(
            reserve_working(41).is_err(),
            "required work still obeys the total budget"
        );
        assert_eq!(resources.usage().working_bytes, 0);
        drop(retained);
        assert!(
            reserve_working(101).is_err(),
            "an impossible workspace remains refused"
        );
        assert_eq!(resources.usage().retained_bytes, 0);
    }

    #[test]
    fn checkpoint_caller_limit_rejects_before_deserialization_and_keeps_identity() {
        struct RefuseDeserialize;
        impl<'de> serde::Deserialize<'de> for RefuseDeserialize {
            fn deserialize<D: serde::Deserializer<'de>>(
                _: D,
            ) -> std::result::Result<Self, D::Error> {
                panic!("oversized checkpoint must be refused before decoding");
            }
        }
        let root = xc_core::test_support::TestDir::new("checkpoint-caller-limit");
        let store = Checkpoints::local(&"caller limit", root.to_path_buf()).unwrap();
        store.save("value", &vec!["1", "2", "3"]).unwrap();
        let limited = store.limited_bytes(1);
        assert_eq!(limited.identity, store.identity);
        assert!(limited
            .load::<RefuseDeserialize>("value")
            .unwrap()
            .is_none());
        assert_eq!(
            store.load::<Vec<String>>("value").unwrap().unwrap(),
            ["1", "2", "3"]
        );
        assert_eq!(store.limited_bytes(u64::MAX).max_bytes, store.max_bytes);
    }

    #[test]
    fn checkpoints_reject_legacy_content_only_identity() {
        let root_dir = xc_core::test_support::TestDir::new("build-bound");
        let root = root_dir.to_path_buf();
        let key = ("legacy", "same inputs");
        let legacy = Checkpoints {
            directory: Some(root.clone()),
            identity: ContentDigest::sha256(&serde_json::to_vec(&key).unwrap()),
            max_bytes: 1024,
            verbose: false,
            shared_directory: false,
            completion_digest: Default::default(),
        };
        legacy.save("block", &vec![1, 2, 3]).unwrap();
        let current = Checkpoints::local(&key, root.clone()).unwrap();
        assert_ne!(legacy.identity, current.identity);
        assert!(current.load::<Vec<u32>>("block").unwrap().is_none());
        assert_eq!(env!("XC_CHECKPOINT_BUILD_ID").len(), 64);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn refresh_blocks_shared_worker_reads_and_preserves_operation_private_spill() {
        let root = xc_core::test_support::TestDir::new("checkpoint-refresh-worker");
        let mut shared = Checkpoints::local(&"shared", root.join("shared")).unwrap();
        shared.shared_directory = true;
        let scratch = Checkpoints::local(&"isolated", root.join("scratch")).unwrap();
        shared.save("block", &7_u32).unwrap();
        xc_core::with_execution_checkpoint_reads(false, || {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        assert_eq!(shared.load::<u32>("block").unwrap(), None);
                        scratch.save("block", &11_u32).unwrap();
                        assert_eq!(scratch.load::<u32>("block").unwrap(), Some(11));
                    })
                    .join()
                    .unwrap();
            });
        });
    }

    #[test]
    fn checkpoint_reuse_binds_sources_and_rejects_corruption_and_resource_excess() {
        let root_dir = xc_core::test_support::TestDir::new("checkpoint-test");
        let root = root_dir.to_path_buf();
        let store = Checkpoints {
            directory: Some(root.clone()),
            identity: ContentDigest::sha256(b"source A and policy"),
            max_bytes: 1024,
            verbose: false,
            shared_directory: false,
            completion_digest: Default::default(),
        };
        store
            .save("block", &vec!["1.234567890123456789012345678901234567890"])
            .unwrap();
        let a: Vec<String> = store.load("block").unwrap().unwrap();
        assert_eq!(a[0], "1.234567890123456789012345678901234567890");
        let other = Checkpoints {
            directory: Some(root.clone()),
            identity: ContentDigest::sha256(b"source B and policy"),
            max_bytes: 1024,
            verbose: false,
            shared_directory: false,
            completion_digest: Default::default(),
        };
        assert!(other.load::<Vec<String>>("block").unwrap().is_none());
        let path = store.path("block").unwrap();
        std::fs::write(path, b"[]").unwrap();
        assert!(store.load::<Vec<String>>("block").unwrap().is_none());
        assert!(store.save("too-large", &"x".repeat(1025)).is_err());
        assert!(store.load::<String>("too-large").unwrap().is_none());
        std::fs::remove_dir_all(root).unwrap();
    }
}
