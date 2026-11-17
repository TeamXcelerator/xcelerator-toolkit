//! Optional exact GPU contraction of the shared prime cosine matrix.
//!
//! This child keeps the parent's event/guard selection and metadata. Exact
//! integer contractions enclose the same rational action, but need not produce
//! the parent's intermediate interval endpoints. Only a unique nonzero final
//! rounding is accepted here. Zero and unresolved results use the original
//! directed row calculation at this same guard, preserving signed-zero bytes
//! and avoiding an enclosure-width regression. Backend failures never retry.

use super::*;
use xc_numerics::exact_product::ProductShape;
use xc_numerics::modular_product::ProductBackend;
use xc_numerics::rational_interval_product::{
    self, ContractionAdmission, ContractionExecution, ContractionOptions,
};

type RowValues = Vec<Result<Option<Float>>>;
type RowResults = Vec<RowValues>;

/// Shrink only an unstarted tile. Completed tiles are retained in row order;
/// any error after entering a product backend remains fatal, even if its
/// cause chain also contains a preflight admission marker.
fn admitted_row_tiles<T>(
    count: usize,
    mut tile_rows: usize,
    mut compute: impl FnMut(usize, usize) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    anyhow::ensure!(tile_rows > 0, "positive response tile size required");
    let mut rows = Vec::with_capacity(count);
    let mut start = 0;
    while start < count {
        let end = start + tile_rows.min(count - start);
        match compute(start, end) {
            Ok(mut values) => {
                anyhow::ensure!(
                    values.len() == end - start,
                    "response tile row count differs"
                );
                rows.append(&mut values);
                start = end;
            }
            Err(error)
                if error.is::<ContractionAdmission>()
                    && !error.is::<ContractionExecution>()
                    && end - start > 1 =>
            {
                tile_rows = (end - start) / 2;
                eprintln!(
                    "[HP] prime-response workspace admission: reducing unstarted tile from {} to {tile_rows} rows; same backend and precision; reason: {error:#}",
                    end - start,
                );
            }
            Err(error) => {
                return Err(if start > 0 {
                    error.context(ContractionExecution)
                } else {
                    error
                });
            }
        }
    }
    Ok(rows)
}

fn parse_backend(value: &str) -> Result<ProductBackend> {
    match value {
        "cpu" => Ok(ProductBackend::Cpu),
        "auto" => Ok(ProductBackend::Auto),
        "cuda" => Ok(ProductBackend::Cuda),
        _ => bail!("XC_PRIME_RESPONSE_BACKEND must be cpu, auto, or cuda"),
    }
}

fn configured_backend() -> Result<ProductBackend> {
    match std::env::var("XC_PRIME_RESPONSE_BACKEND") {
        Ok(value) => parse_backend(&value),
        Err(std::env::VarError::NotPresent) => Ok(ProductBackend::Cpu),
        Err(error) => Err(error.into()),
    }
}

/// Strict CUDA must not disappear through the parent's optional batch refusal.
pub(super) fn requires_batch() -> Result<bool> {
    Ok(configured_backend()? == ProductBackend::Cuda)
}

/// Validate explicit execution policy before expensive quadrature preparation.
pub(super) fn validate_configuration() -> Result<()> {
    if configured_backend()? == ProductBackend::Cuda {
        configured_workspace()?;
        configured_tile_rows()?;
        configured_host_workers(true)?;
    }
    Ok(())
}

fn configured_workspace() -> Result<u64> {
    match std::env::var("XC_PRIME_RESPONSE_GPU_MAXIMUM_BYTES") {
        Ok(value) => {
            anyhow::ensure!(
                !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
                "XC_PRIME_RESPONSE_GPU_MAXIMUM_BYTES must be positive ASCII u64 bytes"
            );
            let bytes = value.parse::<u64>()?;
            anyhow::ensure!(bytes > 0, "positive prime-response GPU workspace required");
            Ok(bytes)
        }
        Err(std::env::VarError::NotPresent) => Ok(4 << 30),
        Err(error) => Err(error.into()),
    }
}

fn configured_tile_rows() -> Result<usize> {
    match std::env::var("XC_PRIME_RESPONSE_GPU_TILE_ROWS") {
        Ok(value) => {
            anyhow::ensure!(
                !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
                "XC_PRIME_RESPONSE_GPU_TILE_ROWS must be positive ASCII rows"
            );
            let rows = value.parse::<usize>()?;
            anyhow::ensure!(
                (1..=8193).contains(&rows),
                "GPU tile rows must be between 1 and 8193"
            );
            Ok(rows)
        }
        Err(std::env::VarError::NotPresent) => Ok(64),
        Err(error) => Err(error.into()),
    }
}

fn host_worker_policy(value: Option<&str>, allowed: usize) -> Result<usize> {
    let Some(value) = value else {
        return Ok(allowed.min(4));
    };
    anyhow::ensure!(
        !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
        "XC_PRIME_RESPONSE_GPU_HOST_WORKERS must be positive ASCII workers"
    );
    let workers = value.parse::<usize>()?;
    anyhow::ensure!(
        workers > 0,
        "positive prime-response GPU host workers required"
    );
    if workers > allowed {
        return Err(anyhow::anyhow!(
            "prime-response GPU host workers {workers} exceed admitted caller/pool/resource limit {allowed}"
        ).context(ContractionAdmission));
    }
    Ok(workers)
}

fn configured_host_workers(parallel: bool) -> Result<usize> {
    let allowed = rayon::current_num_threads()
        .min(
            xc_core::RunResources::current()
                .map_or(usize::MAX, |resources| resources.worker_limit()),
        )
        .min(if parallel { usize::MAX } else { 1 });
    if let Some(admitted) = ADMITTED_HOST_WORKERS.with(std::cell::Cell::get) {
        return Ok(admitted.min(allowed));
    }
    match std::env::var("XC_PRIME_RESPONSE_GPU_HOST_WORKERS") {
        Ok(value) => host_worker_policy(Some(&value), allowed),
        Err(std::env::VarError::NotPresent) => host_worker_policy(None, allowed),
        Err(error) => Err(error.into()),
    }
}

thread_local! {
    static ADMITTED_HOST_WORKERS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Snapshot the already validated request before a phase narrows its pool.
/// The explicit CUDA choice and ordinary invalid-request refusal are retained.
pub(super) fn admission_configuration() -> Result<(Option<usize>, u128)> {
    validate_configuration()?;
    if configured_backend()? == ProductBackend::Cuda {
        Ok((
            Some(configured_host_workers(true)?),
            u128::from(configured_workspace()?),
        ))
    } else {
        Ok((None, 0))
    }
}

pub(super) fn with_admitted_host_workers<R>(requested: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ADMITTED_HOST_WORKERS.with(|value| value.set(self.0));
        }
    }
    let previous = ADMITTED_HOST_WORKERS.with(|value| value.replace(requested));
    let _restore = Restore(previous);
    f()
}

fn admit_integer_row(
    numerators: &[Integer],
    denominator: &Integer,
    sine: &Rational,
    maximum_bits: u128,
) -> Result<()> {
    let sine_bits =
        u128::from(sine.numer().significant_bits()) + u128::from(sine.denom().significant_bits());
    // Canonical reduction only removes a common factor. This upper bound can
    // certify the ORIGINAL reduced-rational budget without performing GCDs.
    // Zero is canonical 0/1 regardless of the common denominator.
    let upper = sine_bits
        + numerators
            .iter()
            .map(|value| {
                if value == &0 {
                    1
                } else {
                    u128::from(value.significant_bits())
                        + u128::from(denominator.significant_bits())
                }
            })
            .sum::<u128>();
    if upper <= maximum_bits {
        return Ok(());
    }
    // A loose bound must not reject a source admitted by the original kernel.
    let exact = sine_bits
        + numerators
            .iter()
            .map(|value| {
                let reduced = Rational::from((value.clone(), denominator.clone()));
                u128::from(reduced.numer().significant_bits())
                    + u128::from(reduced.denom().significant_bits())
            })
            .sum::<u128>();
    if exact > maximum_bits {
        bail!("prime-response row exceeds exact coefficient budget");
    }
    Ok(())
}

fn integer_row(prepared: &CoefficientSource<'_>, row: usize) -> Result<(Vec<Integer>, Rational)> {
    let common = prepared
        .common
        .as_ref()
        .expect("common source admitted before row preparation");
    // This is the same exact identity used by prime_coefficients before it
    // reduces every A/D to Rational. Keep A directly instead of reducing and
    // then dividing D by the reduced denominator to reconstruct A again.
    let mut numerators = prepared
        .arch_numerators(common, row)
        .into_iter()
        .enumerate()
        .map(|(k, alpha)| alpha * (2 * k))
        .collect::<Vec<_>>();
    numerators[row.abs_diff(prepared.modes)] +=
        Integer::from(&common.values[row] * &common.lcm) * 2;
    let sine = prepared.exact[row].clone() * (-4 * row.abs_diff(prepared.modes) as i64);
    admit_integer_row(&numerators, &common.denominator, &sine, 67_108_864)?;
    Ok((numerators, sine))
}

/// Additional simultaneous fallback storage. One fallback row is already
/// covered by the operand reservation. Charge every additional worker for
/// numerator/rational coexistence, converted interval coefficients, ordered
/// interval terms and MPFR scratch; result rows belong to the parent's budget.
/// This is independent of the contraction's own still-live reservation.
fn finishing_scratch_per_row(
    inner: usize,
    left_bits: u32,
    denominator_bits: u32,
    work: u32,
) -> u128 {
    let integer_bytes = u128::from(left_bits.max(denominator_bits)).div_ceil(8) + 128;
    let scalar_bytes = u128::from(work).div_ceil(8) + 128;
    8 * (inner as u128 + 1) * (2 * integer_bytes + 8 * scalar_bytes)
}

struct FinishingSchedule {
    workers: usize,
    _scratch: Option<xc_core::MemoryReservation>,
}

fn admit_finishing(
    resources: &xc_core::RunResources,
    rows: usize,
    requested_workers: usize,
    per_row_bytes: u128,
) -> Result<FinishingSchedule> {
    let workers = requested_workers
        .min(rows)
        .min(resources.worker_limit())
        .min(rayon::current_num_threads());
    let serial = || FinishingSchedule {
        workers: 1,
        _scratch: None,
    };
    if workers <= 1 {
        return Ok(serial());
    }
    let Some(extra_bytes) = per_row_bytes
        .checked_mul((workers - 1) as u128)
        .and_then(|bytes| u64::try_from(bytes).ok())
    else {
        return Ok(serial());
    };
    match resources.try_reserve_working(extra_bytes) {
        Ok(scratch) => Ok(FinishingSchedule {
            workers,
            _scratch: Some(scratch),
        }),
        Err(_capacity_error) => {
            // This typed ledger API fails only for capacity or cancellation.
            // Cancellation is never an optional-optimization refusal. No
            // backend or numerical error is caught here, and the completed
            // contraction is not repeated when capacity selects serial work.
            resources.check_cancelled()?;
            Ok(serial())
        }
    }
}

/// Exactly the admitted number of serial row producers bounds live fallback
/// scratch. Indexed group collection is followed by a SERIAL Result reduction:
/// Rayon short-circuit collection must not select a later row's fatal error.
fn finish_rows_in_order<T: Send>(
    count: usize,
    schedule: &FinishingSchedule,
    resources: &xc_core::RunResources,
    finish: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    if schedule.workers <= 1 || count <= 1 {
        return (0..count).map(finish).collect();
    }
    xc_numerics::mpfr_interval::ensure_uniform_exponent_range()?;
    let chunk = count.div_ceil(schedule.workers);
    let groups = (0..count.div_ceil(chunk))
        .into_par_iter()
        .map(|job| {
            let _scope = resources.enter();
            let start = job * chunk;
            (start..(start + chunk).min(count))
                .map(&finish)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    groups.into_iter().flatten().collect()
}

struct RowFinishing<'a, 'source> {
    prepared: &'a CoefficientSource<'source>,
    active: &'a [(usize, BatchEventGuard)],
    modes: usize,
    exponent: i64,
    p: u32,
    work: u32,
}

impl RowFinishing<'_, '_> {
    fn row(
        &self,
        row: usize,
        cosines: &[I],
        sine: Option<&I>,
        failure: Option<&str>,
    ) -> Result<RowValues> {
        if let Some(message) = failure {
            return Ok(self
                .active
                .iter()
                .map(|_| Err(anyhow::anyhow!(message.to_owned())))
                .collect());
        }
        let mut reference = None;
        let mut values = Vec::with_capacity(self.active.len());
        for (column, (_, event)) in self.active.iter().enumerate() {
            let cosine = &cosines[column];
            let sum = if let Some(sine) = sine {
                cosine.add(
                    &sine
                        .mul(&event.pi)
                        .mul(&event.reduced)
                        .mul(&event.sines[row.abs_diff(self.modes)]),
                )
            } else {
                cosine.clone()
            };
            let value = match scale(&sum.mul(&event.coefficient), self.exponent)
                .and_then(|value| rounded(&value, self.p))
            {
                Ok(value) => value,
                Err(error) => {
                    values.push(Err(error));
                    continue;
                }
            };
            if value.as_ref().is_some_and(|value| !value.is_zero()) {
                values.push(Ok(value));
                continue;
            }
            // Keep the original event loop, every interval operation, and the
            // exact-zero/reference policy. Each row owns its fallback buffer.
            if reference.is_none() {
                let (cosine, _) = self.prepared.prime_coefficients(row)?;
                reference = Some(
                    cosine
                        .iter()
                        .enumerate()
                        .filter(|(_, value)| *value != &0)
                        .map(|(k, value)| (k, I::from_rational(value, self.work)))
                        .collect::<Vec<_>>(),
                );
            }
            values.push(apply_batch_row(
                reference.as_ref().unwrap(),
                sine,
                event,
                row,
                self.modes,
                self.exponent,
                self.p,
                self.work,
            ));
        }
        Ok(values)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_rows(
    prepared: &CoefficientSource<'_>,
    active: &[(usize, BatchEventGuard)],
    modes: usize,
    exponent: i64,
    p: u32,
    work: u32,
    parallel: bool,
    available: u128,
) -> Result<Option<RowResults>> {
    let backend = configured_backend()?;
    // Automatic GPU selection is deliberately unqualified until end-to-end
    // timings establish a winning range. The explicit CUDA path is strict.
    if backend != ProductBackend::Cuda {
        return Ok(None);
    }
    let workspace = available.min(u128::from(configured_workspace()?));
    Ok(Some(apply_rows_with_backend(
        prepared, active, modes, exponent, p, work, parallel, workspace, backend,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn apply_rows_with_backend(
    prepared: &CoefficientSource<'_>,
    active: &[(usize, BatchEventGuard)],
    modes: usize,
    exponent: i64,
    p: u32,
    work: u32,
    parallel: bool,
    workspace: u128,
    backend: ProductBackend,
) -> Result<RowResults> {
    let common = prepared.common.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "exact prime-response GPU contraction requires admitted common-denominator preparation"
        )
        .context(ContractionAdmission)
    })?;
    anyhow::ensure!(!active.is_empty(), "nonempty GPU response batch required");
    anyhow::ensure!(prepared.modes == modes, "GPU response source mode mismatch");
    let inner = modes + 1;
    let count = prepared.exact.len();
    let tile_rows = count.min(configured_tile_rows()?);
    let workers = configured_host_workers(parallel)?;
    let left_bits = common
        .values
        .iter()
        .map(Integer::significant_bits)
        .max()
        .unwrap_or(0)
        + common.lcm.significant_bits()
        + (usize::BITS - count.max(1).leading_zeros())
        + (usize::BITS - (2 * modes).max(1).leading_zeros())
        + 4;
    let scalar_bytes = u128::from(work).div_ceil(8) + 128;
    // Optional operational timing stays outside mathematical payloads and
    // restart identities. Contraction includes CPU packing/reconstruction;
    // it must not be reported as device-only elapsed time.
    let timed = std::env::var("XC_RESPONSE_TIMING").is_ok_and(|value| value == "1");
    let batch_started = std::time::Instant::now();
    let mut preparation = std::time::Duration::ZERO;
    let mut contraction_time = std::time::Duration::ZERO;
    let mut finishing = std::time::Duration::ZERO;
    let result = admitted_row_tiles(count, tile_rows, |start, end| {
        let preparation_started = timed.then(std::time::Instant::now);
        let tile_rows = end - start;
        // This reservation covers borrowed operands excluded from the numerical
        // helper: the common integer row tile, cloned cosine columns, sine factors,
        // reduced rational row construction, and a serial reference-row fallback.
        // The parent's admitted extra/result space covers its events and row results.
        let operands_bytes = 4
            * (tile_rows as u128 * inner as u128 * (u128::from(left_bits).div_ceil(8) + 128)
                + active.len() as u128 * inner as u128 * 2 * scalar_bytes
                + tile_rows as u128 * 2 * scalar_bytes
                + workers.min(tile_rows) as u128
                    * inner as u128
                    * 8
                    * (u128::from(left_bits).div_ceil(8) + scalar_bytes));
        if workspace <= operands_bytes || workspace > u128::from(u64::MAX) {
            return Err(
                anyhow::anyhow!("prime-response GPU operand workspace admission refused")
                    .context(ContractionAdmission),
            );
        }
        let resources = xc_core::RunResources::current().ok_or_else(|| {
            anyhow::anyhow!("prime-response GPU contraction requires an active resource ledger")
                .context(ContractionAdmission)
        })?;
        let _operands_reservation = resources
            .try_reserve_estimated_working(operands_bytes as u64)
            .map_err(|error| anyhow::anyhow!(error).context(ContractionAdmission))?;
        let columns = (0..inner)
            .flat_map(|k| {
                active
                    .iter()
                    .map(move |(_, event)| event.cosines[k].clone())
            })
            .collect::<Vec<_>>();
        let options = ContractionOptions {
            backend,
            max_workspace_bytes: (workspace - operands_bytes) as u64,
            max_integer_bits: 67_108_864,
            max_exponent_span: 67_108_864,
            max_scalar_products: 1_000_000_000_000,
            max_modular_scalar_products: 1_000_000_000_000,
            workers,
        };
        let mut numerators = Vec::with_capacity((end - start) * inner);
        let mut sines = Vec::with_capacity(end - start);
        let mut failures = Vec::with_capacity(end - start);
        let jobs = workers.min(end - start);
        // Exactly `jobs` serial row producers bound preparation concurrency,
        // even when the surrounding Rayon pool has hundreds of workers.
        let mut prepared_rows = (0..jobs)
            .into_par_iter()
            .map(|job| {
                (start + job..end)
                    .step_by(jobs)
                    .map(|row| (row, integer_row(prepared, row)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        prepared_rows.sort_by_key(|(row, _)| *row);
        for (_, result) in prepared_rows {
            match result {
                Ok((cosine, sine)) => {
                    numerators.extend(cosine);
                    sines.push((sine != 0).then(|| I::from_rational(&sine, work)));
                    failures.push(None);
                }
                Err(error) => {
                    numerators.extend((0..inner).map(|_| Integer::new()));
                    sines.push(None);
                    failures.push(Some(error.to_string()));
                }
            }
        }
        // No error from contract, including post-entry resource refusal, is
        // interpreted as permission to switch backends or arithmetic routes.
        if let Some(started) = preparation_started {
            preparation += started.elapsed();
        }
        let contraction_started = timed.then(std::time::Instant::now);
        let contraction = rational_interval_product::contract(
            &numerators,
            &common.denominator,
            &columns,
            ProductShape {
                rows: end - start,
                inner,
                cols: active.len(),
            },
            work,
            options,
        );
        if let Some(started) = contraction_started {
            contraction_time += started.elapsed();
        }
        let contraction = contraction?;
        let finishing_started = timed.then(std::time::Instant::now);
        let schedule = admit_finishing(
            &resources,
            tile_rows,
            workers,
            finishing_scratch_per_row(
                inner,
                left_bits,
                common.denominator.significant_bits(),
                work,
            ),
        )?;
        let context = RowFinishing {
            prepared,
            active,
            modes,
            exponent,
            p,
            work,
        };
        let rows = finish_rows_in_order(tile_rows, &schedule, &resources, |local| {
            context.row(
                start + local,
                &contraction.values()[local * active.len()..(local + 1) * active.len()],
                sines[local].as_ref(),
                failures[local].as_deref(),
            )
        });
        if let Some(started) = finishing_started {
            finishing += started.elapsed();
        }
        rows
    });
    if timed {
        let elapsed = batch_started.elapsed();
        let other = elapsed.saturating_sub(preparation + contraction_time + finishing);
        xc_core::progress_message!(
            "[HP] prime-response tile timing: rows={count}, events={}, work={work} bits, workspace={workspace} bytes, host_workers={workers}, status={}; preparation={:.6}s; contraction_host_and_device={:.6}s; finishing={:.6}s; admission_or_unfinished={:.6}s; total={:.6}s",
            active.len(),
            if result.is_ok() { "tiles_returned" } else { "error" },
            preparation.as_secs_f64(),
            contraction_time.as_secs_f64(),
            finishing.as_secs_f64(),
            other.as_secs_f64(),
            elapsed.as_secs_f64(),
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_finished_rows(actual: &RowResults, expected: &RowResults) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                match (actual, expected) {
                    (Ok(Some(a)), Ok(Some(b))) => {
                        assert_eq!(a.to_integer_exp(), b.to_integer_exp());
                        assert_eq!(a.prec(), b.prec());
                        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
                    }
                    (Ok(None), Ok(None)) => {}
                    (Err(a), Err(b)) => assert_eq!(format!("{a:#}"), format!("{b:#}")),
                    (a, b) => panic!("finishing outcomes differ: {a:?} versus {b:?}"),
                }
            }
        }
    }

    #[test]
    fn parallel_finishing_admission_accounts_live_storage_and_preserves_scope() {
        let ordinary = finishing_scratch_per_row(121, 4096, 64, 6836);
        assert!(finishing_scratch_per_row(121, 4096, 32768, 6836) > ordinary);
        assert!(finishing_scratch_per_row(121, 4096, 64, 13672) > ordinary);
        rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| {
                let resources = xc_core::RunResources::with_worker_limit(1024, 4).unwrap();
                let _scope = resources.enter();
                // Model still-live contraction/operand reservations. Only 224
                // bytes remain, so three additional 100-byte rows cannot fit.
                let held = resources.try_reserve_working(800).unwrap();
                let serial = admit_finishing(&resources, 11, 8, 100).unwrap();
                assert_eq!(serial.workers, 1);
                assert_eq!(resources.usage().working_bytes, 800);
                assert_eq!(
                    finish_rows_in_order(11, &serial, &resources, Ok).unwrap(),
                    (0..11).collect::<Vec<_>>()
                );
                drop(held);
                let schedule = admit_finishing(&resources, 11, 8, 100).unwrap();
                assert_eq!(schedule.workers, 4, "respect the run's worker cap");
                assert_eq!(resources.usage().working_bytes, 300);
                let current = std::sync::atomic::AtomicUsize::new(0);
                let peak = std::sync::atomic::AtomicUsize::new(0);
                let result = finish_rows_in_order(11, &schedule, &resources, |row| {
                    let current_scope = xc_core::RunResources::current().unwrap();
                    let check = current_scope.try_reserve_working(1).unwrap();
                    assert!(check.belongs_to(&resources));
                    let active = current.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    peak.fetch_max(active, std::sync::atomic::Ordering::SeqCst);
                    current.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(row)
                })
                .unwrap();
                assert_eq!(result, (0..11).collect::<Vec<_>>());
                assert!(peak.load(std::sync::atomic::Ordering::SeqCst) <= 4);
                assert_eq!(resources.usage().working_bytes, 300);
                drop(schedule);
                assert_eq!(resources.usage().working_bytes, 0);
                assert_eq!(
                    admit_finishing(&resources, 11, 4, u128::MAX)
                        .unwrap()
                        .workers,
                    1
                );
                assert_eq!(admit_finishing(&resources, 11, 1, 100).unwrap().workers, 1);
                assert_eq!(admit_finishing(&resources, 1, 4, 100).unwrap().workers, 1);
                resources.cancel();
                let error = admit_finishing(&resources, 11, 4, 100).err().unwrap();
                assert!(error.is::<xc_core::ConfigError>());
                assert_eq!(error.to_string(), "run work cancelled by owner");
            });
    }

    #[test]
    fn parallel_finishing_keeps_first_fatal_row_and_nested_none_error_order() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                let resources = xc_core::RunResources::with_worker_limit(1 << 20, 4).unwrap();
                for workers in [1, 2, 4] {
                    let schedule = admit_finishing(&resources, 11, workers, 100).unwrap();
                    let error = finish_rows_in_order(11, &schedule, &resources, |row| {
                        if row == 1 || row == 8 {
                            Err(anyhow::anyhow!("fatal reference row {row}")
                                .context(ContractionExecution))
                        } else {
                            Ok(row)
                        }
                    })
                    .unwrap_err();
                    assert!(error.is::<ContractionExecution>());
                    assert!(format!("{error:#}").contains("fatal reference row 1"));
                    let rows = finish_rows_in_order(11, &schedule, &resources, |row| {
                        Ok(vec![if row == 1 {
                            Ok(None)
                        } else if row == 8 {
                            Err(anyhow::anyhow!("stored later cell error"))
                        } else {
                            Ok(Some(Float::with_val(128, row)))
                        }])
                    })
                    .unwrap();
                    assert!(rows[8][0].is_err(), "preserve the stored cell error");
                    assert!(
                        ordered_batch_rows(rows.into_iter().map(|mut row| row.remove(0)).collect())
                            .unwrap()
                            .is_none(),
                        "earlier unresolved row still suppresses later cell error"
                    );
                }
                assert_eq!(resources.usage().working_bytes, 0);
            });
    }

    #[test]
    fn parallel_finishing_rejects_mixed_worker_exponent_ranges_before_rows() {
        unsafe extern "C" {
            fn mpfr_set_emin(value: std::os::raw::c_long) -> i32;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .start_handler(|index| {
                if index != 0 {
                    assert_eq!(unsafe { mpfr_set_emin(-1000) }, 0);
                }
            })
            .build()
            .unwrap();
        pool.install(|| {
            let resources = xc_core::RunResources::with_worker_limit(1 << 20, 3).unwrap();
            let schedule = admit_finishing(&resources, 9, 3, 100).unwrap();
            let called = std::sync::atomic::AtomicBool::new(false);
            let error = finish_rows_in_order(9, &schedule, &resources, |row| {
                called.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(row)
            })
            .unwrap_err();
            assert!(error.to_string().contains("exponent range"));
            assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
        });
    }

    // Build and admit exactly one set of contraction values outside all
    // finishing timings. Test-owned values remain charged after each original
    // contraction owner is dropped. No artifact or cache is produced.
    fn with_finishing_fixture(
        backend: ProductBackend,
        modes: usize,
        p: u32,
        event_count: usize,
        kind: usize,
        test: impl FnOnce(&RowFinishing<'_, '_>, &[I], &[Option<I>], &xc_core::RunResources, u128),
    ) {
        let resources = xc_core::RunResources::with_worker_limit(2 << 30, 4).unwrap();
        let _scope = resources.enter();
        let exact = (0..2 * modes + 1)
            .map(|k| {
                let value = match kind {
                    0 => (k as i32 - modes as i32) * (k as i32 + 3),
                    1 => k as i32 - modes as i32,
                    _ => 0,
                };
                let denominator = if kind == 0 {
                    k + 5
                } else {
                    k.abs_diff(modes) + 5
                };
                (Float::with_val(p, value) / denominator)
                    .to_rational()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let prepared = CoefficientSource::new(&exact, modes, 2 << 30);
        let common = prepared.common.as_ref().unwrap();
        let work = 2 * p + 64;
        let length = Float::with_val(p, 1000).ln();
        let active = crate::ccm::try_prime_powers_up_to(1000).unwrap()[..event_count]
            .iter()
            .enumerate()
            .map(|(index, &(power, prime, _))| {
                (
                    index,
                    prepare_batch_event(modes, power, prime, &length, p, work, true)
                        .unwrap()
                        .unwrap(),
                )
            })
            .collect::<Vec<_>>();
        let columns = (0..=modes)
            .flat_map(|k| {
                active
                    .iter()
                    .map(move |(_, event)| event.cosines[k].clone())
            })
            .collect::<Vec<_>>();
        let mut numerator_rows = Vec::new();
        let mut sines = Vec::new();
        for row in 0..exact.len() {
            let (numerators, sine) = integer_row(&prepared, row).unwrap();
            numerator_rows.extend(numerators);
            sines.push((sine != 0).then(|| I::from_rational(&sine, work)));
        }
        let left_bits = numerator_rows
            .iter()
            .map(Integer::significant_bits)
            .max()
            .unwrap();
        let storage = (exact.len() * event_count * 2) as u64 * (u64::from(work).div_ceil(8) + 128);
        let _stored = resources.try_reserve_retained(storage).unwrap();
        let mut values = Vec::with_capacity(exact.len() * event_count);
        for start in (0..exact.len()).step_by(128) {
            let end = (start + 128).min(exact.len());
            let result = rational_interval_product::contract(
                &numerator_rows[start * (modes + 1)..end * (modes + 1)],
                &common.denominator,
                &columns,
                ProductShape {
                    rows: end - start,
                    inner: modes + 1,
                    cols: event_count,
                },
                work,
                ContractionOptions {
                    backend,
                    max_workspace_bytes: 1536 << 20,
                    max_integer_bits: 67_108_864,
                    max_exponent_span: 67_108_864,
                    max_scalar_products: 1_000_000_000_000,
                    max_modular_scalar_products: 1_000_000_000_000,
                    workers: 4,
                },
            )
            .unwrap();
            values.extend_from_slice(result.values());
        }
        let context = RowFinishing {
            prepared: &prepared,
            active: &active,
            modes,
            exponent: 0,
            p,
            work,
        };
        let scratch = finishing_scratch_per_row(
            modes + 1,
            left_bits,
            common.denominator.significant_bits(),
            work,
        );
        test(&context, &values, &sines, &resources, scratch);
    }

    #[test]
    fn parallel_finishing_exact_cells_reference_fallback_and_capacity_route() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                for p in [64, 128, 729] {
                    for kind in 0..3 {
                        with_finishing_fixture(
                            ProductBackend::Cpu,
                            3,
                            p,
                            4,
                            kind,
                            |context, values, sines, resources, scratch| {
                                let count = sines.len();
                                let columns = context.active.len();
                                let serial = admit_finishing(resources, count, 1, scratch).unwrap();
                                let finish = |row| {
                                    context.row(
                                        row,
                                        &values[row * columns..(row + 1) * columns],
                                        sines[row].as_ref(),
                                        None,
                                    )
                                };
                                let expected =
                                    finish_rows_in_order(count, &serial, resources, finish)
                                        .unwrap();
                                for workers in [2, 4] {
                                    let schedule =
                                        admit_finishing(resources, count, workers, scratch)
                                            .unwrap();
                                    assert_eq!(schedule.workers, workers);
                                    let actual =
                                        finish_rows_in_order(count, &schedule, resources, finish)
                                            .unwrap();
                                    assert_same_finished_rows(&actual, &expected);
                                    // Wider GPU intervals force the exact same
                                    // reference-row fallback as a zero result.
                                    let forced = vec![
                                        I::new(
                                            Float::with_val(context.work, -1),
                                            Float::with_val(context.work, 1)
                                        )
                                        .unwrap();
                                        columns
                                    ];
                                    let reference =
                                        |row| context.row(row, &forced, sines[row].as_ref(), None);
                                    let baseline =
                                        finish_rows_in_order(count, &serial, resources, reference)
                                            .unwrap();
                                    let actual = finish_rows_in_order(
                                        count, &schedule, resources, reference,
                                    )
                                    .unwrap();
                                    assert_same_finished_rows(&actual, &baseline);
                                }
                                // A typed capacity refusal affects scheduling only.
                                let available = resources.maximum_bytes()
                                    - resources.usage().retained_bytes
                                    - resources.usage().working_bytes;
                                let held = resources.try_reserve_working(available).unwrap();
                                let refused =
                                    admit_finishing(resources, count, 4, scratch).unwrap();
                                assert_eq!(refused.workers, 1);
                                let actual =
                                    finish_rows_in_order(count, &refused, resources, finish)
                                        .unwrap();
                                assert_same_finished_rows(&actual, &expected);
                                drop(held);
                                // Retain individual cell errors; do not promote
                                // them into an outer early-return or drop None.
                                let failed = context
                                    .row(
                                        0,
                                        &values[..columns],
                                        sines[0].as_ref(),
                                        Some("row source refused"),
                                    )
                                    .unwrap();
                                assert!(failed.iter().all(|value| value
                                    .as_ref()
                                    .unwrap_err()
                                    .to_string()
                                    == "row source refused"));
                            },
                        );
                    }
                }
            });
    }

    #[test]
    #[ignore = "supervised same-contraction CUDA row-finishing screen; no claim workload"]
    fn measure_parallel_gpu_row_finishing_same_contraction() {
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
            for (modes, p, events) in [(12, 192, 4), (12, 729, 4), (120, 3386, 32), (120, 3386, 64)] {
                with_finishing_fixture(ProductBackend::Cuda, modes, p, events, 0,
                    |context, values, sines, resources, scratch| {
                        let finish = |row| context.row(row, &values[row * events..(row + 1) * events], sines[row].as_ref(), None);
                        let serial = admit_finishing(resources, sines.len(), 1, scratch).unwrap();
                        let expected = finish_rows_in_order(sines.len(), &serial, resources, finish).unwrap();
                        for trial in 0..4 {
                            let order = if trial % 2 == 0 { [1, 2, 4] } else { [4, 2, 1] };
                            for workers in order {
                                let schedule = admit_finishing(resources, sines.len(), workers, scratch).unwrap();
                                assert_eq!(schedule.workers, workers);
                                let started = std::time::Instant::now();
                                let actual = finish_rows_in_order(sines.len(), &schedule, resources, finish).unwrap();
                                let seconds = started.elapsed().as_secs_f64();
                                assert_same_finished_rows(&actual, &expected);
                                println!("same_contraction_finishing modes={modes} p={p} work={} events={events} rows={} trial={trial} workers={workers} seconds={seconds:.6} extra_scratch_bytes={} exact_scalar_precision_sign_and_outcomes=passed contraction=precomputed_cuda screening_only=true", context.work, sines.len(), schedule._scratch.as_ref().map_or(0, xc_core::MemoryReservation::bytes));
                            }
                        }
                    });
            }
        });
    }

    #[test]
    fn admission_retiles_only_unstarted_rows_and_keeps_order() {
        let mut attempts = Vec::new();
        let got = admitted_row_tiles(11, 8, |start, end| {
            attempts.push((start, end));
            let limit = if start < 4 { 4 } else { 2 };
            if end - start > limit {
                return Err(anyhow::anyhow!("workspace refused").context(ContractionAdmission));
            }
            Ok((start..end).collect::<Vec<_>>())
        })
        .unwrap();
        assert_eq!(got, (0..11).collect::<Vec<_>>());
        assert_eq!(
            attempts,
            [(0, 8), (0, 4), (4, 8), (4, 6), (6, 8), (8, 10), (10, 11)]
        );
    }

    #[test]
    fn execution_errors_and_single_row_refusals_are_not_retried() {
        for completed in [false, true] {
            let mut calls = 0;
            let error = admitted_row_tiles::<usize>(4, 2, |start, end| {
                calls += 1;
                if completed && start == 0 {
                    return Ok((start..end).collect());
                }
                Err(anyhow::anyhow!("backend refused after entry")
                    .context(ContractionAdmission)
                    .context(ContractionExecution))
            })
            .unwrap_err();
            assert!(error.is::<ContractionExecution>());
            assert_eq!(calls, if completed { 2 } else { 1 });
        }
        let mut calls = 0;
        let error = admitted_row_tiles::<usize>(1, 8, |_, _| {
            calls += 1;
            Err(anyhow::anyhow!("single row too large").context(ContractionAdmission))
        })
        .unwrap_err();
        assert!(error.is::<ContractionAdmission>());
        assert_eq!(calls, 1);
        let mut calls = 0;
        assert!(admitted_row_tiles::<usize>(8, 8, |_, _| {
            calls += 1;
            Err(anyhow::anyhow!("unclassified backend failure"))
        })
        .is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn backend_selection_is_explicit() {
        assert_eq!(parse_backend("cpu").unwrap(), ProductBackend::Cpu);
        assert_eq!(parse_backend("auto").unwrap(), ProductBackend::Auto);
        assert_eq!(parse_backend("cuda").unwrap(), ProductBackend::Cuda);
        for invalid in ["", "CPU", " cuda", "cuda ", "approximate"] {
            assert!(parse_backend(invalid).is_err());
        }
    }

    #[test]
    fn host_workers_obey_explicit_and_shared_limits() {
        assert_eq!(host_worker_policy(None, 128).unwrap(), 4);
        assert_eq!(host_worker_policy(None, 2).unwrap(), 2);
        assert_eq!(host_worker_policy(Some("64"), 128).unwrap(), 64);
        for (value, allowed) in [("2", 1), ("129", 128)] {
            assert!(host_worker_policy(Some(value), allowed)
                .unwrap_err()
                .is::<ContractionAdmission>());
        }
        for invalid in ["", "0", "-1", "+4", " 4", "4.0", "18446744073709551616"] {
            assert!(host_worker_policy(Some(invalid), 128).is_err());
        }
    }

    #[test]
    fn raw_integer_rows_equal_original_reduced_coefficients() {
        let resources = xc_core::RunResources::new(256 << 20).unwrap();
        let _scope = resources.enter();
        for modes in [0usize, 1, 3, 8] {
            for precision in [64u32, 128, 3386] {
                let exact = (0..2 * modes + 1)
                    .map(|index| {
                        (Float::with_val(precision, index as i32 - modes as i32) / (index + 5))
                            .to_rational()
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                let prepared = CoefficientSource::new(&exact, modes, 256 << 20);
                let denominator = &prepared.common.as_ref().unwrap().denominator;
                for row in 0..exact.len() {
                    let (raw, sine) = integer_row(&prepared, row).unwrap();
                    let actual = raw
                        .into_iter()
                        .map(|value| Rational::from((value, denominator.clone())))
                        .collect::<Vec<_>>();
                    let (expected, expected_sine) = prepared.prime_coefficients(row).unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(sine, expected_sine);
                }
            }
        }
    }

    #[test]
    fn integer_row_budget_fallback_preserves_cancellation_and_exact_refusal() {
        let denominator = (Integer::from(1) << 4096u32) + 17;
        let numerators = [
            Integer::from(&denominator * 3),
            Integer::from(&denominator * -5),
            Integer::new(),
        ];
        let sine = Rational::new();
        // Reduced coefficients 3,-5,0 plus sine0 require exactly 9 bits by
        // the legacy numerator+denominator measure, despite huge raw inputs.
        assert!(admit_integer_row(&numerators, &denominator, &sine, 9).is_ok());
        let error = admit_integer_row(&numerators, &denominator, &sine, 8).unwrap_err();
        assert_eq!(
            error.to_string(),
            "prime-response row exceeds exact coefficient budget"
        );
        assert!(admit_integer_row(&[Integer::new()], &denominator, &sine, 2).is_ok());
        assert!(admit_integer_row(&[Integer::new()], &denominator, &sine, 1).is_err());
    }

    fn fixture_compare(backend: ProductBackend, p: u32, modes: usize, guard: u32) {
        fixture_compare_workspace(backend, p, modes, guard, 512 << 20);
    }

    fn fixture_compare_workspace(
        backend: ProductBackend,
        p: u32,
        modes: usize,
        guard: u32,
        workspace: u128,
    ) {
        fixture_compare_workspace_routes(backend, p, modes, guard, workspace, &[false, true]);
    }

    fn fixture_compare_workspace_routes(
        backend: ProductBackend,
        p: u32,
        modes: usize,
        guard: u32,
        workspace: u128,
        parallel_routes: &[bool],
    ) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                fixture_compare_workspace_on_pool(
                    backend,
                    p,
                    modes,
                    guard,
                    workspace,
                    parallel_routes,
                );
            });
    }

    fn fixture_compare_workspace_on_pool(
        backend: ProductBackend,
        p: u32,
        modes: usize,
        guard: u32,
        workspace: u128,
        parallel_routes: &[bool],
    ) {
        let resources = xc_core::RunResources::with_worker_limit(1 << 30, 4).unwrap();
        let _scope = resources.enter();
        for kind in 0..3 {
            let vector = (0..2 * modes + 1)
                .map(|k| {
                    let value = match kind {
                        0 => (k as i32 - modes as i32) * (k as i32 + 3),
                        1 => k as i32 - modes as i32,
                        _ => 0,
                    };
                    let divisor = if kind == 0 {
                        k + 5
                    } else {
                        k.abs_diff(modes) + 5
                    };
                    (Float::with_val(p, value) / divisor) >> (k.abs_diff(modes) % 7) as u32
                })
                .collect::<Vec<_>>();
            let exponent = vector
                .iter()
                .filter_map(Float::get_exp)
                .max()
                .map_or(0, i64::from);
            let exact = vector
                .iter()
                .map(|v| scale_float(v, -exponent, p).unwrap().to_rational().unwrap())
                .collect::<Vec<_>>();
            let prepared = CoefficientSource::new(&exact, modes, 1 << 30);
            let length = Float::with_val(p, 3);
            let work = p * 2 + guard;
            let events = [(2, 2), (4, 2), (9, 3), (16, 2)];
            let active = events
                .iter()
                .enumerate()
                .map(|(index, &(power, prime))| {
                    (
                        index,
                        prepare_batch_event(modes, power, prime, &length, p, work, false)
                            .unwrap()
                            .unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            for &parallel in parallel_routes {
                let actual = with_admitted_host_workers(Some(if parallel { 4 } else { 1 }), || {
                    apply_rows_with_backend(
                        &prepared, &active, modes, exponent, p, work, parallel, workspace, backend,
                    )
                })
                .unwrap();
                for (row, values) in actual.into_iter().enumerate() {
                    let (cosine, sine) = prepared.prime_coefficients(row).unwrap();
                    let cosine = cosine
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| *v != &0)
                        .map(|(k, v)| (k, I::from_rational(v, work)))
                        .collect::<Vec<_>>();
                    let sine = (sine != 0).then(|| I::from_rational(&sine, work));
                    for ((_, event), got) in active.iter().zip(values) {
                        let expected = apply_batch_row(
                            &cosine,
                            sine.as_ref(),
                            event,
                            row,
                            modes,
                            exponent,
                            p,
                            work,
                        )
                        .unwrap()
                        .unwrap();
                        let got = got.unwrap().unwrap();
                        assert_eq!(got.to_integer_exp(), expected.to_integer_exp());
                        assert_eq!(got.prec(), expected.prec());
                        assert_eq!(got.is_sign_negative(), expected.is_sign_negative());
                    }
                }
            }
        }
    }

    #[test]
    fn exact_contraction_rows_match_legacy_actions_and_signed_zeros() {
        for guard in [64, 4096] {
            fixture_compare(ProductBackend::Cpu, 128, 3, guard);
        }
    }

    #[test]
    fn constrained_workspace_rows_match_legacy_actions_and_signed_zeros() {
        fixture_compare_workspace(ProductBackend::Cpu, 128, 8, 64, 256 << 10);
    }

    #[test]
    #[ignore = "supervised automatic CUDA constrained workspace and exact action identity"]
    fn cuda_constrained_workspace_rows_match_legacy_actions_and_signed_zeros() {
        // Preserve the original automatic one-worker 32-MiB coverage. Forced
        // pipeline mode has a different fixed-buffer budget and is qualified
        // by the ample-workspace CUDA fixtures, not this automatic-mode test.
        fixture_compare_workspace_routes(ProductBackend::Cuda, 128, 256, 64, 32 << 20, &[false]);
        // Add explicit 64-MiB coverage for both one and four host workers.
        // The four-worker 32-MiB route can refuse AFTER backend entry, where
        // production correctly does not retile. These are planned separate
        // fixtures, never retries. Deterministic retile/error tests are separate.
        fixture_compare_workspace(ProductBackend::Cuda, 128, 256, 64, 64 << 20);
    }

    #[test]
    #[ignore = "supervised CUDA action qualification; includes zero and late guard cases"]
    fn cuda_contraction_rows_match_legacy_actions_and_signed_zeros() {
        for guard in [64, 4096] {
            fixture_compare(ProductBackend::Cuda, 128, 3, guard);
        }
    }

    #[test]
    #[ignore = "supervised high-precision complete action CUDA qualification; no concurrent claim GPU workload"]
    fn cuda_high_precision_actions_match_legacy_including_late_guards() {
        for p in [3386, 6708] {
            for guard in [64, 4096] {
                fixture_compare(ProductBackend::Cuda, p, 3, guard);
            }
        }
    }

    #[test]
    #[ignore = "supervised four-worker complete prime-action CPU/CUDA timing; all preparation included"]
    fn measure_high_precision_prime_actions_cpu_cuda() {
        use std::time::Instant;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            let resources = xc_core::RunResources::with_worker_limit(1 << 30, 4).unwrap();
            let _scope = resources.enter();
            let modes = 120usize;
            let events = [(2, 2), (4, 2), (8, 2), (9, 3), (16, 2), (25, 5), (27, 3), (997, 997)];
            for p in [3386u32, 6708] {
                let vector = (0..2 * modes + 1).map(|k| {
                    Float::with_val(p, k as i32 - 73) / (k + 5)
                }).collect::<Vec<_>>();
                let length = Float::with_val(p, 1000).ln();
                let run = |gpu: bool| {
                    let start = Instant::now();
                    let exponent = vector.iter().filter_map(Float::get_exp).max().map_or(0, i64::from);
                    let exact = vector.iter().map(|value| {
                        scale_float(value, -exponent, p).unwrap().to_rational().unwrap()
                    }).collect::<Vec<_>>();
                    let prepared = CoefficientSource::new(&exact, modes, 1 << 30);
                    let work = p * 2 + 64;
                    let active = events.iter().enumerate().map(|(index, &(power, prime))| {
                        (index, prepare_batch_event(modes, power, prime, &length, p, work, true)
                            .unwrap().expect("benchmark metadata must resolve at first guard"))
                    }).collect::<Vec<_>>();
                    let rows = if gpu {
                        apply_rows_with_backend(&prepared, &active, modes, exponent, p, work,
                            true, 768 << 20, ProductBackend::Cuda).unwrap()
                    } else {
                        (0..vector.len()).into_par_iter().map(|row| {
                            let (cosine, sine) = prepared.prime_coefficients(row).unwrap();
                            let cosine = cosine.iter().enumerate().filter(|(_, value)| *value != &0)
                                .map(|(k, value)| (k, I::from_rational(value, work))).collect::<Vec<_>>();
                            let sine = (sine != 0).then(|| I::from_rational(&sine, work));
                            active.iter().map(|(_, event)| apply_batch_row(&cosine, sine.as_ref(),
                                event, row, modes, exponent, p, work)).collect::<Vec<_>>()
                        }).collect::<Vec<_>>()
                    };
                    let mut actions = active.iter().map(|(_, event)| event.metadata.clone()).collect::<Vec<_>>();
                    for row in rows {
                        for (action, value) in actions.iter_mut().zip(row) {
                            action.push(value.unwrap().expect("benchmark action must resolve at first guard"));
                        }
                    }
                    (actions, start.elapsed().as_secs_f64())
                };
                let (cpu, cpu_seconds) = run(false);
                let (gpu, gpu_seconds) = run(true);
                for (cpu, gpu) in cpu.iter().flatten().zip(gpu.iter().flatten()) {
                    assert_eq!(cpu.to_integer_exp(), gpu.to_integer_exp());
                    assert_eq!(cpu.prec(), gpu.prec());
                    assert_eq!(cpu.is_sign_negative(), gpu.is_sign_negative());
                }
                println!("prime_actions modes=120 p={p} events=8 cpu_workers=4 gpu_host_workers=4 preparation=included metadata_and_action_identity=passed first_guard=64 cpu_seconds={cpu_seconds:.6} cuda_seconds={gpu_seconds:.6} ratio={:.4} ledger_peak={}", cpu_seconds/gpu_seconds, resources.usage().peak_bytes);
            }
        });
    }

    #[test]
    #[ignore = "isolated supervised CUDA batch/tile screening; run exact test with --test-threads=1"]
    fn measure_prime_actions_cuda_batch_tile_sweep() {
        use std::time::Instant;
        const RUN_BYTES: u64 = 2 << 30;
        const GPU_BYTES: u128 = 1536 << 20;
        struct RestoreEnvironment(Vec<(&'static str, Option<std::ffi::OsString>)>);
        impl Drop for RestoreEnvironment {
            fn drop(&mut self) {
                for (key, value) in self.0.iter().rev() {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
        let _restore = RestoreEnvironment(
            [
                "XC_PRIME_RESPONSE_GPU_TILE_ROWS",
                "XC_PRIME_RESPONSE_GPU_HOST_WORKERS",
            ]
            .into_iter()
            .map(|key| (key, std::env::var_os(key)))
            .collect(),
        );
        std::env::set_var("XC_PRIME_RESPONSE_GPU_HOST_WORKERS", "4");
        let all_events = crate::ccm::try_prime_powers_up_to(1000).unwrap();
        // The full 241-row case is screened at 32 events. Its previous 768 MiB
        // allowance correctly refused; these planned larger cases receive an
        // explicit 1.5 GiB helper allowance within a 2 GiB run ledger.
        // Two alternating trials are screening evidence, not an auto policy.
        for (event_count, tile_rows) in [(32, 64), (32, 128), (32, 241), (64, 64), (64, 128)] {
            std::env::set_var("XC_PRIME_RESPONSE_GPU_TILE_ROWS", tile_rows.to_string());
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            pool.install(|| {
                let resources = xc_core::RunResources::with_worker_limit(RUN_BYTES, 4).unwrap();
                let _scope = resources.enter();
                let (modes, p) = (120usize, 3386u32);
                let events = all_events[..event_count].iter()
                    .map(|&(power, prime, _)| (power, prime)).collect::<Vec<_>>();
                let vector = (0..2 * modes + 1).map(|k| {
                    Float::with_val(p, k as i32 - 73) / (k + 5)
                }).collect::<Vec<_>>();
                let length = Float::with_val(p, 1000).ln();
                let run = |gpu: bool| {
                    let start = Instant::now();
                    let exponent = vector.iter().filter_map(Float::get_exp).max().map_or(0, i64::from);
                    let exact = vector.iter().map(|value| {
                        scale_float(value, -exponent, p).unwrap().to_rational().unwrap()
                    }).collect::<Vec<_>>();
                    let prepared = CoefficientSource::new(&exact, modes, u128::from(RUN_BYTES));
                    let work = p * 2 + 64;
                    let active = events.iter().enumerate().map(|(index, &(power, prime))| {
                        (index, prepare_batch_event(modes, power, prime, &length, p, work, true)
                            .unwrap().expect("screening metadata must resolve at first guard"))
                    }).collect::<Vec<_>>();
                    let rows = if gpu {
                        apply_rows_with_backend(&prepared, &active, modes, exponent, p, work,
                            true, GPU_BYTES, ProductBackend::Cuda).unwrap()
                    } else {
                        (0..vector.len()).into_par_iter().map(|row| {
                            let (cosine, sine) = prepared.prime_coefficients(row).unwrap();
                            let cosine = cosine.iter().enumerate().filter(|(_, value)| *value != &0)
                                .map(|(k, value)| (k, I::from_rational(value, work))).collect::<Vec<_>>();
                            let sine = (sine != 0).then(|| I::from_rational(&sine, work));
                            active.iter().map(|(_, event)| apply_batch_row(&cosine, sine.as_ref(),
                                event, row, modes, exponent, p, work)).collect::<Vec<_>>()
                        }).collect::<Vec<_>>()
                    };
                    let mut actions = active.iter().map(|(_, event)| event.metadata.clone()).collect::<Vec<_>>();
                    for row in rows {
                        for (action, value) in actions.iter_mut().zip(row) {
                            action.push(value.unwrap().expect("screening action must resolve at first guard"));
                        }
                    }
                    (actions, start.elapsed().as_secs_f64())
                };
                for trial in 0..2 {
                    let (cpu, gpu) = if trial == 0 {
                        (run(false), run(true))
                    } else {
                        let gpu = run(true);
                        (run(false), gpu)
                    };
                    for (cpu, gpu) in cpu.0.iter().flatten().zip(gpu.0.iter().flatten()) {
                        assert_eq!(cpu.to_integer_exp(), gpu.to_integer_exp());
                        assert_eq!(cpu.prec(), gpu.prec());
                        assert_eq!(cpu.is_sign_negative(), gpu.is_sign_negative());
                    }
                    println!("prime_action_sweep modes=120 p=3386 events={event_count} event_first={} event_last={} tile_rows={tile_rows} host_workers=4 trial={trial} preparation=included metadata_and_action_identity=passed cpu_seconds={:.6} cuda_seconds={:.6} ratio={:.4} ledger_peak={} run_max_bytes={RUN_BYTES} helper_max_bytes={GPU_BYTES} screening_only=true",
                        events[0].0, events.last().unwrap().0, cpu.1, gpu.1, cpu.1/gpu.1,
                        resources.usage().peak_bytes);
                }
                assert!(resources.usage().peak_bytes <= RUN_BYTES);
            });
            drop(pool);
        }
    }

    #[test]
    #[ignore = "isolated supervised CUDA u-flow integration; run this exact test with --test-threads=1"]
    fn cuda_uflow_compute_path_matches_cpu_all_channels_and_tail_singleton() {
        // Follow the repository's restoring environment-guard convention.
        // This ignored test must run alone; each route's Rayon pool is dropped
        // before restoring/changing environment settings for the next route.
        struct RestoreEnvironment(Vec<(&'static str, Option<std::ffi::OsString>)>);
        impl RestoreEnvironment {
            fn set(values: &[(&'static str, &str)]) -> Self {
                let saved = values
                    .iter()
                    .map(|(key, _)| (*key, std::env::var_os(key)))
                    .collect();
                for (key, value) in values {
                    std::env::set_var(key, value);
                }
                Self(saved)
            }
        }
        impl Drop for RestoreEnvironment {
            fn drop(&mut self) {
                for (key, value) in self.0.iter().rev() {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
        type FloatBits = (Option<(Integer, i32)>, u32, bool);
        fn bits(values: &[Float]) -> Vec<FloatBits> {
            values
                .iter()
                .map(|value| {
                    (
                        value.to_integer_exp(),
                        value.prec(),
                        value.is_sign_negative(),
                    )
                })
                .collect()
        }
        let run = |backend: &str, batch_size: usize, cutoff: u64, tile_rows: usize| {
            let batch_text = batch_size.to_string();
            let tile_text = tile_rows.to_string();
            let _environment = RestoreEnvironment::set(&[
                ("XC_PRIME_RESPONSE_BACKEND", backend),
                ("XC_RESPONSE_EVENT_BATCH", batch_text.as_str()),
                ("XC_PRIME_RESPONSE_GPU_MAXIMUM_BYTES", "536870912"),
                ("XC_PRIME_RESPONSE_GPU_TILE_ROWS", tile_text.as_str()),
                ("XC_PRIME_RESPONSE_GPU_HOST_WORKERS", "2"),
            ]);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            pool.install(|| {
                let resources = xc_core::RunResources::with_worker_limit(1 << 30, 2).unwrap();
                let _scope = resources.enter();
                let p = 128;
                let mut cfg = HighPrecConfig::for_decimal_digits(20);
                cfg.precision_bits = p;
                cfg.quad_points = 96;
                cfg.cache_mode = xc_numerics::quadrature::CacheMode::Off;
                let params = CcmParams::from_lambda_sq_integer(cutoff, 1);
                let length = Float::with_val(p, cutoff).ln();
                let events = crate::ccm::try_prime_powers_up_to(cutoff).unwrap();
                assert!(events.len() > batch_size);
                assert_eq!(events.len(), if batch_size == 64 { 65 } else { 9 });
                assert_eq!(
                    events.len() % batch_size,
                    1,
                    "the final strict CUDA batch must be a singleton"
                );
                let mut reports = Vec::new();
                for kind in 0..3 {
                    let vector = match kind {
                        0 => [2, -3, 1].map(|value| Float::with_val(p, value)),
                        1 => [1, 0, -1].map(|value| Float::with_val(p, value)),
                        _ => [
                            -Float::with_val(p, 0),
                            Float::with_val(p, 0),
                            -Float::with_val(p, 0),
                        ],
                    };
                    // Use the normal compute entry, including table admission,
                    // integral/prime assembly, guard loops, and event batching.
                    let action =
                        compute_u_flow_velocity_actions(&params, &cfg, &length, &vector).unwrap();
                    let channels = [
                        &action.tau_pole,
                        &action.tau_archimedean,
                        &action.tau_prime,
                        &action.tau_total,
                    ]
                    .map(|values| bits(values));
                    assert!(channels.iter().all(|values| values.len() == 3));
                    assert_eq!(resources.usage().working_bytes, 0);
                    // The admitted output owns its reservation until consumed.
                    // Check release after dropping it, not while it is live.
                    assert!(resources.usage().retained_bytes > 0);
                    drop(action);
                    assert_eq!(resources.usage().retained_bytes, 0);

                    // The four mathematical channels have been copied above.
                    // Also compare every prime-action metadata field through
                    // the same public-to-parent batch delegate, with its tail.
                    let exponent = vector
                        .iter()
                        .filter_map(Float::get_exp)
                        .max()
                        .map_or(0, i64::from);
                    let exact = vector
                        .iter()
                        .map(|value| {
                            scale_float(value, -exponent, p)
                                .unwrap()
                                .to_rational()
                                .unwrap()
                        })
                        .collect::<Vec<_>>();
                    let prepared = CoefficientSource::new(&exact, 1, 1 << 30);
                    let mut metadata = Vec::new();
                    for batch in events.chunks(batch_size) {
                        let pairs = batch
                            .iter()
                            .map(|&(power, prime, _)| (power, prime))
                            .collect::<Vec<_>>();
                        let owner = evaluate_prepared_batch(
                            1,
                            &pairs,
                            &length,
                            &vector,
                            p,
                            true,
                            &prepared,
                            768 << 20,
                        )
                        .unwrap();
                        let actions = match owner.as_ref() {
                            Some(owner) => &owner.actions,
                            None => {
                                assert_eq!(backend, "cpu");
                                // CPU singleton storage follows the existing
                                // streaming route; explicit CUDA must be Some.
                                let (power, prime) = pairs[0];
                                let value = evaluate_prepared(
                                    1, power, prime, &length, &vector, p, true, &prepared,
                                )
                                .unwrap();
                                metadata.push(bits(&[
                                    value.log_power,
                                    value.von_mangoldt_weight,
                                    value.reduced_position,
                                    value.velocity_coefficient,
                                    value.edge_jump_coefficient,
                                ]));
                                continue;
                            }
                        };
                        for value in actions {
                            metadata.push(bits(&[
                                value.log_power.clone(),
                                value.von_mangoldt_weight.clone(),
                                value.reduced_position.clone(),
                                value.velocity_coefficient.clone(),
                                value.edge_jump_coefficient.clone(),
                            ]));
                        }
                    }
                    drop(prepared);
                    assert_eq!(metadata.len(), events.len());
                    assert_eq!(resources.usage().working_bytes, 0);
                    assert_eq!(resources.usage().retained_bytes, 0);
                    reports.push((channels, metadata));
                }
                assert!(resources.usage().peak_bytes <= 1 << 30);
                reports
            })
        };
        for (batch_size, cutoff, tile_rows) in [(8, 13, 2), (64, 233, 128)] {
            let cpu = run("cpu", batch_size, cutoff, tile_rows);
            let cuda = run("cuda", batch_size, cutoff, tile_rows);
            assert_eq!(
                cpu, cuda,
                "batch={batch_size}, cutoff={cutoff}, tile_rows={tile_rows}"
            );
        }
    }
}
