//! Reuse directed root geometry while preserving correctly rounded responses.
use super::*;

// Cached response records are computed observations. Routine admission checks
// their exact source joins and numerical shape; it does not manufacture a new
// independent cross-check or rerun derivative quadrature/bordered solves.
fn number(value: &str, p: u32, nonnegative: bool) -> std::result::Result<Float, CacheError> {
    let value = parse_hp_scalar(value, p)?;
    if nonnegative && value < 0 {
        return Err(CacheError::InvalidManifest(
            "negative response norm or bound".into(),
        ));
    }
    Ok(value)
}

fn root_values(
    values: &[Option<String>],
    roots: &[EigenvalueResult],
    p: u32,
) -> std::result::Result<(), CacheError> {
    if values.len() != roots.len() {
        return Err(CacheError::InvalidManifest(
            "response root count mismatch".into(),
        ));
    }
    for (value, root) in values.iter().zip(roots) {
        if value.is_some() != root.value().is_some() {
            return Err(CacheError::InvalidManifest(
                "response root availability mismatch".into(),
            ));
        }
        if let Some(value) = value {
            number(value, p, false)?;
        }
    }
    Ok(())
}

fn response_vector(
    values: &[String],
    norm: &str,
    dimension: usize,
    p: u32,
) -> std::result::Result<(), CacheError> {
    if values.len() != dimension {
        return Err(CacheError::InvalidManifest(
            "response vector dimension mismatch".into(),
        ));
    }
    let vector = parse_hp_vector(values, p)?;
    number(norm, p, true)?;
    if lossless_hp_decimal(&deterministic_l2_norm_hp(&vector, p)?) != norm {
        return Err(CacheError::InvalidManifest(
            "response vector norm mismatch".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sanity_prime(
    a: &PortablePrimePowerResponseAnalysis,
    params: &CcmParams,
    cfg: &HighPrecConfig,
    state: &Float,
    xi: &[Float],
    roots: &[EigenvalueResult],
    first: usize,
    tau: &ArtifactManifest,
    eigenpair: &ArtifactManifest,
    root_range: &ArtifactManifest,
    secular: &ArtifactManifest,
    selection: &ContentDigest,
    spectral: &ResponseSpectralPreparation,
) -> std::result::Result<(), CacheError> {
    let p = cfg.precision_bits;
    let dimension = params.matrix_size();
    let content = prime_powers_up_to(params.lambda_sq_int());
    if a.schema_version != 2
        || a.lambda_squared != lambda_squared_cache_identity(params)
        || a.prime_cutoff != params.lambda_sq_int()
        || a.n_modes != params.n_modes
        || a.dimension != dimension
        || a.precision_bits != p
        || !payload_parity_matches(a.force_even, a.parity_policy, cfg.effective_parity_policy())
        || a.tau_content_digest != tau.content_digest.0
        || a.eigenpair_content_digest != eigenpair.content_digest.0
        || a.root_range_content_digest != root_range.content_digest.0
        || a.secular_source_content_digest != secular.content_digest.0
        || a.root_selection_digest != selection.0
        || a.normalization != PRIME_POWER_RESPONSE_NORMALIZATION
        || a.velocity_parameter != PRIME_POWER_RESPONSE_VELOCITY_PARAMETER
        || a.response_definition != PRIME_POWER_RESPONSE_DEFINITION
        || a.edge_jump_direction != PRIME_POWER_RESPONSE_EDGE_DIRECTION
        || a.state_eigenvalue != lossless_hp_decimal(state)
        || a.roots != ccm_response_roots(roots, first)?
        || a.events.len() != content.len()
    {
        return Err(CacheError::InvalidManifest(
            "CCM response identity mismatch".into(),
        ));
    }
    let unit = response_unit_state(xi, p)?;
    if a.spectral_isolation
        != response_spectral_isolation(spectral, params, cfg, state, &unit)
            .map_err(|e| CacheError::InvalidManifest(e.to_string()))?
    {
        return Err(CacheError::InvalidManifest(
            "CCM response source isolation mismatch".into(),
        ));
    }
    for (event, (power, prime, exponent)) in a.events.iter().zip(content) {
        if (event.power, event.prime, event.exponent) != (power, prime, exponent)
            || event.observation_is_event_edge
                != cutoff_equals_event_power(&a.lambda_squared, power)
                    .map_err(|e| CacheError::InvalidManifest(e.to_string()))?
        {
            return Err(CacheError::InvalidManifest(
                "CCM response event identity mismatch".into(),
            ));
        }
        for value in [
            &event.log_power,
            &event.von_mangoldt_weight,
            &event.reduced_position,
            &event.velocity_coefficient,
            &event.edge_jump_coefficient,
            &event.eigenvalue_velocity_response,
            &event.ccm_normalization_scale_velocity_response,
            &event.bordered_lagrange_multiplier,
        ] {
            number(value, p, false)?;
        }
        number(&event.projected_forcing_norm, p, true)?;
        let residual = number(&event.bordered_solve_relative_residual, p, true)?;
        if !weil_eigvec_cache::residual_within_precision_floor(&residual, p) {
            return Err(CacheError::InvalidManifest(
                "CCM response retained residual exceeds tolerance".into(),
            ));
        }
        response_vector(
            &event.l2_eigenvector_velocity_response,
            &event.l2_eigenvector_velocity_response_norm,
            dimension,
            p,
        )?;
        root_values(&event.root_velocity_responses, roots, p)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sanity_u_flow(
    a: &PortableUFlowResponseAnalysis,
    params: &CcmParams,
    cfg: &HighPrecConfig,
    l: &Float,
    state: &Float,
    xi: &[Float],
    roots: &[EigenvalueResult],
    first: usize,
    tau: &ArtifactManifest,
    eigenpair: &ArtifactManifest,
    root_range: &ArtifactManifest,
    secular: &ArtifactManifest,
    selection: &ContentDigest,
    spectral: &ResponseSpectralPreparation,
) -> std::result::Result<(), CacheError> {
    let p = cfg.precision_bits;
    let dimension = params.matrix_size();
    if a.schema_version != 2
        || a.lambda_squared != lambda_squared_cache_identity(params)
        || a.prime_cutoff != params.lambda_sq_int()
        || a.active_prime_power_count != prime_powers_up_to(params.lambda_sq_int()).len()
        || a.n_modes != params.n_modes
        || a.dimension != dimension
        || a.precision_bits != p
        || !payload_parity_matches(a.force_even, a.parity_policy, cfg.effective_parity_policy())
        || a.tau_content_digest != tau.content_digest.0
        || a.eigenpair_content_digest != eigenpair.content_digest.0
        || a.root_range_content_digest != root_range.content_digest.0
        || a.secular_source_content_digest != secular.content_digest.0
        || a.root_selection_digest != selection.0
        || a.normalization != U_FLOW_RESPONSE_NORMALIZATION
        || a.velocity_parameter != U_FLOW_RESPONSE_VELOCITY_PARAMETER
        || a.derivative_convention != U_FLOW_RESPONSE_DERIVATIVE_CONVENTION
        || a.state_eigenvalue != lossless_hp_decimal(state)
        || a.roots != ccm_response_roots(roots, first)?
        || a.channels.len() != U_FLOW_CHANNELS.len()
        || a.normalization_target_velocity != lossless_hp_decimal(&response_target_velocity(l, p)?)
    {
        return Err(CacheError::InvalidManifest(
            "CCM u-flow response identity mismatch".into(),
        ));
    }
    let unit = response_unit_state(xi, p)?;
    if a.spectral_isolation
        != response_spectral_isolation(spectral, params, cfg, state, &unit)
            .map_err(|e| CacheError::InvalidManifest(e.to_string()))?
    {
        return Err(CacheError::InvalidManifest(
            "CCM u-flow source isolation mismatch".into(),
        ));
    }
    for (channel, expected) in a.channels.iter().zip(U_FLOW_CHANNELS) {
        if channel.channel != expected {
            return Err(CacheError::InvalidManifest(
                "CCM u-flow channel identity mismatch".into(),
            ));
        }
        for value in [
            &channel.eigenvalue_velocity_response,
            &channel.ccm_normalization_scale_velocity_response,
            &channel.bordered_lagrange_multiplier,
        ] {
            number(value, p, false)?;
        }
        number(&channel.projected_forcing_norm, p, true)?;
        let residual = number(&channel.bordered_solve_relative_residual, p, true)?;
        if !weil_eigvec_cache::residual_within_precision_floor(&residual, p) {
            return Err(CacheError::InvalidManifest(
                "CCM u-flow retained residual exceeds tolerance".into(),
            ));
        }
        response_vector(
            &channel.tau_velocity_action_on_state,
            &channel.tau_velocity_action_norm,
            dimension,
            p,
        )?;
        response_vector(
            &channel.l2_eigenvector_velocity_response,
            &channel.l2_eigenvector_velocity_response_norm,
            dimension,
            p,
        )?;
        root_values(&channel.fixed_pole_root_velocity_responses, roots, p)?;
    }
    root_values(&a.secular_pole_motion_root_velocity_responses, roots, p)?;
    root_values(&a.total_moving_pole_root_velocity_responses, roots, p)?;
    Ok(())
}
const GEOMETRY_BUDGET_BYTES: u128 = 512 * 1024 * 1024;
// Keep workers occupied when neighboring roots require different guard ladders.
// At most `workers` roots run at once; results and errors are consumed by index.
fn ordered_root_work<T: Send>(
    count: usize,
    workers: usize,
    resources: &xc_core::RunResources,
    compute: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let first_error = AtomicUsize::new(count);
    let parts = (0..workers.max(1).min(count.max(1)))
        .into_par_iter()
        .map(|_| {
            let _scope = resources.enter();
            let mut part = Vec::new();
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= count || index > first_error.load(Ordering::Relaxed) {
                    break;
                }
                let result = compute(index);
                if result.is_err() {
                    first_error.fetch_min(index, Ordering::Relaxed);
                }
                part.push((index, result));
            }
            part
        })
        .collect::<Vec<_>>();
    let mut ordered = parts.into_iter().flatten().collect::<Vec<_>>();
    ordered.sort_unstable_by_key(|(index, _)| *index);
    ordered.into_iter().map(|(_, result)| result).collect()
}
struct PreparedRoot<'a> {
    value: &'a Float,
    geometry: root_response_math::Geometry,
    extended: std::sync::Mutex<root_response_math::GeometryCache>,
}
pub(super) struct PreparedRootResponses<'a> {
    roots: Vec<Option<PreparedRoot<'a>>>,
    unit: &'a [Float],
    poles: &'a [Float],
    precision_bits: u32,
    guard_policy: root_response_math::GuardPolicy,
    resources: xc_core::RunResources,
    _reservation: xc_core::MemoryReservation,
}
impl<'a> PreparedRootResponses<'a> {
    pub(super) fn new(
        unit: &'a [Float],
        poles: &'a [Float],
        roots: &'a [EigenvalueResult],
        bits: u32,
    ) -> Result<Self> {
        Self::with_optional_budget(unit, poles, roots, bits, None)
    }
    #[cfg(test)]
    fn with_budget(
        unit: &'a [Float],
        poles: &'a [Float],
        roots: &'a [EigenvalueResult],
        bits: u32,
        budget: u128,
    ) -> Result<Self> {
        Self::with_optional_budget(unit, poles, roots, bits, Some(budget))
    }
    fn with_optional_budget(
        unit: &'a [Float],
        poles: &'a [Float],
        roots: &'a [EigenvalueResult],
        bits: u32,
        budget: Option<u128>,
    ) -> Result<Self> {
        root_response_math::validate(unit, bits)?;
        root_response_math::validate(poles, bits)?;
        if unit.len() != poles.len() {
            bail!("root-response source dimensions differ");
        }
        let guard_policy = root_response_math::GuardPolicy::configured(bits)?;
        let resources = match xc_core::RunResources::current() {
            Some(resources) => resources,
            None => crate::ccm::capture_runtime::research_resources(
                u64::try_from(super::source_working_budget()?)?,
                rayon::current_num_threads(),
            )?,
        };
        let _scope = resources.enter();
        let budget = match budget {
            Some(value) => value,
            None => configured_geometry_budget(resources.maximum_bytes())?,
        };
        // Retained geometry is always the original 64-bit guard. Larger
        // attempts reserve their own actual workspace only when reached.
        let point_bytes = root_response_math::point_bytes(bits, 64)?;
        let bytes = roots.len() as u128 * poles.len() as u128 * point_bytes * 2;
        let base_storage = roots.len() as u128 * (point_bytes * 4 + 128);
        let workers = roots
            .len()
            .min(rayon::current_num_threads())
            .min(resources.worker_limit())
            .max(1);
        let scratch = workers as u128 * poles.len() as u128 * point_bytes * 24;
        if crate::ccm::capture_runtime::reject_projection(
            "root responses",
            base_storage + scratch,
            u128::from(resources.maximum_bytes()),
        ) {
            bail!("prepared root responses exceed combined workspace budget");
        }
        let usage = resources.usage();
        let available = resources
            .maximum_bytes()
            .saturating_sub(usage.working_bytes)
            .saturating_sub(usage.retained_bytes);
        // The lifetime-held initial table must not grow beyond the old limit.
        // Larger optional storage belongs to the evictable reached-guard cache.
        let optional = if bytes <= GEOMETRY_BUDGET_BYTES
            && base_storage + bytes <= budget
            && base_storage + bytes + scratch <= u128::from(available)
        {
            resources
                .try_reserve_working(u64::try_from(base_storage + bytes)?)
                .ok()
        } else {
            None
        };
        let retain = optional.is_some();
        let storage = base_storage + if retain { bytes } else { 0 };
        let reservation = match optional {
            Some(reservation) => reservation,
            None => resources.try_reserve_estimated_working(u64::try_from(base_storage)?)?,
        };
        let extended_bytes =
            u64::try_from(budget.saturating_sub(storage) / roots.len().max(1) as u128)?;
        let prepared = roots
            .par_chunks(roots.len().div_ceil(workers).max(1))
            .map(|outcomes| {
                let _scope = resources.enter();
                outcomes
                    .iter()
                    .map(|outcome| {
                        outcome
                            .value()
                            .map(|value| {
                                Ok(PreparedRoot {
                                    value,
                                    geometry: root_response_math::Geometry::prepare(
                                        unit, poles, value, bits, 64, retain,
                                    )?,
                                    extended: std::sync::Mutex::new(
                                        root_response_math::GeometryCache::new(extended_bytes),
                                    ),
                                })
                            })
                            .transpose()
                    })
                    .collect::<Vec<Result<_>>>()
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            roots: prepared,
            unit,
            poles,
            precision_bits: bits,
            guard_policy,
            resources,
            _reservation: reservation,
        })
    }
    pub(super) fn values(&self, tangent: &[Float]) -> Result<Vec<Option<String>>> {
        let result = self.values_with_cache(tangent, true);
        if result
            .as_ref()
            .is_err_and(|e| e.is::<xc_core::ConfigError>())
        {
            // Optional persistent geometry must not turn a previously admitted
            // calculation into a failure. Workers have joined before eviction.
            self.clear_optional();
            return self.values_with_cache(tangent, false);
        }
        result
    }
    pub(super) fn clear_optional(&self) -> bool {
        let mut released = false;
        for root in self.roots.iter().flatten() {
            // Eviction does not consume a numerical value, including if a
            // previous computation panicked while holding this root's lock.
            released |= root
                .extended
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        released
    }
    fn values_with_cache(&self, tangent: &[Float], cache: bool) -> Result<Vec<Option<String>>> {
        let _scope = self.resources.enter();
        root_response_math::validate(tangent, self.precision_bits)?;
        if tangent.len() != self.poles.len() {
            bail!("root-response tangent dimensions differ");
        }
        let workers = self
            .roots
            .len()
            .min(rayon::current_num_threads())
            .min(self.resources.worker_limit())
            .max(1);
        // A finer work queue must not increase memory pressure past admission.
        // Account for the largest possible attempt, without changing the guard
        // sequence actually evaluated for any root.
        let usage = self.resources.usage();
        let available = self
            .resources
            .maximum_bytes()
            .saturating_sub(usage.working_bytes)
            .saturating_sub(usage.retained_bytes);
        let attempt = self.poles.len() as u128
            * 24
            * root_response_math::point_bytes(
                self.precision_bits,
                self.guard_policy.maximum_guard_bits(),
            )?;
        let memory_workers =
            (u128::from(available) / attempt.max(1)).min(usize::MAX as u128) as usize;
        ordered_root_work(
            self.roots.len(),
            workers.min(memory_workers.max(1)),
            &self.resources,
            |index| {
                self.roots[index]
                    .as_ref()
                    .map(|root| {
                        let mut extended = root
                            .extended
                            .lock()
                            .map_err(|_| anyhow::anyhow!("root geometry cache poisoned"))?;
                        root_response_math::evaluate_with_cache(
                            self.unit,
                            tangent,
                            self.poles,
                            None,
                            root.value,
                            self.guard_policy,
                            Some(&root.geometry),
                            cache.then_some(&mut *extended),
                        )
                        .map(|x| lossless_hp_decimal(&x))
                    })
                    .transpose()
            },
        )
    }
}

// U-flow historically reaches roots serially, after solving each channel.
// Preparing all roots up front would change both failure order and admission.
// This owner therefore retains only geometry actually reached by that route.
// Source references are immutable for its entire lifetime. Moving-pole terms
// are evaluated by the same directed kernel, never combined after rounding.
pub(super) struct LazyUFlowRootResponses<'a> {
    unit: &'a [Float],
    poles: &'a [Float],
    roots: &'a [EigenvalueResult],
    precision_bits: u32,
    geometry:
        std::sync::Mutex<std::collections::BTreeMap<usize, root_response_math::GeometryCache>>,
}

impl<'a> LazyUFlowRootResponses<'a> {
    pub(super) fn new(
        unit: &'a [Float],
        poles: &'a [Float],
        roots: &'a [EigenvalueResult],
        precision_bits: u32,
    ) -> Self {
        Self {
            unit,
            poles,
            roots,
            precision_bits,
            geometry: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }

    pub(super) fn clear_optional(&self) -> bool {
        let mut entries = self
            .geometry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut released = false;
        for entry in entries.values_mut() {
            released |= entry.clear();
        }
        entries.clear();
        released
    }

    pub(super) fn values(
        &self,
        tangent: &[Float],
        motions: Option<&[Float]>,
    ) -> Result<Vec<Option<String>>> {
        self.roots
            .iter()
            .enumerate()
            .map(|(index, outcome)| {
                outcome
                    .value()
                    .map(|root| {
                        // Read the guard policy exactly when the original
                        // scalar route did, including for each successive root.
                        let policy =
                            root_response_math::GuardPolicy::configured(self.precision_bits)?;
                        self.value(index, root, tangent, motions, policy)
                            .map(|value| lossless_hp_decimal(&value))
                    })
                    .transpose()
            })
            .collect()
    }

    pub(super) fn with_workspace<T>(&self, mut work: impl FnMut() -> Result<T>) -> Result<T> {
        let result = work();
        if result.as_ref().is_err_and(Self::workspace_refusal) && self.clear_optional() {
            return work();
        }
        result
    }

    fn workspace_refusal(error: &anyhow::Error) -> bool {
        error
            .downcast_ref::<xc_core::ConfigError>()
            .is_some_and(|error| error.message().starts_with("run memory budget exceeded:"))
    }

    fn value(
        &self,
        index: usize,
        root: &Float,
        tangent: &[Float],
        motions: Option<&[Float]>,
        policy: root_response_math::GuardPolicy,
    ) -> Result<Float> {
        let cold = || {
            root_response_math::evaluate_with_policy(
                self.unit, tangent, self.poles, motions, root, policy, None,
            )
        };
        let Some(resources) = xc_core::RunResources::current() else {
            return cold();
        };
        // This new optional optimization must not reject a legacy u-flow
        // calculation for a setting it did not previously consume. Invalid
        // optional storage settings disable reuse; numerical policies do not.
        let budget = configured_geometry_budget(resources.maximum_bytes()).unwrap_or(0);
        let per_root = u64::try_from(budget / self.roots.len().max(1) as u128).unwrap_or(0);
        if per_root == 0 {
            return cold();
        }
        let result = {
            let mut entries = match self.geometry.lock() {
                Ok(entries) => entries,
                Err(error) => {
                    drop(error.into_inner());
                    self.clear_optional();
                    return cold();
                }
            };
            let cache = entries
                .entry(index)
                .or_insert_with(|| root_response_math::GeometryCache::new(per_root));
            root_response_math::evaluate_with_cache(
                self.unit,
                tangent,
                self.poles,
                motions,
                root,
                policy,
                None,
                Some(cache),
            )
        };
        if result.as_ref().is_err_and(Self::workspace_refusal) {
            // Optional persistent geometry cannot consume the workspace of a
            // previously admitted scalar attempt. Retry the same guard ladder
            // cold only for resource refusal, never for a numerical failure.
            self.clear_optional();
            return cold();
        }
        result
    }
}

fn configured_geometry_budget(run_bytes: u64) -> Result<u128> {
    match std::env::var("XC_ROOT_RESPONSE_GEOMETRY_BYTES") {
        Ok(text) => {
            let bytes = text.parse::<u64>().ok()
                .filter(|n| n.to_string() == text)
                .ok_or_else(|| anyhow::anyhow!("XC_ROOT_RESPONSE_GEOMETRY_BYTES must be a canonical nonnegative decimal byte count"))?;
            Ok(u128::from(bytes.min(run_bytes)))
        }
        Err(std::env::VarError::NotPresent) => Ok(u128::from(run_bytes / 16)),
        Err(_) => bail!("XC_ROOT_RESPONSE_GEOMETRY_BYTES is not valid Unicode"),
    }
}

// Canonical progress and collection chunks for sequential outer events. Each
// event's root batches and matrix rows can still use the shared Rayon pool;
// the caller reports the first failure in canonical event order.
pub(super) fn event_chunk_size(events: usize) -> usize {
    events
        .div_ceil(rayon::current_num_threads().clamp(1, 16))
        .max(1)
}

pub(super) struct ResponseProgress {
    phase: &'static str,
    total: usize,
    started: Instant,
    state: std::sync::Mutex<(Instant, usize)>,
}
impl ResponseProgress {
    pub(super) fn new(phase: &'static str, total: usize, roots: usize) -> Self {
        let started = Instant::now();
        if total >= 64 {
            xc_core::progress_message!(
                "[HP] prime-power response {phase}: 0/{total} events; {roots} roots/event; {} workers",
                rayon::current_num_threads()
            );
        }
        Self {
            phase,
            total,
            started,
            state: std::sync::Mutex::new((started, 0)),
        }
    }
    pub(super) fn completed(&self) -> bool {
        let mut state = self.state.lock().expect("response progress mutex poisoned");
        state.1 += 1;
        if self.total >= 64 && (state.1 == self.total || state.0.elapsed().as_secs() >= 30) {
            xc_core::progress_message!(
                "[HP] prime-power response {}: {}/{} events; elapsed {:.1}s",
                self.phase,
                state.1,
                self.total,
                self.started.elapsed().as_secs_f64()
            );
            state.0 = Instant::now();
            return true;
        }
        false
    }
}

/// Operational wall time only. These counters never enter response payloads,
/// dependency identities, or numerical admission decisions.
#[derive(Default)]
pub(super) struct ResponsePhaseTimings {
    seconds: RefCell<[f64; 6]>,
}
#[derive(Clone, Copy)]
pub(super) enum ResponsePhase {
    Actions,
    Projection,
    Solve,
    Roots,
    Residual,
    Encoding,
}
impl ResponsePhaseTimings {
    pub(super) fn measure<T>(&self, phase: ResponsePhase, work: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let result = work();
        self.seconds.borrow_mut()[phase as usize] += started.elapsed().as_secs_f64();
        result
    }
    pub(super) fn report(&self) {
        let [actions, projection, solve, roots, residual, encoding] = *self.seconds.borrow();
        xc_core::progress_message!(
            "[HP] prime-power response cumulative seconds: actions={actions:.3}; projection={projection:.3}; bordered_solve={solve:.3}; roots={roots:.3}; residual={residual:.3}; encoding={encoding:.3}"
        );
    }
}

/// A process-local seal for the exact response returned by this producer. Its
/// spectral-isolation and bordered-residual gates already passed, either in the
/// current execution or in a source/build-bound private execution checkpoint.
/// Portable artifact cache reads never receive this seal; they use the requested
/// assurance's validation route. Stream JSON so an additional multi-gigabyte
/// copy is never needed just to bind this witness.
#[derive(Default)]
pub(super) struct FreshResponseSeal(RefCell<Option<ContentDigest>>);
impl FreshResponseSeal {
    fn digest(value: &impl Serialize) -> std::result::Result<ContentDigest, CacheError> {
        use sha2::{Digest, Sha256};
        use std::io::{BufWriter, Write};
        struct HashWriter(Sha256);
        impl Write for HashWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.update(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut output = BufWriter::with_capacity(256 * 1024, HashWriter(Sha256::new()));
        serde_json::to_writer(&mut output, value)
            .map_err(|error| CacheError::Serialization(error.to_string()))?;
        output
            .flush()
            .map_err(|error| CacheError::Serialization(error.to_string()))?;
        let hash = output
            .into_inner()
            .map_err(|error| CacheError::Serialization(error.to_string()))?;
        Ok(ContentDigest(xc_core::hex_lower(&hash.0.finalize())))
    }
    pub(super) fn record(&self, value: &impl Serialize) -> std::result::Result<(), CacheError> {
        self.0.replace(Some(Self::digest(value)?));
        Ok(())
    }
    pub(super) fn verify_fresh(
        &self,
        value: &impl Serialize,
    ) -> std::result::Result<bool, CacheError> {
        let stored = self.0.borrow();
        let Some(expected) = stored.as_ref() else {
            return Ok(false);
        };
        if Self::digest(value)? != *expected {
            return Err(CacheError::InvalidManifest(
                "fresh response changed after its numerical production gates".into(),
            ));
        }
        Ok(true)
    }
}

#[cfg(test)]
#[path = "uflow_root_geometry_tests.rs"]
mod uflow_root_geometry_tests;

#[cfg(test)]
mod tests {
    use super::*;
    fn outcome(value: Float) -> EigenvalueResult {
        let bits = value.prec();
        EigenvalueResult::Converged(RootRefinement {
            value,
            diagnostics: RootRefinementDiagnostics {
                iterations: 1,
                final_correction: Float::with_val(bits, 0),
                residual: Float::with_val(bits, 0),
                achieved_decimal_digits: Float::with_val(bits, 20),
            },
        })
    }
    fn source(
        bits: u32,
        n: usize,
        count: usize,
    ) -> (Vec<Float>, Vec<Float>, Vec<EigenvalueResult>, Vec<Float>) {
        let poles = (-(n as i64)..=n as i64)
            .map(|i| Float::with_val(bits, i))
            .collect::<Vec<_>>();
        let unit = poles
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let mut value = Float::with_val(bits, i + 1);
                value /= 2 * n + 3;
                value
            })
            .collect::<Vec<_>>();
        let tangent = unit
            .iter()
            .enumerate()
            .map(|(i, x)| if i % 2 == 0 { x.clone() } else { -x.clone() })
            .collect();
        let roots = (0..count)
            .map(|i| {
                let mut x = Float::with_val(bits, i + 1);
                x /= 8;
                x += n + 1;
                outcome(x)
            })
            .collect();
        (unit, poles, roots, tangent)
    }
    fn reference(
        unit: &[Float],
        poles: &[Float],
        roots: &[EigenvalueResult],
        tangent: &[Float],
        bits: u32,
    ) -> Vec<Option<String>> {
        roots
            .iter()
            .map(|root| {
                root.value().map(|value| {
                    lossless_hp_decimal(
                        &prime_power_root_velocity_response(unit, tangent, poles, value, bits)
                            .unwrap(),
                    )
                })
            })
            .collect()
    }

    #[test]
    fn optional_geometry_is_evicted_before_rejecting_previously_admitted_response() {
        let p = 64;
        let weights = [
            Float::with_val(p, 1),
            Float::with_val(p, -1),
            Float::with_val(p, 1) >> 5000u32,
        ];
        let poles = [-3, 3, 2].map(|v| Float::with_val(p, v));
        let tangent = [
            Float::with_val(p, 0),
            Float::with_val(p, 0),
            Float::with_val(p, -1) >> 5001u32,
        ];
        let roots = (0..40)
            .map(|_| outcome(Float::with_val(p, 0)))
            .collect::<Vec<_>>();
        let owner = xc_core::RunResources::with_worker_limit(16 << 20, 2).unwrap();
        let _scope = owner.enter();
        let mut prepared =
            PreparedRootResponses::with_budget(&weights, &poles, &roots, p, 8 << 20).unwrap();
        prepared.guard_policy = root_response_math::GuardPolicy::new(p, 8192).unwrap();
        let expected = prepared.values(&tangent).unwrap();
        assert!(expected
            .iter()
            .all(|v| v.as_deref() == Some(lossless_hp_decimal(&Float::with_val(p, 1)).as_str())));
        let usage = owner.usage();
        let hold = owner
            .try_reserve_working(owner.maximum_bytes() - usage.working_bytes - usage.retained_bytes)
            .unwrap();
        assert_eq!(prepared.values(&tangent).unwrap(), expected);
        drop(hold);
        assert!(!prepared.clear_optional());
        drop(prepared);
        assert_eq!(owner.usage().working_bytes, 0);
    }

    #[test]
    fn exhaustive_response_range_prepared_extreme_scale() {
        let p = 128;
        for e in [-700_000_000i32, 700_000_000] {
            let h = Float::with_val(p, 1) << e;
            let unit = [Float::with_val(p, 1), Float::with_val(p, 1)];
            let tangent = [Float::with_val(p, 1), Float::with_val(p, -1)];
            let poles = [-h.clone(), h.clone()];
            let roots = [outcome(Float::with_val(p, 0))];
            for budget in [0, GEOMETRY_BUDGET_BYTES] {
                let prepared =
                    PreparedRootResponses::with_budget(&unit, &poles, &roots, p, budget).unwrap();
                assert_eq!(
                    prepared.values(&tangent).unwrap(),
                    vec![Some(lossless_hp_decimal(&h))]
                );
            }
        }
    }
    #[test]
    fn exhaustive_response_range_scalar_extreme_scale() {
        let p = 128;
        for e in [-700_000_000i32, 700_000_000] {
            let h = Float::with_val(p, 1) << e;
            let unit = [Float::with_val(p, 1), Float::with_val(p, 1)];
            let tangent = [Float::with_val(p, 1), Float::with_val(p, -1)];
            let poles = [-h.clone(), h.clone()];
            let root = Float::with_val(p, 0);
            assert_eq!(
                prime_power_root_velocity_response(&unit, &tangent, &poles, &root, p).unwrap(),
                h
            );
        }
    }
    #[test]
    fn exhaustive_response_range_moving_poles_preserve_finite_translation() {
        let p = 128;
        let big = Float::with_val(p, 1) << 700_000_000u32;
        let unit = [big.clone(), big.clone()];
        let tangent = vec![Float::with_val(p, 0); 2];
        let poles = [Float::with_val(p, -1), Float::with_val(p, 1)];
        let root = Float::with_val(p, 0);
        assert_eq!(
            secular_root_velocity_response(
                &unit,
                &tangent,
                &poles,
                &[big.clone(), big.clone()],
                &root,
                p
            )
            .unwrap(),
            big
        );
    }
    #[test]
    fn exhaustive_response_range_prepared_cancellation() {
        let p = 64;
        let big = Float::with_val(p, 1) << 100u32;
        let unit = [
            Float::with_val(p, 0),
            Float::with_val(p, 0),
            Float::with_val(p, 1),
        ];
        let tangent = [Float::with_val(p, &big * 3u32), Float::with_val(p, 2), -big];
        let poles = [
            Float::with_val(p, -1),
            Float::with_val(p, 0),
            Float::with_val(p, 1),
        ];
        let roots = [outcome(Float::with_val(p, 2))];
        let prepared = PreparedRootResponses::new(&unit, &poles, &roots, p).unwrap();
        assert_eq!(
            prepared.values(&tangent).unwrap(),
            vec![Some(lossless_hp_decimal(&Float::with_val(p, 1)))]
        );
    }
    #[test]
    fn exhaustive_response_range_precision_preflight_is_fallible() {
        let unit = [Float::with_val(128, 1)];
        let poles = [Float::with_val(128, 0)];
        let roots = [outcome(Float::with_val(128, 1))];
        assert!(
            std::panic::catch_unwind(|| PreparedRootResponses::new(&unit, &poles, &roots, 0))
                .is_ok_and(|x| x.is_err())
        );
        assert!(PreparedRootResponses::new(&unit, &poles, &roots, 64).is_err());
    }
    #[test]
    fn exhaustive_response_range_nonfinite_source_rejected() {
        let unit = [Float::with_val(128, rug::float::Special::Nan)];
        let poles = [Float::with_val(128, 0)];
        let roots = [outcome(Float::with_val(128, 1))];
        assert!(PreparedRootResponses::new(&unit, &poles, &roots, 128).is_err());
    }
    #[test]
    fn exhaustive_response_range_nonfinite_tangent_rejected() {
        let unit = [Float::with_val(128, 1)];
        let poles = [Float::with_val(128, 0)];
        let roots = [outcome(Float::with_val(128, 1))];
        let prepared = PreparedRootResponses::new(&unit, &poles, &roots, 128).unwrap();
        assert!(prepared
            .values(&[Float::with_val(128, rug::float::Special::Nan)])
            .is_err());
    }
    #[test]
    fn exhaustive_response_range_unrepresentable_result_is_error() {
        let unit = [Float::with_val(128, 1)];
        let poles = [Float::with_val(128, 0)];
        let roots = [outcome(Float::with_val(128, 2))];
        let prepared = PreparedRootResponses::new(&unit, &poles, &roots, 128).unwrap();
        let tangent = [Float::with_val(128, 0.75) << rug::float::exp_max()];
        assert!(prepared.values(&tangent).is_err());
    }
    #[test]
    fn prepared_root_responses_preserve_bits_threads_and_budget_fallback() {
        for bits in [128, 192, 1024, 3386, 6708] {
            let (unit, poles, mut roots, tangent) = source(bits, 8, 35);
            let mut near_pole = Float::with_val(bits, 2).pow(-((bits / 3) as i32));
            near_pole += 2;
            roots.push(outcome(near_pole));
            let mut negative = Float::with_val(bits, -17);
            negative /= 3;
            roots.push(outcome(negative));
            roots.insert(
                17,
                EigenvalueResult::Failed {
                    iterations: 0,
                    reason: "retained failure".into(),
                },
            );
            let expected = reference(&unit, &poles, &roots, &tangent, bits);
            for workers in [1, 2, 4, 16] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                for budget in [0, GEOMETRY_BUDGET_BYTES] {
                    pool.install(|| {
                        let prepared =
                            PreparedRootResponses::with_budget(&unit, &poles, &roots, bits, budget)
                                .unwrap();
                        assert_eq!(prepared.values(&tangent).unwrap(), expected);
                        let zero = vec![Float::with_val(bits, 0); unit.len()];
                        assert_eq!(
                            prepared.values(&zero).unwrap(),
                            reference(&unit, &poles, &roots, &zero, bits)
                        );
                    });
                }
            }
        }
    }
    #[test]
    fn root_work_queue_preserves_order_errors_and_worker_cap() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let owner = xc_core::RunResources::with_worker_limit(1 << 20, 2).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        pool.install(|| {
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let values = ordered_root_work(127, 2, &owner, |index| {
                assert_eq!(xc_core::RunResources::current().unwrap().worker_limit(), 2);
                let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(count, Ordering::SeqCst);
                if index == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(index)
            })
            .unwrap();
            assert_eq!(values, (0..127).collect::<Vec<_>>());
            assert!(peak.load(Ordering::SeqCst) <= 2);
            let error = ordered_root_work(127, 2, &owner, |index| {
                if index == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    bail!("first root");
                }
                if index == 8 {
                    bail!("later root");
                }
                Ok(index)
            })
            .unwrap_err();
            assert_eq!(error.to_string(), "first root");
            assert!(ordered_root_work::<usize>(0, 2, &owner, |_| unreachable!())
                .unwrap()
                .is_empty());
            assert!(xc_core::RunResources::current().is_none());
        });
        pool.broadcast(|_| assert!(xc_core::RunResources::current().is_none()));
        assert_eq!(owner.usage().working_bytes, 0);
    }
    #[test]
    fn prepared_root_responses_preserve_invalid_geometry_rejection() {
        let (unit, poles, roots, tangent) = source(192, 2, 1);
        let at_pole = vec![outcome(poles[0].clone())];
        assert!(PreparedRootResponses::new(&unit, &poles, &at_pole, 192)
            .err()
            .unwrap()
            .to_string()
            .contains("secular pole"));
        let zero = vec![Float::with_val(192, 0); unit.len()];
        assert!(PreparedRootResponses::new(&zero, &poles, &roots, 192).is_err());
        assert!(PreparedRootResponses::new(&unit[..2], &poles, &roots, 192).is_err());
        let prepared = PreparedRootResponses::new(&unit, &poles, &roots, 192).unwrap();
        assert!(prepared.values(&tangent[..2]).is_err());
    }
    #[test]
    fn root_response_guard_prepared_owner_survives_parallel_scope_and_replay() {
        let p = 64;
        let unit = [
            Float::with_val(p, 1),
            Float::with_val(p, -1),
            Float::with_val(p, 1) >> 5000u32,
        ];
        let poles = [-3, 3, 2].map(|x| Float::with_val(p, x));
        let tangent = [
            Float::with_val(p, 0),
            Float::with_val(p, 0),
            Float::with_val(p, -1) >> 5001u32,
        ];
        let mut roots = (0..33)
            .map(|_| outcome(Float::with_val(p, 0)))
            .collect::<Vec<_>>();
        roots[17] = EigenvalueResult::Failed {
            iterations: 7,
            reason: "retained failure".into(),
        };
        let mut expected = vec![Some(lossless_hp_decimal(&Float::with_val(p, 1))); roots.len()];
        expected[17] = None;
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for budget in [0, GEOMETRY_BUDGET_BYTES] {
                let owner = xc_core::RunResources::with_worker_limit(1 << 20, 1).unwrap();
                pool.install(|| {
                    assert!(xc_core::RunResources::current().is_none());
                    let mut prepared = {
                        let _scope = owner.enter();
                        PreparedRootResponses::with_budget(&unit, &poles, &roots, p, budget)
                            .unwrap()
                    };
                    assert!(xc_core::RunResources::current().is_none());
                    prepared.guard_policy = root_response_math::GuardPolicy::new(p, 4096).unwrap();
                    assert!(prepared
                        .values(&tangent)
                        .unwrap_err()
                        .to_string()
                        .contains("within 4096 guard bits"));
                    prepared.guard_policy = root_response_math::GuardPolicy::new(p, 8192).unwrap();
                    assert_eq!(prepared.values(&tangent).unwrap(), expected);
                    assert_eq!(prepared.values(&tangent).unwrap(), expected);
                    assert!(xc_core::RunResources::current().is_none());
                    // Exhaust the mandatory workspace after releasing the
                    // optional cache; cache eviction is tested separately.
                    prepared.clear_optional();
                    let stored = owner.usage().working_bytes;
                    assert!(stored > 0);
                    let held = owner
                        .try_reserve_working(owner.maximum_bytes() - stored)
                        .unwrap();
                    assert!(prepared
                        .values(&tangent)
                        .unwrap_err()
                        .to_string()
                        .contains("run memory budget exceeded"));
                    drop(held);
                    assert_eq!(owner.usage().working_bytes, stored);
                    drop(prepared);
                    assert_eq!(owner.usage().working_bytes, 0);
                });
                pool.broadcast(|_| assert!(xc_core::RunResources::current().is_none()));
            }
        }
    }
    #[test]
    fn fresh_seal_is_exact_and_never_available_for_cached_or_altered_data() {
        let value = serde_json::json!({"source":"A", "roots":["0", "-0", "1e-2000"], "nested":{"response":"9"}});
        let seal = FreshResponseSeal::default();
        assert!(!seal.verify_fresh(&value).unwrap());
        assert_eq!(
            FreshResponseSeal::digest(&value).unwrap(),
            ContentDigest::sha256(&serde_json::to_vec(&value).unwrap())
        );
        seal.record(&value).unwrap();
        assert!(seal.verify_fresh(&value).unwrap());
        for key in ["source", "roots", "nested"] {
            let mut changed = value.clone();
            changed[key] = serde_json::Value::Null;
            assert!(seal.verify_fresh(&changed).is_err());
        }
        assert!(!FreshResponseSeal::default().verify_fresh(&value).unwrap());
    }
    #[test]
    #[ignore = "explicit bounded release-mode response-kernel benchmark"]
    fn response_root_kernel_benchmark() {
        let bits = 6708;
        let (unit, poles, roots, tangent) = source(bits, 400, 400);
        let repeats = 3;
        let started = Instant::now();
        let expected = (0..repeats)
            .map(|_| reference(&unit, &poles, &roots, &tangent, bits))
            .collect::<Vec<_>>();
        let baseline_seconds = started.elapsed().as_secs_f64();
        let expected_digest = ContentDigest::sha256(&serde_json::to_vec(&expected).unwrap());
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                let preparation = Instant::now();
                let prepared = PreparedRootResponses::new(&unit, &poles, &roots, bits).unwrap();
                let preparation_seconds = preparation.elapsed().as_secs_f64();
                let started = Instant::now();
                let actual = (0..repeats).map(|_| prepared.values(&tangent).unwrap()).collect::<Vec<_>>();
                let candidate_seconds = started.elapsed().as_secs_f64();
                assert_eq!(actual, expected);
                eprintln!("RESPONSE_BENCH {}", serde_json::json!({"bits":bits,"dimension":801,"roots":400,"events":repeats,"workers":workers,"baseline_seconds":baseline_seconds,"preparation_seconds":preparation_seconds,"candidate_seconds":candidate_seconds,"payload_sha256":expected_digest.0,"bit_identical":true}));
            });
        }
    }
    #[test]
    #[ignore = "explicit bounded root scheduling comparison"]
    fn response_root_scheduling_benchmark() {
        let bits = 3386;
        let (unit, poles, roots, tangent) = source(bits, 200, 200);
        for workers in [1, 4, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                let prepared = PreparedRootResponses::new(&unit, &poles, &roots, bits).unwrap();
                let original = || {
                    prepared
                        .roots
                        .par_chunks(16.max(roots.len().div_ceil(workers)))
                        .map(|roots| {
                            let _scope = prepared.resources.enter();
                            roots
                                .iter()
                                .map(|root| {
                                    root.as_ref()
                                        .map(|root| {
                                            root_response_math::evaluate_with_policy(
                                                &unit,
                                                &tangent,
                                                &poles,
                                                None,
                                                root.value,
                                                prepared.guard_policy,
                                                Some(&root.geometry),
                                            )
                                            .map(|x| lossless_hp_decimal(&x))
                                        })
                                        .transpose()
                                })
                                .collect::<Result<Vec<_>>>()
                        })
                        .collect::<Vec<_>>()
                        .into_iter()
                        .collect::<Result<Vec<_>>>()
                        .map(|parts| parts.into_iter().flatten().collect::<Vec<_>>())
                };
                let mut old_seconds = 0.;
                let mut new_seconds = 0.;
                let mut digest = ContentDigest::sha256(b"");
                for iteration in 0..4 {
                    let measure = |f: &dyn Fn() -> Result<Vec<Option<String>>>| {
                        let started = Instant::now();
                        let result = f().unwrap();
                        (result, started.elapsed().as_secs_f64())
                    };
                    let (old, new) = if iteration % 2 == 0 {
                        (measure(&original), measure(&|| prepared.values(&tangent)))
                    } else {
                        let new = measure(&|| prepared.values(&tangent));
                        (measure(&original), new)
                    };
                    assert_eq!(old.0, new.0);
                    old_seconds += old.1;
                    new_seconds += new.1;
                    digest = ContentDigest::sha256(&serde_json::to_vec(&new.0).unwrap());
                }
                eprintln!(
                    "ROOT_SCHEDULING {}",
                    serde_json::json!({"workers":workers,"precision_bits":bits,
                    "poles":401,"roots":200,"events":4,"original_seconds":old_seconds,
                    "candidate_seconds":new_seconds,"payload_sha256":digest.0})
                );
            });
        }
    }
}
