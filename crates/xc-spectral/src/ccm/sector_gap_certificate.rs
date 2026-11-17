#![cfg_attr(not(feature = "arb"), allow(dead_code))]

//! Exact finite-dimensional parity, ordering, and simplicity certificates.
//!
//! Numerical sector spectra remain the discovery guide.  The proof itself is
//! rebuilt from the cutoff-free interval enclosure of the full CCM Weil
//! matrix, projected into exact reflection-parity sectors, and replayed with
//! directed MPFR shifted-inertia counts with recorded proof precision.  The resulting claim is strictly
//! about one recorded finite `(c, N)` matrix; it is not a continuum or
//! convergence theorem.

use anyhow::{bail, Context, Result};
use rug::{ops::Pow, Float, Integer, Rational};
use serde::{Deserialize, Serialize};
use xc_cache::ContentDigest;
#[cfg(feature = "arb")]
use xc_cache::SemanticKeyEnvelope;
use xc_certify::exact::{
    certify_exact_spectral_gap, certify_selected_interval_eigenvalue_mpfr, interval_record, parse,
    parse_interval, rational_record, verify_exact_spectral_gap_certificate,
    verify_portable_interval_inertia_certificate, verify_selected_interval_eigenvalue_enclosure,
};
use xc_certify::{
    ExactRationalIntervalRecord, ExactRationalRecord, ExactSelectedEigenvalueEnclosure,
    ExactSpectralGapCertificate, PortableIntervalInertiaCertificate,
    SelectedEigenvalueEnclosureResult, VerificationReport,
};
use xc_numerics::interval::RationalInterval;

#[cfg(feature = "arb")]
use super::CcmParams;

pub mod compact;

/// Borrow one actual certificate representation without changing its identity.
#[derive(Clone, Copy, Debug)]
pub enum SectorGapCertificateRef<'a> {
    Full(&'a PortableCcmSectorGapCertificate),
    Compact(&'a compact::CompactCcmSectorGapCertificate),
}

impl SectorGapCertificateRef<'_> {
    pub fn precision_bits(self) -> u32 {
        match self {
            Self::Full(c) => c.precision_bits,
            Self::Compact(c) => c.precision_bits,
        }
    }
    pub fn n_modes(self) -> usize {
        match self {
            Self::Full(c) => c.n_modes,
            Self::Compact(c) => c.n_modes,
        }
    }
    pub fn integer_cutoff_c(self) -> u64 {
        match self {
            Self::Full(c) => c.integer_cutoff_c,
            Self::Compact(c) => c.integer_cutoff_c,
        }
    }
    pub fn parity_invariance_premise(self) -> &'static str {
        PARITY_INVARIANCE_PREMISE
    }
    pub fn content_digest(self) -> Result<ContentDigest> {
        match self {
            Self::Full(c) => certificate_content_digest(c),
            Self::Compact(c) => ContentDigest::sha256_finite_json(c).map_err(Into::into),
        }
    }
}

const SCHEMA_VERSION: u32 = 4;
const SELECTED_INERTIA_SEMANTICS: &str = "directed_mpfr_selected_interval_inertia_guard_ladder_v1";
const CLAIM_SCOPE: &str =
    "cutoff_free_finite_ccm_conditional_sector_ordering_simplicity_and_unconditional_full_inertia";
const INTERVAL_MATRIX_SEMANTICS: &str =
    "raw_full_corrected_endpoint_aggregate_prime_tau_certified_by_interval_ldlt_then_reflection_orbits_intersected_for_conditional_parity_projection_v3";
const PARITY_INVARIANCE_PREMISE: &str =
    "the exact closed_form_ccm_tau matrix is centrosymmetric under index reflection";
// The portable verifier is available without Arb, so these supported recorded
// identities remain readable independently of the assembly backend feature.
const ASSEMBLY_SEMANTICS: &str = "ccm-cutoff-free-zero-endpoint-aggregate-primes-v0.15.0-v1";
const INERTIA_SEMANTICS: &str = "mpfr-directed-interval-ldlt-stable-pivot-v2";
// Earlier schema-2 full-matrix proofs remain replayable by their own route.
const LEGACY_INERTIA_SEMANTICS: &str = "mpfr-directed-interval-ldlt-v1";

/// Local real-root transfer for the analytic finite matrix. The existing
/// source certificate is replayed and reassembled once for the entire batch.
/// Positive ordinals require a complete degree census and carrier count.
/// No infinite-dimensional accuracy is inferred.
#[cfg(feature = "arb")]
#[doc(hidden)]
pub mod root_budget {
    use super::PortableCcmSectorGapCertificate;
    use crate::ccm::state_geometry::RetainedState;
    use anyhow::{bail, Result};
    use rug::{float::Round, Float, Rational};
    use serde::{Deserialize, Serialize};
    use xc_cache::ContentDigest;
    use xc_core::CancellationToken;
    use xc_numerics::mpfr_interval::MpfrInterval as I;
    use xc_solver::convergence::{ExactBounds, RootReport, RootStatus};

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Window {
        pub requested_index: usize,
        pub bracket: ExactBounds,
        pub center: String,
    }
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Request {
        pub precision_bits: u32,
        pub windows: Vec<Window>,
    }
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Report {
        pub semantics: String,
        pub request_digest: ContentDigest,
        pub source_digest: ContentDigest,
        /// Full certificates and compact-v1 reports bind the exact bytes.
        /// Compact-v2 binds the canonical proof fields across producer builds.
        pub matrix_certificate_digest: ContentDigest,
        pub lambda_squared: String,
        pub n_modes: usize,
        pub unit_state_l2_error_upper: String,
        pub rows: Vec<RootReport>,
        pub scope: String,
    }
    fn exact(x: &Float) -> Result<String> {
        Ok(x.to_rational()
            .ok_or_else(|| anyhow::anyhow!("nonfinite transfer bound"))?
            .to_string())
    }
    fn bounds(x: &I) -> Result<ExactBounds> {
        Ok(ExactBounds {
            lower: exact(x.lower())?,
            upper: exact(x.upper())?,
        })
    }
    fn scalar(s: &str, p: u32) -> Result<I> {
        if s.is_empty() || s.len() > 131072 {
            bail!("root scalar size");
        }
        if s.contains('/') {
            let r = Rational::from_str_radix(s, 10)?;
            if r.numer().significant_bits() > 65536 || r.denom().significant_bits() > 65536 {
                bail!("root scalar bit budget");
            }
            Ok(I::from_rational(&r, p))
        } else {
            let literal = xc_core::DecimalLiteral::new(s)?.canonical()?;
            let exponent = literal.as_str().split_once('e').map_or("0", |(_, e)| e);
            if exponent.parse::<i32>()?.unsigned_abs() > 16384 {
                bail!("root decimal exponent budget");
            }
            let lo = Float::with_val_round(p, Float::parse(s)?, Round::Down).0;
            let hi = Float::with_val_round(p, Float::parse(s)?, Round::Up).0;
            Ok(I::new(lo, hi)?)
        }
    }
    fn abs_upper(x: &I) -> Float {
        x.lower().clone().abs().max(&x.upper().clone().abs())
    }
    fn magnitude_floor(x: &I) -> Float {
        if x.contains_zero() {
            Float::with_val(x.precision(), 0)
        } else {
            x.lower().clone().abs().min(&x.upper().clone().abs())
        }
    }
    fn widen(x: &I, e: &Float) -> Result<I> {
        Ok(x.add(&I::new(-e.clone(), e.clone())?))
    }
    fn value(
        weights: &[I],
        poles: &[I],
        x: &I,
        derivative: bool,
        token: &CancellationToken,
    ) -> Result<I> {
        let mut sum = I::from_i64(0, x.precision());
        for (a, p) in weights.iter().zip(poles) {
            if token.is_cancelled() {
                bail!("root budget cancelled");
            }
            let d = x.sub(p);
            sum = sum.add(&if derivative {
                a.div(&d.square())?.neg()
            } else {
                a.div(&d)?
            });
        }
        Ok(sum)
    }
    // For an even source, the secular numerator is even of degree at most 2N.
    // N distinct positive off-pole roots exhaust it. The remaining entire
    // transform zeros are the forced carriers outside the retained pole band.
    // A partial local census never establishes preceding counts.
    fn complete_ordinals(rows: &mut [RootReport], modes: usize, spacing: &I, p: u32) -> Result<()> {
        if rows.len() != modes
            || modes == 0
            || rows.iter().any(|r| r.status != RootStatus::CertifiedLocal)
        {
            return Ok(());
        }
        let mut intervals = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let b = row
                .enclosure
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing local root enclosure"))?;
            let lo = scalar(&b.lower, p)?;
            let hi = scalar(&b.upper, p)?;
            if lo.lower() <= &0 {
                return Ok(());
            }
            intervals.push((index, I::new(lo.lower().clone(), hi.upper().clone())?));
        }
        intervals.sort_by(|a, b| a.1.lower().partial_cmp(b.1.lower()).unwrap());
        if intervals
            .windows(2)
            .any(|w| w[0].1.upper() >= w[1].1.lower())
        {
            return Ok(());
        }
        for (rank, (index, interval)) in intervals.iter().enumerate() {
            let position = interval.div(spacing)?;
            let Some((floor, _)) = position.lower().to_integer_round(Round::Down) else {
                continue;
            };
            let integer = Float::with_val(p, &floor);
            let next = Float::with_val(p, floor.clone() + 1u32);
            if position.lower() <= &integer || position.upper() >= &next {
                continue;
            }
            let Some(carrier) = floor.to_usize() else {
                continue;
            };
            let Some(ordinal) = (rank + 1).checked_add(carrier.saturating_sub(modes)) else {
                continue;
            };
            rows[*index].global_ordinal_certified = rows[*index].requested_index == ordinal;
        }
        Ok(())
    }
    pub fn analyze(
        s: &RetainedState,
        c: &PortableCcmSectorGapCertificate,
        request: &Request,
        token: &CancellationToken,
    ) -> Result<Report> {
        analyze_with_certificate_ref(s, super::SectorGapCertificateRef::Full(c), request, token)
    }

    pub fn analyze_with_certificate_ref(
        s: &RetainedState,
        c: super::SectorGapCertificateRef<'_>,
        request: &Request,
        token: &CancellationToken,
    ) -> Result<Report> {
        let p = request.precision_bits;
        if token.is_cancelled() {
            bail!("root budget cancelled");
        }
        let dimension = super::checked_full_dimension(s.modes)?;
        if dimension > i64::MAX as usize
            || s.coefficients.len() != dimension
            || request.windows.is_empty()
            || request.windows.len() > 256
            || p < s.precision
            || p < c.precision_bits()
            || !(64..=65536).contains(&p)
        {
            bail!("root budget dimension, precision or row limit");
        }
        if c.n_modes() != s.modes
            || c.integer_cutoff_c().to_string() != s.cutoff
            || matches!(c, super::SectorGapCertificateRef::Full(full)
                if full.lambda_squared != s.cutoff
                    || dimension.checked_mul(dimension) != Some(full.cutoff_free_tau.len()))
        {
            bail!("root budget source and matrix configuration mismatch");
        }
        let resources = super::runtime_resources()?;
        let _resource_scope = resources.enter();
        let _working = crate::ccm::capture_runtime::reserve_working(u128::from(
            root_workspace_bytes(dimension, p, request.windows.len())?,
        ))?;
        // Full replay is admitted here; compact reconstruction independently
        // admits its larger assembly/LDLT workspace, or uses a live verified handle.
        let _proof_working = match c {
            super::SectorGapCertificateRef::Full(full) => super::reserve_certificate_workspace(
                s.modes,
                p.max(full.full_matrix_inertia_certificate.precision_bits)
                    .max(
                        full.even_ground
                            .inertia_precision_bits
                            .unwrap_or(full.precision_bits),
                    )
                    .max(
                        full.even_first_excited
                            .inertia_precision_bits
                            .unwrap_or(full.precision_bits),
                    )
                    .max(
                        full.odd_ground
                            .inertia_precision_bits
                            .unwrap_or(full.precision_bits),
                    ),
                full.integer_cutoff_c,
                full.geometric_terms,
            )?,
            super::SectorGapCertificateRef::Compact(_) => None,
        };
        let mut indices = std::collections::BTreeSet::new();
        for window in &request.windows {
            if window.requested_index == 0 || !indices.insert(window.requested_index) {
                bail!("root labels must be positive and distinct");
            }
            let lo = scalar(&window.bracket.lower, p)?;
            let hi = scalar(&window.bracket.upper, p)?;
            let center = scalar(&window.center, p)?;
            if lo.upper() >= center.lower() || hi.lower() <= center.upper() {
                bail!("center must be strictly inside bracket");
            }
        }
        // This call verifies the numerical proof and independently reconstructs
        // the named CCM matrix, preventing self-consistent foreign certificates.
        let eta = match c {
            super::SectorGapCertificateRef::Full(c) => {
                crate::ccm::transform_enclosure::verified_state_error(s, c, p)?
            }
            compact => crate::ccm::transform_enclosure::verified_state_error_ref(s, compact, p)?,
        };
        drop(_proof_working);
        if token.is_cancelled() {
            bail!("root budget cancelled");
        }
        let raw: Vec<_> = s
            .coefficients
            .iter()
            .map(|x| I::point(Float::with_val(p, x)))
            .collect();
        let norm = raw
            .iter()
            .fold(I::from_i64(0, p), |sum, x| sum.add(&x.square()))
            .sqrt()?;
        let weights: Vec<_> = raw
            .iter()
            .map(|x| x.div(&norm))
            .collect::<std::result::Result<_, _>>()?;
        let spacing = I::pi(p)
            .mul(&I::from_i64(2, p))
            .div(&scalar(&s.cutoff, p)?.ln()?)?;
        let poles: Vec<_> = (0..weights.len())
            .map(|j| spacing.mul(&I::from_i64(j as i64 - s.modes as i64, p)))
            .collect();
        let matrix_certificate_digest = match c {
            super::SectorGapCertificateRef::Full(_) => c.content_digest()?,
            super::SectorGapCertificateRef::Compact(proof) => proof.proof_digest()?,
        };
        let branch_id = format!("finite-ground:{}:{}", s.cutoff, s.modes);
        let mut rows = Vec::new();
        for window in &request.windows {
            let lo = scalar(&window.bracket.lower, p)?;
            let hi = scalar(&window.bracket.upper, p)?;
            // Outward enlargement encloses the requested exact rational/decimal
            // endpoints; every function bound below covers this larger interval.
            let interval = I::new(lo.lower().clone(), hi.upper().clone())?;
            let center = scalar(&window.center, p)?;
            let mut row = RootReport {
                status: RootStatus::PoleContact,
                requested_index: window.requested_index,
                source_id: s.manifest.content_digest.0.clone(),
                branch_id: branch_id.clone(),
                enclosure: None,
                absolute_error_upper: None,
                evaluation_displacement_upper: None,
                source_displacement_upper: None,
                derivative: None,
                endpoint_values: None,
                global_ordinal_certified: false,
            };
            if poles.iter().any(|pole| interval.sub(pole).contains_zero()) {
                rows.push(row);
                continue;
            }
            let mut l2 = I::from_i64(0, p);
            let mut l4 = l2.clone();
            for pole in &poles {
                if token.is_cancelled() {
                    bail!("root budget cancelled");
                }
                let d = I::point(magnitude_floor(&interval.sub(pole)));
                let t = I::from_i64(1, p).div(&d.square())?;
                l2 = l2.add(&t);
                l4 = l4.add(&t.square());
            }
            let error = eta.mul(&l2.sqrt()?);
            let derror = eta.mul(&l4.sqrt()?);
            let derivative = widen(
                &value(&weights, &poles, &interval, true, token)?,
                derror.upper(),
            )?;
            row.derivative = Some(bounds(&derivative)?);
            let left = widen(
                &value(
                    &weights,
                    &poles,
                    &I::point(interval.lower().clone()),
                    false,
                    token,
                )?,
                error.upper(),
            )?;
            let right = widen(
                &value(
                    &weights,
                    &poles,
                    &I::point(interval.upper().clone()),
                    false,
                    token,
                )?,
                error.upper(),
            )?;
            row.endpoint_values = Some([bounds(&left)?, bounds(&right)?]);
            if derivative.contains_zero() {
                row.status = RootStatus::UnresolvedDerivative;
                rows.push(row);
                continue;
            }
            if !((left.upper() < &0 && right.is_strictly_positive())
                || (left.is_strictly_positive() && right.upper() < &0))
            {
                row.status = RootStatus::NoSignChange;
                rows.push(row);
                continue;
            }
            let nominal = value(&weights, &poles, &center, false, token)?;
            let floor = I::point(magnitude_floor(&derivative));
            let evaluation = I::point(abs_upper(&nominal)).div(&floor)?;
            let source = I::point(error.upper().clone()).div(&floor)?;
            row.evaluation_displacement_upper = Some(exact(evaluation.upper())?);
            row.source_displacement_upper = Some(exact(source.upper())?);
            let f = widen(&nominal, error.upper())?;
            let radius = I::point(abs_upper(&f)).div(&I::point(magnitude_floor(&derivative)))?;
            let around = widen(&center, radius.upper())?;
            let enclosure = I::new(
                interval.lower().clone().max(around.lower()),
                interval.upper().clone().min(around.upper()),
            )?;
            let displacement = enclosure.sub(&center);
            row.status = RootStatus::CertifiedLocal;
            row.enclosure = Some(bounds(&enclosure)?);
            row.absolute_error_upper = Some(exact(&abs_upper(&displacement))?);
            rows.push(row);
        }
        complete_ordinals(&mut rows, s.modes, &spacing, p)?;
        let source_digest = s.manifest.content_digest.clone();
        let semantics = match c {
            super::SectorGapCertificateRef::Full(_) => "ccm-analytic-local-root-budget-v1",
            super::SectorGapCertificateRef::Compact(_) => super::compact::ROOT_BUDGET_SEMANTICS,
        };
        let request_digest = match c {
            super::SectorGapCertificateRef::Compact(_) => {
                super::compact::root_budget_request_digest(
                    &source_digest,
                    &matrix_certificate_digest,
                    request,
                )?
            }
            super::SectorGapCertificateRef::Full(_) => {
                ContentDigest::sha256(&serde_json::to_vec(&(
                    semantics,
                    &source_digest,
                    &matrix_certificate_digest,
                    request,
                ))?)
            }
        };
        Ok(Report{semantics:semantics.into(),request_digest,source_digest,matrix_certificate_digest,
            lambda_squared:s.cutoff.clone(),n_modes:s.modes,unit_state_l2_error_upper:exact(eta.upper())?,rows,
            scope:"reassembled_finite_ccm_ground_inherited_parity_premise_ordinals_only_for_complete_degree_census_with_resolved_carriers_no_continuum_claim".into()})
    }

    /// Vectors, row actions and bounded exact-scalar reports. Matrix proof
    /// workspaces are admitted separately, so a cached handle is never charged
    /// as a second assembly. The 8192-byte term covers the allowed 65536-bit
    /// rational input scalars; factors include directed endpoint temporaries.
    fn root_workspace_bytes(dimension: usize, p: u32, rows: usize) -> Result<u64> {
        let scalar = u128::from(p).div_ceil(8) + 8192;
        let bytes = (dimension as u128)
            .checked_mul(scalar * 64)
            .and_then(|v| v.checked_add((rows as u128) * scalar * 256))
            .and_then(|v| v.checked_add(1 << 20))
            .ok_or_else(|| anyhow::anyhow!("root budget workspace size overflow"))?;
        u64::try_from(bytes).map_err(|_| anyhow::anyhow!("root budget workspace size overflow"))
    }
    pub fn verify(
        s: &RetainedState,
        c: &PortableCcmSectorGapCertificate,
        request: &Request,
        report: &Report,
        token: &CancellationToken,
    ) -> Result<()> {
        verify_with_certificate_ref(
            s,
            super::SectorGapCertificateRef::Full(c),
            request,
            report,
            token,
        )
    }

    pub fn verify_with_certificate_ref(
        s: &RetainedState,
        c: super::SectorGapCertificateRef<'_>,
        request: &Request,
        report: &Report,
        token: &CancellationToken,
    ) -> Result<()> {
        if report.source_digest != s.manifest.content_digest
            || report.rows.len() != request.windows.len()
            || (report.rows.len() != s.modes
                && report.rows.iter().any(|r| r.global_ordinal_certified))
        {
            bail!("analytic root budget source, row count or ordinal scope mismatch");
        }
        // A verifier invocation is independent even inside a retained run.
        let mut replay = super::compact::retained::freshly(|| {
            analyze_with_certificate_ref(s, c, request, token)
        })?;
        // Older portable reports can still be independently verified against
        // their exact producer record. New cache lookups use the v2 proof key.
        if matches!(c, super::SectorGapCertificateRef::Compact(_))
            && report.semantics == "ccm-analytic-local-root-budget-compact-v1"
        {
            replay.semantics = report.semantics.clone();
            replay.matrix_certificate_digest = c.content_digest()?;
            replay.request_digest = ContentDigest::sha256(&serde_json::to_vec(&(
                &replay.semantics,
                &replay.source_digest,
                &replay.matrix_certificate_digest,
                request,
            ))?);
        }
        if replay != *report {
            bail!("analytic root budget replay mismatch");
        }
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn larger_mode_work_is_admitted_by_resources_and_preserves_exact_kernel_order() {
            let dimension = super::super::checked_full_dimension(513).unwrap();
            let bytes = root_workspace_bytes(dimension, 256, 1).unwrap();
            let resources = xc_core::RunResources::new(1 << 30).unwrap();
            let _scope = resources.enter();
            let working = crate::ccm::capture_runtime::reserve_working(u128::from(bytes)).unwrap();
            let proof_bytes = super::super::certificate_workspace_bytes(513, 256, 5, 72).unwrap();
            assert!(proof_bytes < 8 << 30);
            assert!(resources.try_reserve_working(proof_bytes).is_err());
            let poles = (0..dimension)
                .map(|j| I::from_i64(j as i64 - 513, 256))
                .collect::<Vec<_>>();
            let mut weights = vec![I::from_i64(0, 256); dimension];
            weights[513] = I::from_i64(1, 256);
            let x = I::from_rational(&Rational::from((1, 2)), 256);
            let token = CancellationToken::new();
            let result = value(&weights, &poles, &x, false, &token).unwrap();
            assert_eq!(result.lower(), &2);
            assert_eq!(result.upper(), &2);
            let derivative = value(&weights, &poles, &x, true, &token).unwrap();
            assert_eq!(derivative.lower(), &-4);
            assert_eq!(derivative.upper(), &-4);
            token.cancel(xc_core::CancellationReason::UserRequested);
            assert!(value(&weights, &poles, &x, false, &token).is_err());
            drop(working);
            assert_eq!(resources.usage().working_bytes, 0);
            assert!(super::super::checked_full_dimension(usize::MAX).is_err());
            assert!(root_workspace_bytes(usize::MAX, 65536, 256).is_err());
        }
        fn row(index: usize, lo: &str, hi: &str) -> RootReport {
            RootReport {
                status: RootStatus::CertifiedLocal,
                requested_index: index,
                source_id: "fixture".into(),
                branch_id: "even".into(),
                enclosure: Some(ExactBounds {
                    lower: lo.into(),
                    upper: hi.into(),
                }),
                absolute_error_upper: Some("1".into()),
                evaluation_displacement_upper: Some("1".into()),
                source_displacement_upper: Some("0".into()),
                derivative: None,
                endpoint_values: None,
                global_ordinal_certified: false,
            }
        }
        #[test]
        fn complete_census_adds_forced_carriers_and_checks_requested_ordinal() {
            let mut rows = vec![row(3, "3.3", "3.5"), row(1, "0.1", "0.3")];
            complete_ordinals(&mut rows, 2, &I::from_i64(1, 128), 128).unwrap();
            assert!(rows.iter().all(|r| r.global_ordinal_certified));
            rows[0].requested_index = 2;
            rows[0].global_ordinal_certified = false;
            complete_ordinals(&mut rows, 2, &I::from_i64(1, 128), 128).unwrap();
            assert!(!rows[0].global_ordinal_certified);
        }
        #[test]
        fn partial_overlapping_or_carrier_contact_census_keeps_ordinals_open() {
            let spacing = I::from_i64(1, 128);
            let mut rows = vec![row(1, "0.1", "0.3")];
            complete_ordinals(&mut rows, 2, &spacing, 128).unwrap();
            assert!(!rows[0].global_ordinal_certified);
            rows.push(row(2, "0.2", "0.4"));
            complete_ordinals(&mut rows, 2, &spacing, 128).unwrap();
            assert!(rows.iter().all(|r| !r.global_ordinal_certified));
            rows[1] = row(2, "2.9", "3.1");
            complete_ordinals(&mut rows, 2, &spacing, 128).unwrap();
            assert!(!rows[1].global_ordinal_certified);
        }
    }
}

/// Cost and discovery controls for the finite sector-gap certificate.
///
/// The numerical eigenvalues determine only the initial brackets.  Each
/// accepted bracket is independently proved by directed interval shifted
/// inertia.  Expansions are bounded so a positive guide never receives a
/// bracket crossing zero merely because of this discovery policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CcmSectorGapCertificationOptions {
    /// Supported relative precision: 8 through 1,000,000 bits.
    pub relative_enclosure_bits: u32,
    pub maximum_bracket_expansions: u32,
}

impl Default for CcmSectorGapCertificationOptions {
    fn default() -> Self {
        Self {
            relative_enclosure_bits: 20,
            maximum_bracket_expansions: 8,
        }
    }
}

impl CcmSectorGapCertificationOptions {
    pub fn validate(&self) -> Result<()> {
        if !(8..=1_000_000).contains(&self.relative_enclosure_bits) {
            bail!("CCM sector-gap certification requires 8..=1,000,000 relative enclosure bits");
        }
        if self.maximum_bracket_expansions == 0
            || self.maximum_bracket_expansions >= self.relative_enclosure_bits
        {
            bail!(
                "CCM sector-gap certification requires 0 < maximum bracket expansions < relative enclosure bits"
            );
        }
        Ok(())
    }
}

/// Self-contained exact certificate for the bottom of both reflection-parity
/// sectors of one finite cutoff-free CCM Weil matrix.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortableCcmSectorGapCertificate {
    pub schema_version: u32,
    pub lambda_squared: String,
    pub integer_cutoff_c: u64,
    pub n_modes: usize,
    pub precision_bits: u32,
    pub geometric_terms: usize,
    pub scalar_backend: String,
    pub interval_matrix_semantics: String,
    pub relative_enclosure_bits: u32,
    pub maximum_bracket_expansions: u32,
    pub guide_even_spectrum_content_digest: ContentDigest,
    pub guide_odd_spectrum_content_digest: ContentDigest,
    pub guide_sector_gap_content_digest: ContentDigest,
    pub guide_even_ground: String,
    pub guide_even_first_excited: String,
    pub guide_odd_ground: String,
    pub certification_even_ground_guide: String,
    pub certification_even_first_excited_guide: String,
    pub certification_odd_ground_guide: String,
    pub component_evidence_digest: ContentDigest,
    pub full_matrix_inertia_certificate: PortableIntervalInertiaCertificate,
    pub cutoff_free_tau_content_digest: ContentDigest,
    pub cutoff_free_tau: Vec<ExactRationalIntervalRecord>,
    pub even_ground: ExactSelectedEigenvalueEnclosure,
    pub even_first_excited: ExactSelectedEigenvalueEnclosure,
    pub odd_ground: ExactSelectedEigenvalueEnclosure,
    pub even_simplicity_gap: ExactSpectralGapCertificate,
    pub even_odd_ordering_gap_lower: ExactRationalRecord,
    pub even_odd_ordering_gap_upper: ExactRationalRecord,
    pub certified_finite_ground_parity: String,
    pub certifies_finite_ground_state_simple: bool,
    pub certifies_finite_matrix_positive_definite: bool,
    pub parity_invariance_premise: String,
    pub claim_scope: String,
}

fn checked_full_dimension(n_modes: usize) -> Result<usize> {
    let dimension = n_modes
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| anyhow::anyhow!("CCM certificate dimension overflow"))?;
    if n_modes == 0 || dimension.checked_mul(dimension).is_none() {
        bail!("CCM certificate requires a nonempty representable matrix");
    }
    Ok(dimension)
}

#[cfg(feature = "arb")]
fn runtime_resources() -> Result<xc_core::RunResources> {
    if let Some(resources) = xc_core::RunResources::current() {
        Ok(resources)
    } else {
        Ok(crate::ccm::capture_runtime::research_resources(
            super::capture_runtime::CaptureResourcePolicy::from_environment()?
                .maximum_working_bytes,
            usize::MAX,
        )?)
    }
}

/// Conservative allocation allowance, not an OS RSS bound. The 48 scalar slots
/// per full-matrix entry cover simultaneous component/canonical/parity matrices,
/// directed LDLT copies and exact record conversion; 64 bytes per scalar include
/// container/allocation slack. Sieve and geometric-series storage are separate.
/// Admission changes only availability, never arithmetic or proof semantics.
#[cfg(feature = "arb")]
fn certificate_workspace_bytes(n: usize, p: u32, cutoff: u64, terms: usize) -> Result<u64> {
    assembly_workspace_bytes(n, p, cutoff, terms, 48)
}

#[cfg(feature = "arb")]
fn compact_replay_workspace_bytes(n: usize, p: u32, cutoff: u64, terms: usize) -> Result<u64> {
    // Peak dense assembly is four rational intervals (16 integer limb arrays)
    // per cell. Allow eight further precision-sized scalars for GMP slack and
    // temporary values. Components are dropped before LDLT, and canonical
    // decimal records are created only after both projected proofs are dropped.
    assembly_workspace_bytes(n, p, cutoff, terms, 24)
}

#[cfg(feature = "arb")]
fn assembly_workspace_bytes(
    n: usize,
    p: u32,
    cutoff: u64,
    terms: usize,
    scalars: u128,
) -> Result<u64> {
    let d = checked_full_dimension(n)? as u128;
    let scalar = u128::from(p).div_ceil(8) + 64;
    let bytes = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(scalars * scalar + 1024))
        .and_then(|v| v.checked_add(u128::from(cutoff) * 64))
        .and_then(|v| v.checked_add((terms as u128) * scalar * 32))
        .and_then(|v| v.checked_add(1 << 20))
        .ok_or_else(|| anyhow::anyhow!("sector certificate workspace size overflow"))?;
    u64::try_from(bytes).context("sector certificate workspace size overflow")
}

#[cfg(feature = "arb")]
fn reserve_certificate_workspace(
    n: usize,
    p: u32,
    cutoff: u64,
    terms: usize,
) -> Result<Option<xc_core::MemoryReservation>> {
    super::capture_runtime::reserve_working(u128::from(certificate_workspace_bytes(
        n, p, cutoff, terms,
    )?))
}

fn invalid_report(message: impl Into<String>) -> VerificationReport {
    VerificationReport {
        valid: false,
        mathematical_claim_verified: false,
        checks: Vec::new(),
        warnings: Vec::new(),
        errors: vec![message.into()],
    }
}

fn merge_report(report: VerificationReport, checks: &mut Vec<String>) -> Result<()> {
    if !report.valid {
        bail!(report.errors.join("; "));
    }
    checks.extend(report.checks);
    Ok(())
}

fn records_digest(records: &[ExactRationalIntervalRecord]) -> Result<ContentDigest> {
    // Streamed: the same digest without holding the matrix's JSON text.
    ContentDigest::sha256_json(records).context("serialize exact interval records")
}

/// Intersect every entry with its transpose and reflected counterparts.
///
/// The exact CCM form is symmetric and centrosymmetric.  Independent interval
/// evaluations may have slightly different widths, so intersection retains
/// only values compatible with all four mathematically identical entries.
fn canonicalize_full_tau(
    mut canonical: Vec<RationalInterval>,
    dimension: usize,
) -> Result<Vec<RationalInterval>> {
    if dimension == 0 || canonical.len() != dimension.saturating_mul(dimension) {
        bail!("CCM sector-gap certificate requires a nonempty square full Tau enclosure");
    }
    for row in 0..dimension {
        for column in 0..dimension {
            let reflected_row = dimension - 1 - row;
            let reflected_column = dimension - 1 - column;
            let orbit = [
                row * dimension + column,
                column * dimension + row,
                reflected_row * dimension + reflected_column,
                reflected_column * dimension + reflected_row,
            ];
            if orbit.iter().any(|&index| index < orbit[0]) {
                continue;
            }
            let mut common = canonical[orbit[0]].clone();
            for &index in orbit.iter().skip(1) {
                common = common.intersection(&canonical[index]).ok_or_else(|| {
                    anyhow::anyhow!(
                        "cutoff-free Tau enclosures have disjoint symmetry-orbit entries at ({row}, {column})"
                    )
                })?;
            }
            for index in orbit {
                canonical[index] = common.clone();
            }
        }
    }
    Ok(canonical)
}

fn project_parity_sectors(
    tau: &[RationalInterval],
    n_modes: usize,
    precision_bits: u32,
) -> Result<(Vec<RationalInterval>, Vec<RationalInterval>)> {
    if n_modes == 0 {
        bail!("CCM sector-gap certification requires N >= 1");
    }
    let full_dimension = checked_full_dimension(n_modes)?;
    if tau.len() != full_dimension * full_dimension {
        bail!("CCM sector-gap projection received the wrong full Tau dimension");
    }
    let center = n_modes;
    let sqrt_two = RationalInterval::point(Rational::from(2))
        .sqrt_nonnegative(precision_bits)
        .map_err(anyhow::Error::from)?;
    let two = RationalInterval::point(Rational::from(2));
    let at = |row: usize, column: usize| &tau[row * full_dimension + column];

    let even_dimension = n_modes + 1;
    let mut even = Vec::with_capacity(even_dimension * even_dimension);
    for row in 0..even_dimension {
        for column in 0..even_dimension {
            let value = match (row, column) {
                (0, 0) => at(center, center).clone(),
                (0, j) => at(center, center - j)
                    .add(at(center, center + j))
                    .div(&sqrt_two)
                    .map_err(anyhow::Error::from)?,
                (k, 0) => at(center - k, center)
                    .add(at(center + k, center))
                    .div(&sqrt_two)
                    .map_err(anyhow::Error::from)?,
                (k, j) => at(center - k, center - j)
                    .add(at(center - k, center + j))
                    .add(at(center + k, center - j))
                    .add(at(center + k, center + j))
                    .div(&two)
                    .map_err(anyhow::Error::from)?,
            };
            even.push(value);
        }
    }

    let mut odd = Vec::with_capacity(n_modes * n_modes);
    for row in 0..n_modes {
        let k = row + 1;
        for column in 0..n_modes {
            let j = column + 1;
            let value = at(center - k, center - j)
                .sub(at(center - k, center + j))
                .sub(at(center + k, center - j))
                .add(at(center + k, center + j))
                .div(&two)
                .map_err(anyhow::Error::from)?;
            odd.push(value);
        }
    }
    Ok((even, odd))
}

fn exact_guide(guide: &Float, name: &str) -> Result<Rational> {
    if !guide.is_finite() || guide.is_zero() {
        bail!("CCM sector-gap {name} discovery guide must be finite and nonzero");
    }
    guide
        .to_rational()
        .ok_or_else(|| anyhow::anyhow!("CCM sector-gap {name} guide is not exactly rationalizable"))
}

fn interval_midpoint_guides(
    matrix: &[RationalInterval],
    dimension: usize,
    requested_count: usize,
    precision_bits: u32,
) -> Result<Vec<Float>> {
    if requested_count == 0 || requested_count > dimension {
        bail!("CCM sector-gap midpoint guide requested an invalid eigenvalue prefix");
    }
    let midpoint = matrix
        .iter()
        .map(|value| Float::with_val(precision_bits, value.midpoint()))
        .collect::<Vec<_>>();
    let (diagonal, off_diagonal) =
        xc_numerics::eigen::dense_symmetric_tridiagonal_hp(&midpoint, dimension, precision_bits)?;
    let tolerance =
        Float::with_val(precision_bits, 2).pow(-((precision_bits.saturating_sub(32)) as i32));
    let selected = xc_numerics::eigen::tridiag_selected_eigenvalues_hp(
        &diagonal,
        &off_diagonal,
        0,
        requested_count - 1,
        &tolerance,
        (precision_bits as usize).saturating_mul(2),
        precision_bits,
    )?;
    Ok(selected
        .enclosures
        .into_iter()
        .map(|enclosure| {
            let mut midpoint = enclosure.lower;
            midpoint += enclosure.upper;
            midpoint /= 2;
            midpoint
        })
        .collect())
}

/// A valid analytic enclosure was too wide to prove the required counts.
#[derive(Debug)]
struct AssemblyResolutionLimit(String);

impl std::fmt::Display for AssemblyResolutionLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CCM sector resolution limit: {}", self.0)
    }
}

impl std::error::Error for AssemblyResolutionLimit {}

fn guided_selected_certificate(
    matrix: &[RationalInterval],
    dimension: usize,
    requested_index: usize,
    guide: &Float,
    name: &str,
    options: CcmSectorGapCertificationOptions,
) -> Result<ExactSelectedEigenvalueEnclosure> {
    let center = exact_guide(guide, name)?;
    let mut radius = center.clone().abs();
    radius /= Rational::from(Integer::from(1) << options.relative_enclosure_bits);
    let mut failures = Vec::new();
    for expansion in 0..=options.maximum_bracket_expansions {
        let lower = center.clone() - radius.clone();
        let upper = center.clone() + radius.clone();
        let width = upper.clone() - lower.clone();
        let mut previous_precision = 0;
        for guard in [64_u32, 256, 1024] {
            let proof_precision = guide.prec().saturating_add(guard).min(1_000_000);
            if proof_precision == previous_precision {
                continue;
            }
            previous_precision = proof_precision;
            match certify_selected_interval_eigenvalue_mpfr(
                matrix,
                dimension,
                requested_index,
                lower.clone(),
                upper.clone(),
                width.clone(),
                1,
                proof_precision,
            ) {
                SelectedEigenvalueEnclosureResult::Conclusive { certificate } => {
                    if !certificate.simple {
                        bail!("CCM sector-gap {name} bracket enclosed multiple eigenvalues at expansion {expansion}");
                    }
                    return Ok(*certificate);
                }
                SelectedEigenvalueEnclosureResult::Inconclusive { boundary, reason } => {
                    if !matches!(boundary.as_str(), "lower" | "upper" | "bracket") {
                        bail!("CCM sector-gap {name} certification failed at {boundary}: {reason}");
                    }
                    failures.push(format!(
                        "expansion {expansion}, precision {proof_precision}, {boundary}: {reason}"
                    ));
                }
            }
        }
        radius *= 2;
    }
    // Every bracket expansion and proof precision was tried: a resolution
    // limit of this precision, not an error in the certificate's inputs.
    Err(AssemblyResolutionLimit(format!(
        "sector-gap {name} certification remained inconclusive: {}",
        failures.join(" | ")
    ))
    .into())
}

struct ParityProof {
    even_certification_guides: Vec<Float>,
    odd_certification_guides: Vec<Float>,
    even_ground: ExactSelectedEigenvalueEnclosure,
    even_first_excited: ExactSelectedEigenvalueEnclosure,
    odd_ground: ExactSelectedEigenvalueEnclosure,
    even_simplicity_gap: ExactSpectralGapCertificate,
    ordering_gap_lower: Rational,
    ordering_gap_upper: Rational,
    certified_finite_ground_parity: &'static str,
}

fn prove_parity_sectors(
    even: &[RationalInterval],
    odd: &[RationalInterval],
    n_modes: usize,
    precision_bits: u32,
    options: CcmSectorGapCertificationOptions,
) -> Result<ParityProof> {
    // Retained sector spectra remain provenance-bound research guides. Near
    // a deeply cancelled ground state, however, a tiny entrywise difference
    // between that point matrix and the cutoff-free interval midpoint can be
    // many relative orders at the eigenvalue. Use native midpoint guides for
    // proof search; directed interval shifted inertia remains the verifier.
    let even_certification_guides = interval_midpoint_guides(even, n_modes + 1, 2, precision_bits)?;
    let odd_certification_guides = interval_midpoint_guides(odd, n_modes, 1, precision_bits)?;
    let even_ground = guided_selected_certificate(
        even,
        n_modes + 1,
        0,
        &even_certification_guides[0],
        "even ground",
        options,
    )?;
    let even_first_excited = guided_selected_certificate(
        even,
        n_modes + 1,
        1,
        &even_certification_guides[1],
        "even first-excited",
        options,
    )?;
    let odd_ground = guided_selected_certificate(
        odd,
        n_modes,
        0,
        &odd_certification_guides[0],
        "odd ground",
        options,
    )?;
    let even_simplicity_gap = certify_exact_spectral_gap(&even_ground, &even_first_excited)
        .map_err(anyhow::Error::from)?;
    let ordering_gap_lower = parse(&odd_ground.lower).map_err(anyhow::Error::from)?
        - parse(&even_ground.upper).map_err(anyhow::Error::from)?;
    let ordering_gap_upper = parse(&odd_ground.upper).map_err(anyhow::Error::from)?
        - parse(&even_ground.lower).map_err(anyhow::Error::from)?;
    let certified_finite_ground_parity = if ordering_gap_lower > 0 {
        "even"
    } else if ordering_gap_upper < 0 {
        "odd"
    } else {
        "unresolved"
    };
    Ok(ParityProof {
        even_certification_guides,
        odd_certification_guides,
        even_ground,
        even_first_excited,
        odd_ground,
        even_simplicity_gap,
        ordering_gap_lower,
        ordering_gap_upper,
        certified_finite_ground_parity,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_certificate_from_tau(
    lambda_squared: String,
    integer_cutoff_c: u64,
    n_modes: usize,
    precision_bits: u32,
    geometric_terms: usize,
    scalar_backend: String,
    component_evidence_digest: ContentDigest,
    full_matrix_inertia_certificate: PortableIntervalInertiaCertificate,
    even_ground_guide: &Float,
    even_first_excited_guide: &Float,
    odd_ground_guide: &Float,
    even_spectrum_digest: ContentDigest,
    odd_spectrum_digest: ContentDigest,
    sector_gap_digest: ContentDigest,
    options: CcmSectorGapCertificationOptions,
) -> Result<PortableCcmSectorGapCertificate> {
    options.validate()?;
    if n_modes == 0 || !(64..=1_000_000).contains(&precision_bits) || geometric_terms == 0 {
        bail!("CCM sector-gap certificate metadata is outside the supported finite model");
    }
    for digest in [
        &component_evidence_digest,
        &even_spectrum_digest,
        &odd_spectrum_digest,
        &sector_gap_digest,
    ] {
        if !digest.validate() {
            bail!("CCM sector-gap certificate received an invalid source digest");
        }
    }

    let full_dimension = checked_full_dimension(n_modes)?;
    // The caller has just produced this certificate with the deterministic
    // directed LDL^T; repeating that identical computation in-process adds no
    // evidence. Retained certificates are replayed independently by
    // `verify_portable_ccm_sector_gap_certificate`.
    full_matrix_inertia_certificate
        .validate_structure()
        .map_err(anyhow::Error::from)?;
    let expected_cutoff = integer_cutoff_c.to_string();
    let expected_modes = n_modes.to_string();
    let expected_geometric_terms = geometric_terms.to_string();
    if full_matrix_inertia_certificate.dimension != full_dimension
        || full_matrix_inertia_certificate.precision_bits != precision_bits
        || full_matrix_inertia_certificate.scalar_backend != scalar_backend
        || full_matrix_inertia_certificate.assembly_evidence_digest != component_evidence_digest
        || full_matrix_inertia_certificate
            .configuration
            .get("integer_cutoff_c")
            != Some(&expected_cutoff)
        || full_matrix_inertia_certificate.configuration.get("modes") != Some(&expected_modes)
        || full_matrix_inertia_certificate
            .configuration
            .get("geometric_terms")
            != Some(&expected_geometric_terms)
    {
        bail!("CCM full-matrix inertia certificate metadata does not match the sector certificate");
    }
    let full_tau = parse_records(&full_matrix_inertia_certificate.matrix_row_major)?;
    let canonical_tau = canonicalize_full_tau(full_tau, full_dimension)?;
    let cutoff_free_tau = interval_records(&canonical_tau);
    let cutoff_free_tau_content_digest = records_digest(&cutoff_free_tau)?;
    let (even, odd) = project_parity_sectors(&canonical_tau, n_modes, precision_bits)?;
    drop(canonical_tau);
    let ParityProof {
        even_certification_guides,
        odd_certification_guides,
        even_ground,
        even_first_excited,
        odd_ground,
        even_simplicity_gap,
        ordering_gap_lower,
        ordering_gap_upper,
        certified_finite_ground_parity,
    } = prove_parity_sectors(&even, &odd, n_modes, precision_bits, options)?;
    let full_matrix_positive = full_matrix_inertia_certificate.positive == full_dimension
        && full_matrix_inertia_certificate.negative == 0
        && full_matrix_inertia_certificate.zero_or_unresolved == 0;
    Ok(PortableCcmSectorGapCertificate {
        schema_version: SCHEMA_VERSION,
        lambda_squared,
        integer_cutoff_c,
        n_modes,
        precision_bits,
        geometric_terms,
        scalar_backend,
        interval_matrix_semantics: INTERVAL_MATRIX_SEMANTICS.to_owned(),
        relative_enclosure_bits: options.relative_enclosure_bits,
        maximum_bracket_expansions: options.maximum_bracket_expansions,
        guide_even_spectrum_content_digest: even_spectrum_digest,
        guide_odd_spectrum_content_digest: odd_spectrum_digest,
        guide_sector_gap_content_digest: sector_gap_digest,
        guide_even_ground: even_ground_guide.to_string(),
        guide_even_first_excited: even_first_excited_guide.to_string(),
        guide_odd_ground: odd_ground_guide.to_string(),
        certification_even_ground_guide: even_certification_guides[0].to_string(),
        certification_even_first_excited_guide: even_certification_guides[1].to_string(),
        certification_odd_ground_guide: odd_certification_guides[0].to_string(),
        component_evidence_digest,
        full_matrix_inertia_certificate,
        cutoff_free_tau_content_digest,
        cutoff_free_tau,
        even_ground,
        even_first_excited,
        odd_ground,
        even_simplicity_gap,
        even_odd_ordering_gap_lower: rational_record(&ordering_gap_lower),
        even_odd_ordering_gap_upper: rational_record(&ordering_gap_upper),
        certified_finite_ground_parity: certified_finite_ground_parity.to_owned(),
        certifies_finite_ground_state_simple: certified_finite_ground_parity != "unresolved",
        certifies_finite_matrix_positive_definite: full_matrix_positive,
        parity_invariance_premise: PARITY_INVARIANCE_PREMISE.to_owned(),
        claim_scope: CLAIM_SCOPE.to_owned(),
    })
}

/// Cheap structural checks shared by the full verifier and retained-cache
/// sanity: metadata, digests, guides, the full-matrix configuration binding,
/// the cutoff-free Tau digest and its canonical derivation from the recorded
/// raw matrix, and the selected index/simplicity records. Cost O(n^2).
/// Returns the canonical cutoff-free Tau intervals.
fn certificate_structure(
    certificate: &PortableCcmSectorGapCertificate,
) -> Result<Vec<RationalInterval>> {
    if !matches!(certificate.schema_version, 3 | SCHEMA_VERSION)
        || certificate.lambda_squared != certificate.integer_cutoff_c.to_string()
        || certificate.n_modes == 0
        || checked_full_dimension(certificate.n_modes).is_err()
        || certificate.integer_cutoff_c <= 1
        || !(64..=1_000_000).contains(&certificate.precision_bits)
        || certificate.geometric_terms == 0
        || certificate.scalar_backend.trim().is_empty()
        || certificate.interval_matrix_semantics != INTERVAL_MATRIX_SEMANTICS
        || certificate.parity_invariance_premise != PARITY_INVARIANCE_PREMISE
        || certificate.claim_scope != CLAIM_SCOPE
    {
        bail!("CCM sector-gap certificate metadata or finite claim scope is invalid");
    }
    for selected in [
        &certificate.even_ground,
        &certificate.even_first_excited,
        &certificate.odd_ground,
    ] {
        if certificate.schema_version == SCHEMA_VERSION
            && !selected
                .inertia_precision_bits
                .is_some_and(|p| (64..=1_000_000).contains(&p))
        {
            bail!("CCM sector-gap schema 4 requires a recorded directed inertia proof precision");
        }
        if certificate.schema_version == 3 && selected.inertia_precision_bits.is_some() {
            bail!("CCM sector-gap historical schema 3 requires its original exact inertia replay");
        }
    }
    CcmSectorGapCertificationOptions {
        relative_enclosure_bits: certificate.relative_enclosure_bits,
        maximum_bracket_expansions: certificate.maximum_bracket_expansions,
    }
    .validate()?;
    for digest in [
        &certificate.guide_even_spectrum_content_digest,
        &certificate.guide_odd_spectrum_content_digest,
        &certificate.guide_sector_gap_content_digest,
        &certificate.component_evidence_digest,
        &certificate.cutoff_free_tau_content_digest,
    ] {
        if !digest.validate() {
            bail!("CCM sector-gap certificate contains an invalid SHA-256 digest");
        }
    }
    for guide in [
        &certificate.guide_even_ground,
        &certificate.guide_even_first_excited,
        &certificate.guide_odd_ground,
        &certificate.certification_even_ground_guide,
        &certificate.certification_even_first_excited_guide,
        &certificate.certification_odd_ground_guide,
    ] {
        let value = Float::with_val(
            certificate.precision_bits,
            Float::parse(guide).map_err(|error| anyhow::anyhow!(error.to_string()))?,
        );
        if !value.is_finite() || value.is_zero() {
            bail!("CCM sector-gap certificate has an invalid numerical discovery guide");
        }
    }
    let full_dimension = checked_full_dimension(certificate.n_modes)?;
    let expected_cutoff = certificate.integer_cutoff_c.to_string();
    let expected_modes = certificate.n_modes.to_string();
    let expected_geometric_terms = certificate.geometric_terms.to_string();
    if certificate.full_matrix_inertia_certificate.dimension != full_dimension
        || certificate
            .full_matrix_inertia_certificate
            .configuration
            .get("assembly_semantics")
            .map(String::as_str)
            != Some(ASSEMBLY_SEMANTICS)
        || !matches!(
            (
                certificate
                    .full_matrix_inertia_certificate
                    .configuration
                    .get("inertia_semantics")
                    .map(String::as_str),
                certificate.full_matrix_inertia_certificate.schema_version,
            ),
            (Some(INERTIA_SEMANTICS), 4) | (Some(LEGACY_INERTIA_SEMANTICS), 2)
        )
        || certificate.full_matrix_inertia_certificate.precision_bits != certificate.precision_bits
        || certificate.full_matrix_inertia_certificate.scalar_backend != certificate.scalar_backend
        || certificate
            .full_matrix_inertia_certificate
            .assembly_evidence_digest
            != certificate.component_evidence_digest
        || certificate
            .full_matrix_inertia_certificate
            .configuration
            .get("integer_cutoff_c")
            != Some(&expected_cutoff)
        || certificate
            .full_matrix_inertia_certificate
            .configuration
            .get("modes")
            != Some(&expected_modes)
        || certificate
            .full_matrix_inertia_certificate
            .configuration
            .get("geometric_terms")
            != Some(&expected_geometric_terms)
    {
        bail!("CCM full-matrix inertia metadata does not match the sector certificate");
    }
    if records_digest(&certificate.cutoff_free_tau)? != certificate.cutoff_free_tau_content_digest {
        bail!("CCM sector-gap cutoff-free Tau digest does not match its exact records");
    }
    // Each full-dimension representation is released as soon as its check is
    // done, so at most two are alive at once (gigabytes each at large N).
    let raw_tau = parse_records(&certificate.full_matrix_inertia_certificate.matrix_row_major)?;
    let tau = canonicalize_full_tau(raw_tau, full_dimension)?;
    // Compare the exact canonical encoding, including rational normalization.
    // Once equal, the derived matrix is the verified canonical matrix.
    use rayon::prelude::*;
    let derived = tau.len() == certificate.cutoff_free_tau.len()
        && tau
            .par_iter()
            .zip(&certificate.cutoff_free_tau)
            .all(|(value, expected)| interval_record(value) == *expected);
    if !derived {
        bail!("CCM parity-projection Tau records do not derive from the certified raw full matrix");
    }
    if certificate.even_ground.requested_index != 0
        || certificate.even_first_excited.requested_index != 1
        || certificate.odd_ground.requested_index != 0
        || !certificate.even_ground.simple
        || !certificate.even_first_excited.simple
        || !certificate.odd_ground.simple
    {
        bail!("CCM sector-gap selected-eigenvalue indices or simplicity records are invalid");
    }
    Ok(tau)
}

/// Exact outcome replay from the recorded enclosures: simplicity gap,
/// even-versus-odd ordering and the positive-definite flag against the
/// recorded full-matrix counts. Cost O(1) in the matrix dimension.
fn certificate_outcomes(
    certificate: &PortableCcmSectorGapCertificate,
    checks: &mut Vec<String>,
) -> Result<&'static str> {
    merge_report(
        verify_exact_spectral_gap_certificate(&certificate.even_simplicity_gap),
        checks,
    )?;
    let recomputed_gap =
        certify_exact_spectral_gap(&certificate.even_ground, &certificate.even_first_excited)
            .map_err(anyhow::Error::from)?;
    if recomputed_gap != certificate.even_simplicity_gap {
        bail!("CCM even-sector simplicity gap differs from exact recomputation");
    }
    let ordering_gap_lower = parse(&certificate.odd_ground.lower).map_err(anyhow::Error::from)?
        - parse(&certificate.even_ground.upper).map_err(anyhow::Error::from)?;
    let ordering_gap_upper = parse(&certificate.odd_ground.upper).map_err(anyhow::Error::from)?
        - parse(&certificate.even_ground.lower).map_err(anyhow::Error::from)?;
    let parity = if ordering_gap_lower > 0 {
        "even"
    } else if ordering_gap_upper < 0 {
        "odd"
    } else {
        "unresolved"
    };
    if rational_record(&ordering_gap_lower) != certificate.even_odd_ordering_gap_lower
        || rational_record(&ordering_gap_upper) != certificate.even_odd_ordering_gap_upper
        || certificate.certified_finite_ground_parity != parity
        || certificate.certifies_finite_ground_state_simple != (parity != "unresolved")
    {
        bail!("CCM even-versus-odd ordering outcome differs from exact separation replay");
    }
    let full_dimension = checked_full_dimension(certificate.n_modes)?;
    let positive = certificate.full_matrix_inertia_certificate.positive == full_dimension
        && certificate.full_matrix_inertia_certificate.negative == 0
        && certificate
            .full_matrix_inertia_certificate
            .zero_or_unresolved
            == 0;
    if certificate.certifies_finite_matrix_positive_definite != positive {
        bail!("CCM finite positive-definite flag differs from full-matrix inertia replay");
    }
    Ok(parity)
}

/// Ordinary computed-reuse admission of a retained certificate. It performs
/// every O(n^2) structural, digest, canonical-derivation and outcome check of
/// [`verify_portable_ccm_sector_gap_certificate`] but not the cubic interval
/// inertia replays; the certificate was proved when it was produced. Explicit
/// verification and the public verifiers always replay the full proof.
pub(super) fn sanity_retained_sector_gap_certificate(
    certificate: &PortableCcmSectorGapCertificate,
) -> Result<()> {
    certificate_structure(certificate)?;
    let mut checks = Vec::new();
    certificate_outcomes(certificate, &mut checks)?;
    Ok(())
}

/// Independently replay the exact finite-sector claims from the stored Tau
/// intervals.  No numerical guide value participates in the proof replay.
/// This checks the recorded matrix, conditional on its assembly provenance;
/// use the reassembly variant to bind externally supplied records to CCM.
pub fn verify_portable_ccm_sector_gap_certificate(
    certificate: &PortableCcmSectorGapCertificate,
) -> VerificationReport {
    #[cfg(test)]
    PUBLIC_PROOF_REPLAYS.with(|count| count.set(count.get() + 1));
    let verify = || -> Result<Vec<String>> {
        let mut checks = Vec::new();
        merge_report(
            verify_portable_interval_inertia_certificate(
                &certificate.full_matrix_inertia_certificate,
            ),
            &mut checks,
        )?;
        let tau = certificate_structure(certificate)?;
        let (even, odd) =
            project_parity_sectors(&tau, certificate.n_modes, certificate.precision_bits)?;
        drop(tau);
        // Discovery guides are provenance only. Selected-eigenvalue and
        // shifted-inertia records below independently replay the proof.
        merge_report(
            verify_selected_interval_eigenvalue_enclosure(&certificate.even_ground, &even),
            &mut checks,
        )?;
        merge_report(
            verify_selected_interval_eigenvalue_enclosure(&certificate.even_first_excited, &even),
            &mut checks,
        )?;
        merge_report(
            verify_selected_interval_eigenvalue_enclosure(&certificate.odd_ground, &odd),
            &mut checks,
        )?;
        let parity = certificate_outcomes(certificate, &mut checks)?;
        checks.push(
            "recorded raw full-matrix inertia replays without a centrosymmetry premise".to_owned(),
        );
        checks.push(
            "conditional parity projection derives from the recorded reflection-orbit intersections"
                .to_owned(),
        );
        checks.push(format!(
            "finite ground-state parity outcome ({parity}) and simplicity replayed"
        ));
        Ok(checks)
    };

    match verify() {
        Ok(checks) => VerificationReport {
            valid: true,
            mathematical_claim_verified: true,
            checks,
            warnings: vec![
                "matrix-to-CCM assembly binding is not replayed; the finite CCM interpretation requires the stated assembly provenance".to_owned(),
                format!(
                    "parity, sector ordering, and sector simplicity are conditional on this premise: {PARITY_INVARIANCE_PREMISE}; full-matrix positivity is not"
                ),
                "certificate scope is one finite cutoff-free CCM matrix; it does not establish continuum parity, asymptotic convergence, or a global theorem"
                    .to_owned(),
            ],
            errors: Vec::new(),
        },
        Err(error) => invalid_report(error.to_string()),
    }
}

// Internal consumers may reuse the same successful replay within this process.
// The public verification entry points above/below still perform independent
// replay when explicitly called. Bind every certificate byte, exponent limits
// and the stronger assembly requirement; never cache a failed report.
std::thread_local! {
    static RETAINED_CHECKS: std::cell::RefCell<Vec<(ContentDigest, bool, VerificationReport)>> = const { std::cell::RefCell::new(Vec::new()) };
    #[cfg(test)]
    static RETAINED_REPLAYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(test)]
    static PUBLIC_PROOF_REPLAYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Parse exact interval records in order on workers; the first failure in
/// record order is reported, as by a serial parse.
fn parse_records(records: &[ExactRationalIntervalRecord]) -> Result<Vec<RationalInterval>> {
    use rayon::prelude::*;
    records
        .par_iter()
        .map(parse_interval)
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(anyhow::Error::from)
}

/// Exact records of `values` in order, each converted on a worker.
fn interval_records(values: &[RationalInterval]) -> Vec<ExactRationalIntervalRecord> {
    use rayon::prelude::*;
    values.par_iter().map(interval_record).collect()
}

pub(super) fn verify_retained_sector_gap(
    certificate: &PortableCcmSectorGapCertificate,
    reassemble: bool,
) -> VerificationReport {
    use sha2::{Digest, Sha256};
    // The key binds every certificate byte through its canonical digest.
    let Ok(content) = certificate_content_digest(certificate) else {
        return invalid_report("cannot bind the retained certificate bytes");
    };
    let mut hash = Sha256::new();
    hash.update(b"retained-sector-gap-check-content-v1\0");
    hash.update(rug::float::exp_min().to_le_bytes());
    hash.update(rug::float::exp_max().to_le_bytes());
    hash.update(content.0.as_bytes());
    let digest = ContentDigest(xc_core::hex_lower(&hash.finalize()));
    if let Some(report) = RETAINED_CHECKS.with(|cache| {
        cache
            .borrow()
            .iter()
            .find(|(key, assembled, _)| key == &digest && *assembled == reassemble)
            .map(|(_, _, report)| report.clone())
    }) {
        return report;
    }
    #[cfg(test)]
    RETAINED_REPLAYS.with(|count| count.set(count.get() + 1));
    let report = if reassemble {
        #[cfg(feature = "arb")]
        {
            let proof = RETAINED_CHECKS
                .with(|cache| {
                    cache
                        .borrow()
                        .iter()
                        .find(|(key, assembled, _)| key == &digest && !*assembled)
                        .map(|(_, _, report)| report.clone())
                })
                .unwrap_or_else(|| {
                    let proof = verify_portable_ccm_sector_gap_certificate(certificate);
                    retain_successful_check(&digest, false, &proof);
                    proof
                });
            bind_sector_gap_reassembly(certificate, proof)
        }
        #[cfg(not(feature = "arb"))]
        {
            VerificationReport {
                valid: false,
                mathematical_claim_verified: false,
                checks: vec![],
                warnings: vec![],
                errors: vec!["assembly replay requires the Arb feature".into()],
            }
        }
    } else {
        verify_portable_ccm_sector_gap_certificate(certificate)
    };
    retain_successful_check(&digest, reassemble, &report);
    report
}

std::thread_local! {
    /// Certificates bound to their manifests by enclosing captures on this
    /// thread: object address and canonical content digest.
    static ADMITTED_CERTIFICATES: std::cell::RefCell<Vec<(usize, ContentDigest)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A sector certificate serialized and digested once for one capture. While
/// the guard lives the caller holds a shared borrow, so the certificate cannot
/// change; that object takes the retained digest instead of being serialized
/// again.
pub(crate) struct AdmittedCertificate<'a> {
    certificate: &'a PortableCcmSectorGapCertificate,
}

impl<'a> AdmittedCertificate<'a> {
    /// `Some` exactly when `json_payload_matches_manifest(manifest, certificate)`.
    pub(crate) fn bind(
        certificate: &'a PortableCcmSectorGapCertificate,
        manifest: &xc_cache::ArtifactManifest,
    ) -> Result<Option<Self>> {
        let digest = ContentDigest::sha256_finite_json(certificate)?;
        if digest != manifest.content_digest {
            return Ok(None);
        }
        Ok(Some(Self::admit(certificate, digest)))
    }

    fn admit(certificate: &'a PortableCcmSectorGapCertificate, digest: ContentDigest) -> Self {
        ADMITTED_CERTIFICATES.with(|admitted| {
            admitted
                .borrow_mut()
                .push((std::ptr::from_ref(certificate) as usize, digest))
        });
        Self { certificate }
    }
}

impl Drop for AdmittedCertificate<'_> {
    fn drop(&mut self) {
        let address = std::ptr::from_ref(self.certificate) as usize;
        ADMITTED_CERTIFICATES.with(|admitted| {
            let mut admitted = admitted.borrow_mut();
            if let Some(index) = admitted.iter().rposition(|(key, _)| *key == address) {
                admitted.remove(index);
            }
        });
    }
}

/// `ContentDigest::sha256(&serde_json::to_vec(certificate)?)`, taken from an
/// enclosing [`AdmittedCertificate`] of this object, otherwise hashed as the
/// bytes are written.
pub(crate) fn certificate_content_digest(
    certificate: &PortableCcmSectorGapCertificate,
) -> Result<ContentDigest> {
    let address = std::ptr::from_ref(certificate) as usize;
    let admitted = ADMITTED_CERTIFICATES.with(|admitted| {
        admitted
            .borrow()
            .iter()
            .rev()
            .find(|(key, _)| *key == address)
            .map(|(_, digest)| digest.clone())
    });
    if let Some(digest) = admitted {
        return Ok(digest);
    }
    Ok(ContentDigest(xc_core::hex_lower(&xc_core::sha256_json(
        certificate,
    )?)))
}

fn retain_successful_check(digest: &ContentDigest, reassemble: bool, report: &VerificationReport) {
    if report.valid && report.mathematical_claim_verified {
        RETAINED_CHECKS.with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.len() >= 8 {
                cache.remove(0);
            }
            cache.push((digest.clone(), reassemble, report.clone()));
        });
    }
}

/// Replay the finite-sector proof and bind its raw matrix and component digest
/// to the cutoff-free CCM assembly at the recorded settings: an assembly already
/// validated in this process at exactly those settings, or else a new one.
#[cfg(feature = "arb")]
pub fn verify_portable_ccm_sector_gap_certificate_with_reassembly(
    certificate: &PortableCcmSectorGapCertificate,
) -> VerificationReport {
    bind_sector_gap_reassembly(
        certificate,
        verify_portable_ccm_sector_gap_certificate(certificate),
    )
}

#[cfg(feature = "arb")]
fn bind_sector_gap_reassembly(
    certificate: &PortableCcmSectorGapCertificate,
    mut report: VerificationReport,
) -> VerificationReport {
    if !report.valid {
        return report;
    }
    let bind = || -> Result<()> {
        // An assembly validated earlier in this process at the same exact
        // configuration (for example when this certificate was produced) is
        // bound by its retained record digests; otherwise assemble afresh.
        let assembly =
            super::cutoff_free::assembly_binding(&super::cutoff_free::CutoffFreeConfig {
                integer_cutoff_c: certificate.integer_cutoff_c,
                modes: certificate.n_modes,
                precision_bits: certificate.precision_bits,
                geometric_terms: certificate.geometric_terms,
            })?;
        if assembly.scalar_backend != certificate.scalar_backend
            || assembly.component_evidence_digest != certificate.component_evidence_digest
            || super::cutoff_free::records_digest(
                &certificate.full_matrix_inertia_certificate.matrix_row_major,
            )? != assembly.tau_records_digest
        {
            bail!("recorded sector certificate does not match the reconstructed CCM assembly");
        }
        Ok(())
    };
    if let Err(error) = bind() {
        return invalid_report(error.to_string());
    }
    report
        .warnings
        .retain(|warning| !warning.starts_with("matrix-to-CCM assembly binding is not replayed;"));
    report.checks.push(
        "raw matrix, backend, and component evidence match the cutoff-free CCM assembly at the recorded settings".to_owned(),
    );
    report
}

#[cfg(feature = "arb")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_sector_gap_certificate_via_cache(
    params: &CcmParams,
    precision_bits: u32,
    even_ground_guide: &Float,
    even_first_excited_guide: &Float,
    odd_ground_guide: &Float,
    even_manifest: &xc_cache::ArtifactManifest,
    odd_manifest: &xc_cache::ArtifactManifest,
    gap_manifest: &xc_cache::ArtifactManifest,
    options: CcmSectorGapCertificationOptions,
    cache: &xc_cache::ArtifactCacheContext<'_>,
) -> Result<xc_cache::ArtifactExecutionCacheResult<PortableCcmSectorGapCertificate>> {
    use std::collections::BTreeMap;
    use xc_cache::{
        resolve_or_compute_json_artifact_with_assessment, ArtifactAssuranceState,
        ArtifactExecutionCacheRequest, ArtifactProductionAssessment, CacheError, CacheQuality,
        DependencyRef, ToolkitVersion,
    };

    options.validate()?;
    if !params.lambda_sq.is_integer || params.lambda_sq_int() <= 1 || params.n_modes == 0 {
        bail!("CCM sector-gap certification requires integer lambda_squared > 1 and N >= 1");
    }
    if !(64..=1_000_000).contains(&precision_bits) {
        bail!("CCM sector-gap certification requires 64..=1,000,000 bits");
    }
    if even_manifest.key.kind != "ccm_sector_spectrum"
        || odd_manifest.key.kind != "ccm_sector_spectrum"
        || gap_manifest.key.kind != "ccm_sector_gap"
    {
        bail!("CCM sector-gap certification requires retained even, odd, and gap guide manifests");
    }
    let geometric_terms = super::cutoff_free::recommended_geometric_terms(
        params.lambda_sq_int(),
        params.n_modes,
        precision_bits,
    );
    let lambda_squared = params.lambda_sq_int().to_string();
    let scalar_backend = format!("system-flint-arb-{}", super::arb_bridge::backend_version());
    let semantic_key = SemanticKeyEnvelope {
        schema_version: 1,
        artifact_kind: "ccm_sector_gap_certificate".to_owned(),
        mathematical_semantics_version:
            "ccm-cutoff-free-sector-gap-certificate-mpfr-selected-v5".to_owned(),
        resolved_mathematical_parameters: serde_json::json!({
            "lambda_squared": lambda_squared,
            "n_modes": params.n_modes,
            "precision_bits": precision_bits,
            "geometric_terms": geometric_terms,
            "assembly_semantics": super::cutoff_free::ASSEMBLY_SEMANTICS,
            "full_matrix_inertia_semantics": super::cutoff_free::INERTIA_SEMANTICS,
            "selected_inertia_semantics": SELECTED_INERTIA_SEMANTICS,
            "selected_inertia_guard_bits": [64, 256, 1024],
            "relative_enclosure_bits": options.relative_enclosure_bits,
            "maximum_bracket_expansions": options.maximum_bracket_expansions,
            "even_spectrum_content_digest": even_manifest.content_digest.0,
            "odd_spectrum_content_digest": odd_manifest.content_digest.0,
            "sector_gap_content_digest": gap_manifest.content_digest.0,
            "interval_matrix_semantics": INTERVAL_MATRIX_SEMANTICS,
            "parity_invariance_premise": PARITY_INVARIANCE_PREMISE,
            "scalar_backend": scalar_backend,
        }),
        normalization: Some("orthonormal_reflection_parity_sectors".to_owned()),
        target: Some(
            "finite_ccm_conditional_parity_simplicity_and_unconditional_full_inertia"
                .to_owned(),
        ),
        subspace: Some("even_vs_odd".to_owned()),
        source_data_identities: BTreeMap::from([
            (
                "ccm_even_sector_spectrum".to_owned(),
                even_manifest.content_digest.clone(),
            ),
            (
                "ccm_odd_sector_spectrum".to_owned(),
                odd_manifest.content_digest.clone(),
            ),
            (
                "ccm_sector_gap".to_owned(),
                gap_manifest.content_digest.clone(),
            ),
        ]),
        algorithm_semantics: Some(
            "corrected_endpoint_aggregate_prime_interval_assembly_directed_mpfr_full_matrix_ldlt_then_conditional_symmetry_intersection_parity_projection_directed_selected_inertia_v5".to_owned(),
        ),
    };
    let semantic_digest = semantic_key.digest()?;
    let logical_key = format!(
        "ccm/sector-gap-certificate/{}/{}/{}/{}",
        params.lambda_sq_int(),
        params.n_modes,
        precision_bits,
        semantic_digest.0
    );
    let request = ArtifactExecutionCacheRequest {
        operation: "ccm.sector_gap_certificate.resolve_or_compute",
        semantic_key: &semantic_key,
        logical_key: &logical_key,
        resolver: cache.resolver,
        reference_resolver: cache.reference_resolver,
        acceptance: cache.acceptance,
        ordered_overlays: cache.ordered_overlays.clone(),
        mode: cache.mode,
        write_on_miss: cache.write_on_miss,
        write_visibility: cache.write_visibility,
        produced_quality: CacheQuality::Certified,
        producer_toolkit_version: ToolkitVersion::parse(env!("CARGO_PKG_VERSION"))?,
        minimum_reader_version: ToolkitVersion::parse(xc_cache::CLEAN_SLATE)?,
        maximum_reader_version: None,
        tags: BTreeMap::from([
            ("domain".to_owned(), "ccm".to_owned()),
            ("artifact".to_owned(), "sector_gap_certificate".to_owned()),
            (
                "certification_scope".to_owned(),
                "finite_cutoff_free_matrix".to_owned(),
            ),
        ]),
        provenance_digest: Some(gap_manifest.content_digest.clone()),
        production_sink: cache.production_sink,
    };
    let produced_here = std::cell::Cell::new(false);
    let prove_reused = cache.mode.compares_against_reference()
        || cache.requested_assurance != xc_core::AssuranceLevel::Computed;
    let resolved = resolve_or_compute_json_artifact_with_assessment(
        &request,
        || {
            produced_here.set(true);
            let config = super::cutoff_free::CutoffFreeConfig::new(
                params.lambda_sq_int(),
                params.n_modes,
                precision_bits,
            );
            let matrix = super::cutoff_free::assemble(&config).map_err(|error| {
                CacheError::InvalidManifest(format!(
                    "cutoff-free CCM sector-gap assembly failed: {error:#}"
                ))
            })?;
            let full_matrix_inertia_certificate =
                matrix.into_bound_inertia_certificate().map_err(|error| {
                    CacheError::InvalidManifest(format!(
                        "cutoff-free CCM full-matrix inertia certification failed: {error:#}"
                    ))
                })?;
            let artifact = build_certificate_from_tau(
                params.lambda_sq_int().to_string(),
                params.lambda_sq_int(),
                params.n_modes,
                precision_bits,
                config.geometric_terms,
                full_matrix_inertia_certificate.scalar_backend.clone(),
                full_matrix_inertia_certificate
                    .assembly_evidence_digest
                    .clone(),
                full_matrix_inertia_certificate,
                even_ground_guide,
                even_first_excited_guide,
                odd_ground_guide,
                even_manifest.content_digest.clone(),
                odd_manifest.content_digest.clone(),
                gap_manifest.content_digest.clone(),
                options,
            )
            .map_err(|error| {
                CacheError::InvalidManifest(format!(
                    "CCM sector-gap certification failed: {error:#}"
                ))
            })?;
            // Only a staging sink needs the evidence bytes; otherwise stream
            // the identical digest.
            let evidence_digest = if let Some(sink) = cache.production_sink {
                sink.record_evidence(
                    "ccm-sector-gap-certificate",
                    &serde_json::to_vec(&artifact)?,
                )?
            } else {
                ContentDigest::sha256_json(&artifact)?
            };
            let mut dependencies = [even_manifest, odd_manifest, gap_manifest]
                .into_iter()
                .map(|manifest| DependencyRef {
                    key: manifest.key.clone(),
                    content_digest: manifest.content_digest.clone(),
                    required_quality: CacheQuality::Validated,
                })
                .collect::<Vec<_>>();
            dependencies.sort_by(|left, right| {
                (
                    left.key.kind.as_str(),
                    left.key.logical_key.as_str(),
                    left.key.parameters_digest.0.as_str(),
                    left.content_digest.0.as_str(),
                )
                    .cmp(&(
                        right.key.kind.as_str(),
                        right.key.logical_key.as_str(),
                        right.key.parameters_digest.0.as_str(),
                        right.content_digest.0.as_str(),
                    ))
            });
            Ok((
                artifact,
                dependencies,
                ArtifactProductionAssessment {
                    achieved_assurance: ArtifactAssuranceState::Certified,
                    evidence_digests: vec![evidence_digest],
                },
            ))
        },
        |artifact| {
            if artifact.lambda_squared != params.lambda_sq_int().to_string()
                || artifact.integer_cutoff_c != params.lambda_sq_int()
                || artifact.n_modes != params.n_modes
                || artifact.precision_bits != precision_bits
                || artifact.geometric_terms != geometric_terms
                || artifact.scalar_backend != scalar_backend
                || artifact.full_matrix_inertia_certificate.schema_version != 4
                || artifact
                    .full_matrix_inertia_certificate
                    .configuration
                    .get("inertia_semantics")
                    .map(String::as_str)
                    != Some(super::cutoff_free::INERTIA_SEMANTICS)
                || artifact.relative_enclosure_bits != options.relative_enclosure_bits
                || artifact.maximum_bracket_expansions != options.maximum_bracket_expansions
                || artifact.guide_even_spectrum_content_digest != even_manifest.content_digest
                || artifact.guide_odd_spectrum_content_digest != odd_manifest.content_digest
                || artifact.guide_sector_gap_content_digest != gap_manifest.content_digest
                || artifact.guide_even_ground != even_ground_guide.to_string()
                || artifact.guide_even_first_excited != even_first_excited_guide.to_string()
                || artifact.guide_odd_ground != odd_ground_guide.to_string()
            {
                return Err(CacheError::InvalidManifest(
                    "CCM sector-gap certificate does not match its semantic identity".to_owned(),
                ));
            }
            // Fresh certificates are independently replayed once (and the
            // successful proof is retained for later consumers in this
            // process). Explicit verification and requests above computed
            // assurance replay the full proof. Ordinary computed reuse admits
            // the retained certificate with every O(n^2) structural, digest,
            // canonical-derivation and outcome check, without the cubic
            // interval inertia replays it passed when it was produced.
            if !produced_here.get() && !prove_reused {
                return sanity_retained_sector_gap_certificate(artifact).map_err(|error| {
                    CacheError::InvalidManifest(format!(
                        "CCM sector-gap certificate failed retained sanity checks: {error:#}"
                    ))
                });
            }
            let report = if prove_reused {
                verify_portable_ccm_sector_gap_certificate(artifact)
            } else {
                verify_retained_sector_gap(artifact, false)
            };
            if !report.valid {
                return Err(CacheError::InvalidManifest(format!(
                    "CCM sector-gap certificate failed exact replay: {}",
                    report.errors.join("; ")
                )));
            }
            Ok(())
        },
    )?;
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_certificate_replay_preserves_tamper_and_stronger_binding_checks() {
        RETAINED_CHECKS.with(|cache| cache.borrow_mut().clear());
        RETAINED_REPLAYS.with(|count| count.set(0));
        let certificate = synthetic_certificate();
        PUBLIC_PROOF_REPLAYS.with(|count| count.set(0));
        assert!(verify_retained_sector_gap(&certificate, false).mathematical_claim_verified);
        assert!(verify_retained_sector_gap(&certificate, false).mathematical_claim_verified);
        assert_eq!(RETAINED_REPLAYS.with(|count| count.get()), 1);
        let mut changed = certificate.clone();
        changed.precision_bits = 1_000_001;
        for expected in [2, 3] {
            assert!(!verify_retained_sector_gap(&changed, false).valid);
            assert_eq!(RETAINED_REPLAYS.with(|count| count.get()), expected);
        }
        // The synthetic matrix has no CCM assembly binding. A cached weaker
        // proof must never satisfy the stronger reassembly requirement.
        assert!(!verify_retained_sector_gap(&certificate, true).valid);
        assert_eq!(RETAINED_REPLAYS.with(|count| count.get()), 4);
        #[cfg(feature = "arb")]
        assert_eq!(
            PUBLIC_PROOF_REPLAYS.with(|count| count.get()),
            3,
            "assembly binding repeated the already qualified finite proof"
        );
        assert!(verify_portable_ccm_sector_gap_certificate(&certificate).valid);
        assert_eq!(PUBLIC_PROOF_REPLAYS.with(|count| count.get()), 4);
    }

    #[test]
    fn admitted_certificate_digest_equals_serialized_digest_and_shares_one_replay() {
        RETAINED_CHECKS.with(|cache| cache.borrow_mut().clear());
        RETAINED_REPLAYS.with(|count| count.set(0));
        let certificate = synthetic_certificate();
        let serialized = ContentDigest::sha256(&serde_json::to_vec(&certificate).unwrap());
        assert_eq!(
            ContentDigest::sha256(&xc_core::finite_json::to_vec(&certificate).unwrap()),
            serialized
        );
        assert_eq!(
            certificate_content_digest(&certificate).unwrap(),
            serialized
        );
        let version = serde_json::json!({"major":0,"minor":16,"patch":0,"prerelease":null});
        let manifest = |content: &ContentDigest| -> xc_cache::ArtifactManifest {
            serde_json::from_value(serde_json::json!({
                "schema_version":1,"key":{"kind":"ccm_sector_gap_certificate","logical_key":"admitted certificate","parameters_digest":digest("key")},
                "content_digest":content,"size_bytes":0,"objects":[],"created_unix_seconds":1,
                "producer_toolkit_version":version,"minimum_reader_version":version,"maximum_reader_version":null,"quality":"validated","visibility":"local","immutable":true,"dependencies":[],"tags":{},"provenance_digest":null
            }))
            .unwrap()
        };
        let foreign = manifest(&digest("other certificate"));
        assert!(AdmittedCertificate::bind(&certificate, &foreign)
            .unwrap()
            .is_none());
        let outside = verify_retained_sector_gap(&certificate, false);
        assert!(outside.mathematical_claim_verified);
        {
            let admitted = AdmittedCertificate::bind(&certificate, &manifest(&serialized))
                .unwrap()
                .unwrap();
            assert_eq!(
                certificate_content_digest(&certificate).unwrap(),
                serialized
            );
            // Inside and outside the scope the replay is bound to the same key.
            assert_eq!(verify_retained_sector_gap(&certificate, false), outside);
            drop(admitted);
        }
        assert_eq!(RETAINED_REPLAYS.with(|count| count.get()), 1);
        let mut changed = certificate.clone();
        changed.precision_bits += 1;
        assert_ne!(certificate_content_digest(&changed).unwrap(), serialized);
        assert!(ADMITTED_CERTIFICATES.with(|admitted| admitted.borrow().is_empty()));
    }

    #[test]
    fn retained_sanity_checks_structure_and_outcomes_without_proof_replay() {
        let certificate = synthetic_certificate();
        PUBLIC_PROOF_REPLAYS.with(|count| count.set(0));
        sanity_retained_sector_gap_certificate(&certificate).unwrap();
        assert_eq!(PUBLIC_PROOF_REPLAYS.with(|count| count.get()), 0);
        let mut changed = certificate.clone();
        changed.certified_finite_ground_parity = "odd".into();
        assert!(sanity_retained_sector_gap_certificate(&changed).is_err());
        changed = certificate.clone();
        changed.certifies_finite_matrix_positive_definite =
            !changed.certifies_finite_matrix_positive_definite;
        assert!(sanity_retained_sector_gap_certificate(&changed).is_err());
        changed = certificate.clone();
        changed.precision_bits = 1_000_001;
        assert!(sanity_retained_sector_gap_certificate(&changed).is_err());
        changed = certificate.clone();
        changed.cutoff_free_tau_content_digest = digest("other cutoff-free Tau records");
        assert!(sanity_retained_sector_gap_certificate(&changed).is_err());
    }

    fn digest(label: &str) -> ContentDigest {
        ContentDigest::sha256(label.as_bytes())
    }

    fn synthetic_certificate() -> PortableCcmSectorGapCertificate {
        let precision_bits = 128;
        let diagonal = [5, 2, 1, 2, 5];
        let mut tau = vec![RationalInterval::point(Rational::from(0)); 25];
        for (index, value) in diagonal.into_iter().enumerate() {
            tau[index * 5 + index] = RationalInterval::point(Rational::from(value));
        }
        let component_digest = digest("components");
        let full_matrix_inertia_certificate =
            xc_certify::exact::build_portable_interval_inertia_certificate_mpfr_stable(
                &tau,
                5,
                precision_bits,
                "synthetic-exact",
                component_digest.clone(),
                std::collections::BTreeMap::from([
                    (
                        "assembly_semantics".to_owned(),
                        ASSEMBLY_SEMANTICS.to_owned(),
                    ),
                    ("inertia_semantics".to_owned(), INERTIA_SEMANTICS.to_owned()),
                    ("integer_cutoff_c".to_owned(), "5".to_owned()),
                    ("modes".to_owned(), "2".to_owned()),
                    ("geometric_terms".to_owned(), "32".to_owned()),
                ]),
                vec!["synthetic exact fixture".to_owned()],
            )
            .unwrap();
        build_certificate_from_tau(
            "5".to_owned(),
            5,
            2,
            precision_bits,
            32,
            "synthetic-exact".to_owned(),
            component_digest,
            full_matrix_inertia_certificate,
            &Float::with_val(precision_bits, 1),
            &Float::with_val(precision_bits, 2),
            &Float::with_val(precision_bits, 2),
            digest("even"),
            digest("odd"),
            digest("gap"),
            CcmSectorGapCertificationOptions::default(),
        )
        .unwrap()
    }

    #[test]
    fn invalid_selected_matrix_is_terminal_for_assembly() {
        let matrix = [1, 2, 0, 3].map(|v| RationalInterval::point(Rational::from(v)));
        let error = guided_selected_certificate(
            &matrix,
            2,
            0,
            &Float::with_val(128, 1),
            "asymmetric test matrix",
            CcmSectorGapCertificationOptions::default(),
        )
        .unwrap_err();
        assert!(!error.is::<AssemblyResolutionLimit>());
        assert!(error.to_string().contains("asymmetric"), "{error}");
    }

    #[test]
    fn directed_selected_sector_certificate_dense_exact_oracle() {
        // Rational Householder similarity Q D Q^T, Q=I-2vv^T/(v^Tv).
        // Its exact eigenvalues are 1,...,7 despite dense entries.
        let n = 7;
        let v: Vec<Rational> = (1..=n).map(Rational::from).collect();
        let norm: Rational = v.iter().map(|x| x.clone() * x).sum();
        let q: Vec<Rational> = (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                Rational::from(i32::from(i == j)) - Rational::from(2) * &v[i] * &v[j] / &norm
            })
            .collect();
        let matrix: Vec<RationalInterval> = (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                RationalInterval::point(
                    (0..n)
                        .map(|r| q[i * n + r].clone() * &q[j * n + r] * Rational::from(r + 1))
                        .sum(),
                )
            })
            .collect();
        for index in [0, 1, 5] {
            let certificate = guided_selected_certificate(
                &matrix,
                n,
                index,
                &Float::with_val(128, index + 1),
                "dense exact oracle",
                CcmSectorGapCertificationOptions::default(),
            )
            .unwrap();
            assert_eq!(certificate.inertia_precision_bits, Some(192));
            assert!(parse(&certificate.lower).unwrap() < index + 1);
            assert!(parse(&certificate.upper).unwrap() > index + 1);
            assert!(
                verify_selected_interval_eigenvalue_enclosure(&certificate, &matrix)
                    .mathematical_claim_verified
            );
        }
    }

    #[test]
    fn exhaustive_resumed_sector_gap_rejects_unbounded_radius_precision() {
        assert!(CcmSectorGapCertificationOptions {
            relative_enclosure_bits: u32::MAX,
            maximum_bracket_expansions: 1,
        }
        .validate()
        .is_err());
        assert!(CcmSectorGapCertificationOptions {
            relative_enclosure_bits: 1_000_000,
            maximum_bracket_expansions: 1,
        }
        .validate()
        .is_ok());
        let mut certificate = synthetic_certificate();
        certificate.precision_bits = 1_000_001;
        assert!(!verify_portable_ccm_sector_gap_certificate(&certificate).valid);
    }

    #[test]
    fn sector_recorded_proof_discloses_assembly_premise() {
        let mut certificate = synthetic_certificate();
        let report = verify_portable_ccm_sector_gap_certificate(&certificate);
        assert!(report.valid, "{:?}", report.errors);
        assert!(report
            .warnings
            .iter()
            .any(|x| x.contains("assembly binding is not replayed")));
        certificate
            .full_matrix_inertia_certificate
            .configuration
            .insert("assembly_semantics".into(), "foreign".into());
        assert!(!verify_portable_ccm_sector_gap_certificate(&certificate).valid);
        let mut certificate = synthetic_certificate();
        certificate
            .full_matrix_inertia_certificate
            .configuration
            .insert("inertia_semantics".into(), "foreign".into());
        assert!(!verify_portable_ccm_sector_gap_certificate(&certificate).valid);
    }

    #[cfg(feature = "arb")]
    #[test]
    fn sector_reassembly_rejects_foreign_matrix() {
        assert_eq!(
            ASSEMBLY_SEMANTICS,
            super::super::cutoff_free::ASSEMBLY_SEMANTICS
        );
        assert_eq!(
            INERTIA_SEMANTICS,
            super::super::cutoff_free::INERTIA_SEMANTICS
        );
        assert_eq!(
            LEGACY_INERTIA_SEMANTICS,
            super::super::cutoff_free::LEGACY_INERTIA_SEMANTICS
        );
        let certificate = synthetic_certificate();
        assert!(verify_portable_ccm_sector_gap_certificate(&certificate).valid);
        let report = verify_portable_ccm_sector_gap_certificate_with_reassembly(&certificate);
        assert!(!report.valid);
        assert!(report
            .errors
            .iter()
            .any(|x| x.contains("reconstructed CCM assembly")));
    }

    #[test]
    #[cfg(feature = "arb")]
    fn a_lent_run_certificate_computes_as_one_embedded_in_the_input() {
        use crate::ccm::extended_research::{
            extended_compute, ExtensionOptions, ExternalResearchInputs,
        };
        use crate::ccm::state_geometry::RetainedState;
        let certificate = synthetic_certificate();
        let mut other = synthetic_certificate();
        other.n_modes = 3;
        let ver = serde_json::json!({"major":0,"minor":16,"patch":0,"prerelease":null});
        let manifest = serde_json::from_value(serde_json::json!({
            "schema_version":1,"key":{"kind":"ccm_weil_eigenpair","logical_key":"lent certificate","parameters_digest":digest("key")},
            "content_digest":digest("state"),"size_bytes":0,"objects":[],"created_unix_seconds":1,
            "producer_toolkit_version":ver,"minimum_reader_version":ver,"maximum_reader_version":null,"quality":"validated","visibility":"local","immutable":true,"dependencies":[],"tags":{},"provenance_digest":null
        }))
        .unwrap();
        let state = RetainedState {
            manifest,
            cutoff: "5".into(),
            modes: 2,
            precision: 128,
            coefficients: [0, 0, 1, 0, 0]
                .iter()
                .map(|v| Float::with_val(128, *v))
                .collect(),
            eigenvalue: "0.5".into(),
            selection_policy: Some("synthetic even ground".into()),
        };
        let bare: ExternalResearchInputs = serde_json::from_value(serde_json::json!({
            "schema_version":1,"source_eigenpair":digest("state"),"lambda_squared":"5","n_modes":2,
            "precision_bits":128,"convention_id":"fixture","definition_digest":digest("definition"),
            "approximation_scope":"fixture"
        }))
        .unwrap();
        let mut contour = bare.clone();
        contour
            .run_once
            .get_or_insert_with(Default::default)
            .completion
            .get_or_insert_with(Default::default)
            .contour = Some(
            serde_json::from_value(serde_json::json!({"left":"-1","right":"3","bottom":"-1","top":"1","maximum_depth":6,"maximum_segments":64}))
                .unwrap(),
        );
        // The route this replaces: a copy of the input with the certificate embedded.
        let embedded = |input: &ExternalResearchInputs, c: &PortableCcmSectorGapCertificate| {
            let mut augmented = input.clone();
            augmented
                .run_once
                .get_or_insert_with(Default::default)
                .completion
                .get_or_insert_with(Default::default)
                .sector_certificate = Some(c.clone());
            augmented
        };
        let options = ExtensionOptions::for_source(&state);
        let compute = |id: &str,
                       input: &ExternalResearchInputs,
                       run: Option<&PortableCcmSectorGapCertificate>| {
            extended_compute(
                id,
                &state,
                None,
                None,
                &options,
                Some(input),
                run,
                None,
                false,
            )
            .map(|report| serde_json::to_value(report).unwrap())
            .map_err(|error| error.to_string())
        };
        for id in ["capture_preflight", "transform_enclosure"] {
            for input in [&bare, &contour] {
                let lent = compute(id, input, Some(&certificate));
                assert_eq!(
                    lent,
                    compute(id, &embedded(input, &certificate), None),
                    "{id}"
                );
                if id == "transform_enclosure" {
                    assert!(lent
                        .as_ref()
                        .unwrap_err()
                        .contains("source certificate verification failed"));
                    assert!(compute(id, input, None).is_ok());
                }
                assert_ne!(lent, compute(id, input, None), "{id} uses the certificate");
                // A certificate embedded in the input takes precedence.
                let own = embedded(input, &other);
                assert_eq!(
                    compute(id, &own, Some(&certificate)),
                    compute(id, &own, None)
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "arb")]
    fn exhaustive_resumed_source_error_interval_contains_exact_zero_error() {
        use crate::ccm::{state_geometry::RetainedState, transform_enclosure::test_source_error};
        let certificate = synthetic_certificate();
        let ver = serde_json::json!({"major":0,"minor":15,"patch":1,"prerelease":null});
        let manifest=serde_json::from_value(serde_json::json!({
            "schema_version":1,"key":{"kind":"ccm_weil_eigenpair","logical_key":"synthetic finite angle","parameters_digest":digest("key")},
            "content_digest":digest("state"),"size_bytes":0,"objects":[],"created_unix_seconds":1,
            "producer_toolkit_version":ver,"minimum_reader_version":ver,"maximum_reader_version":null,"quality":"validated","visibility":"local","immutable":true,"dependencies":[],"tags":{},"provenance_digest":null
        })).unwrap();
        let state = RetainedState {
            manifest,
            cutoff: "5".into(),
            modes: 2,
            precision: 128,
            coefficients: [0, 0, 1, 0, 0]
                .iter()
                .map(|v| Float::with_val(128, *v))
                .collect(),
            eigenvalue: "0.5".into(),
            selection_policy: Some("synthetic even ground".into()),
        };
        assert!(
            crate::ccm::transform_enclosure::test_source_error_with_reassembly(
                &state,
                &certificate
            )
            .is_err(),
            "external manufactured matrix must not be admitted as a CCM source allowance"
        );
        // The vector is the exact ground eigenvector of the diagonal fixture.
        // An inexact trial eigenvalue creates a positive residual bound, but
        // cannot establish a positive lower bound for the actual state error.
        let bound = test_source_error(&state, &certificate).unwrap();
        assert!(
            bound.contains_zero(),
            "upper-bound estimate was mislabeled as an actual error enclosure: {bound:?}"
        );
        assert!(bound.upper() > &0);
        let request = root_budget::Request {
            precision_bits: 128,
            windows: vec![root_budget::Window {
                requested_index: 1,
                bracket: xc_solver::convergence::ExactBounds {
                    lower: "1".into(),
                    upper: "2".into(),
                },
                center: "1.5".into(),
            }],
        };
        let token = xc_core::CancellationToken::new();
        assert!(
            root_budget::analyze(&state, &certificate, &request, &token).is_err(),
            "new root budget must independently reject a manufactured foreign matrix"
        );
        let mut wrong = request.clone();
        wrong.windows[0].requested_index = 0;
        assert!(root_budget::analyze(&state, &certificate, &wrong, &token).is_err());
        wrong = request;
        wrong.windows[0].center = "1e-2000000000".into();
        assert!(root_budget::analyze(&state, &certificate, &wrong, &token).is_err());
    }

    #[test]
    #[cfg(feature = "arb")]
    fn replayed_finite_certificate_bounds_source_angle_and_rejects_wrong_binding() {
        use crate::ccm::{state_geometry::RetainedState, transform_enclosure::test_source_error};
        let mut certificate = synthetic_certificate();
        let ver = serde_json::json!({"major":0,"minor":15,"patch":1,"prerelease":null});
        let manifest=serde_json::from_value(serde_json::json!({
            "schema_version":1,"key":{"kind":"ccm_weil_eigenpair","logical_key":"synthetic finite angle","parameters_digest":digest("key")},
            "content_digest":digest("state"),"size_bytes":0,"objects":[],"created_unix_seconds":1,
            "producer_toolkit_version":ver,"minimum_reader_version":ver,"maximum_reader_version":null,"quality":"validated","visibility":"local","immutable":true,"dependencies":[],"tags":{},"provenance_digest":null
        })).unwrap();
        let mut state = RetainedState {
            manifest,
            cutoff: "5".into(),
            modes: 2,
            precision: 128,
            coefficients: [0, 0, 1, 0, 0]
                .iter()
                .map(|v| Float::with_val(128, *v))
                .collect(),
            eigenvalue: "1".into(),
            selection_policy: Some("synthetic even ground".into()),
        };
        let exact = test_source_error(&state, &certificate).unwrap();
        assert!(exact.contains_zero());
        state.coefficients[1] = Float::with_val(128, 1) / 100;
        state.coefficients[3] = state.coefficients[1].clone();
        let allowance = test_source_error(&state, &certificate).unwrap();
        let norm = Float::with_val(128, 1) + Float::with_val(128, 2) / 10000u32;
        let actual = (Float::with_val(128, 2) - Float::with_val(128, 2) / norm.sqrt()).sqrt();
        assert!(allowance.upper() >= &actual);
        assert!(allowance.upper() < &Float::with_val(128, 0.021));
        let mut malformed = certificate.clone();
        malformed.n_modes = usize::MAX;
        let completion = crate::ccm::research_completion::CompletionInputs {
            sector_certificate: Some(malformed),
            ..Default::default()
        };
        assert!(completion.validate(5, 128).is_err());
        certificate.lambda_squared = "6".into();
        assert!(test_source_error(&state, &certificate).is_err());
    }

    #[test]
    fn exact_sector_certificate_replays_and_proves_the_finite_claims() {
        let certificate = synthetic_certificate();
        let report = verify_portable_ccm_sector_gap_certificate(&certificate);
        assert!(report.valid, "{:?}", report.errors);
        assert_eq!(certificate.certified_finite_ground_parity, "even");
        assert!(certificate.certifies_finite_ground_state_simple);
        assert!(certificate.certifies_finite_matrix_positive_definite);
        assert!(parse(&certificate.even_odd_ordering_gap_lower).unwrap() > 0);
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.contains("conditional") && warning.contains("centrosymmetric")));
    }

    #[test]
    fn exact_sector_certificate_rejects_tau_or_claim_tampering() {
        let mut tau_tampered = synthetic_certificate();
        tau_tampered.cutoff_free_tau[0].lower.numerator = "6".to_owned();
        assert!(!verify_portable_ccm_sector_gap_certificate(&tau_tampered).valid);

        let mut claim_tampered = synthetic_certificate();
        claim_tampered.certifies_finite_matrix_positive_definite = false;
        assert!(!verify_portable_ccm_sector_gap_certificate(&claim_tampered).valid);

        let mut parity_tampered = synthetic_certificate();
        parity_tampered.certified_finite_ground_parity = "odd".to_owned();
        assert!(!verify_portable_ccm_sector_gap_certificate(&parity_tampered).valid);

        let mut premise_tampered = synthetic_certificate();
        premise_tampered.parity_invariance_premise = "none".to_owned();
        assert!(!verify_portable_ccm_sector_gap_certificate(&premise_tampered).valid);
    }

    #[cfg(feature = "arb")]
    #[test]
    fn cutoff_free_small_matrix_produces_a_replayable_sector_certificate() {
        let precision_bits = 256;
        let matrix = super::super::cutoff_free::assemble(
            &super::super::cutoff_free::CutoffFreeConfig::new(5, 2, precision_bits),
        )
        .unwrap();
        let certificate = build_certificate_from_tau(
            matrix.config.integer_cutoff_c.to_string(),
            matrix.config.integer_cutoff_c,
            matrix.config.modes,
            precision_bits,
            matrix.config.geometric_terms,
            matrix.scalar_backend.clone(),
            matrix.component_evidence_digest().unwrap(),
            matrix.portable_inertia_certificate().unwrap(),
            &Float::with_val(precision_bits, 1),
            &Float::with_val(precision_bits, 2),
            &Float::with_val(precision_bits, 3),
            digest("real-even"),
            digest("real-odd"),
            digest("real-gap"),
            CcmSectorGapCertificationOptions::default(),
        )
        .unwrap();
        let report = verify_portable_ccm_sector_gap_certificate(&certificate);
        assert!(report.valid, "{:?}", report.errors);
        assert_eq!(certificate.certified_finite_ground_parity, "even");
        let strict = verify_portable_ccm_sector_gap_certificate_with_reassembly(&certificate);
        assert!(strict.valid, "{:?}", strict.errors);
        // The binding retained for this configuration still rejects any
        // recorded matrix, component digest or backend that differs.
        let proof = verify_portable_ccm_sector_gap_certificate(&certificate);
        assert!(bind_sector_gap_reassembly(&certificate, proof.clone()).valid);
        let mut matrix = certificate.clone();
        matrix.full_matrix_inertia_certificate.matrix_row_major[1] =
            matrix.full_matrix_inertia_certificate.matrix_row_major[0].clone();
        let mut component = certificate.clone();
        component.component_evidence_digest = digest("other component evidence");
        let mut backend = certificate.clone();
        backend.scalar_backend = "other backend".into();
        for tampered in [matrix, component, backend] {
            let report = bind_sector_gap_reassembly(&tampered, proof.clone());
            assert!(!report.valid);
            assert!(report
                .errors
                .iter()
                .any(|x| x.contains("reconstructed CCM assembly")));
        }
        assert!(!strict
            .warnings
            .iter()
            .any(|x| x.contains("assembly binding is not replayed")));
        // Independent defining-integral point references, not claimed as
        // certificates. The exact inertia brackets must contain these guides.
        for (enclosure, reference) in [
            (
                &certificate.even_ground,
                "0.0000002813455493029913661539146578227022091079",
            ),
            (
                &certificate.odd_ground,
                "0.0000368183629881845746854474379778896395739896",
            ),
        ] {
            let point = Float::with_val(precision_bits, Float::parse(reference).unwrap())
                .to_rational()
                .unwrap();
            assert!(parse(&enclosure.lower).unwrap() < point);
            assert!(point < parse(&enclosure.upper).unwrap());
        }
    }

    #[test]
    fn offline_replay_does_not_require_reproducing_numerical_discovery_guides() {
        let mut certificate = synthetic_certificate();
        certificate.certification_even_ground_guide = "0.75".to_owned();
        let report = verify_portable_ccm_sector_gap_certificate(&certificate);
        assert!(report.valid, "{:?}", report.errors);
    }

    #[test]
    fn malformed_dimensions_and_old_schema_fail_closed() {
        let mut certificate = synthetic_certificate();
        certificate.n_modes = usize::MAX;
        assert!(!verify_portable_ccm_sector_gap_certificate(&certificate).valid);
        let mut certificate = synthetic_certificate();
        certificate.schema_version = 2;
        assert!(!verify_portable_ccm_sector_gap_certificate(&certificate).valid);
    }

    #[test]
    fn certification_options_reject_brackets_that_can_cross_zero_by_policy() {
        assert!(CcmSectorGapCertificationOptions {
            relative_enclosure_bits: 8,
            maximum_bracket_expansions: 8,
        }
        .validate()
        .is_err());
        assert!(CcmSectorGapCertificationOptions::default()
            .validate()
            .is_ok());
    }
}
