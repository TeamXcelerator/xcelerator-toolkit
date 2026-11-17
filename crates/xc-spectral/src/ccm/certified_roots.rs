//! Certified roots and independent counts for finite CCM secular functions.
//!
//! A stored finite state defines
//! `R(z) = sum_j weight_j / (z - pole_j)`.  Interval Newton supplies root
//! enclosures and uniqueness.  When every nonzero residue has one strict
//! sign, monotonicity and the one-sided pole limits give an independent count
//! of exactly one root in every open interval between adjacent poles.

pub(in crate::ccm) mod boundary;
#[cfg(feature = "arb")]
mod complete_positive;
#[cfg(feature = "arb")]
pub use complete_positive::certify_production_complete_positive_ccm_roots_at_cutoff;

use anyhow::{bail, Context, Result};
#[cfg(feature = "arb")]
use rug::ops::Pow;
use rug::{float::Round, ops::MulAssignRound, Float, Integer, Rational};
use serde::{Deserialize, Serialize};
use xc_cache::ContentDigest;
use xc_core::ConvergenceTableRow;
use xc_numerics::interval::{
    certify_polynomial_zero_count_on_rectangle, differentiate_complex_polynomial,
    evaluate_complex_polynomial_ball, evaluate_complex_polynomial_exact,
    evaluate_real_polynomial_exact, exact_sturm_isolate_roots, exact_sturm_root_count,
    ComplexRational, ComplexRationalBall, PolynomialContourCount, RationalContourRectangle,
};
use xc_numerics::mpfr_interval::MpfrInterval;
use xc_root::{
    interval_newton_hp, verify_interval_root_certificate_hp, IntervalNewtonOptions,
    IntervalRootCertificate, IntervalRootEndpointEncoding, IntervalRootStatus,
    RealIntervalFunctionHp, RootError,
};

fn root_stage_metadata(
    operation: &str,
    source: &CertifiedSecularFunction,
) -> xc_core::PerformanceStageMetadata {
    let mut metadata = xc_core::PerformanceStageMetadata::matrix(
        source.poles.len(),
        source.precision_bits(),
        rayon::current_num_threads(),
    );
    metadata.operation = Some(operation.to_owned());
    metadata
}

type ExactNumerator = (Vec<Rational>, Vec<Rational>);

#[derive(Clone, Debug)]
pub struct CertifiedSecularFunction {
    poles: Vec<MpfrInterval>,
    weights: Vec<MpfrInterval>,
    /// Exact poles and numerator coefficients, derived once from the
    /// immutable stored poles and residues and shared by every count.
    exact_numerator: std::sync::OnceLock<ExactNumerator>,
    /// Exact endpoints of every real-root ball strictly inside the stored
    /// pole span, from one FLINT/Arb isolation. `None` records an isolation
    /// that could not classify the span; window counts then use FLINT directly.
    #[cfg(feature = "arb")]
    span_real_roots: std::sync::OnceLock<Option<Vec<(Rational, Rational)>>>,
    /// Memoized pole-gap census results, one per adjacent pole pair.
    #[cfg(feature = "arb")]
    gap_census: Vec<std::sync::OnceLock<std::result::Result<GapCensus, String>>>,
}

impl CertifiedSecularFunction {
    /// Build a finite rational function with shared point stages: L=RN(p)(ln(c)),
    /// spacing=RN(p)(2*pi/L), and poles=RN(p)(index*spacing). Certificates refer to those
    /// stored MPFR poles and supplied residues, not exact transcendental poles
    /// or the continuum spectral problem. For analytic pole enclosures, supply
    /// directed intervals through `from_intervals` instead.
    pub fn from_integer_ccm_state(
        integer_cutoff_c: u64,
        modes: usize,
        weights: &[Float],
        precision_bits: u32,
    ) -> Result<Self> {
        boundary::shape(modes, weights.len(), precision_bits)?;
        if integer_cutoff_c <= 1 {
            bail!("CCM secular source requires c > 1 and exactly 2N+1 weights");
        }
        Self::from_ccm_cutoff_state(
            &integer_cutoff_c.to_string(),
            modes,
            weights,
            precision_bits,
        )
    }

    /// Same shared point stages for an exact decimal cutoff, which may be
    /// fractional: L=RN(p)(ln(cutoff)) is the logarithm used by CCM assembly
    /// and refinement for that declared decimal.
    pub fn from_ccm_cutoff_state(
        cutoff: &str,
        modes: usize,
        weights: &[Float],
        precision_bits: u32,
    ) -> Result<Self> {
        boundary::shape(modes, weights.len(), precision_bits)?;
        cutoff_floor(cutoff)?;
        if modes.checked_mul(2).and_then(|n| n.checked_add(1)) != Some(weights.len())
            || i64::try_from(modes).is_err()
            || !(32..=1_000_000).contains(&precision_bits)
        {
            bail!("CCM secular source requires c > 1 and exactly 2N+1 weights");
        }
        let log_c =
            super::retained_evidence::finite_math::rounded_log_cutoff(cutoff, precision_bits)?;
        let spacing = boundary::rounded_spacing(&log_c, precision_bits)?;
        let poles = (-(modes as i64)..=(modes as i64))
            .map(|index| {
                let mut pole = spacing.clone();
                pole *= index;
                pole
            })
            .collect::<Vec<_>>();
        Self::from_point_data(&poles, weights, precision_bits)
    }

    pub fn from_point_data(
        poles: &[Float],
        weights: &[Float],
        precision_bits: u32,
    ) -> Result<Self> {
        if poles.is_empty() || poles.len() != weights.len() {
            bail!("finite secular source needs equal nonempty pole and weight arrays");
        }
        boundary::source_budget(poles.len(), precision_bits)?;
        let poles = poles
            .iter()
            .map(|value| MpfrInterval::from_float(value, precision_bits))
            .collect::<Result<Vec<_>, _>>()?;
        let weights = weights
            .iter()
            .map(|value| MpfrInterval::from_float(value, precision_bits))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_intervals(poles, weights)
    }

    /// Interval data for perturbation enclosures: residue intervals may
    /// contain zero. Such a source supports evaluation and interval Newton but
    /// must not be used for residue-sign root counting.
    #[cfg(feature = "arb")]
    pub(crate) fn from_interval_data(
        poles: Vec<MpfrInterval>,
        weights: Vec<MpfrInterval>,
    ) -> Result<Self> {
        if poles.is_empty() || poles.len() != weights.len() {
            bail!("finite secular source needs equal nonempty pole and weight arrays");
        }
        for value in poles.iter().chain(&weights) {
            value.validate()?;
        }
        let precision = poles[0].precision();
        boundary::source_budget(poles.len(), precision)?;
        if poles
            .iter()
            .chain(&weights)
            .any(|value| value.precision() != precision)
            || poles
                .windows(2)
                .any(|pair| pair[0].upper() >= pair[1].lower())
        {
            bail!(
                "finite secular interval data must share precision and have ordered disjoint poles"
            );
        }
        Ok(Self {
            weights,
            exact_numerator: std::sync::OnceLock::new(),
            #[cfg(feature = "arb")]
            span_real_roots: std::sync::OnceLock::new(),
            #[cfg(feature = "arb")]
            gap_census: (1..poles.len())
                .map(|_| std::sync::OnceLock::new())
                .collect(),
            poles,
        })
    }

    pub fn from_intervals(poles: Vec<MpfrInterval>, weights: Vec<MpfrInterval>) -> Result<Self> {
        if poles.is_empty() || poles.len() != weights.len() {
            bail!("finite secular source needs equal nonempty pole and weight arrays");
        }
        for value in poles.iter().chain(&weights) {
            value.validate()?;
        }
        let precision = poles[0].precision();
        boundary::source_budget(poles.len(), precision)?;
        if poles
            .iter()
            .chain(&weights)
            .any(|value| value.precision() != precision)
        {
            bail!("finite secular pole and weight intervals must share one precision");
        }
        for pair in poles.windows(2) {
            if pair[0].upper() >= pair[1].lower() {
                bail!("finite secular pole intervals must be strictly ordered and disjoint");
            }
        }
        if weights.iter().any(MpfrInterval::contains_zero) {
            bail!("finite secular residue intervals must exclude zero");
        }
        Ok(Self {
            weights,
            exact_numerator: std::sync::OnceLock::new(),
            #[cfg(feature = "arb")]
            span_real_roots: std::sync::OnceLock::new(),
            #[cfg(feature = "arb")]
            gap_census: (1..poles.len())
                .map(|_| std::sync::OnceLock::new())
                .collect(),
            poles,
        })
    }

    pub fn poles(&self) -> &[MpfrInterval] {
        &self.poles
    }

    pub fn precision_bits(&self) -> u32 {
        self.poles[0].precision()
    }

    fn with_precision(&self, precision: u32) -> Result<Self> {
        if precision < self.precision_bits() || precision > 1_000_000 {
            bail!("finite secular proof precision must retain the source precision");
        }
        Self::from_intervals(
            self.poles
                .iter()
                .map(|x| x.with_precision(precision))
                .collect::<Result<Vec<_>, _>>()?,
            self.weights
                .iter()
                .map(|x| x.with_precision(precision))
                .collect::<Result<Vec<_>, _>>()?,
        )
    }

    pub fn isolate(
        &self,
        candidate: &MpfrInterval,
        options: &IntervalNewtonOptions,
    ) -> Result<IntervalRootCertificate> {
        if self.overlaps_pole(candidate) {
            bail!("candidate root interval overlaps a finite secular pole");
        }
        interval_newton_hp(self, candidate, options).map_err(anyhow::Error::from)
    }

    /// Discover and certify the unique root in one adjacent-pole interval.
    ///
    /// The bracket is obtained only from pole geometry and interval signs;
    /// no reference ordinate or point-solver seed participates. All residue
    /// intervals must have one strict sign, which proves uniqueness throughout
    /// the open pole gap. Use an exact-count window route for mixed-sign sources.
    pub fn certify_pole_interval(
        &self,
        left_pole: usize,
        bisection_steps: usize,
        options: &IntervalNewtonOptions,
    ) -> Result<IntervalRootCertificate> {
        if left_pole >= self.poles.len() - 1 || bisection_steps == 0 {
            bail!("pole-interval certification needs an adjacent pole pair and bisection steps");
        }
        self.monotone_count_between_poles(left_pole, left_pole + 1)?;
        let precision = self.precision_bits();
        let left_boundary = self.poles[left_pole].upper();
        let right_boundary = self.poles[left_pole + 1].lower();
        let mut margin = Float::with_val(precision, right_boundary - left_boundary);
        margin /= 1024;
        if !margin.is_finite() || margin <= 0 {
            bail!("pole separation margin is unrepresentable");
        }
        let mut lower = Float::with_val(precision, left_boundary + &margin);
        let mut upper = Float::with_val(precision, right_boundary - &margin);
        let mut lower_value = self
            .evaluate_interval(&MpfrInterval::point(lower.clone()))
            .map_err(anyhow::Error::from)?;
        let upper_value = self
            .evaluate_interval(&MpfrInterval::point(upper.clone()))
            .map_err(anyhow::Error::from)?;
        let opposite = (lower_value.is_strictly_positive() && upper_value.upper() < &0)
            || (lower_value.upper() < &0 && upper_value.is_strictly_positive());
        if !opposite {
            bail!("finite secular pole interval lacks strict opposite endpoint signs");
        }
        for _ in 0..bisection_steps {
            let midpoint = MpfrInterval::new(lower.clone(), upper.clone())?
                .midpoint_point()
                .lower()
                .clone();
            let midpoint_value = self
                .evaluate_interval(&MpfrInterval::point(midpoint.clone()))
                .map_err(anyhow::Error::from)?;
            if midpoint_value.contains_zero() {
                break;
            }
            let same_as_lower =
                midpoint_value.is_strictly_positive() == lower_value.is_strictly_positive();
            if same_as_lower {
                lower = midpoint;
                lower_value = midpoint_value;
            } else {
                upper = midpoint;
            }
        }
        let certificate = self.isolate(&MpfrInterval::new(lower, upper)?, options)?;
        self.retain_replayable_newton_box(certificate, options)
    }

    /// A uniqueness witness from an earlier Newton iterate need not remain a
    /// strict inclusion on the last, rounded contraction. Retain an independently
    /// replayable box without exceeding the requested width or crossing a pole.
    fn retain_replayable_newton_box(
        &self,
        mut certificate: IntervalRootCertificate,
        options: &IntervalNewtonOptions,
    ) -> Result<IntervalRootCertificate> {
        if certificate.status != IntervalRootStatus::CertifiedUnique {
            return Ok(certificate);
        }
        if certificate.schema_version == 2 {
            if !verify_interval_root_certificate_hp(self, &certificate)? {
                bail!("finite secular root witness does not replay");
            }
            return Ok(certificate);
        }
        let precision = certificate.precision_bits;
        let tolerance = options.validate(precision).map_err(anyhow::Error::from)?;
        let mut enclosure = MpfrInterval::new(
            parse_endpoint(&certificate.lower, precision)?,
            parse_endpoint(&certificate.upper, precision)?,
        )?;
        for attempt in 0..=8 {
            if self.overlaps_pole(&enclosure) || enclosure.width() > tolerance {
                break;
            }
            let derivative = self
                .derivative_interval(&enclosure)
                .map_err(anyhow::Error::from)?;
            if !derivative.contains_zero() {
                let midpoint = enclosure.midpoint_point();
                let value = self
                    .evaluate_interval(&midpoint)
                    .map_err(anyhow::Error::from)?;
                let image = midpoint.sub(&value.div(&derivative)?);
                if image.is_interior_subset_of(&enclosure) {
                    if attempt != 0 {
                        certificate.lower = serialize_float(enclosure.lower(), precision);
                        certificate.upper = serialize_float(enclosure.upper(), precision);
                    }
                    return Ok(certificate);
                }
            }
            let width = enclosure.width();
            let mut lower =
                Float::with_val_round(precision, enclosure.lower() - &width, Round::Down).0;
            let mut upper =
                Float::with_val_round(precision, enclosure.upper() + &width, Round::Up).0;
            // Includes point/underflowed-width cases and guarantees progress.
            lower.next_down();
            upper.next_up();
            if !lower.is_finite() || !upper.is_finite() {
                break;
            }
            enclosure = MpfrInterval::new(lower, upper)?;
        }
        bail!("finite secular root has no replayable strict Newton box within the requested width")
    }

    fn overlaps_pole(&self, argument: &MpfrInterval) -> bool {
        self.poles
            .iter()
            .any(|pole| argument.lower() <= pole.upper() && argument.upper() >= pole.lower())
    }

    pub fn monotone_count(&self) -> Result<SecularCountCertificate> {
        self.monotone_count_between_poles(0, self.poles.len() - 1)
    }

    pub fn monotone_count_between_poles(
        &self,
        first_pole: usize,
        last_pole: usize,
    ) -> Result<SecularCountCertificate> {
        if first_pole >= last_pole || last_pole >= self.poles.len() {
            bail!("monotone count needs an ordered in-range pole span");
        }
        let positive = self.weights.iter().all(MpfrInterval::is_strictly_positive);
        let negative = self.weights.iter().all(|weight| weight.upper() < &0);
        if !positive && !negative {
            bail!("independent monotone count requires all residue intervals to have one sign");
        }
        Ok(SecularCountCertificate {
            pole_count: last_pole - first_pole + 1,
            open_intervals_counted: last_pole - first_pole,
            certified_root_count: last_pole - first_pole,
            residue_sign: if positive { "positive" } else { "negative" }.to_owned(),
            method: "same-sign-residue monotonicity and one-sided pole limits".to_owned(),
            square_free: true,
        })
    }

    fn exact_numerator_data(&self) -> Result<&ExactNumerator> {
        if let Some(data) = self.exact_numerator.get() {
            return Ok(data);
        }
        let data = self.compute_exact_numerator_data()?;
        Ok(self.exact_numerator.get_or_init(|| data))
    }

    fn compute_exact_numerator_data(&self) -> Result<ExactNumerator> {
        let _stage = xc_core::performance_stage_with("ccm.roots.exact_numerator", || {
            root_stage_metadata("ccm.roots.exact_numerator", self)
        });
        boundary::rational_budget(
            self.poles
                .iter()
                .chain(&self.weights)
                .flat_map(|x| [x.lower(), x.upper()]),
            self.poles.len(),
        )?;
        let point = |interval: &MpfrInterval| -> Result<Rational> {
            if interval.lower() != interval.upper() {
                bail!("exact numerator count requires point poles and residues");
            }
            interval
                .lower()
                .to_rational()
                .context("convert finite MPFR point to an exact rational")
        };
        let poles = self.poles.iter().map(point).collect::<Result<Vec<_>>>()?;
        let weights = self.weights.iter().map(point).collect::<Result<Vec<_>>>()?;
        // Build P(x) = product_j (x - p_j) once, then obtain each excluded
        // product P(x)/(x-p_j) by exact synthetic division. The former
        // implementation rebuilt n-1 factors for every residue (O(n^3)
        // rational operations); this route is O(n^2) and produces the same
        // exact ascending coefficient vector.
        let mut pole_product = vec![Rational::from((1, 1))];
        for pole in &poles {
            let mut next = vec![Rational::from((0, 1)); pole_product.len() + 1];
            for (power, coefficient) in pole_product.iter().enumerate() {
                let mut constant = coefficient.clone();
                constant *= pole;
                next[power] -= constant;
                next[power + 1] += coefficient;
            }
            pole_product = next;
        }
        let mut numerator = vec![Rational::from((0, 1)); poles.len()];
        for (excluded, weight) in weights.iter().enumerate() {
            let pole = &poles[excluded];
            let mut term = vec![Rational::from((0, 1)); poles.len()];
            term[poles.len() - 1] = pole_product[poles.len()].clone();
            for power in (1..poles.len()).rev() {
                let mut carried = term[power].clone();
                carried *= pole;
                term[power - 1] = pole_product[power].clone();
                term[power - 1] += carried;
            }
            let mut remainder = term[0].clone();
            remainder *= pole;
            remainder += &pole_product[0];
            if remainder != 0 {
                bail!("exact secular pole-product synthetic division left a remainder");
            }
            for (power, coefficient) in term.iter().enumerate() {
                let mut contribution = coefficient.clone();
                contribution *= weight;
                numerator[power] += contribution;
            }
        }
        Ok((poles, numerator))
    }

    /// Construct the monic finite entire function obtained by cancelling the
    /// known secular poles. No reference roots or sampled contour values are
    /// used: every coefficient is derived exactly from the stored point poles
    /// and residues.
    pub fn normalized_finite_entire_function(&self) -> Result<FiniteEntireFunction> {
        let (_, numerator) = self.exact_numerator_data()?;
        FiniteEntireFunction::from_real_coefficients_monic(numerator.clone())
    }

    pub fn exact_numerator_count_between_poles(
        &self,
        first_pole: usize,
        last_pole: usize,
    ) -> Result<SecularCountCertificate> {
        if first_pole >= last_pole || last_pole >= self.poles.len() {
            bail!("exact numerator count needs an ordered in-range pole span");
        }
        let (poles, numerator) = self.exact_numerator_data()?;
        let count = exact_sturm_root_count(
            numerator,
            poles[first_pole].clone(),
            poles[last_pole].clone(),
        )?;
        Ok(SecularCountCertificate {
            pole_count: last_pole - first_pole + 1,
            open_intervals_counted: last_pole - first_pole,
            certified_root_count: count.distinct_real_roots,
            residue_sign: "not_required".to_owned(),
            method: "exact-rational secular numerator Sturm sequence".to_owned(),
            square_free: count.square_free,
        })
    }

    /// Reference-free discovery by exact Sturm subdivision followed by an
    /// independent interval-Newton existence/uniqueness proof for each root.
    pub fn certify_exact_numerator_window(
        &self,
        first_pole: usize,
        last_pole: usize,
        isolation_bits: u32,
        options: &IntervalNewtonOptions,
    ) -> Result<SecularWindowCertificate> {
        boundary::isolation(isolation_bits, self.precision_bits())?;
        options
            .validate(self.precision_bits())
            .map_err(anyhow::Error::from)?;
        let (poles, numerator) = self.exact_numerator_data()?;
        if first_pole >= last_pole || last_pole >= poles.len() {
            bail!("exact numerator window needs an ordered in-range pole span");
        }
        let denominator = Integer::from(1) << isolation_bits;
        let target_width = Rational::from((Integer::from(1), denominator));
        let candidates = exact_sturm_isolate_roots(
            numerator,
            poles[first_pole].clone(),
            poles[last_pole].clone(),
            target_width,
            (isolation_bits as usize).saturating_mul(4),
        )?;
        let roots = candidates
            .iter()
            .map(|candidate| {
                let lower = MpfrInterval::from_rational(candidate.lower(), self.precision_bits());
                let upper = MpfrInterval::from_rational(candidate.upper(), self.precision_bits());
                let interval = MpfrInterval::new(lower.lower().clone(), upper.upper().clone())?;
                self.isolate(&interval, options)
            })
            .collect::<Result<Vec<_>>>()?;
        let count = self.exact_numerator_count_between_poles(first_pole, last_pole)?;
        let reconciliation = reconcile_complete_window(&roots, &count)?;
        if !reconciliation.complete {
            bail!(
                "exact Sturm window failed interval-Newton reconciliation: {}",
                reconciliation.reason
            );
        }
        Ok(SecularWindowCertificate {
            roots,
            count,
            reconciliation,
        })
    }

    /// Production-scale exact numerator count using the system FLINT
    /// engine. Rational MPFR source points are transferred losslessly; FLINT
    /// clears denominators, isolates every root in a certified Arb complex
    /// ball, and classifies only balls strictly separated from the rational
    /// window boundaries.
    #[cfg(feature = "arb")]
    pub fn exact_flint_numerator_count_between_poles(
        &self,
        first_pole: usize,
        last_pole: usize,
    ) -> Result<SecularCountCertificate> {
        if first_pole >= last_pole || last_pole >= self.poles.len() {
            bail!("FLINT numerator count needs an ordered in-range pole span");
        }
        let (poles, _) = self.exact_numerator_data()?;
        let mut count =
            self.exact_flint_numerator_count_in_window(&poles[first_pole], &poles[last_pole])?;
        count.pole_count = last_pole - first_pole + 1;
        count.open_intervals_counted = last_pole - first_pole;
        Ok(count)
    }

    /// Count all distinct real roots in an arbitrary exact rational window.
    /// This is the primitive used for height-window discovery and ordinal
    /// assignment; neither endpoint may be derived from a reference zero in
    /// an independent run.
    #[cfg(feature = "arb")]
    pub fn exact_flint_numerator_count_in_window(
        &self,
        lower: &Rational,
        upper: &Rational,
    ) -> Result<SecularCountCertificate> {
        if lower >= upper {
            bail!("FLINT numerator count requires lower < upper");
        }
        let (_, numerator) = self.exact_numerator_data()?;
        let (count, square_free) = match self.span_window_count(lower, upper)? {
            Some(count) => (count, true),
            None => {
                let _stage = xc_core::performance_stage_with("ccm.roots.flint_count", || {
                    root_stage_metadata("ccm.roots.flint_count", self)
                });
                crate::ccm::arb_bridge::rational_polynomial_root_count(numerator, lower, upper)?
            }
        };
        Ok(SecularCountCertificate {
            pole_count: self
                .poles
                .iter()
                .filter(|pole| {
                    pole.lower()
                        .to_rational()
                        .is_some_and(|value| &value >= lower && &value <= upper)
                })
                .count(),
            open_intervals_counted: 0,
            certified_root_count: count,
            residue_sign: "not_required".to_owned(),
            method: "FLINT/Arb certified integer-polynomial complex-root isolation and real-window classification"
                .to_owned(),
            square_free,
        })
    }

    /// Count a window from the shared span isolation. Each retained ball holds
    /// exactly one real root of the square-free numerator, and the isolation
    /// already proved every other root nonreal or outside the span. A window
    /// inside the span therefore contains exactly the balls strictly inside
    /// it. A ball touching a window boundary, or a window outside the span,
    /// returns `None` so the caller runs the direct FLINT window count.
    #[cfg(feature = "arb")]
    fn span_window_count(&self, lower: &Rational, upper: &Rational) -> Result<Option<usize>> {
        let (poles, numerator) = self.exact_numerator_data()?;
        let (Some(first), Some(last)) = (poles.first(), poles.last()) else {
            return Ok(None);
        };
        if lower < first || upper > last || first >= last {
            return Ok(None);
        }
        let roots = self.span_real_roots.get_or_init(|| {
            let _stage = xc_core::performance_stage_with("ccm.roots.flint_span_isolation", || {
                root_stage_metadata("ccm.roots.flint_span_isolation", self)
            });
            let (balls, square_free) =
                crate::ccm::arb_bridge::rational_polynomial_real_roots(numerator, first, last, 128)
                    .ok()?;
            if !square_free {
                return None;
            }
            balls
                .iter()
                .map(|ball| Some((ball.lower().to_rational()?, ball.upper().to_rational()?)))
                .collect()
        });
        let Some(roots) = roots else {
            return Ok(None);
        };
        let mut count = 0;
        for (ball_lower, ball_upper) in roots {
            if ball_upper < lower || ball_lower > upper {
                continue;
            }
            if ball_lower > lower && ball_upper < upper {
                count += 1;
                continue;
            }
            return Ok(None);
        }
        Ok(Some(count))
    }

    /// Reference-free production isolation through exact FLINT/Arb root balls.
    /// The subsequent exact count repeats the same FLINT/Arb engine; it is
    /// not an independent-backend oracle. Interval-Newton uniqueness replay
    /// is a separate verification step. Reconciliation checks agreement of
    /// these retained results without claiming backend independence.
    /// Production isolation through exact FLINT/Arb root balls
    /// followed by the independent interval-Newton proof for the original
    /// rational secular function.
    #[cfg(feature = "arb")]
    pub fn certify_flint_numerator_window(
        &self,
        first_pole: usize,
        last_pole: usize,
        isolation_bits: u32,
        options: &IntervalNewtonOptions,
    ) -> Result<SecularWindowCertificate> {
        boundary::isolation(isolation_bits, self.precision_bits())?;
        options
            .validate(self.precision_bits())
            .map_err(anyhow::Error::from)?;
        let (poles, _) = self.exact_numerator_data()?;
        if first_pole >= last_pole || last_pole >= poles.len() {
            bail!("FLINT numerator window needs an ordered in-range pole span");
        }
        let mut window = self.certify_flint_numerator_rational_window(
            &poles[first_pole],
            &poles[last_pole],
            isolation_bits,
            options,
        )?;
        // The rational-window primitive has no pole-span designation. This
        // wrapper supplies the same exact span metadata as the count API.
        window.count.pole_count = last_pole - first_pole + 1;
        window.count.open_intervals_counted = last_pole - first_pole;
        Ok(window)
    }

    /// Interval-Newton existence and uniqueness for every window candidate,
    /// escalating proof precision until each enclosure lies strictly inside
    /// the open window.
    #[cfg(feature = "arb")]
    fn newton_window_roots(
        &self,
        candidates: Vec<MpfrInterval>,
        lower_bound: &Rational,
        upper_bound: &Rational,
        target_width: &Float,
        options: &IntervalNewtonOptions,
    ) -> Result<Vec<IntervalRootCertificate>> {
        let newton_stage = xc_core::performance_stage_with("ccm.roots.interval_newton", || {
            root_stage_metadata("ccm.roots.interval_newton", self)
        });
        let roots = candidates.into_iter().map(|candidate| {
            let mut failure = String::new();
            let mut previous_precision = 0;
            for guard in [0_u32, 64, 256, 1024, 4096] {
                let work = self.precision_bits().saturating_add(guard).min(1_000_000);
                if work == previous_precision { continue; }
                previous_precision = work;
                let promoted = self.with_precision(work)?;
                let lower = Float::with_val_round(work, candidate.lower() - target_width, Round::Down).0;
                let upper = Float::with_val_round(work, candidate.upper() + target_width, Round::Up).0;
                let mut refined_options = options.clone();
                if guard > 0 {
                    let fine_width = Float::with_val(work, 1) >> work.saturating_sub(16);
                    let requested = options.validate(work)?;
                    if fine_width < requested {
                        refined_options.width_tolerance = xc_core::DecimalLiteral::new(
                            xc_numerics::fmt::decimal_string_round(&fine_width, None, Round::Down))?;
                    }
                }
                let root = promoted.isolate(&MpfrInterval::new(lower, upper)?, &refined_options)?;
                let (lower, upper) = exact_root_bounds(&root)?;
                if root.status == IntervalRootStatus::CertifiedUnique
                    && lower > *lower_bound && upper < *upper_bound
                {
                    return Ok(root);
                }
                failure = format!("proof precision {work}: {:?}; enclosure does not establish open-window membership",root.status);
            }
            bail!("finite secular window boundary remains unresolved within the proof precision budget: {failure}")
        }).collect::<Result<Vec<_>>>()?;
        drop(newton_stage);
        Ok(roots)
    }

    /// Isolate and certify every real root in an arbitrary exact rational
    /// window. Completeness comes from the exact numerator count, while each
    /// retained root receives an interval-Newton existence/uniqueness proof.
    #[cfg(feature = "arb")]
    pub fn certify_flint_numerator_rational_window(
        &self,
        lower_bound: &Rational,
        upper_bound: &Rational,
        isolation_bits: u32,
        options: &IntervalNewtonOptions,
    ) -> Result<SecularWindowCertificate> {
        boundary::isolation(isolation_bits, self.precision_bits())?;
        options
            .validate(self.precision_bits())
            .map_err(anyhow::Error::from)?;
        let (_, numerator) = self.exact_numerator_data()?;
        if lower_bound >= upper_bound {
            bail!("FLINT numerator window requires lower < upper");
        }
        let (mut candidates, square_free) = {
            let _stage = xc_core::performance_stage_with("ccm.roots.flint_isolation", || {
                root_stage_metadata("ccm.roots.flint_isolation", self)
            });
            crate::ccm::arb_bridge::rational_polynomial_real_roots(
                numerator,
                lower_bound,
                upper_bound,
                self.precision_bits(),
            )?
        };
        if !square_free {
            bail!("FLINT numerator isolation requires a square-free polynomial");
        }
        let target_width = Float::with_val(self.precision_bits(), 2).pow(-(isolation_bits as i32));
        for candidate in &candidates {
            let width = candidate.width();
            if !width.is_finite() || width > target_width {
                bail!("Arb root enclosure did not meet the requested absolute width");
            }
        }
        candidates.sort_by(|left, right| {
            left.lower()
                .partial_cmp(right.lower())
                .expect("certified Arb root endpoints are finite")
        });
        let count = self.exact_flint_numerator_count_in_window(lower_bound, upper_bound)?;
        if count.certified_root_count != candidates.len() || count.square_free != square_free {
            bail!("FLINT root isolation disagrees with a repeated exact count from the same FLINT/Arb engine");
        }
        let roots =
            self.newton_window_roots(candidates, lower_bound, upper_bound, &target_width, options)?;
        let reconciliation = reconcile_complete_window(&roots, &count)?;
        if !reconciliation.complete {
            bail!(
                "FLINT/Arb production window failed interval-Newton reconciliation: {}",
                reconciliation.reason
            );
        }
        Ok(SecularWindowCertificate {
            roots,
            count,
            reconciliation,
        })
    }
}

/// Count method recorded by the pole-gap census route.
pub const POLE_GAP_COUNT_METHOD: &str =
    "directed pole-gap subdivision with Taylor-model exclusion and derivative monotonicity";
/// Discovery and count methods recorded by each independent certificate route.
const FLINT_DISCOVERY_METHOD: &str =
    "exact_cumulative_finite_source_counts_then_flint_arb_isolation_and_interval_newton";
const FLINT_COUNT_METHOD: &str =
    "flint_arb_complete_complex_root_isolation_with_real_window_classification";
const TIGHT_FLINT_DISCOVERY_METHOD: &str =
    "exact_cumulative_finite_source_counts_then_flint_arb_tight_boxes_and_interval_newton_v1";
const COMPLETE_POSITIVE_DISCOVERY_METHOD: &str =
    "exact_cauchy_bound_complete_positive_numerator_then_flint_arb_and_interval_newton";
const COMPLETE_POSITIVE_COUNT_METHOD: &str =
    "exact_cauchy_bound_and_flint_arb_all_positive_movable_root_count";

pub(super) fn is_complete_positive_route(discovery: &str, count: &str) -> bool {
    discovery == COMPLETE_POSITIVE_DISCOVERY_METHOD && count == COMPLETE_POSITIVE_COUNT_METHOD
}
pub(super) fn is_tight_root_route(discovery: &str, count: &str) -> bool {
    discovery == TIGHT_FLINT_DISCOVERY_METHOD && count == FLINT_COUNT_METHOD
}
const POLE_GAP_DISCOVERY_METHOD: &str =
    "exact_cumulative_pole_gap_census_counts_then_interval_newton";
const POLE_GAP_CERTIFICATE_COUNT_METHOD: &str =
    "directed_pole_gap_subdivision_with_taylor_model_exclusion_and_derivative_monotonicity";
/// Guard bits tried, in order, for a gap whose subdivision stalls.
#[cfg(feature = "arb")]
const POLE_GAP_GUARDS: [u32; 5] = [0, 64, 256, 1024, 4096];
/// Taylor-model order of the per-piece G and G' enclosures.
#[cfg(feature = "arb")]
const POLE_GAP_TAYLOR_ORDER: usize = 8;
/// Safety bound on interval evaluations per gap and precision.
#[cfg(feature = "arb")]
const POLE_GAP_EVALUATION_LIMIT: usize = 100_000;

/// Census of one gap: the precision at which it resolved and its brackets.
#[cfg(feature = "arb")]
type GapCensus = (u32, Vec<(Float, Float)>);
/// A census bracket inside a window: its gap, census precision and endpoints.
#[cfg(feature = "arb")]
type WindowBracket = (usize, u32, (Float, Float));

/// How an independent certificate counts roots. The exact FLINT route needs
/// the exact secular numerator; the pole-gap census never forms it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CountRoute {
    ExactFlint,
    ExactFlintTight,
    PoleGap,
}

impl CountRoute {
    /// The exact route whenever its rational workspace budget admits the source.
    #[cfg(feature = "arb")]
    fn for_source(source: &CertifiedSecularFunction) -> Self {
        if boundary::rational_budget(
            source
                .poles
                .iter()
                .chain(&source.weights)
                .flat_map(|x| [x.lower(), x.upper()]),
            source.poles.len(),
        )
        .is_ok()
        {
            Self::ExactFlint
        } else {
            Self::PoleGap
        }
    }
    fn methods(self) -> (&'static str, &'static str) {
        match self {
            Self::ExactFlint => (FLINT_DISCOVERY_METHOD, FLINT_COUNT_METHOD),
            Self::ExactFlintTight => (TIGHT_FLINT_DISCOVERY_METHOD, FLINT_COUNT_METHOD),
            Self::PoleGap => (POLE_GAP_DISCOVERY_METHOD, POLE_GAP_CERTIFICATE_COUNT_METHOD),
        }
    }
    fn from_methods(discovery: &str, count: &str) -> Result<Self> {
        [Self::ExactFlint, Self::ExactFlintTight, Self::PoleGap]
            .into_iter()
            .find(|route| route.methods() == (discovery, count))
            .ok_or_else(|| anyhow::anyhow!("unknown independent CCM certificate route"))
    }
}

/// Outcome of one gap's subdivision at one precision.
#[cfg(feature = "arb")]
enum GapSubdivision {
    Resolved(Vec<(Float, Float)>),
    /// No progress is possible at this precision; the reason names where.
    Stalled(String),
}

/// Pole-gap census. Between adjacent poles p_g < p_{g+1} with spacing h,
/// G(z) = (z - p_g)(p_{g+1} - z) R(z) is smooth on the closed gap, has the
/// same roots as R inside it, and equals w_g h and -w_{g+1} h at the poles.
/// A piece of the gap is resolved when an enclosure of G excludes zero (no
/// root) or one of G' excludes zero (G is monotone there and has exactly one
/// simple root when its endpoint signs differ, none otherwise); any other
/// piece is halved. Enclosures are order-8 Taylor models around each piece's
/// midpoint: point coefficients keep the cancellation among residue terms that
/// natural interval sums lose, and only the remainder, scaled by the radius to
/// the eighth power, uses natural bounds. A gap whose pieces can no longer be
/// halved at the working precision is retried with more guard bits; one that
/// still stalls is reported unresolved. No polynomial or reference value is used.
#[cfg(feature = "arb")]
impl CertifiedSecularFunction {
    fn point_poles(&self) -> Result<Vec<Rational>> {
        if self
            .poles
            .iter()
            .chain(&self.weights)
            .any(|value| value.lower() != value.upper())
        {
            bail!("pole-gap census requires point poles and residues");
        }
        self.poles
            .iter()
            .map(|pole| {
                pole.lower()
                    .to_rational()
                    .context("convert finite MPFR pole to an exact rational")
            })
            .collect()
    }

    /// Natural enclosures of G, G' and G'' over `x` inside the closed gap
    /// after pole `gap`. With A = x - p_g, B = p_{g+1} - x and
    /// S = sum_{k != g, g+1} w_k / (x - p_k):
    /// G = w_g B - w_{g+1} A + A B S,
    /// G' = -w_g - w_{g+1} + (B - A) S + A B S',
    /// G'' = -2 S + 2 (B - A) S' + A B S''.
    fn gap_function(&self, gap: usize, x: &MpfrInterval) -> Result<[MpfrInterval; 3]> {
        let p = x.precision();
        let left = x.sub(&self.poles[gap]);
        let right = self.poles[gap + 1].sub(x);
        let mut s0 = MpfrInterval::from_i64(0, p);
        let mut s1 = MpfrInterval::from_i64(0, p);
        let mut s2 = MpfrInterval::from_i64(0, p);
        for (index, (pole, weight)) in self.poles.iter().zip(&self.weights).enumerate() {
            if index == gap || index == gap + 1 {
                continue;
            }
            let reciprocal = MpfrInterval::from_i64(1, p).div(&x.sub(pole))?;
            let term = weight.mul(&reciprocal);
            s0 = s0.add(&term);
            let term = term.mul(&reciprocal);
            s1 = s1.sub(&term);
            s2 = s2.add(&term.mul(&reciprocal));
        }
        let s2 = s2.add(&s2);
        let product = left.mul(&right);
        let spread = right.sub(&left);
        let value = self.weights[gap]
            .mul(&right)
            .sub(&self.weights[gap + 1].mul(&left))
            .add(&product.mul(&s0));
        let first = MpfrInterval::from_i64(0, p)
            .sub(&self.weights[gap])
            .sub(&self.weights[gap + 1])
            .add(&spread.mul(&s0))
            .add(&product.mul(&s1));
        let second = MpfrInterval::from_i64(0, p)
            .sub(&s0.add(&s0))
            .add(&spread.mul(&s1).add(&spread.mul(&s1)))
            .add(&product.mul(&s2));
        for value in [&value, &first, &second] {
            value.validate()?;
        }
        Ok([value, first, second])
    }

    /// Taylor-model enclosures of G and G' over the piece [lower, upper].
    /// Around the midpoint m, with t = x - m and |t| <= r,
    /// G(m + t) = sum_{j<K} c_j t^j + G^(K)(xi)/K! t^K. The coefficients come
    /// from point evaluations at m, which keep the cancellation among the
    /// residue terms; only the remainder uses natural interval bounds, and it
    /// is scaled by r^K. With A = x - p_g, B = p_{g+1} - x and
    /// S = sum_{k != g, g+1} w_k / (x - p_k), whose Taylor coefficients are
    /// s_j = (-1)^j sum w_k / (m - p_k)^(j+1), G = w_g B - w_{g+1} A + A B S
    /// and A B = a0 + a1 t - t^2, so c_j = a0 s_j + a1 s_{j-1} - s_{j-2} plus
    /// the linear terms in c_0 and c_1.
    fn gap_enclosures(
        &self,
        gap: usize,
        lower: &Float,
        upper: &Float,
    ) -> Result<(MpfrInterval, MpfrInterval)> {
        use rug::ops::{AddAssignRound, MulAssignRound};
        const K: usize = POLE_GAP_TAYLOR_ORDER;
        let p = lower.prec().max(upper.prec());
        let piece = MpfrInterval::new(lower.clone(), upper.clone())?;
        let middle = piece.midpoint_point();
        let radius = {
            let below = Float::with_val_round(p, middle.upper() - lower, Round::Up).0;
            let above = Float::with_val_round(p, upper - middle.lower(), Round::Up).0;
            below.max(&above)
        };
        // Point Taylor coefficients of S at m, and natural bounds of
        // S^(j)/j! over the piece for the remainder orders.
        let mut s = vec![MpfrInterval::from_i64(0, p); K];
        let mut remainder = vec![MpfrInterval::from_i64(0, p); 3];
        for (index, (pole, weight)) in self.poles.iter().zip(&self.weights).enumerate() {
            if index == gap || index == gap + 1 {
                continue;
            }
            let inverse = MpfrInterval::from_i64(1, p).div(&middle.sub(pole))?;
            let mut power = weight.mul(&inverse);
            for (j, coefficient) in s.iter_mut().enumerate() {
                let term = if j.is_multiple_of(2) {
                    power.clone()
                } else {
                    MpfrInterval::from_i64(0, p).sub(&power)
                };
                *coefficient = coefficient.add(&term);
                power = power.mul(&inverse);
            }
            let inverse = MpfrInterval::from_i64(1, p).div(&piece.sub(pole))?;
            let mut power = weight.mul(&inverse);
            for _ in 0..K - 2 {
                power = power.mul(&inverse);
            }
            // power = w_k / (X - p_k)^(K-1), the order K-2 bound.
            for (offset, bound) in remainder.iter_mut().enumerate() {
                let order = K - 2 + offset;
                let term = if order.is_multiple_of(2) {
                    power.clone()
                } else {
                    MpfrInterval::from_i64(0, p).sub(&power)
                };
                *bound = bound.add(&term);
                power = power.mul(&inverse);
            }
        }
        let a = middle.sub(&self.poles[gap]);
        let b = self.poles[gap + 1].sub(&middle);
        let a0 = a.mul(&b);
        let a1 = b.sub(&a);
        let mut c = (0..K)
            .map(|j| {
                let mut value = a0.mul(&s[j]);
                if j >= 1 {
                    value = value.add(&a1.mul(&s[j - 1]));
                }
                if j >= 2 {
                    value = value.sub(&s[j - 2]);
                }
                value
            })
            .collect::<Vec<_>>();
        c[0] = c[0]
            .add(&self.weights[gap].mul(&b))
            .sub(&self.weights[gap + 1].mul(&a));
        c[1] = c[1].sub(&self.weights[gap]).sub(&self.weights[gap + 1]);
        // G^(K)(X)/K! = AB(X) S^(K)/K! + (B - A)(X) S^(K-1)/(K-1)! - S^(K-2)/(K-2)!.
        let piece_a = piece.sub(&self.poles[gap]);
        let piece_b = self.poles[gap + 1].sub(&piece);
        let top = piece_a
            .mul(&piece_b)
            .mul(&remainder[2])
            .add(&piece_b.sub(&piece_a).mul(&remainder[1]))
            .sub(&remainder[0]);
        top.validate()?;
        let magnitude = |x: &MpfrInterval| -> Float {
            let low = x.lower().clone().abs();
            let high = x.upper().clone().abs();
            low.max(&high)
        };
        let scaled = |mut value: Float, power: usize| -> Float {
            for _ in 0..power {
                value.mul_assign_round(&radius, Round::Up);
            }
            value
        };
        // G: c_0 +- (sum_{j>=1} |c_j| r^j + M r^K).
        let mut spread = scaled(magnitude(&top), K);
        for (j, coefficient) in c.iter().enumerate().skip(1) {
            spread.add_assign_round(scaled(magnitude(coefficient), j), Round::Up);
        }
        // G': c_1 +- (sum_{j>=2} j |c_j| r^(j-1) + K M r^(K-1)).
        let mut slope_spread = scaled(magnitude(&top), K - 1);
        slope_spread.mul_assign_round(K as u32, Round::Up);
        for (j, coefficient) in c.iter().enumerate().skip(2) {
            let mut term = scaled(magnitude(coefficient), j - 1);
            term.mul_assign_round(j as u32, Round::Up);
            slope_spread.add_assign_round(term, Round::Up);
        }
        let widen = |center: &MpfrInterval, spread: &Float| -> Result<MpfrInterval> {
            let low = Float::with_val_round(p, center.lower() - spread, Round::Down).0;
            let high = Float::with_val_round(p, center.upper() + spread, Round::Up).0;
            let value = MpfrInterval::new(low, high)?;
            value.validate()?;
            Ok(value)
        };
        Ok((widen(&c[0], &spread)?, widen(&c[1], &slope_spread)?))
    }

    /// Proven sign of G at a point of the closed gap, or `None` if unresolved.
    fn gap_sign(&self, gap: usize, point: &Float) -> Result<Option<std::cmp::Ordering>> {
        let [value, _, _] = self.gap_function(gap, &MpfrInterval::point(point.clone()))?;
        Ok(if value.is_strictly_positive() {
            Some(std::cmp::Ordering::Greater)
        } else if value.upper() < &0 {
            Some(std::cmp::Ordering::Less)
        } else {
            None
        })
    }

    fn midpoint(lower: &Float, upper: &Float) -> Option<Float> {
        let precision = lower.prec().max(upper.prec());
        let middle = Float::with_val(precision, lower + upper) / 2u32;
        (middle > *lower && middle < *upper).then_some(middle)
    }

    /// Split point of [lower, upper] with a proven G sign when one exists: the
    /// midpoint, else the first of a fixed sequence of nearby fractions. A
    /// root exactly at the midpoint has no sign at any precision; moving the
    /// split leaves it inside a piece instead of on a piece boundary. Returns
    /// the midpoint with no sign when none resolves, and `None` when the
    /// piece cannot be split at this precision.
    fn split_point(
        &self,
        gap: usize,
        lower: &Float,
        upper: &Float,
    ) -> Result<Option<(Float, Option<std::cmp::Ordering>)>> {
        let Some(middle) = Self::midpoint(lower, upper) else {
            return Ok(None);
        };
        if let Some(sign) = self.gap_sign(gap, &middle)? {
            return Ok(Some((middle, Some(sign))));
        }
        let precision = lower.prec().max(upper.prec());
        let width = Float::with_val(precision, upper - lower);
        for (numerator, denominator) in [(3u32, 8u32), (5, 8), (5, 16), (11, 16), (7, 16), (9, 16)]
        {
            let mut point = Float::with_val(precision, &width * numerator);
            point /= denominator;
            point += lower;
            if point > *lower && point < *upper {
                if let Some(sign) = self.gap_sign(gap, &point)? {
                    return Ok(Some((point, Some(sign))));
                }
            }
        }
        Ok(Some((middle, None)))
    }

    /// One subdivision of the gap after pole `gap` at this source's precision.
    fn subdivide_gap(&self, gap: usize) -> Result<GapSubdivision> {
        let mut pending = vec![(
            self.poles[gap].lower().clone(),
            self.poles[gap + 1].lower().clone(),
        )];
        let mut brackets = Vec::new();
        let mut evaluations = 0usize;
        while let Some((lower, upper)) = pending.pop() {
            evaluations += 1;
            if evaluations > POLE_GAP_EVALUATION_LIMIT {
                return Ok(GapSubdivision::Stalled(format!(
                    "{POLE_GAP_EVALUATION_LIMIT} enclosures did not resolve the gap"
                )));
            }
            let (value, derivative) = self.gap_enclosures(gap, &lower, &upper)?;
            if !value.contains_zero() {
                continue;
            }
            if !derivative.contains_zero() {
                if let (Some(left), Some(right)) =
                    (self.gap_sign(gap, &lower)?, self.gap_sign(gap, &upper)?)
                {
                    if left != right {
                        brackets.push((lower, upper));
                    }
                    continue;
                }
            }
            let Some((middle, _)) = self.split_point(gap, &lower, &upper)? else {
                // No further progress at this precision: a nearly double root
                // or a value within arithmetic error of zero near this point.
                return Ok(GapSubdivision::Stalled(format!(
                    "G stays within arithmetic error of zero near {}",
                    xc_numerics::fmt::decimal_string_round(&lower, Some(24), Round::Nearest)
                )));
            };
            pending.push((middle.clone(), upper));
            pending.push((lower, middle));
        }
        Ok(GapSubdivision::Resolved(brackets))
    }

    /// The source at `precision` bits (unchanged when already there).
    fn at_precision(&self, precision: u32) -> Result<std::borrow::Cow<'_, Self>> {
        Ok(if precision == self.precision_bits() {
            std::borrow::Cow::Borrowed(self)
        } else {
            std::borrow::Cow::Owned(self.with_precision(precision)?)
        })
    }

    /// Census of one gap through the fixed guard ladder.
    fn census_gap(&self, gap: usize) -> Result<GapCensus> {
        if gap + 1 >= self.poles.len() {
            bail!("pole-gap census needs an adjacent pole pair");
        }
        self.point_poles()?;
        let mut stalled = String::new();
        let mut previous = 0;
        for guard in POLE_GAP_GUARDS {
            let precision = self.precision_bits().saturating_add(guard).min(1_000_000);
            if precision == previous {
                continue;
            }
            previous = precision;
            match self.at_precision(precision)?.subdivide_gap(gap)? {
                GapSubdivision::Resolved(brackets) => return Ok((precision, brackets)),
                GapSubdivision::Stalled(reason) => stalled = format!("{precision} bits: {reason}"),
            }
        }
        bail!("pole gap {gap} is unresolved through the guard ladder ({stalled})")
    }

    /// Memoized census of one gap; failures are memoized with their reason.
    fn gap_census(&self, gap: usize) -> Result<&GapCensus> {
        let cell = self
            .gap_census
            .get(gap)
            .context("pole gap is outside the finite source")?;
        cell.get_or_init(|| self.census_gap(gap).map_err(|error| format!("{error:#}")))
            .as_ref()
            .map_err(|reason| anyhow::anyhow!("{reason}"))
    }

    /// Census gaps in parallel; each result is memoized independently, so the
    /// outcome does not depend on scheduling.
    fn prefetch_gap_census(&self, gaps: std::ops::Range<usize>) -> Result<()> {
        use rayon::prelude::*;
        xc_numerics::mpfr_interval::ensure_uniform_exponent_range()?;
        gaps.into_par_iter().for_each(|gap| {
            let _ = self.gap_census(gap);
        });
        Ok(())
    }

    /// Halve a census bracket by its proven G signs until it lies strictly on
    /// one side of `bound`; a root inseparable from `bound` is an error.
    fn separate_bracket(
        &self,
        gap: usize,
        mut bracket: (Float, Float),
        bound: &Rational,
    ) -> Result<(Float, Float)> {
        let left = self
            .gap_sign(gap, &bracket.0)?
            .context("census bracket lost its endpoint sign")?;
        loop {
            let lower = bracket.0.to_rational().context("finite bracket endpoint")?;
            let upper = bracket.1.to_rational().context("finite bracket endpoint")?;
            if upper < *bound || lower > *bound {
                return Ok(bracket);
            }
            let (middle, sign) = self
                .split_point(gap, &bracket.0, &bracket.1)?
                .context("root is not separable from a window bound at the working precision")?;
            match sign {
                Some(sign) if sign == left => bracket.0 = middle,
                Some(_) => bracket.1 = middle,
                None => {
                    bail!("root is not separable from a window bound at the working precision")
                }
            }
        }
    }

    /// Census brackets of every root strictly inside (lower, upper), ordered,
    /// with their gap and census precision.
    fn census_window(&self, lower: &Rational, upper: &Rational) -> Result<Vec<WindowBracket>> {
        let poles = self.point_poles()?;
        let gaps = (0..poles.len() - 1)
            .filter(|&gap| poles[gap] < *upper && poles[gap + 1] > *lower)
            .collect::<Vec<_>>();
        if let (Some(first), Some(last)) = (gaps.first(), gaps.last()) {
            self.prefetch_gap_census(*first..*last + 1)?;
        }
        let mut roots = Vec::new();
        for gap in gaps {
            let (precision, brackets) = self.gap_census(gap)?;
            let source = self.at_precision(*precision)?;
            for bracket in brackets {
                let mut bracket = bracket.clone();
                if poles[gap] < *lower {
                    bracket = source.separate_bracket(gap, bracket, lower)?;
                }
                if poles[gap + 1] > *upper {
                    bracket = source.separate_bracket(gap, bracket, upper)?;
                }
                let (a, b) = (
                    bracket.0.to_rational().context("finite bracket endpoint")?,
                    bracket.1.to_rational().context("finite bracket endpoint")?,
                );
                if a >= *lower && b <= *upper {
                    roots.push((gap, *precision, bracket));
                }
            }
        }
        Ok(roots)
    }

    /// Narrow a census bracket by proven G signs to width at most `width`.
    fn narrow_bracket(
        &self,
        gap: usize,
        bracket: &(Float, Float),
        width: &Float,
    ) -> Result<MpfrInterval> {
        let (mut lower, mut upper) = bracket.clone();
        let left = self
            .gap_sign(gap, &lower)?
            .context("census bracket lost its endpoint sign")?;
        while Float::with_val_round(self.precision_bits(), &upper - &lower, Round::Up).0 > *width {
            let Some((middle, sign)) = self.split_point(gap, &lower, &upper)? else {
                break;
            };
            match sign {
                Some(sign) if sign == left => lower = middle,
                Some(_) => upper = middle,
                None => return Ok(MpfrInterval::point(middle)),
            }
        }
        Ok(MpfrInterval::new(lower, upper)?)
    }

    /// Certify every root strictly inside (lower, upper) from the census:
    /// complete by the census count, each root by interval Newton.
    fn certify_pole_gap_window(
        &self,
        lower_bound: &Rational,
        upper_bound: &Rational,
        isolation_bits: u32,
        options: &IntervalNewtonOptions,
    ) -> Result<SecularWindowCertificate> {
        boundary::isolation(isolation_bits, self.precision_bits())?;
        options
            .validate(self.precision_bits())
            .map_err(anyhow::Error::from)?;
        if lower_bound >= upper_bound {
            bail!("pole-gap window requires lower < upper");
        }
        let poles = self.point_poles()?;
        let target_width = Float::with_val(self.precision_bits(), 2).pow(-(isolation_bits as i32));
        let census = self.census_window(lower_bound, upper_bound)?;
        let candidates = census
            .iter()
            .map(|(gap, precision, bracket)| {
                self.at_precision(*precision)?
                    .narrow_bracket(*gap, bracket, &target_width)
            })
            .collect::<Result<Vec<_>>>()?;
        let count = SecularCountCertificate {
            pole_count: poles
                .iter()
                .filter(|pole| *pole >= lower_bound && *pole <= upper_bound)
                .count(),
            open_intervals_counted: census
                .iter()
                .map(|(gap, _, _)| gap)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            certified_root_count: census.len(),
            residue_sign: "not_required".to_owned(),
            method: POLE_GAP_COUNT_METHOD.to_owned(),
            square_free: true,
        };
        let roots =
            self.newton_window_roots(candidates, lower_bound, upper_bound, &target_width, options)?;
        let reconciliation = reconcile_complete_window(&roots, &count)?;
        if !reconciliation.complete {
            bail!(
                "pole-gap census window failed interval-Newton reconciliation: {}",
                reconciliation.reason
            );
        }
        Ok(SecularWindowCertificate {
            roots,
            count,
            reconciliation,
        })
    }
}

/// Cumulative pole-gap counts from the zero pole: `counts[k]` roots strictly
/// between poles `zero` and `zero + k`, extended until `needed` roots or the
/// last pole. A census failure stops the scan and is returned with the counts.
/// Each parallel batch covers at most twice the roots still needed, so work
/// beyond the requested ordinals stays bounded; results never depend on it.
#[cfg(feature = "arb")]
fn pole_gap_prefix(
    source: &CertifiedSecularFunction,
    zero: usize,
    maximum: usize,
    needed: usize,
) -> (Vec<usize>, Option<anyhow::Error>) {
    let mut counts = vec![0];
    let threads = rayon::current_num_threads().max(1);
    let mut gap = zero;
    while gap < maximum && *counts.last().expect("nonempty") < needed {
        let remaining = needed - *counts.last().expect("nonempty");
        let chunk = remaining.saturating_mul(2).clamp(1, threads);
        let end = (gap + chunk).min(maximum);
        if let Err(error) = source.prefetch_gap_census(gap..end) {
            return (counts, Some(error));
        }
        while gap < end && *counts.last().expect("nonempty") < needed {
            match source.gap_census(gap) {
                Ok((_, brackets)) => counts.push(counts.last().expect("nonempty") + brackets.len()),
                Err(error) => return (counts, Some(error)),
            }
            gap += 1;
        }
    }
    (counts, None)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteEntireFunction {
    coefficients_ascending: Vec<ComplexRational>,
    derivative_coefficients_ascending: Vec<ComplexRational>,
}

impl FiniteEntireFunction {
    pub fn from_real_coefficients_monic(mut coefficients: Vec<Rational>) -> Result<Self> {
        while coefficients.len() > 1 && coefficients.last().is_some_and(|value| value == &0) {
            coefficients.pop();
        }
        let Some(leading) = coefficients.last().cloned() else {
            bail!("finite entire function requires at least one coefficient");
        };
        if leading == 0 {
            bail!("finite entire function cannot be identically zero");
        }
        for coefficient in &mut coefficients {
            *coefficient /= &leading;
        }
        let coefficients_ascending = coefficients
            .into_iter()
            .map(|real| ComplexRational {
                real,
                imaginary: Rational::from((0, 1)),
            })
            .collect::<Vec<_>>();
        let derivative_coefficients_ascending =
            differentiate_complex_polynomial(&coefficients_ascending)?;
        Ok(Self {
            coefficients_ascending,
            derivative_coefficients_ascending,
        })
    }

    pub fn coefficients(&self) -> &[ComplexRational] {
        &self.coefficients_ascending
    }

    pub fn derivative_coefficients(&self) -> &[ComplexRational] {
        &self.derivative_coefficients_ascending
    }

    pub fn degree(&self) -> usize {
        self.coefficients_ascending.len().saturating_sub(1)
    }

    pub fn evaluate_real_exact(&self, argument: &Rational) -> Result<Rational> {
        let coefficients = self
            .coefficients_ascending
            .iter()
            .map(|coefficient| coefficient.real.clone())
            .collect::<Vec<_>>();
        Ok(evaluate_real_polynomial_exact(&coefficients, argument)?)
    }

    pub fn evaluate_exact(&self, argument: &ComplexRational) -> Result<ComplexRational> {
        Ok(evaluate_complex_polynomial_exact(
            &self.coefficients_ascending,
            argument,
        )?)
    }

    pub fn evaluate_ball(&self, argument: &ComplexRationalBall) -> Result<ComplexRationalBall> {
        Ok(evaluate_complex_polynomial_ball(
            &self.coefficients_ascending,
            argument,
        )?)
    }

    pub fn evaluate_derivative_exact(&self, argument: &ComplexRational) -> Result<ComplexRational> {
        Ok(evaluate_complex_polynomial_exact(
            &self.derivative_coefficients_ascending,
            argument,
        )?)
    }

    pub fn evaluate_derivative_ball(
        &self,
        argument: &ComplexRationalBall,
    ) -> Result<ComplexRationalBall> {
        Ok(evaluate_complex_polynomial_ball(
            &self.derivative_coefficients_ascending,
            argument,
        )?)
    }

    pub fn certify_zero_count(
        &self,
        rectangle: RationalContourRectangle,
        maximum_subdivision_depth: usize,
    ) -> Result<PolynomialContourCount> {
        Ok(certify_polynomial_zero_count_on_rectangle(
            &self.coefficients_ascending,
            rectangle,
            maximum_subdivision_depth,
        )?)
    }
}

impl RealIntervalFunctionHp for CertifiedSecularFunction {
    fn evaluate_interval(&self, argument: &MpfrInterval) -> Result<MpfrInterval, RootError> {
        if argument.precision() != self.precision_bits() {
            return Err(RootError::InvalidConfiguration(
                "secular argument precision differs from source precision".to_owned(),
            ));
        }
        if self.overlaps_pole(argument) {
            return Err(RootError::PoleCollision(
                "secular interval evaluation overlaps a pole".to_owned(),
            ));
        }
        let mut value = MpfrInterval::from_i64(0, self.precision_bits());
        for (pole, weight) in self.poles.iter().zip(&self.weights) {
            value = value.add(
                &weight
                    .div(&argument.sub(pole))
                    .map_err(|error| RootError::Evaluation(error.to_string()))?,
            );
        }
        Ok(value)
    }

    fn derivative_interval(&self, argument: &MpfrInterval) -> Result<MpfrInterval, RootError> {
        if argument.precision() != self.precision_bits() {
            return Err(RootError::InvalidConfiguration(
                "secular argument precision differs from source precision".to_owned(),
            ));
        }
        if self.overlaps_pole(argument) {
            return Err(RootError::PoleCollision(
                "secular derivative interval overlaps a pole".to_owned(),
            ));
        }
        let mut derivative = MpfrInterval::from_i64(0, self.precision_bits());
        for (pole, weight) in self.poles.iter().zip(&self.weights) {
            derivative = derivative.sub(
                &weight
                    .div(&argument.sub(pole).square())
                    .map_err(|error| RootError::Evaluation(error.to_string()))?,
            );
        }
        Ok(derivative)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SecularCountCertificate {
    pub pole_count: usize,
    pub open_intervals_counted: usize,
    pub certified_root_count: usize,
    pub residue_sign: String,
    pub method: String,
    pub square_free: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RootCountReconciliation {
    pub complete: bool,
    pub isolated_root_count: usize,
    pub independently_counted_roots: usize,
    pub ordered_and_disjoint: bool,
    pub reason: String,
}

/// Schema-2 certificates historically stored an over-specific explanation.
/// Accept that exact legacy annotation only after every mathematical field
/// agrees with a fresh reconciliation. It is not an additional verified claim.
fn reconciliation_matches_replay(
    stored: &RootCountReconciliation,
    replay: &RootCountReconciliation,
) -> bool {
    if stored == replay {
        return true;
    }
    if !replay.complete
        || stored.reason != "every monotonic pole interval has one disjoint certified unique root"
    {
        return false;
    }
    let mut canonical = stored.clone();
    canonical.reason.clone_from(&replay.reason);
    canonical == *replay
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SecularWindowCertificate {
    pub roots: Vec<IntervalRootCertificate>,
    pub count: SecularCountCertificate,
    pub reconciliation: RootCountReconciliation,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FirstPositiveCcmRootOptions {
    pub integer_cutoff_c: u64,
    pub modes: usize,
    pub requested_roots: usize,
    pub precision_bits: u32,
    pub pole_interval_bisection_steps: usize,
    pub interval_newton: IntervalNewtonOptions,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FirstPositiveCcmRootCertificate {
    pub schema_version: u32,
    pub integer_cutoff_c: u64,
    pub modes: usize,
    pub requested_roots: usize,
    pub precision_bits: u32,
    pub source_weights: Vec<String>,
    pub source_weights_digest: ContentDigest,
    pub roots: Vec<IntervalRootCertificate>,
    pub independent_count: SecularCountCertificate,
    pub reconciliation: RootCountReconciliation,
    pub reference_seeds_used: bool,
    pub discovery_method: String,
    pub count_method: String,
    pub finite_model_statement: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductionFirstPositiveCcmRootCertificate {
    pub schema_version: u32,
    pub integer_cutoff_c: u64,
    pub modes: usize,
    pub requested_roots: usize,
    pub precision_bits: u32,
    pub isolation_bits: u32,
    pub interval_newton: IntervalNewtonOptions,
    pub first_pole: usize,
    pub last_pole: usize,
    pub source_weights: Vec<String>,
    pub source_weights_digest: ContentDigest,
    pub window: SecularWindowCertificate,
    pub preceding_window_count: SecularCountCertificate,
    /// Absent when the selected prefix ends at the final retained pole (schema 3).
    pub following_window_count: Option<SecularCountCertificate>,
    pub reference_seeds_used: bool,
    pub discovery_method: String,
    pub count_method: String,
    pub finite_model_statement: String,
}

/// Reference-free root selection for a finite production CCM source.
/// Positive indices are assigned by exact cumulative counts from the zero
/// pole; they are never copied from an external zeta-zero table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "target")]
pub enum IndependentCcmRootTarget {
    Prefix { count: usize },
    IndexRange { first: usize, last: usize },
    PositiveHeightWindow { lower: String, upper: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FiniteSourceCertificationScope {
    /// Exact certification of the stored dyadic/MPFR point source. This does
    /// not claim that Tau/eigenvector uncertainty was propagated.
    ExactStoredPointSource,
    /// Reserved for a certificate that propagates interval Tau, spectral-gap,
    /// eigenvector, normalization, and residue uncertainty end to end.
    IntervalFiniteCcmOperator,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductionIndependentCcmRootCertificate {
    pub schema_version: u32,
    pub integer_cutoff_c: u64,
    /// Exact declared decimal lambda-squared when it is not an integer; the
    /// integer field then holds its floor, the prime cutoff. Absent for
    /// integer cutoffs, whose certificates are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_squared_decimal: Option<String>,
    pub modes: usize,
    pub precision_bits: u32,
    pub isolation_bits: u32,
    pub interval_newton: IntervalNewtonOptions,
    pub target: IndependentCcmRootTarget,
    /// Exact rational discovery boundaries used by FLINT.
    pub lower_bound: String,
    pub upper_bound: String,
    /// Number of positive finite-source roots strictly before `lower_bound`.
    pub positive_roots_before_window: usize,
    /// Offset and length of the requested roots within `window.roots`.
    pub selected_root_offset: usize,
    pub selected_root_count: usize,
    pub first_selected_positive_index: Option<usize>,
    pub last_selected_positive_index: Option<usize>,
    pub source_weights: Vec<String>,
    pub source_weights_digest: ContentDigest,
    pub source_certification_scope: FiniteSourceCertificationScope,
    pub window: SecularWindowCertificate,
    pub reference_seeds_used: bool,
    pub discovery_method: String,
    pub count_method: String,
    pub finite_model_statement: String,
}

impl ProductionIndependentCcmRootCertificate {
    /// Exact cutoff text that determines the certified pole geometry.
    pub fn cutoff_text(&self) -> String {
        self.lambda_squared_decimal
            .clone()
            .unwrap_or_else(|| self.integer_cutoff_c.to_string())
    }

    /// Return the selected range without panicking on malformed public fields.
    /// This checks slice bounds; use the certificate validators for source truth.
    pub fn try_selected_roots(&self) -> Result<&[IntervalRootCertificate]> {
        let end = self
            .selected_root_offset
            .checked_add(self.selected_root_count)
            .context("selected root range overflows usize")?;
        self.window
            .roots
            .get(self.selected_root_offset..end)
            .context("selected root range is outside the certificate window")
    }
    /// Access a previously validated selected range.
    ///
    /// # Panics
    /// Panics if public selection fields are outside the stored root window.
    /// Use [`Self::try_selected_roots`] when reading unvalidated data.
    pub fn selected_roots(&self) -> &[IntervalRootCertificate] {
        self.try_selected_roots()
            .expect("validated selected root range required")
    }
}

/// Canonical digest used to bind a certificate to the exact retained MPFR
/// secular weights that produced it.
pub fn production_ccm_source_weights_digest(
    weights: &[Float],
    precision_bits: u32,
) -> Result<ContentDigest> {
    boundary::source_budget(weights.len(), precision_bits)?;
    if weights
        .iter()
        .any(|w| !w.is_finite() || w.prec() > precision_bits)
    {
        bail!("source-weight digest requires finite points without precision loss");
    }
    let serialized = weights
        .iter()
        .map(|weight| serialize_float(&Float::with_val(precision_bits, weight), precision_bits))
        .collect::<Vec<_>>();
    weights_digest(&serialized)
}

/// Validate the identity, source binding, target accounting, and isolated-root
/// structure and per-root numerical witnesses of a persisted independent CCM
/// certificate without repeating the
/// expensive FLINT root census. This is the cache-read validation boundary;
/// `verify_production_independent_ccm_root_certificate` remains the explicit
/// full count replay operation. That function is `arb`-gated, so this is
/// deliberately not an intra-doc link: it would not resolve in an `hp`-only
/// documentation build.
pub fn validate_production_independent_ccm_root_certificate_structure(
    certificate: &ProductionIndependentCcmRootCertificate,
) -> Result<()> {
    boundary::shape(
        certificate.modes,
        certificate.source_weights.len(),
        certificate.precision_bits,
    )?;
    let cutoff_valid = match &certificate.lambda_squared_decimal {
        Some(decimal) => cutoff_floor(decimal).ok() == Some(certificate.integer_cutoff_c),
        None => certificate.integer_cutoff_c > 1,
    };
    if certificate.schema_version != 2
        || !cutoff_valid
        || certificate.modes == 0
        || certificate.precision_bits <= 64
        || certificate.isolation_bits < 16
        || certificate.isolation_bits >= certificate.precision_bits
        || certificate.reference_seeds_used
        || certificate.source_weights.len() != 2 * certificate.modes + 1
        || !certificate.source_weights_digest.validate()
        || certificate.source_weights_digest != weights_digest(&certificate.source_weights)?
        || certificate.source_certification_scope
            != FiniteSourceCertificationScope::ExactStoredPointSource
        || (CountRoute::from_methods(&certificate.discovery_method, &certificate.count_method)
            .is_err()
            && !is_complete_positive_route(
                &certificate.discovery_method,
                &certificate.count_method,
            ))
        || certificate.selected_root_count == 0
        || !certificate.window.reconciliation.complete
        || certificate.window.count.certified_root_count != certificate.window.roots.len()
        || certificate.window.reconciliation.isolated_root_count != certificate.window.roots.len()
        || certificate
            .window
            .reconciliation
            .independently_counted_roots
            != certificate.window.roots.len()
        || !certificate.window.reconciliation.ordered_and_disjoint
    {
        bail!("production independent CCM certificate structure is invalid");
    }
    certificate
        .interval_newton
        .validate(certificate.precision_bits)
        .map_err(anyhow::Error::from)?;
    let selected_end = certificate
        .selected_root_offset
        .checked_add(certificate.selected_root_count)
        .context("independent CCM selected certificate range overflows")?;
    if selected_end > certificate.window.roots.len() {
        bail!("independent CCM selected certificate range leaves its certified window");
    }
    let first = certificate
        .positive_roots_before_window
        .checked_add(certificate.selected_root_offset)
        .and_then(|n| n.checked_add(1))
        .context("first selected ordinal overflows")?;
    let last = first
        .checked_add(certificate.selected_root_count - 1)
        .context("last selected ordinal overflows")?;
    if certificate.first_selected_positive_index != Some(first)
        || certificate.last_selected_positive_index != Some(last)
    {
        bail!("selected ordinals do not match preceding count and window offset");
    }
    for weight in &certificate.source_weights {
        if parse_endpoint(weight, certificate.precision_bits)?.is_zero() {
            bail!("finite secular weights must be nonzero");
        }
    }
    let lower_bound = boundary::rational_text(&certificate.lower_bound)?;
    let upper_bound = boundary::rational_text(&certificate.upper_bound)?;
    if is_complete_positive_route(&certificate.discovery_method, &certificate.count_method)
        && (lower_bound != 0 || certificate.positive_roots_before_window != 0)
    {
        bail!("complete-positive CCM certificate must count from zero");
    }
    let expected_indices = match &certificate.target {
        IndependentCcmRootTarget::Prefix { count } => {
            if *count != certificate.selected_root_count {
                bail!("independent CCM prefix certificate count is inconsistent");
            }
            Some((1, *count))
        }
        IndependentCcmRootTarget::IndexRange { first, last } => {
            if *first == 0 || first > last || *last - *first + 1 != certificate.selected_root_count
            {
                bail!("independent CCM indexed certificate target is inconsistent");
            }
            Some((*first, *last))
        }
        IndependentCcmRootTarget::PositiveHeightWindow { lower, upper } => {
            let lower = boundary::decimal(lower)?;
            let upper = boundary::decimal(upper)?;
            if lower <= 0
                || lower >= upper
                || lower != lower_bound
                || upper != upper_bound
                || certificate.selected_root_offset != 0
                || certificate.selected_root_count != certificate.window.roots.len()
            {
                bail!("independent CCM height certificate target is invalid");
            }
            match certificate.first_selected_positive_index {
                Some(first) => Some((
                    first,
                    first
                        .checked_add(certificate.selected_root_count - 1)
                        .context("independent CCM height certificate ordinal range overflows")?,
                )),
                None => None,
            }
        }
    };
    if expected_indices
        != certificate
            .first_selected_positive_index
            .zip(certificate.last_selected_positive_index)
    {
        bail!("independent CCM certificate ordinal assignment is inconsistent");
    }
    if lower_bound < 0 || lower_bound >= upper_bound {
        bail!("independent CCM certificate discovery bounds are invalid");
    }
    let weights = certificate
        .source_weights
        .iter()
        .map(|x| parse_endpoint(x, certificate.precision_bits))
        .collect::<Result<Vec<_>>>()?;
    let source = CertifiedSecularFunction::from_ccm_cutoff_state(
        &certificate.cutoff_text(),
        certificate.modes,
        &weights,
        certificate.precision_bits,
    )?;
    for root in &certificate.window.roots {
        replay_root(&source, root, Some(&certificate.interval_newton))?;
        let (lower, upper) = exact_root_bounds(root)?;
        if lower <= lower_bound || lower > upper || upper >= upper_bound {
            bail!("independent CCM root enclosure leaves its certified bounds");
        }
    }
    for pair in certificate.window.roots.windows(2) {
        if exact_root_bounds(&pair[0])?.1 >= exact_root_bounds(&pair[1])?.0 {
            bail!("independent CCM root enclosures are not strictly ordered and disjoint");
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceZeroDataset {
    pub schema_version: u32,
    pub dataset_id: String,
    pub source_citation: String,
    pub source_revision: String,
    pub precision_bits: u32,
    pub positive_ordinates: Vec<String>,
    pub dataset_digest: ContentDigest,
}

#[derive(Serialize)]
struct ReferenceZeroDatasetEnvelope<'a> {
    schema_version: u32,
    dataset_id: &'a str,
    source_citation: &'a str,
    source_revision: &'a str,
    precision_bits: u32,
    positive_ordinates: &'a [String],
}

impl ReferenceZeroDataset {
    pub fn new(
        dataset_id: impl Into<String>,
        source_citation: impl Into<String>,
        source_revision: impl Into<String>,
        precision_bits: u32,
        positive_ordinates: Vec<String>,
    ) -> Result<Self> {
        let mut dataset = Self {
            schema_version: 1,
            dataset_id: dataset_id.into(),
            source_citation: source_citation.into(),
            source_revision: source_revision.into(),
            precision_bits,
            positive_ordinates,
            dataset_digest: ContentDigest::sha256(b"pending-reference-zero-dataset"),
        };
        dataset.dataset_digest = dataset.recompute_digest()?;
        dataset.validate()?;
        Ok(dataset)
    }

    fn recompute_digest(&self) -> Result<ContentDigest> {
        let envelope = ReferenceZeroDatasetEnvelope {
            schema_version: self.schema_version,
            dataset_id: &self.dataset_id,
            source_citation: &self.source_citation,
            source_revision: &self.source_revision,
            precision_bits: self.precision_bits,
            positive_ordinates: &self.positive_ordinates,
        };
        Ok(ContentDigest::sha256(&serde_json::to_vec(&envelope)?))
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1
            || self.dataset_id.trim().is_empty()
            || self.source_citation.trim().is_empty()
            || self.source_revision.trim().is_empty()
            || self.precision_bits <= 64
            || self.positive_ordinates.is_empty()
            || !self.dataset_digest.validate()
            || self.dataset_digest != self.recompute_digest()?
        {
            bail!("reference-zero dataset identity or provenance is invalid");
        }
        let values = self
            .positive_ordinates
            .iter()
            .map(|value| parse_endpoint(value, self.precision_bits))
            .collect::<Result<Vec<_>>>()?;
        if values.iter().any(|value| value <= &0)
            || values.windows(2).any(|pair| pair[0] >= pair[1])
        {
            bail!("reference-zero ordinates must be positive and strictly ordered");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RootReferenceComparisonRecord {
    pub positive_index: usize,
    pub enclosure_lower: String,
    pub enclosure_upper: String,
    pub reference_ordinate: String,
    /// Round-trip encoding of an upward bound for the difference between the
    /// computed midpoint and the stored reference (comparison schema 2).
    pub absolute_midpoint_error: String,
    pub measured_agreement_digits: u32,
    pub reference_inside_enclosure: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Schema 2 decodes every scalar at its owning precision and uses an upward
/// bound for the stored midpoint difference and conservative digit counts.
/// Schema 1 comparisons must be recomputed before current verification.
pub struct PostDiscoveryReferenceComparison {
    pub schema_version: u32,
    pub root_certificate_digest: ContentDigest,
    pub source_weights_digest: ContentDigest,
    pub reference_dataset_digest: ContentDigest,
    pub reference_influenced_discovery: bool,
    pub records: Vec<RootReferenceComparisonRecord>,
    pub finite_comparison_statement: String,
}

fn weights_digest(weights: &[String]) -> Result<ContentDigest> {
    Ok(ContentDigest::sha256(&serde_json::to_vec(weights)?))
}

fn serialize_float(value: &Float, precision_bits: u32) -> String {
    let digits = ((precision_bits as f64) * std::f64::consts::LOG10_2)
        .ceil()
        .max(32.0) as usize
        + 2;
    xc_numerics::fmt::decimal_string_round(value, Some(digits), Round::Nearest)
}

fn parse_source_weights(certificate: &FirstPositiveCcmRootCertificate) -> Result<Vec<Float>> {
    certificate
        .source_weights
        .iter()
        .map(|weight| parse_endpoint(weight, certificate.precision_bits))
        .collect()
}

/// Discover and certify the first positive roots from one finite CCM secular
/// source. Pole geometry supplies every bracket; the count is obtained
/// independently from same-sign residue monotonicity.
pub fn certify_first_positive_ccm_roots(
    weights: &[Float],
    options: &FirstPositiveCcmRootOptions,
) -> Result<FirstPositiveCcmRootCertificate> {
    boundary::shape(options.modes, weights.len(), options.precision_bits)?;
    if options.requested_roots == 0
        || options.requested_roots > options.modes
        || weights.len() != 2 * options.modes + 1
        || options.precision_bits <= 64
        || options.pole_interval_bisection_steps == 0
    {
        bail!(
            "first-positive CCM root request has invalid count, source dimension, precision, or bisection policy"
        );
    }
    let source = CertifiedSecularFunction::from_integer_ccm_state(
        options.integer_cutoff_c,
        options.modes,
        weights,
        options.precision_bits,
    )?;
    let first_pole = options.modes;
    let last_pole = options.modes + options.requested_roots;
    let independent_count = source.monotone_count_between_poles(first_pole, last_pole)?;
    let roots = (first_pole..last_pole)
        .map(|left_pole| {
            source.certify_pole_interval(
                left_pole,
                options.pole_interval_bisection_steps,
                &options.interval_newton,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let reconciliation = reconcile_complete_window(&roots, &independent_count)?;
    if !reconciliation.complete {
        bail!(
            "first-positive CCM root window is incomplete: {}",
            reconciliation.reason
        );
    }
    if roots.iter().any(|root| {
        parse_endpoint(&root.lower, root.precision_bits)
            .map(|lower| lower <= 0)
            .unwrap_or(true)
    }) {
        bail!("first-positive CCM certificate contains a nonpositive enclosure");
    }
    let source_weights = weights
        .iter()
        .map(|weight| {
            serialize_float(
                &Float::with_val(options.precision_bits, weight),
                options.precision_bits,
            )
        })
        .collect::<Vec<_>>();
    Ok(FirstPositiveCcmRootCertificate {
        schema_version: 2,
        integer_cutoff_c: options.integer_cutoff_c,
        modes: options.modes,
        requested_roots: options.requested_roots,
        precision_bits: options.precision_bits,
        source_weights_digest: weights_digest(&source_weights)?,
        source_weights,
        roots,
        independent_count,
        reconciliation,
        reference_seeds_used: false,
        discovery_method: "adjacent_ccm_pole_geometry_plus_interval_newton".to_owned(),
        count_method: "same_sign_residue_monotonicity_independent_of_isolated_candidates"
            .to_owned(),
        finite_model_statement: "certified roots of one finite CCM secular source; no claim of exact equality with limiting zeta zeros"
            .to_owned(),
    })
}

pub fn verify_first_positive_ccm_root_certificate(
    certificate: &FirstPositiveCcmRootCertificate,
) -> Result<()> {
    boundary::shape(
        certificate.modes,
        certificate.source_weights.len(),
        certificate.precision_bits,
    )?;
    if certificate.schema_version != 2
        || certificate.integer_cutoff_c <= 1
        || certificate.precision_bits <= 64
        || certificate.requested_roots == 0
        || certificate.requested_roots > certificate.modes
        || certificate.roots.len() != certificate.requested_roots
        || certificate.reference_seeds_used
        || certificate.source_weights.len() != 2 * certificate.modes + 1
        || !certificate.source_weights_digest.validate()
        || certificate.source_weights_digest != weights_digest(&certificate.source_weights)?
        || certificate.independent_count.certified_root_count != certificate.requested_roots
        || certificate.independent_count.open_intervals_counted != certificate.requested_roots
        || certificate.independent_count.pole_count != certificate.requested_roots + 1
        || !certificate.independent_count.square_free
        || certificate.discovery_method != "adjacent_ccm_pole_geometry_plus_interval_newton"
        || certificate.count_method
            != "same_sign_residue_monotonicity_independent_of_isolated_candidates"
        || certificate.finite_model_statement
            != "certified roots of one finite CCM secular source; no claim of exact equality with limiting zeta zeros"
    {
        bail!("first-positive CCM root certificate identity or provenance is invalid");
    }
    let weights = parse_source_weights(certificate)?;
    let source = CertifiedSecularFunction::from_integer_ccm_state(
        certificate.integer_cutoff_c,
        certificate.modes,
        &weights,
        certificate.precision_bits,
    )?;
    let replayed_count = source.monotone_count_between_poles(
        certificate.modes,
        certificate.modes + certificate.requested_roots,
    )?;
    if replayed_count != certificate.independent_count {
        bail!("first-positive CCM root certificate count does not replay from its source");
    }
    for (offset, root) in certificate.roots.iter().enumerate() {
        replay_root(&source, root, None)?;
        let enclosure = decoded_root_interval(root)?;
        let left_pole = &source.poles()[certificate.modes + offset];
        let right_pole = &source.poles()[certificate.modes + offset + 1];
        if enclosure.lower() <= left_pole.upper() || enclosure.upper() >= right_pole.lower() {
            bail!("first-positive CCM root enclosure leaves its assigned pole interval");
        }
    }
    let replay = reconcile_complete_window(&certificate.roots, &certificate.independent_count)?;
    if !replay.complete || !reconciliation_matches_replay(&certificate.reconciliation, &replay) {
        bail!("first-positive CCM root certificate fails order/count reconciliation");
    }
    if certificate.roots.iter().any(|root| {
        parse_endpoint(&root.lower, root.precision_bits)
            .map(|lower| lower <= 0)
            .unwrap_or(true)
    }) {
        bail!("first-positive CCM root certificate contains a nonpositive root");
    }
    Ok(())
}

/// Discover the smallest positive-pole window containing exactly the requested
/// number of roots of a production mixed-sign CCM secular source. The boundary
/// search and root balls use only the exact finite numerator; reference zeros
/// are not accepted by this API.
#[cfg(feature = "arb")]
pub fn certify_production_first_positive_ccm_roots(
    weights: &[Float],
    integer_cutoff_c: u64,
    modes: usize,
    requested_roots: usize,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
) -> Result<ProductionFirstPositiveCcmRootCertificate> {
    boundary::shape(modes, weights.len(), precision_bits)?;
    if integer_cutoff_c <= 1
        || modes == 0
        || requested_roots == 0
        || requested_roots > modes
        || weights.len() != 2 * modes + 1
        || precision_bits <= 64
    {
        bail!("production first-positive CCM request is invalid");
    }
    let _stage =
        xc_core::performance_top_level_stage_with("ccm.roots.production_certificate", || {
            let mut metadata =
                xc_core::PerformanceStageMetadata::matrix(weights.len(), precision_bits, 1);
            metadata.operation = Some("ccm.roots.production_certificate".to_owned());
            metadata
        });
    let source = CertifiedSecularFunction::from_integer_ccm_state(
        integer_cutoff_c,
        modes,
        weights,
        precision_bits,
    )?;
    let first_pole = modes;
    let maximum_pole = 2 * modes;
    xc_core::progress_message!(
        "[HP] root certification: locating the first {requested_roots} positive roots among {modes} positive poles"
    );
    let search_started = std::time::Instant::now();
    let mut exact_counts = 0usize;
    let mut low = first_pole;
    let mut high = (first_pole + requested_roots).min(maximum_pole);
    let step = (requested_roots / 5).max(4);
    loop {
        exact_counts += 1;
        let count = source.exact_flint_numerator_count_between_poles(first_pole, high)?;
        if count.certified_root_count >= requested_roots {
            break;
        }
        low = high;
        if high == maximum_pole {
            bail!("production CCM positive pole range does not contain the requested roots");
        }
        high = (high + step).min(maximum_pole);
    }
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        exact_counts += 1;
        let count = source.exact_flint_numerator_count_between_poles(first_pole, middle)?;
        if count.certified_root_count >= requested_roots {
            high = middle;
        } else {
            low = middle;
        }
    }
    let last_pole = high;
    xc_core::progress_message!(
        "[HP] phase timing: root count search={:.3}s ({exact_counts} exact counts; boundary pole {last_pole})",
        search_started.elapsed().as_secs_f64()
    );
    let window_started = std::time::Instant::now();
    let preceding_window_count = if last_pole == first_pole + 1 {
        SecularCountCertificate {
            pole_count: 1,
            open_intervals_counted: 0,
            certified_root_count: 0,
            residue_sign: "not_required".into(),
            method: "empty open pole span".into(),
            square_free: true,
        }
    } else {
        source.exact_flint_numerator_count_between_poles(first_pole, last_pole - 1)?
    };
    let exact_count = source.exact_flint_numerator_count_between_poles(first_pole, last_pole)?;
    if preceding_window_count.certified_root_count >= requested_roots
        || exact_count.certified_root_count != requested_roots
    {
        bail!(
            "smallest production CCM pole boundary does not isolate exactly the requested prefix"
        );
    }
    let following_window_count = if last_pole < maximum_pole {
        Some(source.exact_flint_numerator_count_between_poles(first_pole, last_pole + 1)?)
    } else {
        None
    };
    let window = source.certify_flint_numerator_window(
        first_pole,
        last_pole,
        isolation_bits,
        interval_newton,
    )?;
    if window.count != exact_count
        || window.roots.len() != requested_roots
        || !window.reconciliation.complete
    {
        bail!("production CCM isolated window disagrees with its exact prefix count");
    }
    xc_core::progress_message!(
        "[HP] phase timing: root window certification={:.3}s ({} interval-Newton proofs)",
        window_started.elapsed().as_secs_f64(),
        window.roots.len()
    );
    let source_weights = weights
        .iter()
        .map(|weight| serialize_float(&Float::with_val(precision_bits, weight), precision_bits))
        .collect::<Vec<_>>();
    Ok(ProductionFirstPositiveCcmRootCertificate {
        schema_version: 3,
        integer_cutoff_c,
        modes,
        requested_roots,
        precision_bits,
        isolation_bits,
        interval_newton: interval_newton.clone(),
        first_pole,
        last_pole,
        source_weights_digest: weights_digest(&source_weights)?,
        source_weights,
        window,
        preceding_window_count,
        following_window_count,
        reference_seeds_used: false,
        discovery_method: "exact_finite_numerator_arb_root_balls_then_interval_newton".to_owned(),
        count_method: "flint_arb_complete_complex_root_isolation_with_real_window_classification"
            .to_owned(),
        finite_model_statement: "certified first positive roots of one finite production CCM secular source; comparison with limiting zeta zeros is post-discovery and non-certifying"
            .to_owned(),
    })
}

#[cfg(feature = "arb")]
pub fn verify_production_first_positive_ccm_root_certificate(
    certificate: &ProductionFirstPositiveCcmRootCertificate,
) -> Result<()> {
    boundary::shape(
        certificate.modes,
        certificate.source_weights.len(),
        certificate.precision_bits,
    )?;
    if !matches!(certificate.schema_version, 2 | 3)
        || (certificate.schema_version == 2 && certificate.following_window_count.is_none())
        || certificate.reference_seeds_used
        || certificate.first_pole != certificate.modes
        || certificate.source_weights.len() != 2 * certificate.modes + 1
        || !certificate.source_weights_digest.validate()
        || certificate.source_weights_digest != weights_digest(&certificate.source_weights)?
        || certificate.discovery_method
            != "exact_finite_numerator_arb_root_balls_then_interval_newton"
        || certificate.count_method
            != "flint_arb_complete_complex_root_isolation_with_real_window_classification"
    {
        bail!("production first-positive CCM certificate identity is invalid");
    }
    let weights = certificate
        .source_weights
        .iter()
        .map(|weight| parse_endpoint(weight, certificate.precision_bits))
        .collect::<Result<Vec<_>>>()?;
    let mut replay = certify_production_first_positive_ccm_roots(
        &weights,
        certificate.integer_cutoff_c,
        certificate.modes,
        certificate.requested_roots,
        certificate.precision_bits,
        certificate.isolation_bits,
        &certificate.interval_newton,
    )?;
    let source = CertifiedSecularFunction::from_integer_ccm_state(
        certificate.integer_cutoff_c,
        certificate.modes,
        &weights,
        certificate.precision_bits,
    )?;
    for root in &certificate.window.roots {
        replay_root(&source, root, Some(&certificate.interval_newton))?;
        let (lower, upper) = exact_root_bounds(root)?;
        let window_lower = source.poles()[certificate.first_pole]
            .upper()
            .to_rational()
            .context("finite first pole")?;
        let window_upper = source.poles()[certificate.last_pole]
            .lower()
            .to_rational()
            .context("finite last pole")?;
        if lower <= window_lower || upper >= window_upper {
            bail!("production root enclosure leaves the replayed pole window");
        }
    }
    if !reconcile_complete_window(&certificate.window.roots, &replay.window.count)?.complete {
        bail!("production first-positive CCM root certificates do not reconcile with the replayed count");
    }
    replay.window.roots.clone_from(&certificate.window.roots);
    // Schema 2 always retained a following span; numerical replay is unchanged.
    replay.schema_version = certificate.schema_version;
    if reconciliation_matches_replay(
        &certificate.window.reconciliation,
        &replay.window.reconciliation,
    ) {
        replay
            .window
            .reconciliation
            .reason
            .clone_from(&certificate.window.reconciliation.reason);
    }
    if &replay != certificate {
        bail!("production first-positive CCM certificate does not replay from its source");
    }
    Ok(())
}

#[cfg(feature = "arb")]
fn parse_discovery_boundary(text: &str, precision_bits: u32) -> Result<Rational> {
    boundary::source_budget(1, precision_bits)?;
    boundary::decimal(text)
}

#[cfg(feature = "arb")]
fn cumulative_positive_count(
    source: &CertifiedSecularFunction,
    zero_pole: usize,
    boundary_pole: usize,
) -> Result<usize> {
    if boundary_pole == zero_pole {
        return Ok(0);
    }
    Ok(source
        .exact_flint_numerator_count_between_poles(zero_pole, boundary_pole)?
        .certified_root_count)
}

/// Discover an independently indexed positive root prefix, index range, or
/// height window. The only inputs are the finite CCM source and the requested
/// target. Exact cumulative finite-source counts assign ordinals before any
/// optional comparison with an external zero dataset.
#[cfg(feature = "arb")]
pub fn certify_production_independent_ccm_roots(
    weights: &[Float],
    integer_cutoff_c: u64,
    modes: usize,
    target: &IndependentCcmRootTarget,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
) -> Result<ProductionIndependentCcmRootCertificate> {
    boundary::shape(modes, weights.len(), precision_bits)?;
    if integer_cutoff_c <= 1
        || modes == 0
        || weights.len() != 2 * modes + 1
        || precision_bits <= 64
        || isolation_bits < 16
        || isolation_bits >= precision_bits
    {
        bail!("production independent CCM request is invalid");
    }
    let source = CertifiedSecularFunction::from_integer_ccm_state(
        integer_cutoff_c,
        modes,
        weights,
        precision_bits,
    )?;
    certify_independent_with_source(
        &source,
        weights,
        &integer_cutoff_c.to_string(),
        modes,
        target,
        precision_bits,
        isolation_bits,
        interval_newton,
        CountRoute::for_source(&source),
    )
}

/// Certify an independently indexed root target for an exact decimal cutoff,
/// which may be fractional. The pole geometry is the one CCM refinement uses
/// for that declared decimal; integer text gives the integer certificate.
#[cfg(feature = "arb")]
#[allow(clippy::too_many_arguments)]
pub fn certify_production_independent_ccm_roots_at_cutoff(
    weights: &[Float],
    cutoff: &str,
    modes: usize,
    target: &IndependentCcmRootTarget,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
) -> Result<ProductionIndependentCcmRootCertificate> {
    let source = independent_source(weights, cutoff, modes, precision_bits, isolation_bits)?;
    certify_independent_with_source(
        &source,
        weights,
        cutoff,
        modes,
        target,
        precision_bits,
        isolation_bits,
        interval_newton,
        CountRoute::for_source(&source),
    )
}

/// Explicit narrow-box proof policy with the historical exact pole-window
/// ordinal count. Only the requested counted window receives Newton witnesses;
/// roots outside the positive pole span still require the complete-positive API.
#[cfg(feature = "arb")]
#[allow(clippy::too_many_arguments)]
pub fn certify_production_independent_ccm_roots_tight_at_cutoff(
    weights: &[Float],
    cutoff: &str,
    modes: usize,
    target: &IndependentCcmRootTarget,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
) -> Result<ProductionIndependentCcmRootCertificate> {
    let source = independent_source(weights, cutoff, modes, precision_bits, isolation_bits)?;
    certify_independent_with_source(
        &source,
        weights,
        cutoff,
        modes,
        target,
        precision_bits,
        isolation_bits,
        interval_newton,
        CountRoute::ExactFlintTight,
    )
}

/// Integer floor of an exact decimal cutoff greater than one: the prime cutoff.
fn cutoff_floor(cutoff: &str) -> Result<u64> {
    let value = boundary::decimal(cutoff)?;
    if value <= 1 {
        bail!("CCM cutoff must be an exact decimal greater than one");
    }
    rug::Integer::from(value.floor_ref())
        .to_u64()
        .context("CCM cutoff floor exceeds the supported range")
}

/// Root-by-root outcome of certifying an ordinal range: certified pieces plus
/// the reason each remaining ordinal could not be certified. Numerical
/// limitations never discard the pieces that did certify.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialIndependentCcmRootCertification {
    pub first_index: usize,
    pub last_index: usize,
    /// Exact count of positive roots inside the positive pole range, when
    /// that count resolved. Ordinals beyond it are outside certification reach.
    pub available_positive_roots: Option<usize>,
    /// Whole-source limitation that prevented any certification, if any.
    pub source_limitation: Option<String>,
    /// Disjoint independently replayable certificates, ordered by ordinal.
    pub certificates: Vec<ProductionIndependentCcmRootCertificate>,
    /// Ordinal -> reason for every requested ordinal without a certificate.
    pub uncertified: std::collections::BTreeMap<usize, String>,
}

/// Certify every certifiable ordinal in `first..=last`. The whole range is
/// tried first, so a fully certifiable request yields the same single
/// certificate as `certify_production_independent_ccm_roots_at_cutoff`.
/// On failure the range is bisected; an ordinal that fails alone, or lies
/// beyond the exact positive root count, is recorded with its reason.
#[cfg(feature = "arb")]
#[allow(clippy::too_many_arguments)]
pub fn certify_production_independent_ccm_roots_partially(
    weights: &[Float],
    cutoff: &str,
    modes: usize,
    first: usize,
    last: usize,
    whole_range_target: &IndependentCcmRootTarget,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
) -> Result<PartialIndependentCcmRootCertification> {
    certify_partial_scope(
        weights,
        cutoff,
        modes,
        PartialRootScope::Ordinals {
            first,
            last,
            target: whole_range_target,
        },
        precision_bits,
        isolation_bits,
        interval_newton,
    )
}

#[cfg(feature = "arb")]
pub(super) enum PartialRootScope<'a> {
    Ordinals {
        first: usize,
        last: usize,
        target: &'a IndependentCcmRootTarget,
    },
    /// Count through the first positive pole at or above this retained point.
    /// Beyond the final pole count all positive movable roots instead.
    /// Membership in the resulting enclosures is checked separately.
    ThroughPoint(&'a Float),
}

#[cfg(feature = "arb")]
pub(super) fn certify_partial_scope(
    weights: &[Float],
    cutoff: &str,
    modes: usize,
    scope: PartialRootScope<'_>,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
) -> Result<PartialIndependentCcmRootCertification> {
    let (first, last) = match scope {
        PartialRootScope::Ordinals { first, last, .. } => (first, last),
        PartialRootScope::ThroughPoint(_) => (1, 1),
    };
    if first == 0 || first > last {
        bail!("partial CCM certification requires 1 <= first <= last");
    }
    let mut result = PartialIndependentCcmRootCertification {
        first_index: first,
        last_index: last,
        available_positive_roots: None,
        source_limitation: None,
        certificates: Vec::new(),
        uncertified: std::collections::BTreeMap::new(),
    };
    let limited = |result: &mut PartialIndependentCcmRootCertification, reason: String| {
        for ordinal in first..=last {
            result.uncertified.insert(ordinal, reason.clone());
        }
        result.source_limitation = Some(reason);
    };
    let source = match independent_source(weights, cutoff, modes, precision_bits, isolation_bits) {
        Ok(source) => source,
        Err(error) => {
            limited(&mut result, format!("finite secular source: {error:#}"));
            return Ok(result);
        }
    };
    let route = CountRoute::for_source(&source);
    let maximum_pole = 2 * modes;
    let (boundary, needed) = match scope {
        PartialRootScope::Ordinals { .. } => (maximum_pole, last),
        PartialRootScope::ThroughPoint(point) => {
            let height = point
                .to_rational()
                .context("expected a finite reference-seeded point")?;
            let poles = source.point_poles()?;
            if height > poles[maximum_pole] {
                // The last pole is not a root bound. A reference point selects
                // the scope only, never an isolation seed or a claimed rank.
                match complete_positive::certify_with_source(
                    &source,
                    weights,
                    cutoff,
                    modes,
                    None,
                    precision_bits,
                    isolation_bits,
                    interval_newton,
                ) {
                    Ok(certificate) => {
                        let count = certificate.window.count.certified_root_count;
                        result.last_index = count;
                        result.available_positive_roots = Some(count);
                        result.certificates.push(certificate);
                    }
                    Err(error) => {
                        limited(&mut result, format!("complete positive census: {error:#}"))
                    }
                }
                return Ok(result);
            }
            (
                poles
                    .partition_point(|pole| pole < &height)
                    .clamp(modes, maximum_pole),
                usize::MAX,
            )
        }
    };
    let beyond_reason = |count| {
        if boundary == maximum_pole {
            format!("ordinal beyond the {count} positive roots inside the positive pole range")
        } else {
            format!("ordinal beyond the {count} positive roots counted through the bounding pole")
        }
    };
    let (available, beyond) = match route {
        CountRoute::ExactFlint | CountRoute::ExactFlintTight => {
            match cumulative_positive_count(&source, modes, boundary) {
                Ok(count) => {
                    result.available_positive_roots = (boundary == maximum_pole).then_some(count);
                    (count, beyond_reason(count))
                }
                Err(error) => {
                    limited(&mut result, format!("exact positive root count: {error:#}"));
                    return Ok(result);
                }
            }
        }
        // The census counts only as far as the requested ordinals; the total
        // is recorded only when every positive gap was counted.
        CountRoute::PoleGap => {
            let (counts, stopped) = pole_gap_prefix(&source, modes, boundary, needed);
            let reached = *counts.last().expect("nonempty census counts");
            let reason = match stopped {
                Some(error) => {
                    format!("pole-gap census stopped after {reached} positive roots: {error:#}")
                }
                None => {
                    if boundary == maximum_pole && reached < needed {
                        result.available_positive_roots = Some(reached);
                    }
                    beyond_reason(reached)
                }
            };
            (reached, reason)
        }
    };
    let prefix = IndependentCcmRootTarget::Prefix {
        count: available.max(1),
    };
    let (last, whole_range_target) = match scope {
        PartialRootScope::Ordinals { target, .. } => (last, target),
        PartialRootScope::ThroughPoint(_) => (available.max(1), &prefix),
    };
    result.last_index = last;
    for ordinal in first.max(available + 1)..=last {
        result.uncertified.insert(ordinal, beyond.clone());
    }
    if first > available {
        return Ok(result);
    }
    let reachable_last = last.min(available);
    let whole = (reachable_last == last).then_some(whole_range_target);
    let attempt = |low: usize, high: usize, target: Option<&IndependentCcmRootTarget>| {
        let range = IndependentCcmRootTarget::IndexRange {
            first: low,
            last: high,
        };
        certify_independent_with_source(
            &source,
            weights,
            cutoff,
            modes,
            target.unwrap_or(&range),
            precision_bits,
            isolation_bits,
            interval_newton,
            route,
        )
    };
    // Full bisection: a failure is isolated down to single ordinals, so every
    // certifiable ordinal is certified even when a neighbor is not. A
    // systematic failure therefore costs about 2n attempts; that is the price
    // of never discarding a certifiable root.
    let mut pending = vec![(first, reachable_last, whole)];
    while let Some((low, high, target)) = pending.pop() {
        match attempt(low, high, target) {
            Ok(certificate) => result.certificates.push(certificate),
            Err(error) if low == high => {
                result.uncertified.insert(low, format!("{error:#}"));
            }
            Err(_) => {
                let middle = low + (high - low) / 2;
                pending.push((middle + 1, high, None));
                pending.push((low, middle, None));
            }
        }
    }
    result
        .certificates
        .sort_by_key(|certificate| certificate.first_selected_positive_index);
    Ok(result)
}

#[cfg(feature = "arb")]
fn independent_source(
    weights: &[Float],
    cutoff: &str,
    modes: usize,
    precision_bits: u32,
    isolation_bits: u32,
) -> Result<CertifiedSecularFunction> {
    boundary::shape(modes, weights.len(), precision_bits)?;
    if modes == 0
        || weights.len() != 2 * modes + 1
        || precision_bits <= 64
        || isolation_bits < 16
        || isolation_bits >= precision_bits
    {
        bail!("production independent CCM request is invalid");
    }
    CertifiedSecularFunction::from_ccm_cutoff_state(cutoff, modes, weights, precision_bits)
}

#[cfg(feature = "arb")]
#[allow(clippy::too_many_arguments)]
fn certify_independent_with_source(
    source: &CertifiedSecularFunction,
    weights: &[Float],
    cutoff: &str,
    modes: usize,
    target: &IndependentCcmRootTarget,
    precision_bits: u32,
    isolation_bits: u32,
    interval_newton: &IntervalNewtonOptions,
    route: CountRoute,
) -> Result<ProductionIndependentCcmRootCertificate> {
    let poles = match route {
        CountRoute::ExactFlint | CountRoute::ExactFlintTight => {
            source.exact_numerator_data()?.0.clone()
        }
        CountRoute::PoleGap => source.point_poles()?,
    };
    let zero_pole = modes;
    let maximum_pole = 2 * modes;

    let (lower_bound, upper_bound, roots_before, selected_offset, selected_count, first_index) =
        match target {
            IndependentCcmRootTarget::Prefix { count } => {
                if *count == 0 {
                    bail!("independent CCM prefix count must be positive");
                }
                let requested = IndependentCcmRootTarget::IndexRange {
                    first: 1,
                    last: *count,
                };
                let certificate = certify_independent_with_source(
                    source,
                    weights,
                    cutoff,
                    modes,
                    &requested,
                    precision_bits,
                    isolation_bits,
                    interval_newton,
                    route,
                )?;
                return Ok(ProductionIndependentCcmRootCertificate {
                    target: target.clone(),
                    ..certificate
                });
            }
            IndependentCcmRootTarget::IndexRange { first, last } => {
                if *first == 0 || first > last {
                    bail!("independent CCM positive indices require 1 <= first <= last");
                }
                let (first_boundary, last_boundary, before) = match route {
                    CountRoute::ExactFlint | CountRoute::ExactFlintTight => {
                        let available = cumulative_positive_count(source, zero_pole, maximum_pole)?;
                        if *last > available {
                            bail!(
                                "finite CCM source has only {available} positive roots inside its positive pole range; requested index {last}"
                            );
                        }

                        // Largest pole boundary with a cumulative count below `first`.
                        let mut low = zero_pole;
                        let mut high = maximum_pole;
                        while high - low > 1 {
                            let middle = low + (high - low) / 2;
                            if cumulative_positive_count(source, zero_pole, middle)? < *first {
                                low = middle;
                            } else {
                                high = middle;
                            }
                        }
                        let first_boundary = low;
                        let before = cumulative_positive_count(source, zero_pole, first_boundary)?;

                        // Smallest pole boundary whose cumulative count reaches `last`.
                        let mut low = first_boundary;
                        let mut high = maximum_pole;
                        while high - low > 1 {
                            let middle = low + (high - low) / 2;
                            if cumulative_positive_count(source, zero_pole, middle)? >= *last {
                                high = middle;
                            } else {
                                low = middle;
                            }
                        }
                        let last_boundary = high;
                        (first_boundary, last_boundary, before)
                    }
                    CountRoute::PoleGap => {
                        // counts[k]: roots strictly between poles zero and zero + k.
                        let (counts, stopped) =
                            pole_gap_prefix(source, zero_pole, maximum_pole, *last);
                        let reached = *counts.last().expect("nonempty census counts");
                        if reached < *last {
                            match stopped {
                                Some(error) => {
                                    return Err(error.context(format!(
                                        "pole-gap census stopped after {reached} positive roots; requested index {last}"
                                    )))
                                }
                                None => bail!(
                                    "finite CCM source has only {reached} positive roots inside its positive pole range; requested index {last}"
                                ),
                            }
                        }
                        let first_offset = counts
                            .iter()
                            .rposition(|&count| count < *first)
                            .expect("counts start at zero");
                        let last_offset = counts
                            .iter()
                            .position(|&count| count >= *last)
                            .expect("requested count reached");
                        (
                            zero_pole + first_offset,
                            zero_pole + last_offset,
                            counts[first_offset],
                        )
                    }
                };
                (
                    poles[first_boundary].clone(),
                    poles[last_boundary].clone(),
                    before,
                    *first - 1 - before,
                    *last - *first + 1,
                    Some(*first),
                )
            }
            IndependentCcmRootTarget::PositiveHeightWindow { lower, upper } => {
                let lower = parse_discovery_boundary(lower, precision_bits)?;
                let upper = parse_discovery_boundary(upper, precision_bits)?;
                if lower <= 0 || lower >= upper || upper > poles[maximum_pole] {
                    bail!(
                        "positive CCM height window requires 0 < lower < upper <= largest positive pole"
                    );
                }
                let count_in = |a: &Rational, b: &Rational| -> Result<usize> {
                    Ok(match route {
                        CountRoute::ExactFlint | CountRoute::ExactFlintTight => {
                            source
                                .exact_flint_numerator_count_in_window(a, b)?
                                .certified_root_count
                        }
                        CountRoute::PoleGap => source.census_window(a, b)?.len(),
                    })
                };
                let before = count_in(&poles[zero_pole], &lower)?;
                let selected = count_in(&lower, &upper)?;
                if selected == 0 {
                    bail!("independent CCM height window contains no finite-source roots");
                }
                (lower, upper, before, 0, selected, Some(before + 1))
            }
        };

    let window = match route {
        CountRoute::ExactFlintTight => complete_positive::certify_tight_window(
            source,
            &lower_bound,
            &upper_bound,
            isolation_bits,
            interval_newton,
        )?,
        CountRoute::ExactFlint => source.certify_flint_numerator_rational_window(
            &lower_bound,
            &upper_bound,
            isolation_bits,
            interval_newton,
        )?,
        CountRoute::PoleGap => source.certify_pole_gap_window(
            &lower_bound,
            &upper_bound,
            isolation_bits,
            interval_newton,
        )?,
    };
    let (discovery_method, count_method) = route.methods();
    if selected_offset
        .checked_add(selected_count)
        .is_none_or(|end| end > window.roots.len())
    {
        bail!("independent CCM target is not contained in its certified root window");
    }
    let last_index = first_index.and_then(|first| first.checked_add(selected_count - 1));
    let source_weights = weights
        .iter()
        .map(|weight| serialize_float(&Float::with_val(precision_bits, weight), precision_bits))
        .collect::<Vec<_>>();
    let integer_cutoff_c = cutoff_floor(cutoff)?;
    let lambda_squared_decimal =
        (cutoff != integer_cutoff_c.to_string()).then(|| cutoff.to_owned());
    Ok(ProductionIndependentCcmRootCertificate {
        schema_version: 2,
        integer_cutoff_c,
        lambda_squared_decimal,
        modes,
        precision_bits,
        isolation_bits,
        interval_newton: interval_newton.clone(),
        target: target.clone(),
        lower_bound: lower_bound.to_string(),
        upper_bound: upper_bound.to_string(),
        positive_roots_before_window: roots_before,
        selected_root_offset: selected_offset,
        selected_root_count: selected_count,
        first_selected_positive_index: first_index,
        last_selected_positive_index: last_index,
        source_weights_digest: weights_digest(&source_weights)?,
        source_certification_scope: FiniteSourceCertificationScope::ExactStoredPointSource,
        source_weights,
        window,
        reference_seeds_used: false,
        discovery_method: discovery_method.to_owned(),
        count_method: count_method.to_owned(),
        finite_model_statement: "certified independently indexed roots of one finite production CCM secular source; external zeta-zero data did not seed, bound, count, or alter discovery"
            .to_owned(),
    })
}

#[cfg(feature = "arb")]
pub fn verify_production_independent_ccm_root_certificate(
    certificate: &ProductionIndependentCcmRootCertificate,
) -> Result<()> {
    validate_production_independent_ccm_root_certificate_structure(certificate)?;
    boundary::shape(
        certificate.modes,
        certificate.source_weights.len(),
        certificate.precision_bits,
    )?;
    if certificate.schema_version != 2
        || certificate.reference_seeds_used
        || certificate.source_weights.len() != 2 * certificate.modes + 1
        || !certificate.source_weights_digest.validate()
        || certificate.source_weights_digest != weights_digest(&certificate.source_weights)?
        || certificate.source_certification_scope
            != FiniteSourceCertificationScope::ExactStoredPointSource
        || certificate.selected_root_count == 0
    {
        bail!("production independent CCM certificate identity is invalid");
    }
    let weights = certificate
        .source_weights
        .iter()
        .map(|weight| parse_endpoint(weight, certificate.precision_bits))
        .collect::<Result<Vec<_>>>()?;
    let source = independent_source(
        &weights,
        &certificate.cutoff_text(),
        certificate.modes,
        certificate.precision_bits,
        certificate.isolation_bits,
    )?;
    let mut replay =
        if is_complete_positive_route(&certificate.discovery_method, &certificate.count_method) {
            complete_positive::certify_with_source(
                &source,
                &weights,
                &certificate.cutoff_text(),
                certificate.modes,
                Some(&certificate.target),
                certificate.precision_bits,
                certificate.isolation_bits,
                &certificate.interval_newton,
            )?
        } else {
            let route =
                CountRoute::from_methods(&certificate.discovery_method, &certificate.count_method)?;
            certify_independent_with_source(
                &source,
                &weights,
                &certificate.cutoff_text(),
                certificate.modes,
                &certificate.target,
                certificate.precision_bits,
                certificate.isolation_bits,
                &certificate.interval_newton,
                route,
            )?
        };
    replay.window.roots.clone_from(&certificate.window.roots);
    // Schema 2 always retained a following span; numerical replay is unchanged.
    replay.schema_version = certificate.schema_version;
    if reconciliation_matches_replay(
        &certificate.window.reconciliation,
        &replay.window.reconciliation,
    ) {
        replay
            .window
            .reconciliation
            .reason
            .clone_from(&certificate.window.reconciliation.reason);
    }
    if &replay != certificate {
        bail!("production independent CCM certificate does not replay from its source");
    }
    Ok(())
}

fn certified_decimal_digits(root: &IntervalRootCertificate) -> Result<u32> {
    let (lower, upper) = exact_root_bounds(root)?;
    let mut width = Float::with_val_round(root.precision_bits, upper - lower, Round::Up).0;
    if width.is_zero() {
        return Ok(100_000);
    }
    if !width.is_finite() || width < 0 {
        bail!("certified CCM root enclosure must have nonnegative width");
    }
    let mut digits = 0_u32;
    while width <= 1 && digits < 100_000 {
        width.mul_assign_round(10, Round::Up);
        if width <= 1 {
            digits += 1;
        }
    }
    Ok(digits)
}

/// Convert a verified finite-root certificate into the fixed publication dataset
/// row. Digit counts are conservative: directed arithmetic may undercount at
/// a rounding boundary, but cannot round an excessive width into acceptance.
/// Accuracy is measured from certified enclosure widths, never from a
/// post-discovery reference comparison.
pub fn first_positive_certificate_convergence_row(
    sequence_index: u64,
    certificate: &FirstPositiveCcmRootCertificate,
) -> Result<ConvergenceTableRow> {
    if sequence_index == 0 {
        bail!("CCM convergence sequence indices are one-based");
    }
    verify_first_positive_ccm_root_certificate(certificate)?;
    let digits = certificate
        .roots
        .iter()
        .map(certified_decimal_digits)
        .collect::<Result<Vec<_>>>()?;
    let minimum = digits.iter().copied().min().unwrap_or(0);
    let mut ordered = digits.clone();
    ordered.sort_unstable();
    let middle = ordered.len() / 2;
    let median = if ordered.len() % 2 == 1 {
        ordered[middle].to_string()
    } else {
        let sum = u64::from(ordered[middle - 1]) + u64::from(ordered[middle]);
        if sum % 2 == 0 {
            (sum / 2).to_string()
        } else {
            format!("{}.5", sum / 2)
        }
    };
    let index_penalty = i64::from(digits[0]) - i64::from(digits[digits.len() - 1]);
    Ok(ConvergenceTableRow {
        sequence_index,
        lambda_squared: certificate.integer_cutoff_c.to_string(),
        n_modes: certificate.modes as u64,
        precision_bits: u64::from(certificate.precision_bits),
        root_count: certificate.requested_roots as u64,
        minimum_accuracy_digits: minimum.to_string(),
        median_accuracy_digits: median,
        index_penalty_digits: index_penalty.to_string(),
        completion_status: "certified_stored_point_source".to_owned(),
        accuracy_scope: "exact_stored_point_secular_source".to_owned(),
        source_weights_digest: Some(certificate.source_weights_digest.0.clone()),
    })
}

fn first_positive_certificate_digest(
    certificate: &FirstPositiveCcmRootCertificate,
) -> Result<ContentDigest> {
    verify_first_positive_ccm_root_certificate(certificate)?;
    Ok(ContentDigest::sha256_json(certificate)?)
}

fn measured_agreement_digits(error: &Float, precision_bits: u32) -> u32 {
    if error == &0 {
        return ((precision_bits as f64) * std::f64::consts::LOG10_2).floor() as u32;
    }
    let mut scaled = Float::with_val_round(precision_bits, error, Round::Up).0;
    let mut digits = 0_u32;
    while scaled <= 1 && digits < 100_000 {
        scaled.mul_assign_round(10, Round::Up);
        if scaled <= 1 {
            digits += 1;
        }
    }
    digits
}

/// Compare only after reference-free discovery has produced and verified a
/// complete certificate. The reference dataset cannot alter root order,
/// enclosures, counts, or discovery provenance.
pub fn compare_first_positive_roots_to_references(
    certificate: &FirstPositiveCcmRootCertificate,
    references: &ReferenceZeroDataset,
) -> Result<PostDiscoveryReferenceComparison> {
    verify_first_positive_ccm_root_certificate(certificate)?;
    references.validate()?;
    if references.positive_ordinates.len() < certificate.requested_roots {
        bail!("reference-zero dataset does not cover the certified root window");
    }
    let records = certificate
        .roots
        .iter()
        .zip(&references.positive_ordinates)
        .enumerate()
        .map(|(offset, (root, reference))| {
            reference_comparison_record(root, reference, references.precision_bits, offset + 1)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PostDiscoveryReferenceComparison {
        schema_version: 2,
        root_certificate_digest: first_positive_certificate_digest(certificate)?,
        source_weights_digest: certificate.source_weights_digest.clone(),
        reference_dataset_digest: references.dataset_digest.clone(),
        reference_influenced_discovery: false,
        records,
        finite_comparison_statement: "post-discovery comparison of finite CCM roots with an external reference dataset; references did not seed or alter discovery"
            .to_owned(),
    })
}

pub fn verify_post_discovery_reference_comparison(
    comparison: &PostDiscoveryReferenceComparison,
    certificate: &FirstPositiveCcmRootCertificate,
    references: &ReferenceZeroDataset,
) -> Result<()> {
    let replay = compare_first_positive_roots_to_references(certificate, references)?;
    if comparison.schema_version != 2
        || comparison.reference_influenced_discovery
        || comparison.records.len() != certificate.requested_roots
        || &replay != comparison
    {
        bail!("post-discovery reference comparison does not match replayed evidence");
    }
    Ok(())
}

/// Compare a verified production mixed-sign certificate with external
/// reference ordinates only after reference-free discovery and counting have
/// completed. The comparison cannot alter any certificate field.
#[cfg(feature = "arb")]
pub fn compare_production_first_positive_roots_to_references(
    certificate: &ProductionFirstPositiveCcmRootCertificate,
    references: &ReferenceZeroDataset,
) -> Result<PostDiscoveryReferenceComparison> {
    verify_production_first_positive_ccm_root_certificate(certificate)?;
    references.validate()?;
    if references.positive_ordinates.len() < certificate.requested_roots {
        bail!("reference-zero dataset does not cover the production root window");
    }
    let records = certificate
        .window
        .roots
        .iter()
        .zip(&references.positive_ordinates)
        .enumerate()
        .map(|(offset, (root, reference))| {
            reference_comparison_record(root, reference, references.precision_bits, offset + 1)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PostDiscoveryReferenceComparison {
        schema_version: 2,
        root_certificate_digest: ContentDigest::sha256_json(certificate)?,
        source_weights_digest: certificate.source_weights_digest.clone(),
        reference_dataset_digest: references.dataset_digest.clone(),
        reference_influenced_discovery: false,
        records,
        finite_comparison_statement: "post-discovery comparison of a finite production CCM root prefix with an external reference dataset; references did not seed, bound, count, or alter discovery"
            .to_owned(),
    })
}

#[cfg(feature = "arb")]
pub fn verify_production_post_discovery_reference_comparison(
    comparison: &PostDiscoveryReferenceComparison,
    certificate: &ProductionFirstPositiveCcmRootCertificate,
    references: &ReferenceZeroDataset,
) -> Result<()> {
    let replay = compare_production_first_positive_roots_to_references(certificate, references)?;
    if comparison.schema_version != 2
        || comparison.reference_influenced_discovery
        || comparison.records.len() != certificate.requested_roots
        || &replay != comparison
    {
        bail!("production post-discovery comparison does not match replayed evidence");
    }
    Ok(())
}

/// Attach external reference ordinates to an independently indexed production
/// window only after its exact count and root isolation replay successfully.
#[cfg(feature = "arb")]
pub fn compare_production_independent_roots_to_references(
    certificate: &ProductionIndependentCcmRootCertificate,
    references: &ReferenceZeroDataset,
) -> Result<PostDiscoveryReferenceComparison> {
    verify_production_independent_ccm_root_certificate(certificate)?;
    references.validate()?;
    let first = certificate
        .first_selected_positive_index
        .context("independent production comparison requires positive root indices")?;
    let last = certificate
        .last_selected_positive_index
        .context("independent production comparison requires positive root indices")?;
    if references.positive_ordinates.len() < last {
        bail!("reference-zero dataset does not cover the independent production window");
    }
    let records = certificate
        .try_selected_roots()?
        .iter()
        .zip(&references.positive_ordinates[first - 1..last])
        .enumerate()
        .map(|(offset, (root, reference))| {
            reference_comparison_record(root, reference, references.precision_bits, first + offset)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PostDiscoveryReferenceComparison {
        schema_version: 2,
        root_certificate_digest: ContentDigest::sha256_json(certificate)?,
        source_weights_digest: certificate.source_weights_digest.clone(),
        reference_dataset_digest: references.dataset_digest.clone(),
        reference_influenced_discovery: false,
        records,
        finite_comparison_statement: "post-discovery comparison of an independently indexed finite production CCM root window; references did not seed, bound, count, or alter discovery"
            .to_owned(),
    })
}

#[cfg(feature = "arb")]
pub fn verify_production_independent_post_discovery_comparison(
    comparison: &PostDiscoveryReferenceComparison,
    certificate: &ProductionIndependentCcmRootCertificate,
    references: &ReferenceZeroDataset,
) -> Result<()> {
    let replay = compare_production_independent_roots_to_references(certificate, references)?;
    if comparison.reference_influenced_discovery || &replay != comparison {
        bail!("independent production post-discovery comparison does not replay");
    }
    Ok(())
}

fn parse_endpoint(text: &str, precision: u32) -> Result<Float> {
    if !(32..=1_000_000).contains(&precision) {
        bail!("certified endpoint precision must be in 32..=1000000");
    }
    if text.len() > 1_048_576 {
        bail!("certified scalar exceeds input budget");
    }
    let literal = xc_core::DecimalLiteral::new(text)?;
    let parsed = Float::parse(text).context("parse certified root endpoint")?;
    let value = Float::with_val(precision, parsed);
    if !value.is_finite() || (value.is_zero() && literal.canonical()?.as_str() != "0") {
        bail!("certified endpoint is outside the finite MPFR range");
    }
    Ok(value)
}

fn exact_root_bounds(root: &IntervalRootCertificate) -> Result<(Rational, Rational)> {
    if !(32..=1_000_000).contains(&root.precision_bits) {
        bail!("invalid certified root precision");
    }
    let pair = match (root.schema_version, root.endpoint_encoding) {
        (1, IntervalRootEndpointEncoding::StoredBinaryNearestV1) => {
            let lower = parse_endpoint(&root.lower, root.precision_bits)?;
            let upper = parse_endpoint(&root.upper, root.precision_bits)?;
            boundary::rational_point_vector_budget([&lower, &upper].into_iter())?;
            (
                lower.to_rational().context("finite root lower bound")?,
                upper.to_rational().context("finite root upper bound")?,
            )
        }
        (2, IntervalRootEndpointEncoding::OutwardDecimalV2) => (
            boundary::decimal(&root.lower)?,
            boundary::decimal(&root.upper)?,
        ),
        _ => bail!("unsupported certified root endpoint schema"),
    };
    if pair.0 > pair.1 {
        bail!("certified root endpoints are reversed");
    }
    Ok(pair)
}

fn decoded_root_interval(root: &IntervalRootCertificate) -> Result<MpfrInterval> {
    let (lower, upper) = exact_root_bounds(root)?;
    Ok(MpfrInterval::new(
        Float::with_val_round(root.precision_bits, lower, Round::Down).0,
        Float::with_val_round(root.precision_bits, upper, Round::Up).0,
    )?)
}

fn replay_root(
    source: &CertifiedSecularFunction,
    root: &IntervalRootCertificate,
    options: Option<&IntervalNewtonOptions>,
) -> Result<()> {
    if root.precision_bits < source.precision_bits()
        || root.precision_bits > source.precision_bits().saturating_add(4096).min(1_000_000)
        || root.status != IntervalRootStatus::CertifiedUnique
        || !root.uniqueness_witnessed
    {
        bail!("finite secular root has invalid proof precision or uniqueness status");
    }
    let (lower, upper) = exact_root_bounds(root)?;
    if lower > upper {
        bail!("finite secular root proof endpoints are reversed");
    }
    if let Some(options) = options {
        options.validate(root.precision_bits)?;
        if upper.clone() - lower.clone() > boundary::decimal(options.width_tolerance.as_str())? {
            bail!("finite secular root enclosure exceeds its recorded width tolerance");
        }
    }
    let promoted = source.with_precision(root.precision_bits)?;
    let enclosure = decoded_root_interval(root)?;
    if promoted.overlaps_pole(&enclosure) {
        bail!("finite secular root enclosure overlaps a pole");
    }
    if root.schema_version == 2 {
        if !verify_interval_root_certificate_hp(&promoted, root)? {
            bail!("finite secular root witness does not replay");
        }
    } else {
        if root.uniqueness_witness.is_some() {
            bail!("legacy finite root carries incompatible witness metadata");
        }
        let derivative = promoted.derivative_interval(&enclosure)?;
        if derivative.contains_zero() {
            bail!("finite secular root derivative includes zero");
        }
        let midpoint = enclosure.midpoint_point();
        let image = midpoint.sub(&promoted.evaluate_interval(&midpoint)?.div(&derivative)?);
        if !image.is_interior_subset_of(&enclosure) {
            bail!("finite secular root strict Newton inclusion does not replay");
        }
    }
    Ok(())
}

fn reference_comparison_record(
    root: &IntervalRootCertificate,
    reference: &str,
    reference_precision: u32,
    positive_index: usize,
) -> Result<RootReferenceComparisonRecord> {
    let precision = root.precision_bits.max(reference_precision);
    let enclosure = decoded_root_interval(root)?.with_precision(precision)?;
    let reference_value = parse_endpoint(reference, reference_precision)?;
    let midpoint = enclosure.midpoint_point();
    let (high, low) = if midpoint.lower() >= &reference_value {
        (midpoint.lower(), &reference_value)
    } else {
        (&reference_value, midpoint.lower())
    };
    let error = Float::with_val_round(precision, high - low, Round::Up).0;
    if !error.is_finite() {
        bail!("reference midpoint difference exceeds the finite MPFR range");
    }
    Ok(RootReferenceComparisonRecord {
        positive_index,
        enclosure_lower: root.lower.clone(),
        enclosure_upper: root.upper.clone(),
        reference_ordinate: reference.to_owned(),
        absolute_midpoint_error: serialize_float(&error, precision),
        measured_agreement_digits: measured_agreement_digits(&error, precision),
        reference_inside_enclosure: {
            let (lower, upper) = exact_root_bounds(root)?;
            let reference = reference_value
                .to_rational()
                .context("finite reference point")?;
            reference >= lower && reference <= upper
        },
    })
}

/// Check the structure, ordering and count agreement of supplied certificates.
/// This does not replay their source mathematics: uniqueness and the independent
/// count remain caller-supplied premises. Every stored enclosure must be valid.
pub fn reconcile_complete_window(
    roots: &[IntervalRootCertificate],
    count: &SecularCountCertificate,
) -> Result<RootCountReconciliation> {
    let all_unique = roots.iter().all(|root| {
        root.status == IntervalRootStatus::CertifiedUnique && root.uniqueness_witnessed
    });
    let enclosures = roots
        .iter()
        .map(exact_root_bounds)
        .collect::<Result<Vec<_>>>()?;
    let ordered_and_disjoint = enclosures.windows(2).all(|pair| pair[0].1 < pair[1].0);
    let counts_agree = roots.len() == count.certified_root_count;
    let complete = all_unique && ordered_and_disjoint && counts_agree;
    Ok(RootCountReconciliation {
        complete,
        isolated_root_count: roots.len(),
        independently_counted_roots: count.certified_root_count,
        ordered_and_disjoint,
        reason: if complete {
            "all supplied roots are individually certified unique, their enclosures are ordered and disjoint, and their count matches the supplied independent count".to_owned()
        } else if !all_unique {
            "at least one isolated candidate lacks a uniqueness certificate".to_owned()
        } else if !ordered_and_disjoint {
            "certified root enclosures overlap or are not ordered".to_owned()
        } else {
            "isolated root count differs from the supplied independent count".to_owned()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccm::window::{
        build_ccm_research_sequence, verify_ccm_research_sequence, CcmResearchObservation,
        CcmResearchSequenceOutcome, CcmResearchTarget,
    };
    use xc_core::DecimalLiteral;

    #[test]
    fn outward_root_endpoints_contain_exact_rational_root_and_replay() {
        for precision in [80u32, 128] {
            let poles = [Float::with_val(precision, 0), Float::with_val(precision, 1)];
            let weights = [Float::with_val(precision, 1), Float::with_val(precision, 2)];
            let source =
                CertifiedSecularFunction::from_point_data(&poles, &weights, precision).unwrap();
            let candidate = MpfrInterval::new(
                Float::with_val(precision, Rational::from((1, 4))),
                Float::with_val(precision, Rational::from((1, 2))),
            )
            .unwrap();
            let options = IntervalNewtonOptions {
                width_tolerance: DecimalLiteral::new("1e-20").unwrap(),
                maximum_iterations: 40,
            };
            let certificate = source.isolate(&candidate, &options).unwrap();
            let (lower, upper) = exact_root_bounds(&certificate).unwrap();
            assert!(lower <= Rational::from((1, 3)) && upper >= Rational::from((1, 3)));
            replay_root(&source, &certificate, Some(&options)).unwrap();
            let mut fake = certificate.clone();
            fake.lower = "0.34".into();
            fake.upper = "0.35".into();
            assert!(replay_root(&source, &fake, None).is_err());
        }
    }

    #[cfg(feature = "arb")]
    #[test]
    fn cached_mixed_sign_root_witness_rejects_fabricated_and_widened_boxes() {
        let p = 256;
        let weights = [-1, 1, 4, -4, -5, -2, 2, -2, -1, -4, -5, 3, -1, -1, 3, 2, 4]
            .map(|x| Float::with_val(p, x));
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-50").unwrap(),
            maximum_iterations: 40,
        };
        let certificate = certify_production_independent_ccm_roots(
            &weights,
            13,
            8,
            &IndependentCcmRootTarget::IndexRange { first: 1, last: 3 },
            p,
            40,
            &options,
        )
        .unwrap();
        validate_production_independent_ccm_root_certificate_structure(&certificate).unwrap();
        verify_production_independent_ccm_root_certificate(&certificate).unwrap();
        let mut fake = certificate.clone();
        fake.window.roots[0].lower = "2.5".into();
        fake.window.roots[0].upper = "2.500000000000000000000000000000000000000000000000001".into();
        assert!(validate_production_independent_ccm_root_certificate_structure(&fake).is_err());
        let mut wide = certificate.clone();
        wide.window.roots[0].lower = "1".into();
        wide.window.roots[0].upper = "4.8".into();
        assert!(validate_production_independent_ccm_root_certificate_structure(&wide).is_err());
    }

    #[cfg(feature = "arb")]
    #[test]
    fn height_window_near_root_promotes_proof_without_changing_source() {
        for p in [80u32, 256] {
            let weights = [-1, 1, 4, -4, -5, -2, 2, -2, -1, -4, -5, 3, -1, -1, 3, 2, 4]
                .map(|x| Float::with_val(p, x));
            let options = IntervalNewtonOptions {
                width_tolerance: DecimalLiteral::new("1e-10").unwrap(),
                maximum_iterations: 40,
            };
            let target = IndependentCcmRootTarget::PositiveHeightWindow {
                lower: "3.89006533256502547362763243520353".into(),
                upper: "11.1".into(),
            };
            let certificate =
                certify_production_independent_ccm_roots(&weights, 13, 8, &target, p, 40, &options)
                    .unwrap();
            assert_eq!(certificate.precision_bits, p);
            assert_eq!(certificate.first_selected_positive_index, Some(2));
            validate_production_independent_ccm_root_certificate_structure(&certificate).unwrap();
            verify_production_independent_ccm_root_certificate(&certificate).unwrap();
            if p == 80 {
                assert!(certificate.window.roots[0].precision_bits > p);
            }
        }
    }

    fn synthetic_source(precision: u32) -> CertifiedSecularFunction {
        let poles = [-1, 0, 1]
            .into_iter()
            .map(|value| Float::with_val(precision, value))
            .collect::<Vec<_>>();
        let weights = [1, 1, 1]
            .into_iter()
            .map(|value| Float::with_val(precision, value))
            .collect::<Vec<_>>();
        CertifiedSecularFunction::from_point_data(&poles, &weights, precision).unwrap()
    }

    fn interval(precision: u32, lower: f64, upper: f64) -> MpfrInterval {
        MpfrInterval::new(
            Float::with_val(precision, lower),
            Float::with_val(precision, upper),
        )
        .unwrap()
    }

    #[test]
    fn same_sign_residues_count_roots_without_using_candidates() {
        let source = synthetic_source(192);
        let count = source.monotone_count().unwrap();
        assert_eq!(count.certified_root_count, 2);
        assert_eq!(count.open_intervals_counted, 2);
    }

    #[test]
    fn finite_entire_adapter_evaluates_derivative_and_certifies_contour_count() {
        let entire = synthetic_source(192)
            .normalized_finite_entire_function()
            .unwrap();
        // The normalized numerator is z^2 - 1/3.
        assert_eq!(entire.degree(), 2);
        assert_eq!(
            entire.evaluate_real_exact(&Rational::from((0, 1))).unwrap(),
            Rational::from((-1, 3))
        );
        let one = ComplexRational {
            real: Rational::from((1, 1)),
            imaginary: Rational::from((0, 1)),
        };
        assert_eq!(
            entire.evaluate_derivative_exact(&one).unwrap(),
            ComplexRational {
                real: Rational::from((2, 1)),
                imaginary: Rational::from((0, 1)),
            }
        );
        let rectangle = RationalContourRectangle::new(
            Rational::from((-2, 1)),
            Rational::from((2, 1)),
            Rational::from((-1, 1)),
            Rational::from((1, 1)),
        )
        .unwrap();
        let count = entire.certify_zero_count(rectangle, 20).unwrap();
        assert_eq!(count.zero_count, 2);
        assert!(count.boundary_excludes_zero && count.rigorous);
    }

    #[test]
    fn ccm_constructor_records_centered_pole_geometry() {
        let precision = 128;
        let weights = vec![Float::with_val(precision, 1); 5];
        let source =
            CertifiedSecularFunction::from_integer_ccm_state(5, 2, &weights, precision).unwrap();
        assert_eq!(source.poles().len(), 5);
        assert!(source.poles()[2].contains_zero());
        assert_eq!(
            source
                .monotone_count_between_poles(2, 4)
                .unwrap()
                .certified_root_count,
            2
        );
    }

    #[test]
    fn interval_newton_isolates_and_reconciles_complete_window() {
        let precision = 192;
        let source = synthetic_source(precision);
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-35").unwrap(),
            maximum_iterations: 20,
        };
        let left = source.certify_pole_interval(0, 12, &options).unwrap();
        let right = source.certify_pole_interval(1, 12, &options).unwrap();
        assert_eq!(left.status, IntervalRootStatus::CertifiedUnique);
        assert_eq!(right.status, IntervalRootStatus::CertifiedUnique);
        let reconciliation =
            reconcile_complete_window(&[left, right], &source.monotone_count().unwrap()).unwrap();
        assert!(reconciliation.complete, "{}", reconciliation.reason);
    }

    #[test]
    fn pole_overlap_fails_before_interval_arithmetic() {
        let precision = 128;
        let source = synthetic_source(precision);
        let error = source
            .isolate(
                &interval(precision, -0.1, 0.1),
                &IntervalNewtonOptions {
                    width_tolerance: DecimalLiteral::new("1e-20").unwrap(),
                    maximum_iterations: 10,
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("overlaps"));
    }

    #[test]
    fn real_ccm_finite_source_certifies_positive_window_without_reference_seeds() {
        let precision = 192;
        let modes = 2;
        let params = crate::ccm::CcmParams::from_lambda_sq_integer(5, modes);
        let mut config = crate::ccm::hp::HighPrecConfig::for_decimal_digits(40);
        config.precision_bits = precision;
        config.quad_points = crate::ccm::hp::MIN_QUAD_POINTS;
        let matrix = crate::ccm::hp::weil_matrix_hp(&params, &config, true).unwrap();
        let spectrum =
            xc_numerics::eigen::dense_symmetric_eigenvalues_hp(&matrix, 2 * modes + 1, precision)
                .unwrap();
        let weights = xc_numerics::eigen::dense_symmetric_eigenvector_for_value_hp(
            &matrix,
            2 * modes + 1,
            &spectrum[0],
            precision,
            20,
        )
        .unwrap();
        let source =
            CertifiedSecularFunction::from_integer_ccm_state(5, modes, &weights, precision)
                .unwrap();
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-30").unwrap(),
            maximum_iterations: 20,
        };
        let certificate = source
            .certify_exact_numerator_window(modes, 2 * modes, 80, &options)
            .unwrap();
        assert!(certificate.count.square_free);
        assert!(
            certificate.reconciliation.complete,
            "{}",
            certificate.reconciliation.reason
        );
        #[cfg(feature = "arb")]
        {
            let flint_certificate = source
                .certify_flint_numerator_window(modes, 2 * modes, 80, &options)
                .unwrap();
            assert_eq!(flint_certificate.roots.len(), certificate.roots.len());
            assert_eq!(
                flint_certificate.count.certified_root_count,
                certificate.count.certified_root_count
            );
            assert!(flint_certificate.count.square_free);
            assert!(flint_certificate.reconciliation.complete);
        }
    }

    #[cfg(feature = "arb")]
    #[test]
    fn fallible_selected_roots_rejects_overflow_and_out_of_window_fields() {
        let p = 128;
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-15").unwrap(),
            maximum_iterations: 30,
        };
        let mut c = certify_production_independent_ccm_roots(
            &vec![Float::with_val(p, 1); 3],
            13,
            1,
            &IndependentCcmRootTarget::Prefix { count: 1 },
            p,
            48,
            &options,
        )
        .unwrap();
        assert_eq!(c.try_selected_roots().unwrap(), c.selected_roots());
        for (offset, count) in [
            (usize::MAX, 1),
            (0, usize::MAX),
            (c.window.roots.len() + 1, 0),
        ] {
            c.selected_root_offset = offset;
            c.selected_root_count = count;
            assert!(c.try_selected_roots().is_err());
        }
        c.selected_root_offset = c.window.roots.len();
        c.selected_root_count = 0;
        assert!(c.try_selected_roots().unwrap().is_empty());
    }

    #[cfg(feature = "arb")]
    #[test]
    fn independent_targets_assign_ordinals_without_reference_data() {
        let precision = 192;
        let modes = 6;
        let weights = vec![Float::with_val(precision, 1); 2 * modes + 1];
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-30").unwrap(),
            maximum_iterations: 30,
        };
        let certificate = certify_production_independent_ccm_roots(
            &weights,
            13,
            modes,
            &IndependentCcmRootTarget::IndexRange { first: 2, last: 4 },
            precision,
            64,
            &options,
        )
        .unwrap();
        assert!(!certificate.reference_seeds_used);
        assert_eq!(certificate.first_selected_positive_index, Some(2));
        assert_eq!(certificate.last_selected_positive_index, Some(4));
        assert_eq!(certificate.selected_roots().len(), 3);
        validate_production_independent_ccm_root_certificate_structure(&certificate).unwrap();
        verify_production_independent_ccm_root_certificate(&certificate).unwrap();

        let mut wrong_target = certificate.clone();
        wrong_target.target = IndependentCcmRootTarget::IndexRange { first: 1, last: 3 };
        assert!(
            validate_production_independent_ccm_root_certificate_structure(&wrong_target).is_err()
        );

        let prefix = certify_production_independent_ccm_roots(
            &weights,
            13,
            modes,
            &IndependentCcmRootTarget::Prefix { count: 4 },
            precision,
            64,
            &options,
        )
        .unwrap();
        assert_eq!(prefix.first_selected_positive_index, Some(1));
        assert_eq!(prefix.last_selected_positive_index, Some(4));
        assert_eq!(prefix.selected_roots().len(), 4);
        validate_production_independent_ccm_root_certificate_structure(&prefix).unwrap();
    }

    #[cfg(feature = "arb")]
    #[test]
    fn pole_gap_census_route_matches_the_exact_route_and_replays() {
        let precision = 192;
        let modes = 10;
        let params = crate::ccm::CcmParams::from_lambda_sq_integer(13, modes);
        let mut config = crate::ccm::hp::HighPrecConfig::for_decimal_digits(40);
        config.precision_bits = precision;
        config.quad_points = crate::ccm::hp::MIN_QUAD_POINTS;
        config.cache_mode = xc_numerics::quadrature::CacheMode::Off;
        let result = crate::ccm::hp::build_source(&params, &config).unwrap();
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-30").unwrap(),
            maximum_iterations: 30,
        };
        let source = independent_source(&result.xi, "13", modes, precision, 64).unwrap();
        // Every positive gap: the census count equals the exact numerator count.
        for gap in modes..2 * modes {
            assert_eq!(
                source.gap_census(gap).unwrap().1.len(),
                source
                    .exact_flint_numerator_count_between_poles(gap, gap + 1)
                    .unwrap()
                    .certified_root_count,
                "gap {gap}"
            );
        }
        let certify = |target: &IndependentCcmRootTarget, route| {
            certify_independent_with_source(
                &source, &result.xi, "13", modes, target, precision, 64, &options, route,
            )
        };
        for target in [
            // This source has two positive roots, in gaps 15 and 18.
            IndependentCcmRootTarget::Prefix { count: 2 },
            IndependentCcmRootTarget::IndexRange { first: 2, last: 2 },
            IndependentCcmRootTarget::PositiveHeightWindow {
                lower: "5".into(),
                upper: "22".into(),
            },
        ] {
            let exact = certify(&target, CountRoute::ExactFlint).unwrap();
            let census = certify(&target, CountRoute::PoleGap).unwrap();
            let ordinals = |c: &ProductionIndependentCcmRootCertificate| {
                (
                    c.lower_bound.clone(),
                    c.upper_bound.clone(),
                    c.positive_roots_before_window,
                    c.selected_root_offset,
                    c.selected_root_count,
                    c.first_selected_positive_index,
                    c.last_selected_positive_index,
                    c.window.count.certified_root_count,
                )
            };
            assert_eq!(ordinals(&census), ordinals(&exact), "{target:?}");
            for (a, b) in census.window.roots.iter().zip(&exact.window.roots) {
                let (a_lower, a_upper) = exact_root_bounds(a).unwrap();
                let (b_lower, b_upper) = exact_root_bounds(b).unwrap();
                assert!(a_lower <= b_upper && b_lower <= a_upper, "{target:?}");
            }
            assert_eq!(census.count_method, POLE_GAP_CERTIFICATE_COUNT_METHOD);
            assert_eq!(census.window.count.method, POLE_GAP_COUNT_METHOD);
            validate_production_independent_ccm_root_certificate_structure(&census).unwrap();
            verify_production_independent_ccm_root_certificate(&census).unwrap();
            let mut tampered = census.clone();
            tampered.window.count.certified_root_count += 1;
            assert!(verify_production_independent_ccm_root_certificate(&tampered).is_err());
            let mut relabeled = census.clone();
            relabeled.count_method = "unknown".into();
            assert!(
                validate_production_independent_ccm_root_certificate_structure(&relabeled).is_err()
            );
        }
        // A synthetic mixed-sign source with two roots in one gap and none in
        // another; the census is identical at any thread count.
        let p = 128;
        let point = |x: i64| Float::with_val(p, x);
        let synthetic = || {
            CertifiedSecularFunction::from_point_data(
                &[point(-2), point(-1), point(0), point(1), point(2)],
                &[point(1), point(-3), point(1), point(1), point(-2)],
                p,
            )
            .unwrap()
        };
        let exact = synthetic();
        let census = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let source = synthetic();
                    source.prefetch_gap_census(0..4).unwrap();
                    (0..4)
                        .map(|gap| source.gap_census(gap).unwrap().clone())
                        .collect::<Vec<_>>()
                })
        };
        let serial = census(1);
        for (gap, brackets) in serial.iter().enumerate() {
            assert_eq!(
                brackets.1.len(),
                exact
                    .exact_flint_numerator_count_between_poles(gap, gap + 1)
                    .unwrap()
                    .certified_root_count,
                "synthetic gap {gap}"
            );
        }
        assert!(serial.iter().any(|b| b.1.len() == 2) || serial.iter().any(|b| b.1.is_empty()));
        for _ in 0..10 {
            assert_eq!(census(4), serial);
        }
    }

    /// A simple root exactly at the first split point (1/2) must not stall the
    /// census: R = 21/2/(z+1) - 3/z + 1/2/(z-1) has numerator 8z^2 - 10z + 3,
    /// so the gap (0, 1) holds the simple roots 1/2 and 3/4.
    #[cfg(feature = "arb")]
    #[test]
    fn pole_gap_census_counts_a_root_on_a_split_point() {
        let p = 128;
        let source = CertifiedSecularFunction::from_point_data(
            &[
                Float::with_val(p, -1),
                Float::with_val(p, 0),
                Float::with_val(p, 1),
            ],
            &[
                Float::with_val(p, 10.5),
                Float::with_val(p, -3),
                Float::with_val(p, 0.5),
            ],
            p,
        )
        .unwrap();
        let (precision, brackets) = source.gap_census(1).unwrap();
        assert_eq!(*precision, p);
        assert_eq!(brackets.len(), 2);
        assert_eq!(
            brackets.len(),
            source
                .exact_flint_numerator_count_between_poles(1, 2)
                .unwrap()
                .certified_root_count
        );
        let half = Rational::from((1, 2));
        let three_quarters = Rational::from((3, 4));
        for (bracket, root) in brackets.iter().zip([&half, &three_quarters]) {
            assert!(bracket.0.to_rational().unwrap() <= *root);
            assert!(bracket.1.to_rational().unwrap() >= *root);
        }
    }

    /// Larger-scale agreement of the two count routes; run with --ignored.
    #[cfg(feature = "arb")]
    #[test]
    #[ignore = "larger source; run explicitly"]
    fn pole_gap_census_matches_the_exact_route_at_sixty_modes() {
        let precision = 320;
        let modes = 60;
        let params = crate::ccm::CcmParams::from_lambda_sq_integer(13, modes);
        let mut config = crate::ccm::hp::HighPrecConfig::for_decimal_digits(80);
        config.precision_bits = precision;
        config.cache_mode = xc_numerics::quadrature::CacheMode::Off;
        let result = crate::ccm::hp::build_source(&params, &config).unwrap();
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-60").unwrap(),
            maximum_iterations: 60,
        };
        let source = independent_source(&result.xi, "13", modes, precision, 96).unwrap();
        let target = IndependentCcmRootTarget::Prefix { count: 10 };
        let certify = |route| {
            certify_independent_with_source(
                &source, &result.xi, "13", modes, &target, precision, 96, &options, route,
            )
            .unwrap()
        };
        let exact = certify(CountRoute::ExactFlint);
        let census = certify(CountRoute::PoleGap);
        assert_eq!(
            census.positive_roots_before_window,
            exact.positive_roots_before_window
        );
        assert_eq!(census.upper_bound, exact.upper_bound);
        assert_eq!(census.window.roots.len(), exact.window.roots.len());
        for (a, b) in census.window.roots.iter().zip(&exact.window.roots) {
            let (a_lower, a_upper) = exact_root_bounds(a).unwrap();
            let (b_lower, b_upper) = exact_root_bounds(b).unwrap();
            assert!(a_lower <= b_upper && b_lower <= a_upper);
        }
        verify_production_independent_ccm_root_certificate(&census).unwrap();
    }

    #[cfg(feature = "arb")]
    #[test]
    fn production_mixed_sign_prefix_replays_before_reference_comparison() {
        let precision = 192;
        let modes = 10;
        let params = crate::ccm::CcmParams::from_lambda_sq_integer(13, modes);
        let mut config = crate::ccm::hp::HighPrecConfig::for_decimal_digits(40);
        config.precision_bits = precision;
        config.quad_points = crate::ccm::hp::MIN_QUAD_POINTS;
        config.cache_mode = xc_numerics::quadrature::CacheMode::Off;
        let result = crate::ccm::hp::build_source(&params, &config).unwrap();
        let options = IntervalNewtonOptions {
            width_tolerance: DecimalLiteral::new("1e-30").unwrap(),
            maximum_iterations: 30,
        };
        let certificate = certify_production_independent_ccm_roots(
            &result.xi,
            13,
            modes,
            &IndependentCcmRootTarget::Prefix { count: 1 },
            precision,
            64,
            &options,
        )
        .unwrap();
        verify_production_independent_ccm_root_certificate(&certificate).unwrap();
        assert_eq!(certificate.window.roots.len(), 1);
        assert_eq!(certificate.positive_roots_before_window, 0);
        let root = &certificate.selected_roots()[0];
        let mut midpoint = parse_endpoint(&root.lower, precision).unwrap();
        midpoint += parse_endpoint(&root.upper, precision).unwrap();
        midpoint /= 2;
        let references = ReferenceZeroDataset::new(
            "test-only-production-midpoint",
            "test-only finite midpoint; not an external zeta dataset",
            "test-fixture-revision",
            precision,
            vec![serialize_float(&midpoint, precision)],
        )
        .unwrap();
        let comparison =
            compare_production_independent_roots_to_references(&certificate, &references).unwrap();
        verify_production_independent_post_discovery_comparison(
            &comparison,
            &certificate,
            &references,
        )
        .unwrap();
        let mut tampered = comparison;
        tampered.reference_influenced_discovery = true;
        assert!(verify_production_independent_post_discovery_comparison(
            &tampered,
            &certificate,
            &references,
        )
        .is_err());
    }

    #[test]
    fn first_fifty_positive_ccm_roots_and_growing_window_are_certified_without_seeds() {
        let configurations = [
            (10_usize, 128_u32, "1e-8", 5_u32),
            (25, 192, "1e-18", 14),
            (50, 256, "1e-35", 28),
        ];
        let mut certificates = Vec::new();
        let mut observations = Vec::new();
        for (offset, (modes, precision, tolerance, target_digits)) in
            configurations.into_iter().enumerate()
        {
            let weights = vec![Float::with_val(precision, 1); 2 * modes + 1];
            let options = FirstPositiveCcmRootOptions {
                integer_cutoff_c: 5,
                modes,
                requested_roots: modes,
                precision_bits: precision,
                pole_interval_bisection_steps: 16,
                interval_newton: IntervalNewtonOptions {
                    width_tolerance: DecimalLiteral::new(tolerance).unwrap(),
                    maximum_iterations: 30,
                },
            };
            let certificate = certify_first_positive_ccm_roots(&weights, &options).unwrap();
            verify_first_positive_ccm_root_certificate(&certificate).unwrap();
            let row = first_positive_certificate_convergence_row(offset as u64 + 1, &certificate)
                .unwrap();
            observations.push(CcmResearchObservation {
                target: CcmResearchTarget {
                    sequence_index: row.sequence_index,
                    lambda_squared: row.lambda_squared.clone(),
                    n_modes: row.n_modes,
                    precision_bits: row.precision_bits,
                    root_count: row.root_count,
                    uniform_accuracy_target_digits: target_digits,
                },
                measured: row,
                limiting_reason: None,
            });
            certificates.push(certificate);
        }
        let sequence = build_ccm_research_sequence(observations).unwrap();
        assert_eq!(sequence.outcome, CcmResearchSequenceOutcome::Achieved);
        verify_ccm_research_sequence(&sequence).unwrap();

        let certificate = certificates.last().unwrap();
        assert_eq!(certificate.roots.len(), 50);
        assert_eq!(certificate.independent_count.certified_root_count, 50);
        assert!(certificate.reconciliation.complete);
        assert!(!certificate.reference_seeds_used);

        let encoded = serde_json::to_vec(certificate).unwrap();
        let decoded: FirstPositiveCcmRootCertificate = serde_json::from_slice(&encoded).unwrap();
        verify_first_positive_ccm_root_certificate(&decoded).unwrap();

        let reference_ordinates = decoded
            .roots
            .iter()
            .map(|root| {
                let mut midpoint = parse_endpoint(&root.lower, decoded.precision_bits).unwrap();
                midpoint += parse_endpoint(&root.upper, decoded.precision_bits).unwrap();
                midpoint /= 2;
                serialize_float(&midpoint, decoded.precision_bits)
            })
            .collect();
        let references = ReferenceZeroDataset::new(
            "post-discovery-regression-fixture",
            "test-only midpoint comparison data; not an external zeta-zero source",
            "fixture-v1",
            decoded.precision_bits,
            reference_ordinates,
        )
        .unwrap();
        let comparison = compare_first_positive_roots_to_references(&decoded, &references).unwrap();
        assert!(!comparison.reference_influenced_discovery);
        assert!(comparison
            .records
            .iter()
            .all(|record| record.reference_inside_enclosure));
        verify_post_discovery_reference_comparison(&comparison, &decoded, &references).unwrap();

        let mut tampered_comparison = comparison;
        tampered_comparison.records[0].reference_inside_enclosure = false;
        assert!(verify_post_discovery_reference_comparison(
            &tampered_comparison,
            &decoded,
            &references,
        )
        .is_err());

        let mut tampered = decoded;
        tampered.roots.swap(0, 1);
        assert!(verify_first_positive_ccm_root_certificate(&tampered).is_err());
    }
}

#[cfg(test)]
mod independent_boundary_audit_tests {
    use super::*;
    #[test]
    fn certified_digits_do_not_round_an_excess_width_into_one_tenth() {
        let p = 64;
        let lower = Float::with_val(p, 1) >> 100u32;
        let upper = Float::with_val(p, Rational::from((1, 10)));
        let exact_width = upper.to_rational().unwrap() - lower.to_rational().unwrap();
        assert!(exact_width > Rational::from((1, 10)));
        let root = IntervalRootCertificate {
            schema_version: 1,
            endpoint_encoding: xc_root::IntervalRootEndpointEncoding::StoredBinaryNearestV1,
            uniqueness_witness: None,
            lower: serialize_float(&lower, p),
            upper: serialize_float(&upper, p),
            precision_bits: p,
            iterations: 1,
            status: IntervalRootStatus::CertifiedUnique,
            uniqueness_witnessed: true,
            reason: "synthetic width fixture".into(),
        };
        assert_eq!(certified_decimal_digits(&root).unwrap(), 0);
    }
    #[test]
    fn measured_digits_do_not_round_an_excess_error_into_one_tenth() {
        let error = Float::with_val(64, Rational::from((1, 10)));
        assert!(error.to_rational().unwrap() > Rational::from((1, 10)));
        assert_eq!(measured_agreement_digits(&error, 64), 0);
    }
    #[test]
    fn certified_width_subtraction_itself_must_round_upward() {
        let p = 66;
        let lower = Float::with_val(p, -1) >> 71u32;
        let upper = Float::with_val(p, Rational::from((1, 10)));
        assert!(upper.to_rational().unwrap() < Rational::from((1, 10)));
        let exact_width = upper.to_rational().unwrap() - lower.to_rational().unwrap();
        assert!(exact_width > Rational::from((1, 10)));
        let root = IntervalRootCertificate {
            schema_version: 1,
            endpoint_encoding: xc_root::IntervalRootEndpointEncoding::StoredBinaryNearestV1,
            uniqueness_witness: None,
            lower: serialize_float(&lower, p),
            upper: serialize_float(&upper, p),
            precision_bits: p,
            iterations: 1,
            status: IntervalRootStatus::CertifiedUnique,
            uniqueness_witnessed: true,
            reason: "cross-zero subtraction fixture".into(),
        };
        assert_eq!(certified_decimal_digits(&root).unwrap(), 0);
    }
    #[test]
    fn decimal_digit_bounds_never_exceed_an_exact_rational_oracle() {
        use rug::ops::Pow;
        for p in [64, 80, 128, 256, 512] {
            for k in 1..=24u32 {
                let threshold = Rational::from((1, Integer::from(10).pow(k)));
                for round in [Round::Down, Round::Nearest, Round::Up] {
                    let error = Float::with_val_round(p, &threshold, round).0;
                    let mut exact = error.to_rational().unwrap();
                    let mut expected = 0;
                    while exact <= 1 {
                        exact *= 10;
                        if exact <= 1 {
                            expected += 1;
                        }
                    }
                    assert!(measured_agreement_digits(&error, p) <= expected);
                    let root = IntervalRootCertificate {
                        schema_version: 1,
                        endpoint_encoding:
                            xc_root::IntervalRootEndpointEncoding::StoredBinaryNearestV1,
                        uniqueness_witness: None,
                        lower: "0".into(),
                        upper: serialize_float(&error, p),
                        precision_bits: p,
                        iterations: 1,
                        status: IntervalRootStatus::CertifiedUnique,
                        uniqueness_witnessed: true,
                        reason: "exact arithmetic fixture".into(),
                    };
                    assert!(certified_decimal_digits(&root).unwrap() <= expected);
                }
            }
        }
        for (text, digits) in [("1", 0), ("0.125", 0), ("0.0625", 1), ("0.0078125", 2)] {
            let value = Float::with_val(128, Float::parse(text).unwrap());
            assert_eq!(measured_agreement_digits(&value, 128), digits);
        }
    }
}

#[cfg(all(test, feature = "arb"))]
mod exhaustive_certificate_contract {
    use super::*;

    #[test]
    fn exhaustive_certificate_exact_boundary_and_resource_controls() {
        for p in [64, 128, 256, 512] {
            for (text, expected) in [
                ("0", Rational::from(0)),
                ("-0.125", Rational::from((-1, 8))),
                ("+001.2300e2", Rational::from(123)),
                (
                    "1e-1000",
                    Rational::from((Integer::from(1), Integer::from(10).pow(1000))),
                ),
            ] {
                assert_eq!(parse_discovery_boundary(text, p).unwrap(), expected);
            }
        }
        for text in ["NaN", "inf", "1e1000001", "1e-1000001"] {
            assert!(boundary::decimal(text).is_err());
        }
        assert!(boundary::shape(usize::MAX, 1, 128).is_err());
        // The maximum accepted shape stays below the 8 GiB workspace screen.
        assert!(boundary::source_budget(8193, 1_000_000).is_ok());
        assert!(boundary::source_budget(8194, 1_000_000).is_err());
        assert!(boundary::source_budget(8193, 1_000_001).is_err());
        assert!(boundary::isolation(u32::MAX, 128).is_err());
        let huge = Float::with_val(128, 1) << 700_000_000i32;
        let source = CertifiedSecularFunction::from_point_data(
            &[-huge.clone(), huge],
            &[Float::with_val(128, 1), Float::with_val(128, 1)],
            128,
        )
        .unwrap();
        assert!(source.exact_numerator_data().is_err());
        let point = Float::with_val(64, Rational::from((1, 3)));
        assert_eq!(
            production_ccm_source_weights_digest(std::slice::from_ref(&point), 256).unwrap(),
            production_ccm_source_weights_digest(&[Float::with_val(256, &point)], 256).unwrap()
        );
        assert!(
            production_ccm_source_weights_digest(&[Float::with_val(256, &point)], 128).is_err()
        );
    }
    #[cfg(feature = "arb")]
    #[test]
    fn terminal_first_positive_prefix_replays() {
        for p in [128, 256] {
            let n = 2;
            let weights = vec![Float::with_val(p, 1); 2 * n + 1];
            let certificate =
                certify_production_first_positive_ccm_roots(&weights, 13, n, n, p, 32, &options())
                    .unwrap();
            assert_eq!(certificate.schema_version, 3);
            assert!(certificate.following_window_count.is_none());
            verify_production_first_positive_ccm_root_certificate(&certificate).unwrap();
        }
    }
    #[test]
    fn incomplete_exact_sturm_window_returns_error() {
        let p = 128;
        let source = CertifiedSecularFunction::from_point_data(
            &[
                Float::with_val(p, 0),
                Float::with_val(p, 1),
                Float::with_val(p, 2),
            ],
            &[
                Float::with_val(p, 1),
                Float::with_val(p, 1),
                Float::with_val(p, 1),
            ],
            p,
        )
        .unwrap();
        let options = IntervalNewtonOptions {
            width_tolerance: xc_core::DecimalLiteral::new("1e-30").unwrap(),
            maximum_iterations: 1,
        };
        assert!(source
            .certify_exact_numerator_window(0, 2, 8, &options)
            .is_err());
    }
    #[test]
    fn exhaustive_certificate_valid_prefix_and_exact_height_controls_replay() {
        for p in [128, 192, 256] {
            for n in [2, 3, 4] {
                let weights = vec![Float::with_val(p, 1); 2 * n + 1];
                let prefix = certify_production_first_positive_ccm_roots(
                    &weights,
                    13,
                    n,
                    1,
                    p,
                    32,
                    &options(),
                )
                .unwrap();
                assert_eq!(prefix.preceding_window_count.certified_root_count, 0);
                verify_production_first_positive_ccm_root_certificate(&prefix).unwrap();
                let target = IndependentCcmRootTarget::PositiveHeightWindow {
                    lower: "1".into(),
                    upper: "2".into(),
                };
                let c = certify_production_independent_ccm_roots(
                    &weights,
                    13,
                    n,
                    &target,
                    p,
                    32,
                    &options(),
                )
                .unwrap();
                validate_production_independent_ccm_root_certificate_structure(&c).unwrap();
                verify_production_independent_ccm_root_certificate(&c).unwrap();
                assert_eq!(c.lower_bound, "1");
                assert_eq!(c.upper_bound, "2");
                let mut missing = c.clone();
                missing.first_selected_positive_index = None;
                assert!(
                    validate_production_independent_ccm_root_certificate_structure(&missing)
                        .is_err()
                );
            }
        }
    }

    fn options() -> IntervalNewtonOptions {
        IntervalNewtonOptions {
            width_tolerance: xc_core::DecimalLiteral::new("1e-30").unwrap(),
            maximum_iterations: 30,
        }
    }
    fn fixture() -> ProductionIndependentCcmRootCertificate {
        static SOURCE: std::sync::OnceLock<ProductionIndependentCcmRootCertificate> =
            std::sync::OnceLock::new();
        SOURCE
            .get_or_init(|| {
                certify_production_independent_ccm_roots(
                    &vec![Float::with_val(192, 1); 7],
                    13,
                    3,
                    &IndependentCcmRootTarget::Prefix { count: 2 },
                    192,
                    64,
                    &options(),
                )
                .unwrap()
            })
            .clone()
    }
    #[test]
    fn exhaustive_certificate_preceding_count_binds_selected_ordinal() {
        let mut c = fixture();
        c.positive_roots_before_window = 7;
        assert!(validate_production_independent_ccm_root_certificate_structure(&c).is_err());
    }
    #[test]
    fn exhaustive_certificate_selection_offset_binds_selected_ordinal() {
        let mut c = fixture();
        c.target = IndependentCcmRootTarget::Prefix { count: 1 };
        c.selected_root_offset = 1;
        c.selected_root_count = 1;
        c.last_selected_positive_index = Some(1);
        assert!(validate_production_independent_ccm_root_certificate_structure(&c).is_err());
    }
    #[test]
    fn exhaustive_certificate_height_target_binds_discovery_window() {
        let mut c = fixture();
        c.target = IndependentCcmRootTarget::PositiveHeightWindow {
            lower: "100".into(),
            upper: "101".into(),
        };
        assert!(validate_production_independent_ccm_root_certificate_structure(&c).is_err());
    }
    #[test]
    fn exhaustive_certificate_structure_rejects_nonfinite_weights() {
        let mut c = fixture();
        c.source_weights[0] = "NaN".into();
        c.source_weights_digest = weights_digest(&c.source_weights).unwrap();
        assert!(validate_production_independent_ccm_root_certificate_structure(&c).is_err());
    }
    #[test]
    fn exhaustive_certificate_shape_overflow_is_fallible() {
        let mut c = fixture();
        c.modes = usize::MAX;
        assert!(std::panic::catch_unwind(|| {
            validate_production_independent_ccm_root_certificate_structure(&c)
        })
        .is_ok_and(|r| r.is_err()));
    }
    fn simple() -> CertifiedSecularFunction {
        CertifiedSecularFunction::from_point_data(
            &[Float::with_val(192, -4), Float::with_val(192, 4)],
            &vec![Float::with_val(192, 1); 2],
            192,
        )
        .unwrap()
    }
    #[test]
    fn exhaustive_certificate_rational_window_rejects_wrapped_isolation_bits() {
        assert!(simple()
            .certify_flint_numerator_rational_window(
                &Rational::from(-3),
                &Rational::from(3),
                u32::MAX,
                &options()
            )
            .is_err());
    }
    #[test]
    fn exhaustive_certificate_rational_window_negation_cannot_panic() {
        assert!(
            std::panic::catch_unwind(|| simple().certify_flint_numerator_rational_window(
                &Rational::from(-3),
                &Rational::from(3),
                1 << 31,
                &options()
            ))
            .is_ok_and(|r| r.is_err())
        );
    }
    #[test]
    fn exhaustive_certificate_weight_digest_checks_precision_before_allocation() {
        assert!(
            std::panic::catch_unwind(|| production_ccm_source_weights_digest(
                &[Float::with_val(128, 1)],
                0
            ))
            .is_ok_and(|r| r.is_err())
        );
    }
    #[test]
    fn exhaustive_certificate_weight_digest_rejects_nonfinite_source() {
        assert!(production_ccm_source_weights_digest(
            &[Float::with_val(128, rug::float::Special::Nan)],
            128
        )
        .is_err());
    }
    #[test]
    fn exhaustive_certificate_decimal_discovery_boundary_is_exact() {
        let value = parse_discovery_boundary(
            "1.000000000000000000000000000000000000000000000000000000000001",
            128,
        )
        .unwrap();
        assert_eq!(
            value,
            Rational::from(1) + Rational::from((Integer::from(1), Integer::from(10).pow(60)))
        );
    }
    #[test]
    fn exhaustive_certificate_first_adjacent_positive_interval_is_supported() {
        let result = certify_production_first_positive_ccm_roots(
            &vec![Float::with_val(192, 1); 5],
            13,
            2,
            1,
            192,
            64,
            &options(),
        );
        assert!(result.is_ok(), "{result:?}");
    }
    #[test]
    fn exhaustive_certificate_point_constructor_checks_resource_precision() {
        assert!(CertifiedSecularFunction::from_point_data(
            &[Float::with_val(64, -1), Float::with_val(64, 1)],
            &vec![Float::with_val(64, 1); 2],
            1_000_001
        )
        .is_err());
    }
}
#[cfg(test)]
mod exhaustive_certificate_pole_stage {
    use super::*;
    #[test]
    fn exhaustive_certificate_poles_preserve_declared_common_spacing_stages() {
        for p in [32, 64, 128, 256] {
            for c in [3u64, 5, 13, 1009] {
                let source = CertifiedSecularFunction::from_integer_ccm_state(
                    c,
                    3,
                    &vec![Float::with_val(p, 1); 7],
                    p,
                )
                .unwrap();
                for k in 1..=3 {
                    let length = Float::with_val(p, Float::with_val(2048, c).ln());
                    let spacing = Float::with_val(
                        p,
                        Float::with_val(2048, rug::float::Constant::Pi) * 2u32 / length,
                    );
                    let pole = Float::with_val(2048, spacing) * k;
                    assert_eq!(
                        source.poles[3 + k].lower(),
                        &Float::with_val(p, pole),
                        "p={p}, C={c}, k={k}"
                    );
                }
            }
        }
    }
}

#[cfg(all(test, feature = "arb"))]
mod span_count_equivalence_tests {
    use super::*;

    #[test]
    fn span_window_counts_equal_direct_flint_window_counts() {
        let precision = 192;
        let modes = 12;
        // Mixed-sign residues place zero, one, or several roots between poles.
        let weights = (0..2 * modes + 1)
            .map(|j| {
                let value = ((j * 7 + 3) % 11) as i32 - 5;
                Float::with_val(precision, if value == 0 { 3 } else { value }) / 7u32
            })
            .collect::<Vec<_>>();
        let source =
            CertifiedSecularFunction::from_integer_ccm_state(13, modes, &weights, precision)
                .unwrap();
        let (poles, numerator) = source.exact_numerator_data().unwrap();
        let mut compared = 0;
        for first in 0..poles.len() {
            for last in first + 1..poles.len() {
                let direct = crate::ccm::arb_bridge::rational_polynomial_root_count(
                    numerator,
                    &poles[first],
                    &poles[last],
                )
                .unwrap();
                let shared = source
                    .exact_flint_numerator_count_between_poles(first, last)
                    .unwrap();
                assert_eq!(shared.certified_root_count, direct.0, "{first}..{last}");
                assert_eq!(shared.square_free, direct.1);
                compared += 1;
            }
        }
        // Windows strictly between poles exercise the arbitrary-window entry.
        let midpoint = |k: usize| (poles[k].clone() + &poles[k + 1]) / 2u32;
        for first in 0..poles.len() - 2 {
            let (lower, upper) = (midpoint(first), midpoint(first + 1));
            let direct =
                crate::ccm::arb_bridge::rational_polynomial_root_count(numerator, &lower, &upper)
                    .unwrap();
            let shared = source
                .exact_flint_numerator_count_in_window(&lower, &upper)
                .unwrap();
            assert_eq!(shared.certified_root_count, direct.0);
            compared += 1;
        }
        assert!(source.span_real_roots.get().is_some_and(Option::is_some));
        assert_eq!(compared, 300 + 23);
    }
}
