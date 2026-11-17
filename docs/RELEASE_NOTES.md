# Release notes

## 0.17.2 (amended 2026-12-31)

When a requested reference-seeded point converges beyond the largest
positive pole, the Toolkit uses a Cauchy bound to count and isolate all
positive movable roots of the finite source. Each point must lie in a unique
certified enclosure, and the matched ranks must increase in order.

These requests use a [separate report cache key](CACHE_SCHEMA.md) so an
earlier partial report cannot mask the complete count. The point solver and
the report keys for requests within the pole span are unchanged.

## 0.17.2 (amended 2026-12-23)

Supervised CCM runs can select
[`XC_RESEARCH_MEMORY_POLICY=advisory`](ULTRA_COMPLETENESS.md#memory-policy)
to warn on projected numerical memory use, including compact sector-gap
precision retries and replay. Use this option with an operating-system
memory ceiling. The default policy remains strict. Certificate verification,
cache identities and completion requirements are unchanged.

## 0.17.2 (amended 2026-12-15)

When the required ground-index check cannot separate an endpoint, the
Toolkit can combine a directed residual enclosure with an inertia count
at a wider threshold. The proof still requires exactly one eigenvalue
below that threshold. Recorded-outcome replay retains its original method.

Compact sector-gap production checks full inertia twice and replays the
six shifted counts. It streams matrix digests to reduce peak memory.

Independent compact verification now identifies any unequal mirrored entries
and retries a fresh assembly once. All original hashes and counts must match.
A second asymmetry or any other verification failure stops verification.
Schur update errors report the matrix cell, eliminated column count,
dimension, precision and worker count.

An optional [local preparation handoff](EXECUTION_EVIDENCE_CONTRACTS.md#trusted-local-preparation-handoff)
lets a caller reuse reviewed arithmetic and u-flow integral inputs across
compatible builds. Automatic checkpoint lookup remains build-specific.
The handoff cannot supply a completed diagnostic or authorize publication.

Complex transform, observable budget and resolution budget diagnostics can
use additional precision when cancellation persists. The selected guard
ceiling enters the cache key before lookup. At the original 4096-bit ceiling,
existing keys remain valid. See the [execution evidence contracts](EXECUTION_EVIDENCE_CONTRACTS.md#transform-precision)
for the default and optional override.

## 0.17.2 (amended 2026-12-10)

Directional response now doubles its guard precision when cancellation leaves
a required interval too wide. It checks the stored root residual before the
dense matrix action and shares parsed perturbations across roots. The full
matrix projection is advisory. Actual arithmetic rungs reserve workspace under
the run budget. High-precision requests record their guard ceiling in the cache
identity, and root transport uses the resulting directional parent.

When a sector transform exceeds its Gram row tolerance, the error reports the
parity, row, column, partial row bound, tolerance and requested precision.

The transform-enclosure JSON Schema now accepts the producer's current
`ccm_transform_enclosure/value-v2` records and rejects the obsolete value
revision. The synthetic backfill and band-recovery checks use source records
at the supported producer-version floor.

The finite root budget diagnostic now warns when its certificate reassembly
estimate exceeds the working memory budget. The root calculation and certificate
verifier each reserve the workspace they need, so a verified compact matrix can
be reused without reserving memory to rebuild it. A refused reservation still
blocks the diagnostic.

Sector-gap certificate assembly now hashes exact interval records in bounded
batches and releases the component matrices before proving inertia. Compact
replay transfers its memory reservation to the verified output when the proof
finishes. This reduces peak memory at high precision while preserving the
canonical record bytes, mathematical proof digest and cache key.

Reference-seeded refinement looks up the exact requested root window first.
When a writable cache has a wider prefix for the bundled reference dataset,
the resolver can select the requested seeds and outcomes from that prefix
after validating its payload. It stores the slice under the same numerical
key as a fresh refinement and records the wider source in provenance.
Diagnostic capture, convergence evidence and recovery then use that exact
window. Read-only required reuse needs the exact artifact to exist.

Managed publication checks compact sector-gap certificates that share a key
and producer version but differ in bytes. Builds with the Arb spectral verifier
replay both certificates against the keyed request. Matching proofs can reuse
the active certificate. A child that cites a different exact producer retains
that evidence separately. A different proof, an invalid archive or an
unavailable verifier blocks the conflicting publication.

Repeating a publication can reuse the exact compact certificate retained for
a child even when the live index points to a lower-assurance producer. After
replaying the equivalent proofs, the publisher verifies the stored producer's
own batch, assurance, ancestry, revocations and transport before reporting a hit.

Fourier reference sources now serialize with deterministic object ordering.
Reference projections reuse equivalent authenticated inputs across JSON field
orders. Compact sector-gap consumers reuse equivalent proofs across producing
builds while retaining the original certificate as a dependency. The compact
root-budget report records the canonical proof digest. Existing compact-v1
reports can still be verified against their original certificate bytes. The
first request for a transform enclosure or compact root budget under its new
key can require recomputation.

Assembly-error analyses now include the ordered root ordinals and full-precision
point values in their cache key. On reuse, the reader checks each row against
the requested roots. Requests that differ by even one retained ordinal or
point value have distinct keys. Earlier assembly-error entries are ineligible
for reuse.

Compact sector-gap certification automatically increases analytic assembly
precision when the interval counts are inconclusive. Reuse selects an existing
certificate by its actual precision and guide identities. The primary spectral
calculation retains its configured precision.

Operator-cluster analysis now warns and continues when its dense workspace
estimate exceeds the working-byte budget. The guard ladder still checks vector
scratch, and the complement feedback must pass its interval proof.
For exactly symmetric inputs, the last guard now uses the verified solution
and its residual to tighten wide feedback bounds after cancellation. The
operator-cluster cache key includes the revised method so earlier partial
reports cannot mask a successful calculation.

Root certification for reference-seeded refinements records the reference
label and the independently counted finite-source rank. The count extends
through the retained points. A successful report requires a unique, ordered
enclosure for each converged point. These reports have their own cache identity.
Independent ordinal requests continue to use their stated finite ranks.

U-flow checks the directed separation of the selected state and its neighbor
before computing velocity actions. A finite overlap retains both endpoints and
their source precision for applications assessing response applicability.

### Cache, publication and capture

Local cache records use the v3 index layout and share content-addressed immutable
objects. The reader does not enumerate v2 workstation indexes. A run on a
v2-only cache recomputes local inputs unless an enabled remote source supplies
them. Recovery needs exact, admissible manifests in the current layout.
Use separate cache and checkpoint directories when comparing development builds.
During publication-enabled reuse, the reader checks the exact dependencies of
a cached result before reporting a hit or copying the result to the workstation.
If an older diagnostic refers to an obsolete roots contract, ordinary reuse
tries another eligible candidate and can regenerate the diagnostic with its
current inputs. Require-reuse mode reports a miss when no candidate qualifies.
Publication can also replace a value-equivalent diagnostic with obsolete
ancestry in the live index when a downstream artifact requires the repair.
Capture receipts and hypothesis evaluations can stage their source artifacts
under portable research labels. When a producer's draft is already staged,
the receipt reuses its exact canonical manifest across local labels. Staging
also checks the exact parent set before reusing a previously staged child.
Finite diagnostics, transform enclosures, capture receipts, and u-flow responses
require a producer version of at least 0.17.2. Readers check the numerical
contract as well, so earlier builds of the same release cannot supply an obsolete
result. U-flow generates quadrature tables from the requested order and working
precision. A completed action checkpoint can be reopened using the digest
retained by its writer. Restarted computations can resume from partial work.

Explicit refresh starts a new local candidate history for ordinary lookups.
Exact dependencies retain access to earlier payloads. Index reconstruction
uses recorded write order. Shard lookup checks newer revocations before
returning historical artifacts and refuses reads when it cannot establish policy.

Capture receipts distinguish resource refusal from a completed measurement.
Receipt repair and cache admission verify the outcome and coverage of embedded
and referenced measurements. A completed full directional response or root
transport requires every requested row to resolve. An explicitly qualified
partial assessment remains admissible for diagnostics that allow one.
Certificate-backed recovery uses the selected certificate representation.
Publication retry binds the destination and exact staged descriptors to the
authorized run, and refuses a withdrawn publication policy. Public admission
recognizes the bundled zero table's content-bound attribution and checks
producer-supplied public documents before scheduling destination writes. It
checks reference syntax, dataset identifiers and numerical dataset records,
reviewed formulas and target labels. Root certificate counts and indices use
unsigned JSON integers. Height bounds accept finite decimals at source precision.

A refused assembly root bound or automatic u-flow action blocks dependent measurements.
Certified contour counts recompute their interval contributions. Replay can bind an explicitly
requested gap certificate. Cohort selection authenticates the Tau configuration along a
producer edge, including when multiple configurations produce identical matrix bytes.

A workstation copy of a published artifact requires an admitted exact manifest in its
original destination. Publication checks candidates and their dependency chains
against readable shards before committing them. A public family can publish
different reviewed artifact shapes together, with a separate proof for each
disclosure policy.
Explicit replacements can advance recomputed parents. Retry retains the authorized
descriptors across sessions that share a staging root and destination.

High-precision root cross-checks support separate evaluators. Fresh dense LU
factors report successful CPU and CUDA Schur products. These counters describe
execution and do not contribute to a numerical cache key.

## 0.17.2 (2026-11-17)

Amended 2026-11-19 with cache-validation, native Windows Git transport and
publication-performance fixes. The release version and portable defaults are
unchanged.

### Cache reuse and resource accounting

The normal workstation disk defaults are 100 GiB for temporary and permanent
storage. Temporary readers use the temporary allowance and admit prefetch
capacity before downloading; memory and transfer allowances remain separate.
See [resource configuration](PUBLICATION_RECOVERY.md#resource-limits).

Self-contained retained input views and preflight inventories preserve producer
ancestry as provenance without fetching unrelated historical payloads. Exact
decimal coordinate equality allows alternate decimal spellings without rounded
comparisons. Reference projection authenticates original cached JSON bytes when
typed serialization changes field order or whitespace.
Root-window replay tolerates the obsolete seed-dataset attribution field in
older summaries while still checking acquisition decisions, source schema,
every retained root and all finite statistics against the authenticated source.

Publication recognizes obsolete visibility annotations consistently across
shards. Disclosure, mathematical assumptions, compatibility, assurance and
revocation checks remain enforced. Retained transport schema/profile labels
are reconciled only when their complete encoding digest is already authorized
by the manifest; package and ordered-part bytes must still match exactly.
Existing repositories are not rewritten automatically.

Git transport commands explicitly select their bare repository instead of
allowing parent-directory discovery. On Windows, long publication-journal paths
use an owned, short temporary Git workspace with the same locking, resource
accounting and cleanup; retained artifacts and journals keep their original
paths. This avoids repository-discovery failures before Git's long-path setting
has taken effect.

Publication preflight reuses validated index and exact-parent metadata within
an admission pass, with separate Git revisions and destinations. Shared disk
accounting uses directory-entry metadata to avoid per-file reopen overhead on
Windows. Limits and ancestry/revocation checks remain enforced; progress logs
report per-family preflight timing and reuse counts.
Wide producer-ancestry graphs prefetch manifest, index and revocation metadata
in bounded batches instead of negotiating a separate transfer for each parent.
Prefetch never substitutes for hashing, compatibility or disclosure validation.
Small metadata reads and authenticated absence are shared across publication
phases by repository, full commit and path. Session cleanup retains this bounded
invocation memo; resource-policy changes detach it. Memory hits avoid disk scans,
while cold metadata reads and blob-size checks use batched Git processes.
Successful exact ancestry proofs also survive phase boundaries, bound to every
observed head and topology and expiring at scheduled revocations. Each transaction
refreshes its read snapshot; mutation authorization and compare-and-swap checks
remain live. Numerical payloads remain streamed, with unchanged resource limits.

New V2 descendants bind to the compatible existing producer selected during
publication reuse. A changed provenance wrapper no longer forces equal parents
and their ancestors back into the write set. Numerical keys and payload digests
remain unchanged, with exact ancestry, version and disclosure checks retained.

### Optional CPU execution tuning

Portable execution remains the default. Opt-in packed, AVX2 and AVX-512 integer
product kernels preserve exact accumulation and CRT reconstruction. Runtime
dispatch checks the required ISA features; unsupported explicit choices fail
before CPU execution. Optional contiguous residue storage also applies to CUDA
preparation. Both choices preserve conservative workspace admission and
numerical cache identities, with bounded logs identifying nondefault execution.
See [CPU execution tuning](CPU_EXECUTION.md) for runtime controls, local compiler
flags, LTO/PGO considerations and measurement guidance. Hardware-specific build
flags and process affinity are not enabled by repository defaults.

Parallel profile diagnostics bind schema-4 targets by their declared numerical
identity. Unchanged targets and provenance-only changes remain valid; changed
numerical inputs and invalid value contracts are rejected. Synthetic provider
regressions cover complete residual and deviation payloads with legacy and
schema-4 targets under serial and parallel execution.

### Toolchain and compatibility

Development and native Windows qualification now use stable Rust 1.100.0;
the declared MSRV remains 1.99. The Windows dependency lock binds the updated
Rust package and compiler files. GMP 6.3.0, MPFR 4.2.2, FLINT 3.6.0, numerical
library versions and archive encoders are unchanged. An unused cache dependency
and workspace aliases were removed; a transfer-response loop was adjusted for
strict lint without changing arithmetic order.

This release adds execution options, not a new numerical identity or archive
format. Existing producer/reader floors, schema-2 capability requirements and
private-publication restrictions remain in force. Compatible earlier artifacts
are reused with their original provenance. A newer producer version alone is
not grounds for republishing. No cache migration or scientific rerun is implied.

Native Windows qualification covers exact-product oracles, optional kernels and
layouts, CPU/CUDA equality, managed-cache reuse, external consumers and strict
lint. These bounded checks do not establish whole-claim speedups. The historical
Linux/Windows byte comparisons in the 0.17.1 notes apply to that native port;
they are not a new Linux qualification of 0.17.2. See
[numerical compatibility](NUMERICAL_COMPATIBILITY.md).

## 0.17.1 (2026-11-11)

### Cache identity and disclosure maintenance

Canonical manifest schema 2 separates reusable numerical payloads from exact
producer ancestry, attribution and disclosure policy. Keys bind each artifact's
consumed values, precision, normalization, basis, coverage and evidence semantics.
Toolkit/build versions, provider labels and public/private storage location do
not create new numerical requests. A report that describes a changed policy or
evidence statement still has distinct content. The explicit contract catalog
covers all nine families, including registration-only and reserved kinds.

Read-time producer floors and reader compatibility remain enforced. Existing
schema-1 hashes and decoding rules are unchanged. New canonical records require
reader 0.17.1 **and schema-2 capability**: an earlier binary with the same release
version does not gain that capability from its version string. Changed keys may
miss older entries until an authenticated legacy mapping is supplied separately.
No automatic repository migration, reindexing or publication occurs.

Public publication now requires artifact-bound admission before any payload or
metadata write, including resumed transactions and low-level writer APIs.
Target-related artifacts and required private ancestors cannot be made public
by matching a public key or payload. Unknown disclosure evidence fails closed.
Independent public input matrices remain eligible for public reuse.

Publication deduplication validates the selected compatible producer and its
exact ancestry across every readable shard, including revocations. A newer
Toolkit producer alone does not require another upload. Reusing a complete
existing result also avoids publishing unnecessary new parent wrappers.
Execution-budget refusals are not reusable observations: increasing a band
diagnostic's disk budget retries the work, while a complete cached result remains
usable with a smaller execution budget. Retained-observation JSON schemas and
offline validation tools distinguish the legacy and new payload wrappers.

Runtime target schema 4 separates declared base/auxiliary values from authorized
provider execution. Admission precedes lookup without launching the provider;
samples and Fourier projections have separate private cache payloads. Opaque
schema-3 target inputs keep their conservative identities. Retained diagnostics
and explicit cohorts use per-kind consumed-input contracts; seeded roots use
explicit payload schemas 7/8 while legacy readers remain available.

Native Windows regression qualification includes CPU/CUDA factor equality,
persisted managed-cache reuse, legacy serialization, rejected-publication
zero-write checks, cross-shard compatibility/revocation, target and cohort
consumers, strict lint and downstream builds. These bounded tests do not replace
scientific claim validation. Linux execution of this maintenance was not run;
the earlier cross-platform byte comparisons below describe the native port.
See [cache schemas](CACHE_SCHEMA.md), [kind contracts](CACHE_KIND_CONTRACTS.md),
[runtime targets](RUNTIME_TARGETS.md) and [cohorts](CCM_EXPLICIT_COHORTS.md).

### Cache publication maintenance

Managed publication checks every readable shard before selecting artifacts for
the current writable shard. An existing canonical artifact and its committed
batch receipt prevent another upload after shard rollover. The same checks
apply when the destination changes during preparation, and logs identify
publication cache hits. Manifest, payload, assurance and dependency checks
remain in force.

Native Windows Git transport enables long paths for each invocation, including
repository initialization and streamed object reads, without changing global
Git configuration. This covers publication paths whose nested Git files exceed
the Windows path limit. Scientific cache identities and numerical data are unchanged.

### Optional retained-source diagnostics

Explicit cohorts compare authenticated retained eigenvalues, states and selected
root points without opening matrix payloads during numerical comparison. Selected embedded-state residuals
open only the required larger matrix. Reports retain parameter and quadrature
changes, missing roots and unresolved branch identification. Cohorts never run
automatically, including with Ultra; omitted extensions are not incomplete.
Their reports use a new semantic identity in the existing private diagnostic
family. Publication staging can separately read dependency payloads when encoded
transport is unavailable. See [explicit cohorts](CCM_EXPLICIT_COHORTS.md).

### Compact sector-gap certificates

An explicit compact analytic certificate API retains exact scalar assertions,
configuration, source identity and reconstruction hashes without permanently
storing the two dense interval matrices or pivot traces. Its independent
verifier freshly reconstructs the analytic matrix and proves the recorded
inertia counts. Managed production stages only the compact record under a
distinct semantic identity in the existing certificate family. Existing full
certificate readers and claim capture routes remain available. The optional
compact capture builder now connects actual compact identities to source-error,
transform and finite-root-budget consumers through verified reconstruction;
its end-to-end qualification is recorded separately from the API-only tests. See
[compact sector certificates](CCM_COMPACT_SECTOR_CERTIFICATES.md). This work is
additive; no existing artifact migration is required or performed.

Internal consumers share a verified immutable reconstruction within a run,
binding its exact certificate and MPFR exponent context. Every returned handle
owns its resident allocation charge; independent public verification still
reconstructs afresh. Certified root-budget work uses checked dimensions and
resource admission instead of the former N<=512 gate, with unchanged arithmetic
and the existing 256-window limit. The larger-N control checks the numerical
kernel and source rejection at N=513; it is not a large-N analytic campaign or
a complete-spectrum ordinal certificate.

### U-flow maintenance

U-flow reuses MPFR integral term storage and directed root geometry across
response channels while retaining the original operation order, guard ladder,
and validation gates. Private restart records retain completed integral blocks
and prime-event batch prefixes; they bind exact sources, loaded quadrature,
build, precision, and execution policy. Invalid or unavailable optional records
fall back to the original computation. Refresh and higher-assurance replay
bypass partial records. Scientific artifact formats and identities are unchanged.

Phase logs distinguish completed and incomplete exits. Optional
`XC_RESPONSE_TIMING=1` separates GPU row preparation, contraction including host
work, and finishing. Neither timing nor execution checkpoints enter scientific
payloads. See [response performance](CCM_RESPONSE_PERFORMANCE.md). These changes
passed local native Windows qualification, including exact managed-artifact
replay against the preceding published v0.17.1 source.

Additional locally qualified maintenance enables the opt-in GL root schedule only for
the verified native Windows x64 GNU/UCRT/Arb lane, with native-library and
MPFR context checks. GPU response finishing uses bounded independent row
workers with charged fallback scratch and canonical error selection. Capacity
refusal retains serial finishing of the completed contraction. Arithmetic,
artifact formats, dependency versions, and the default GL policy are unchanged.
Native Windows CPU/CUDA replays preserve 30 intact managed artifacts byte for
byte. These bounded checks and phase benchmarks do not establish a universal
speedup or replace whole-claim qualification.

### Native Windows and compatible dependencies

Native Windows x64 high precision uses a coherent UCRT toolchain, without WSL
or a Linux container. The native environment selects the matching GNU Rust/C
host, GMP/MPFR, FLINT headers, linker paths, and DLLs. Both C bridges share an
explicit prefix. The executed MPFR TLS probe checks header/runtime versions
and uses the correct Windows executable name. Every numerical spectral Arb
entry checks loaded library versions, object sizes, TLS, and the calling
thread's MPFR exponent context before sharing native objects. The Windows
bootstrap pins native package/signature hashes and verifies the selected
compiler/runtime dependency graph. See [Windows setup](WINDOWS.md).

Rust is pinned to stable 1.99.1, with MSRV 1.99. Dependency maintenance is
selective: nalgebra remains exactly 0.33.3 with matrixmultiply 0.3.10, and archive encoding retains ZIP
2.4.2, flate2 1.1.9 and miniz_oxide 0.8.9. The newer eigensolver changes
arithmetic; switching compression backends changes encoded bytes. Neither
change is necessary for native Windows. Existing V1/V2 profiles and reader
floors remain in use; this release introduces no archive-format migration.

SHA-2 0.11 and getrandom 0.4 are updated. Rug remains at 1.30; the qualified
Windows native libraries are GMP 6.3.0, MPFR 4.2.2, and FLINT 3.6.0.
SHA-256 formatting and streamed JSON adapters preserve input
bytes, framing and lowercase digests. The native port retains HP arithmetic
policies, source digests, rounding and mathematical artifact identities.

The bounded Linux 0.17.0 / native Windows 0.17.1 comparison matches 591 portable
HP scalars, mathematical JSON bytes, and complete deterministic ZIP bytes
exactly. Scalar coverage reaches 23,284 bits. The C=13, N=8, p=192 CCM run
also produces eleven byte-identical managed-cache object ZIPs from independent
empty caches. A separate C=13, N=80, p=3386 comparison at approximately 1,000
decimal digits reproduces all 26,367 scalar fields of the matrix, eigenpair,
and independently discovered first root. Its mathematical JSON, aggregate ZIP,
and eleven managed-cache object ZIPs are also byte-identical. Two larger
retained quadrature packages re-encode to their original bytes. This is exact
tested equality, not a claim of exhaustive cross-platform equality for every
input or binary64 transcendental function.

Source/target-bound execution checkpoints retain their existing platform
binding. Historical artifacts keep their original producer metadata and
package digests. A new package version does not authorize relabeling or
replacing existing research evidence. The experimental parallel-GL-root
policy supports native Linux and the qualified Windows lane described above.
Native performance versus WSL requires a matched benchmark.

Retained-source utilities expose authenticated root-only recovery and exact
finite-window movable-root counts, including zero counts. Root-only recovery
inherits the original matrix and ground-selection evidence; it does not replay
those proofs or improve assembly accuracy. Window counts explicitly exclude
carrier zeros, stored poles, endpoints, and roots outside the declared window.

Performance maintenance in this release reuses high-precision Krylov scratch
storage and batches independent vector work according to precision, vector
length, and the available worker pool. Product rounding and ordered summation
are preserved. Optional `XC_KRYLOV_TIMING=1` reports solver phase costs separately
from numerical results. These timers do not enter artifact identities.

Private restart checkpoints preserve completed prime-power response events
after their numerical gates, so a restart can reuse a completed prefix. They
bind the build, exact sources, precision, and execution policy; invalid or
unavailable checkpoints cause recomputation. Explicit refresh and validation
runs do not use these event checkpoints. Scientific payload formats and
assurance levels are unchanged.

Git pushes dominated by compressed artifact parts avoid a second compression
pass. Ordinary metadata pushes retain Git's normal compression and automatic
thread selection. This changes transport packing only: artifact ZIPs, Git
blobs, trees, commits, and destination verification remain unchanged.

## 0.17.0 (2026-10-19)

U-flow admits a stage worker pool from live retained and working reservations,
including nested exact-action workspace. It preserves arithmetic order, event
order, precision, strict CUDA selection, and numerical payload identities.
Other stages retain the available worker pool. Insufficient capacity for one
worker remains an explicit refusal; reservations are not a measured RSS bound.

Large retained even matrices can share their already validated runtime and its
allocation reservation with prefix diagnostics. The handoff replays the exact
canonical payload digest and byte count without building another whole JSON
payload. The legacy raw-payload decoder keeps its existing admission limit.

Stored-state validation streams normalized residual rows and consumes owned
inertia matrices without duplicating them. Cached factor owners release their
dense allocations before independent ground-index validation. Pure cache identity
construction no longer requires the capacity of a cold guarded solve; a cold
miss still passes the unchanged producer admission checks. Source preflight
precedes guarded allocations, and only existing conclusive mathematical
refusals can select the established Auto fallback.

Sector spectrum construction reuses authenticated transform bounds and one
immutable, source-owned tridiagonal recovery guide. Independent eigenvectors
retain their original arithmetic, output order, index counts, residual and
angle gates. A worker with different MPFR exponent bounds uses the original
recovery route. Numerical payloads and artifact identities remain unchanged.

Remote cache readers reuse bounded raw topology documents only at the exact
repository, revision, and path. Existing head observations, strict document
validation, revocation, provenance, and dependency checks remain. Lowering a
reader's memory policy releases retained raw metadata above the new allowance;
this allowance is not a whole-process memory bound.

These ownership changes do not establish that every large cold claim fits a
particular host. The full guarded-solve admission formula remains unchanged,
including the portable factorization and cache-validation phases.

Exact response contractions reduce an unstarted row tile when workspace
admission refuses it. Completed tiles are retained; CUDA remains required
when explicitly selected, and backend execution errors are never retried.
Precision, exact products, directed rounding, and artifact identities are
unchanged. `XC_PRIME_RESPONSE_GPU_TILE_ROWS` is an upper tile-size limit.

Independent root assignment admits exact seed/value conversions and scalar
distance scratch against the run budget, rather than charging a polynomial
that this check never constructs. The reservation lasts through every exact
nearest-seed comparison. This removes a spurious HP-2000 large-window refusal
without changing refinement, acceptance inequalities, payloads, or identities.

External target providers accept an explicit unlimited request deadline through
`XC_TARGET_PROVIDER_TIMEOUT_SECONDS=0`. Positive values specify seconds; the
default remains 300. Protocol validation, byte admission, disconnect errors and
child cleanup remain enforced. This operational setting does not change
numerical payloads or artifact identities.

Prime-power root responses reuse directed geometry at the guard precisions
actually reached, including exact interval reciprocal endpoints. The optional
cache follows the run memory budget and can be configured with
`XC_ROOT_RESPONSE_GEOMETRY_BYTES`. Guard order, directed sums, rounding gates,
numerical payloads, and mathematical artifact identities are preserved.

Complete positive-root discovery uses configured run workspace instead of
the legacy fixed numerator limit. Its even-source polynomial is built by
the shared exact integer product tree, retaining identical rational
coefficients, root-point rounding, and artifact identities. Reservations
cover construction and isolation; progress messages identify both stages.

Exact CUDA integer products pad the reduction dimension to complete 32-element
tiles in synchronous and pipelined execution. This avoids rectangular-shape
refusals observed with Ampere/cuBLAS. Admission includes the extra zero-filled
storage; integer sums, final rounding, and mathematical artifact identities
are unchanged.

Residual and deviation profiles evaluate pure external targets concurrently,
then retain the original point, arithmetic, and error order. Runtime target
sampling can resume integrity-checked 16-point execution checkpoints across
worker counts. Independent root responses use a memory-bounded work queue so
slow guard attempts do not strand fixed root batches. Scientific payloads,
precision policies, and mathematical artifact identities are unchanged.

Continuous finite-interpolant energy evaluation accepts an explicit operational
work ceiling through `XC_CONTINUOUS_MAX_OPERATIONS`. The default is unchanged.
Refusals report both requested and allowed work; raising the ceiling retains the
complete calculation, numerical payloads, and mathematical artifact identities.

HP tridiagonal QR can resume exact sweep-boundary state from private, integrity-
checked execution checkpoints. Inputs, requested precision, sweep controls,
executable digest, native versions, and exponent range bind each checkpoint.
The full spectrum, arithmetic order, convergence limits, and mathematical
artifact identities are unchanged. Progress reports deflation and sweep counts.

Run resource ledgers can reserve independent task workspaces and let foreground
admission wait for their release, including during nested allocations. Dedicated
tasks use separate capped ledgers; speculative work cannot consume the foreground
budget permanently. Cooperative cancellation preserves completed artifacts.

Pure external target evaluations for HP distance quadrature run concurrently under
bounded worker and memory admission. The integrator consumes the same quadrature
coordinates in their established order; arithmetic, norms, refinement decisions,
error precedence, and serialized results are unchanged. Conditional refinement evaluates only the requested rules.
Unsupported providers and unavailable parallel admission use the existing serial
route. Published artifact identities are unchanged.

Standalone prime-power responses use the existing bounded CPU/GPU action batches,
retaining canonical event and error order. Repeated bordered-residual checks
reuse admitted immutable source preparation at the actual working precision;
independent residual rows preserve their scalar arithmetic and ordered output.
The explicit CUDA policy applies to both standalone response and u-flow actions.

Finite cluster complement verification reuses MPFR scratch and temporarily
transposes its owned interval matrix for contiguous contraction reads, without
another dense allocation. Pivot selection, directed accumulation, guard attempts,
enclosure endpoints, and mathematical artifact identities are unchanged.
Operational phase timings distinguish inverse construction, contraction proof,
right-hand-side verification, and checkpoint storage.

Exact stored-point root discovery constructs its secular numerator with a
balanced dyadic integer product tree. Arb builds use FLINT polynomial products;
the portable route uses the same exact tree. Canonical rational coefficients,
root isolation, multiplicities, endpoint checks, and artifact identities are
unchanged. The existing source and working-memory admission rules still apply.

Certified finite-transform contours prepare immutable source and precision
data once, including the near-carrier Taylor powers, and reuse them across
segment evaluations. Each call owns its workspace under the shared memory
budget. Interval operations and accumulation order are unchanged; source data
are copied into the prepared context and released with its memory reservation.

Cold HP finite-Dirichlet mode recovery shares one source-bound, working-precision
guide spectrum across its selected vectors. It no longer repeats the complete
QR solve for each vector. Each vector retains its directed index, residual, and
angle gates; numerical operations after guide preparation and artifact identities
are unchanged. Progress distinguishes shared guide construction from recovery.

HP finite-Dirichlet prolate admission now estimates its banded recovery,
piecewise-linear sampling, and cache serialization storage against the active
run memory budget. It no longer applies Legendre polynomial work ceilings to
this different numerical model. A planning API checks the same resources before
primary acquisition. Numerical operations and artifact identities are unchanged.

Exact root discovery within a requested stored-point window admits exact-polynomial construction and
isolation against the configured run memory budget, with reservations retained
through root isolation. This replaces the fixed aggregate coefficient ceiling;
exact source values, endpoint semantics, rounding checks, and artifact identities
are unchanged. Progress messages distinguish polynomial construction from
isolation. Memory estimates are admission policy, not measured resident memory.

Finite-Dirichlet prolate comparisons retain recovered mode vectors and sampled
profiles as separate managed artifacts, with exact source dependencies. Warm
reuse avoids inverse iteration and profile production; verification and refresh
recompute them. The complete spectrum and established numerical values are
unchanged. See [the numerical model](PROLATE_NUMERICAL_MODEL.md).

Complete runtime target documents have configurable byte admission through
`XC_TARGET_MAXIMUM_BYTES` (64 MiB by default, at most 4 GiB), additionally bounded
by one eighth of an explicit research working-memory budget. Oversized documents
and provider request frames are rejected without dropping coefficients.

This release also includes the response-acceleration and retained-recovery updates below. Use the exact Git revision to identify a build.

U-flow prime actions reuse exact coefficient rows across bounded event batches,
with optional storage admitted by the shared memory budget. Exact quadrant
rejection avoids rational allocation for ordinary stored quadrature nodes.
Independent phase evaluations run in bounded parallel chunks with the same
interval operations, native exponent range, and ordered outputs.
Successful values, signed zeros, ordered failures, and artifact identities are
preserved. An explicit CUDA route contracts common-denominator coefficients
using exact integer products and rigorous interval radii, retaining the original
unique-rounding requirement. Workspace, tile rows, host workers, and event batch
size are configurable; CPU batching remains the default. See
[response performance](CCM_RESPONSE_PERFORMANCE.md) for scope and controls.

Exact interval contractions classify native-range, midpoint/radius, and first
product-preparation refusals as admission failures before any backend executes.
Failures after backend entry remain execution failures.

Prime-response event evaluation and verifying replay now retain the shared run
resource owner. Outer events execute sequentially while rows and root batches
remain parallel, avoiding simultaneous reservations for the whole worker pool.
Standalone exact point conversion respects the caller's explicit budget.
Implicit root responses support a configurable extra-precision guard ceiling
with admission for each actual attempt and unchanged correct-rounding checks.
Retained-source recovery can reconstruct explicitly finite runtime-reference
jets from authenticated projection coefficients, without evaluating a provider
or inferring an infinite tail. Previously successful artifact values and keys
are unchanged.

Stored-point response dot products retain their previous interval attempts and
then use an admitted exact-product sum when cancellation prevents resolution.
The shared response guard setting also applies to downstream stored-point
helpers, with workspace admission for extended attempts. Completed u-flow
derivative actions have validated local, build-bound checkpoints before channel
solves. Earlier successful artifact bytes and identities remain unchanged;
resource refusals and unresolved mathematical quantities remain explicit.

Finite signed and indexed transforms can retry cancellation-limited inputs
with additional directed-arithmetic precision. The legacy precision policy
and cache identity are tried first; only exhaustion of that policy selects a
separately identified extended attempt. Previously successful calculations
retain their arithmetic and artifact identities. Automatic retained-input
preparation uses the same extended transform support. Accuracy requirements,
source-state scope, and infinite-tail qualifications are unchanged.

Finite prime-power and u-flow responses now admit exact point-vector
conversion using its own allocation estimate instead of the unrelated exact
polynomial-construction estimate. Reservations include source exponent spans
and concurrent rational row workspace. Insufficient configured memory still
refuses the operation before conversion; exact arithmetic is unchanged.

Pure external-provider sampling now distributes interleaved points across
persistent workers, balancing uneven evaluation costs while preserving point
order, arithmetic, and the lowest failing-point result. Worker threads inherit
the run resource owner. New phase timings and rate-limited completion counts
separate provider setup and sampling from Fourier projection and checkpoint
work. Provider authentication, numerical payloads, and artifact identities are
unchanged by this scheduling update.

Exact HP products that exceed the single-pass residue family's reconstruction
capacity now use bounded signed-magnitude limb products on the selected backend.
Their shifted integer results are combined exactly before any Float rounding.
This allows high-precision shifted LU solves to continue using CUDA while
preserving successful arithmetic, factor identities, and saved artifact reuse.
Aggregate operation admission and retained workspace include the wider route;
device errors still propagate and no partial product is accepted.

Retained arithmetic preparation streams bounded row batches, releases exact
coefficient storage between stages, and defers dense block workspace until its
earlier owners are dropped. `XC_RESEARCH_PREP_WORKERS` controls preparation
concurrency independently of the global numerical pool and GPU scheduling.
For supported dyadic inputs, exact forms use bounded integer products and
triangular accumulators instead of retaining the full matrix-vector product.
The original rational route remains available outside the proved integer domain.
Exact tail splitting streams its differences and admits promoted output before
allocation, while preserving conversion and precision-check order.
Automatic finite-matrix diagnostics retain packed intervals, generate canonical
endpoint text on demand, borrow unchanged shifted entries, and transfer their
converted matrix into interval inertia. Reservations follow each diagnostic
and attempted precision guard. Numerical order, request hashes, retained
artifacts, and mathematical checks are preserved; memory stops remain
unretained. These reservations are allocation estimates, not process RSS limits.

CUDA product logging now defaults to the first admission and rate-limited
process-wide summaries of successful exact products and per-device residue
work. `XC_CUDA_LOG=verbose` retains per-product details; `XC_CUDA_TIMINGS=1`
remains independent. Errors, numerical execution, resource admission, product
reports, and artifact identities are unchanged.

Filtered Git metadata fetches now clear implicit-fetch configuration on both
success and failure. A failed configuration cleanup refuses reuse of the
affected session until explicit session cleanup. Local-commit cache hits retain
their existing command count. Artifact identities, payload authentication, and
publication compare-and-swap checks are unchanged.

Automatic dense LU workspace can grow after allocation-admission refusals when
wide dyadic exponent spans make CRT storage exceed its nominal-precision
estimate. Each retry releases the previous attempt and reserves its new
allowance within the original available run memory and automatic ceiling.
Explicit workspace overrides remain hard limits. Numerical arithmetic and
artifact identities are unchanged; arithmetic and device execution errors
still propagate without retry.

Natural-evenness measurement now has an explicit-cache entry point so callers
can retain its results and defer publication until a campaign finishes. The
ordinary managed entry point retains immediate finalization. Both routes use
the same numerical calculation, resource checks, and artifact identities.
Both public evenness entry points now share the primary path's run-resource
setup: an existing owner is inherited, or the configured working budget and
current pool establish one across source construction and both solves. This
removes the unscoped 1 GiB LU availability fallback on those routes, while
preserving the automatic ceiling, explicit overrides, arithmetic, and successful
artifact bytes. Shared-budget and pool-limit violations remain errors, and the
previous resource scope is restored on return or unwinding.

Exact CUDA products now zero-pad reduction dimensions to complete 16-element
tiles in both synchronous and pipelined execution. This avoids unsupported
integer GEMM shapes on recent CUDA libraries while preserving exact products
and artifact identities. Workspace admission includes the additional padding.

Publication now writes an operational attempt summary outside artifact
identities, distinguishes a closed telemetry handle from successful execution,
and shares one staged inventory snapshot and authenticated draft facts across
destination checks within each finalization. Explicit
retained-queue retry preserves normal author, mutation, nonempty-inventory and
destination checks. Resource progress identifies reservation estimates rather
than measured RSS and prints unlimited worker admission without a raw sentinel.

CUDA products automatically prefer two pinned transfer lanes when there are
at least 128 residue primes per admitted device. Both lanes are packed before
their transfers and exact batched digit products are submitted. Planning keeps
the synchronous path if optional symbols or additional workspace are unavailable,
or if the pipeline would lose an admitted device. Requesting the pipeline also permits synchronous CUDA if the workspace cannot fit it before work begins. Execution and arithmetic failures propagate. Exact CPU comparisons, lane reuse, wide CRT, and sanitizer checks passed
on one RTX 5090; this does not establish complete-workload or multi-device speedups.

Publication routes each encoded part directly to its authenticated source root
and batches missing-path checks by immutable Git commit. Bounded negative lookup
entries cannot survive a commit change. Cancellation, byte verification, routing,
authorization, and atomic compare-and-swap remain required. These changes reduce
local filesystem and Git-process overhead without changing artifact identities.

Retained arithmetic input preparation now admits checked problem shapes against
the configured shared memory budget rather than a fixed mode-count ceiling.
Exact rational scratch, output serialization, and checkpoint reads are bounded;
the bundled ordinate table remains an explicit mathematical prerequisite.
Numerical formulas, accumulation order, and successful artifact identities stay
unchanged.

Retained-source capture recovery can authenticate existing state, matrix, and
root parents without an acquisition fallback. A missing cluster basis may carry
an explicit source-bound preparation assessment. This records measured
norm, Rayleigh quotient, and residual with unresolved cluster coverage; it does
not establish a gap, isolation, simplicity, or a projection bound. Existing
resolved cluster reports retain their identities.

Unresolved cluster assessments validate their retained eigenvalue at the
authenticated source precision, matching the precision used to serialize that
measurement. Parsing its round-trip decimal at a higher working precision no
longer causes a false exact-equality rejection. This changes no numerical
calculation, report bytes, artifact identity, or unresolved scientific conclusion;
source binding and rejection of altered retained eigenvalues remain required.

Research response preparation reuses exact rational coefficients and common
directed quadrature factors without changing accumulation order. Prime-power
and u-flow diagnostics can share a run-owned bordered factorization after
binding the exact matrix, state, precision, exponent range, and arithmetic
identity. Retention is optional, resource-admitted, and skipped when it would
consume required working memory. Warm artifact reuse does not construct a
factorization. Numerical payloads and cache identities are unchanged.

Managed publication reads verified encoded parts from their original staging
roots and retains immutable Git sessions across dependency waves. Each
transaction still refreshes authorization, routing, and heads; acquires its
required lease; and performs atomic compare-and-swap. Shared temporary-disk
accounting includes every retained session. Ref verification batches related
queries, and `XC_PUBLICATION_FAMILY_WORKERS` allows a positive concurrency
limit with the existing default of four. See
[publication performance](PUBLICATION_PERFORMANCE.md). These changes preserve
artifact bytes and do not require cache resets.

HP CCM primary LU now uses dimension-bound panels and exact Schur products by
default for every dimension greater than one, including small claims. Initial
and shifted-refinement factorizations, standalone evenness, and bordered
prime-power/u-flow response solves use the same rule. Admitted CUDA devices
share prime-residue work; CPU execution retains identical product arithmetic.
The `hp` feature includes runtime discovery of CUDA 12/13 and cuBLAS, without a
CUDA compile/link dependency. Auto may choose CPU before dispatch; selected-GPU
failures propagate, and forced CUDA refuses unavailable execution. This changes
primary factorization/eigenpair identities and standalone cache stamps, including
the `Require` route. Both response envelopes independently stamp the arithmetic
at their bordered dimension `N + 2` before lookup. These artifacts require reader
0.17.0. Historical artifacts are preserved, and unchanged source matrices remain
reusable. This is a CCM LU integration, not GPU execution of every diagnostic or
a measured claim-speedup guarantee. See [controls and arithmetic](HIGH_PRECISION_PRODUCTS.md).

CUDA discovery reports visible ordinals and physical PCI bus IDs. Each admitted
GPU owns its handle and buffers, receives one reserved prime-residue product,
and then consumes a dynamic shared queue. Independent residue products require
neither peer access nor NVLink. Matching worker allowances reuse the caller's
Rayon pool instead of allocating a second pool for each product. Per-device `successful_moduli` counts record
actual work, and successful return requires checked cleanup and restoration of
the host worker's previous device. Admission remains bounded by workers, prime
count, aggregate workspace, and configurable free-memory headroom. CPU and GPU
execution retain identical exact integer results and the common LU arithmetic
identity `dense_lu_partial_pivot_dimension_panel512_exact_schur_v1`. Local
hardware validation used one RTX 5090 with CUDA runtime 13.2; physical two-GPU
validation and complete-workload timing remain for server runs.

Dense LU output tiling also handles pre-execution workspace refusals from the
integer bridge and modular reconstruction planner. A tile that fits initial
preparation but exceeds the combined product allowance is split before any
output update. Complete panel inner sums, rounding, and cache identities remain
unchanged. Backend execution and arithmetic-domain errors still propagate;
an irreducible tile that cannot fit the configured allowance still refuses.

The optional `arb` feature provides certified, nearest-even Gauss-Legendre
nodes and weights. Select `HighPrecConfig::archimedean_gl_generator =
GaussLegendreGenerator::ArbCertified` for Archimedean assembly. The default
remains `LegacyNewton`, with unchanged table, integral, and matrix identities.
The alternate generator has distinct identities before parent lookups and
retains rounding evidence; its certification does not bound quadrature
truncation or the assembled operator error. See
[high-precision products and quadrature](HIGH_PRECISION_PRODUCTS.md).

Arb builds use the installed shared GMP/MPFR libraries for both Rug and FLINT,
avoiding mixed bundled and system native contexts. Matching development headers
and runtime libraries with thread-safe MPFR are required; a native build probe
checks that prerequisite. FLINT must be built with thread-local storage,
which the bridge enforces at compile time. Builds without Arb retain bundled
GMP 6.3.0 and MPFR 4.2.2. The qualified Arb system stack uses FLINT 3.0.1,
GMP 6.3.0, and MPFR 4.2.1.

Archimedean integration releases completed batches of prepared node tables.
Successful arithmetic and result ordering are unchanged. Concurrent failures
are selected deterministically by table order, then mode index; resource
admission also checks the actual stored-point exponent spans before expansion.
Ground-index admission accounts for live MPFR intervals and exact pivot
temporaries rather than charging removed dense rational matrices. These are
ownership estimates under the run budget, not process-RSS guarantees.

Large managed ZIP writes use a buffered staging file instead of retaining a
second complete compressed object in memory. Encoding settings, object bytes,
logical digests, and artifact identities are unchanged. Publication verifies
concurrent existing objects and cleans up owned staging files on ordinary
failure paths. Filesystems without hard links retain the earlier buffered
publication behavior. Optional performance reports separate compression,
synchronization, hashing, and object/manifest publication time.

Explicit product APIs provide exact stored-dyadic HP products, exact integer
modular products, and a CUDA INT8 backend with full CRT reconstruction.
They enforce explicit shape, precision, exponent, operation, and workspace
limits. HP outputs select one final nearest or directed rounding; this generally
differs from legacy sequential rounding. Integrated CCM blocked LU uses these products;
the explicit low-level legacy LU API retains its prior arithmetic. See [high-precision products](HIGH_PRECISION_PRODUCTS.md)
for features, build requirements, resource limits, and the arithmetic contract.

Retained Tau decoding uses two typed passes over authenticated seekable payload
streams. Metadata and shared resource checks precede the final Float allocation;
neither full JSON bytes nor decimal entry strings are retained in a second full matrix.
Stored values, signed zeros, source admission, and exact-symmetry checks are
preserved. Malformed scalar errors can include JSON location context. Fixed
payload and matrix-memory ceilings are replaced by the caller's run budget;
owned clones share one reservation. Read-only cache sessions honor larger explicit
budgets. Backfill and retained finite replay use these readers without rerunning
primary computations. Scratch disk must accommodate the logical decoded payload.
Automatic finite diagnostics above dimension 512 use checked shape/work admission
and a new identity only for those formerly blocked shapes. Convergence input-size
checks and hashing stream without a second complete JSON allocation.

Arb workspace admission counts byte-sized limb storage rather than interpreting
bit counts as bytes. GL mapping, integral batches, and the SafeCapped owner
callback propagate cooperative run resources. Explicit source-run budgets are
preserved; mathematical precision, integrity, and proof checks are unchanged.

This version changes public Rust APIs. Solver reports expose operator-application
error evidence, `ApproximationKind` has an `OperatorApplication` variant, and
`CcmStoredStateResolution::residual_angle_upper` is optional. Applications that
construct reports or exhaustively match these types must update their code.
See [execution and evidence contracts](EXECUTION_EVIDENCE_CONTRACTS.md) for
migration and resource-lifetime details.

Stored-state resolution separates residual inclusion from conclusions requiring
an admitted ground index. The default `Require` policy preserves the 0.16
resolution record format; the default LU change separately versions its
Weil-eigenpair semantic identity. The opt-in
`RecordOutcome` policy uses a distinct resolution identity; when index admission
fails, separation and angle conclusions are unavailable with an explicit reason.
Its earlier eigenpair records and dependent results require recomputation.
The policy, rather than the eventual proof outcome, determines the identity.
Native operator cross-check records use v3 semantics to include action-error
agreement. Default matrix, quadrature, and sector-gap-certificate identities and
their managed artifact floors remain unchanged at 0.16.0. There is no general
artifact cache reset. New artifacts record producer 0.17.0; publication retains
the existing producer-version monotonicity rule.

Validated runtime values use explicit run lifetimes, shared ownership, and
runtime-byte accounting. The legacy owned memoized resolver still validates
its result but no longer retains an implicit process-wide copy. Retained runs
share decoded matrices and input admission, account for active diagnostic
workspaces, and execute diagnostics inline under the shared run budget so
speculative work cannot consume their required memory allowance. This removes
speculative overlap for budgeted capture. Arithmetic-energy admission follows
its owned arrays and streamed matrix actions, with the full guard ladder and
report serialization included. It no longer charges for dense scratch copies
that the evaluator does not allocate. Resource estimates are conservative and
can block a diagnostic when its configured
budget is insufficient; they are not measurements of process RSS.

Ground-index checks avoid redundant decimal conversions, and directed inertia
uses reusable scratch values without changing arithmetic order. Root validation
can run concurrently with stable result and error ordering. Execution
checkpoints remain build-bound and are revalidated before reuse.

Operator reports preserve declared approximation allowances separately from
ordinary scalar roundoff. Inconsistent coverage cardinalities are reported as
unassessed. Decimal formatting retains the established output while avoiding
allocations proportional to exponent magnitude. Parallel MPFR entry points
check worker exponent-range agreement.

External-provider failures retain bounded diagnostics and exit information
without echoing untrusted protocol fields. In particular, malformed protocol
version values are no longer reproduced verbatim in error messages.


## 0.16.1 (2026-10-16)

Version 0.16.1 is the 0.16.0 release as amended through 2026-10-15, published
under its own version. The `v0.16.0` tag moved as those amendments were
published; pinning `v0.16.1` identifies this code exactly. The amendments are
described under 0.16.0 below, including the removal of in-capture comparison
cohorts, blocked reporting for declared arithmetic limits, and the publication
and preparation speedups.

No computation, artifact format, semantic identity or cache rule changes.
0.16.1 reads and reuses 0.16.0 artifacts unchanged, and the producer and
reader floor stays 0.16.0. Artifacts it publishes record producer 0.16.1.
Publication is producer-version monotonic per semantic identity, so once a
shard holds an active 0.16.1 entry for an identity, 0.16.0 can no longer
publish that identity there; applications sharing artifact repositories should
move to 0.16.1 together.

## 0.16.0 (2026-10-02)

This release starts a clean artifact fabric: identities, receipts and capture
plans change, and artifacts from earlier releases are not reused. Every managed
family and kind has producer and reader floor 0.16.0, so earlier artifacts are
cache misses and are recomputed, and earlier readers refuse 0.16.0 artifacts.
The CCM evidence family registers `ccm_root_certification_report`,
`ccm_assembly_error_analysis` and `ccm_checkpoint_spectra`.

Ultra (capture-plan v7) adds two measurements that give CCM datapoints
trustworthy digits. `assembly_error` bounds the stored Tau matrix against the
exact finite Weil form at the declared cutoff, integer or fractional, using the
cutoff-free FLINT/Arb closed form, and converts every retained stored eigenvalue
enclosure into an exact-form enclosure, including exact-form root enclosures
through a Davis-Kahan state bound and interval Newton. `checkpoint_spectra` encloses the lowest
eigenvalues, gap and gap ratio of leading even-sector blocks along a dimension
ladder. See [capture levels](CAPTURE_LEVELS.md#exact-form-error-bars-and-checkpoint-spectra-v7).

Root certification in a retained run now certifies what is certifiable and
retains everything else: every requested ordinal is either certified, computed
but not certified (with its reason), or neither. Stagnated roots receive a
certified enclosure when one exists, and disagreements are flagged instead of
failing the measurement. Fractional cutoffs are certified and replay.
Sector-gap certification in the maximum-capture path is additive too: a
certification that cannot complete records its reason instead of ending the
capture.

Capture receipts record measurements that are retained artifacts by reference
instead of embedding a second copy; `measurement_value` reconstructs and
verifies them.

Archimedean quadrature orders now also meet a per-mode Bernstein-ellipse
requirement that accounts for oscillation growth. With an explicit low
`quad_points` floor, small cutoffs (lambda squared below about 11) previously
under-resolved middle modes: about 2^-244 instead of the intended 2^-320 at
lambda squared 2 and 256 bits. Default floors at lambda squared 2 and above
select the same orders as before, so those artifact identities are unchanged.

Production root certification derives the exact secular numerator once and
counts pole windows from one shared FLINT/Arb isolation of the pole span. A
root ball touching a window boundary falls back to the direct window count, so
certificates are unchanged; the first-fifty example now certifies and verifies
about ten times faster. Certification phases report `ccm.roots.*` timings and
print progress (see [performance reporting](PERFORMANCE_REPORTING.md)).

Archimedean integrals prepare their node-only terms (density, decay and
weight products) once per quadrature order and share them across every mode
using that order. Each mode's interval enclosure is formed by the same
operations as before, so the correctly rounded integrals and every Tau,
eigenstate and root artifact are byte-identical while the stage does less
repeated work.

Library progress messages go through one facility,
`xc_core::set_message_sink`. Without a sink they print to stderr exactly as
before; applications can silence, capture or forward them.

### Cache reuse admission

Ordinary computed reuse of a cached artifact now admits it with quick sanity
checks instead of repeating the computation or proof that produced it. Fresh
results still pass every gate when they are produced, and the explicit
verification mode (`VerifyAgainstReference`) or a request above computed
assurance still replays the full computation or proof. Content digests,
semantic identities, dependency joins and publication privacy are unchanged.

- Weil eigenpair: every O(d^2) gate (eigenstate contract, full-Tau residual and
  its stopping evidence, polishing floor, stored-state resolution record) runs
  on reuse; the O(d^3) directed ground-index inertia proof runs for fresh states
  and explicit verification.
- Sector transform: the payload records the exact source-matrix eigenvalue
  allowance established by the full directed Gram and A Q = Q T proof at
  production. Reuse checks three fixed Gram and A Q = Q T columns at the proof's
  tolerances, O(d^2). The transform identity advances to
  `ccm-parity-householder-basis-recorded-allowance-v0.16.0-v2`; earlier
  transforms and their dependents are recomputed once.
- Sector-gap certificate: reuse performs every structural, digest,
  canonical-derivation and outcome check, without the interval inertia replays.
  The public verifiers always replay the full proof.
- LU factorization: three directed PA x = L(U x) probes, O(d^2), instead of
  full reconstruction.
- Gauss--Legendre rules: O(n) structure, moments and three probes; fresh rules
  and `verify_gl_cache_dir` check every root.
- Prime-power and u-flow responses: source joins, shapes, finite values, vector
  norms and recorded residual acceptance, without event-by-event replay;
  u-flow derivative actions are computed only on a miss.
- Prefix and retained-reduction reports: the O(d^2) checks described in
  [numerical compatibility](NUMERICAL_COMPATIBILITY.md).
- Discretization distance: the weighted integrals run only on a miss or under
  explicit verification.

Successful source-bound proofs (ground index, sector transform, sector-gap
certificate, Mellin rule, prolate spectrum) are also reused within a thread for
identical inputs. Sanity checks detect storage and association errors; they are
not proofs, and a forged payload with a matching forged manifest requires
explicit verification to detect.

Numerical stage workspace checks that previously used a fixed 8 GiB limit
(parity projection, prime-power and u-flow responses, response point
arithmetic, root conditioning and response, sector-gap scaling, sector
transform and vector validation, spectrum accuracy, prefix decoding, prime
assembly and research preparation) now use `XC_RESEARCH_WORKING_BYTES`, whose
default remains 8 GiB.

### Private publication coordination cleanup

A clean private publication release now deletes the shard's
`xcelerator-coordination` branch with a compare-and-swap on the releasing
holder's exact head, instead of leaving a released-state commit behind. The next
publisher recreates the branch atomically, and a publisher that finds it removed
mid-acquisition retries. Fencing is unchanged: renewals, batches and releases
name exact commit identities that a recreated branch never matches. A branch
left by a crashed publisher is taken over after expiry and removed by that
publisher's release. Existing released branches are removed by the next
publication to their shard.

The GitHub API authentication and permission probe, a read-only request,
retries transient failures: transport errors (resolution, connection, timeout,
TLS, empty or partial replies), HTTP 408, 429, 500, 502, 503 and 504, and 403
responses that GitHub marks as rate limits, waiting for the stated
`Retry-After` or rate-limit reset. Each attempt runs separately, so only the
final response is decoded. At most four retries are made, and a retry starts
only within two minutes of the first attempt; a rate limit that resets later
fails at once. Other HTTP errors are not retried. Previously one transient
failure aborted that invocation's publication after its computation had
completed. A failure now names the HTTP status or curl exit code and the
number of attempts.

A later publication in the same process keeps the already-published parents of
its new artifacts in its dependency closure, matched by exact identity, so each
child's dependencies map to the published identities exactly as they would in a
fresh process. Previously a run that published twice in one process (the
evenness measurement, then the claim capture) could fail with "publication
closure is missing exact dependency" for a parent the first publication had
already published. Republishing a parent finds it present and commits nothing.

### Performance and large-configuration repairs

Every change below is deterministic: parallel stages preserve each value's
operation order, fold sums in their original order and report the first error
in a fixed order, so repeated runs produce identical results at any thread count.
New parallel MPFR stages, the interval inertia rows and the selected
bisection first confirm that every worker of the Rayon pool shares the
caller's exponent range, and stop with an error otherwise. The Toolkit never
changes MPFR exponent bounds; the check rejects pools configured otherwise.
Unless noted, results and cache identities are bit-identical to the previous
build.

- Selected tridiagonal eigenvalues: once Sturm bisection isolates an
  eigenvalue, a point Newton guide places two points whose directed counts are
  verified; the remaining bisection steps are replayed by comparison with them.
  Enclosures, counts and iteration totals are unchanged.
- Interval inertia: the historical first-signed pivot route (portable schema 2)
  uses the same order-preserving parallel Schur rows as the stable route.
- Sector-gap certificate production no longer repeats its full-matrix inertia
  computation in-process before the documented independent replay.
- Continuous L1 profile bounds evaluate their nodes in parallel; interval
  elimination rows and complement columns run in parallel.
- A successful validation of external research inputs is remembered per thread
  (up to eight inputs) for their exact content and MPFR exponent range.
- Managed publication runs in artifact dependency waves, with the family
  groups of each wave publishing concurrently (at most four). An artifact
  publishes after every exact parent that the same run publishes and that is
  not already present at the destination; a parent in another family
  publishes in an earlier wave, so families that depend on each other in both
  directions (such as evidence and distance artifacts) publish across several
  waves. An artifact whose exact parent did not publish is skipped with an
  error naming that parent, while unaffected artifacts of the same family
  still publish. A parent already present at the destination, or committed
  by a family transaction that later failed (found by rechecking the
  destination), never blocks its child. A historical closure artifact may
  publish after the newer artifact that shares its semantic key, which it
  could never replace in the live index. Which artifacts publish depends only
  on transaction outcomes, destination contents and the planned dependency
  graph; reports and the first error keep a fixed order (per wave, skips and
  then transaction results, each in family order).
- Response stages report timing for velocity actions, bordered factorization
  and response solves.
- Shift-invert Krylov solves each restart's inverse images concurrently with
  its one retained factorization, and forms Gram-Schmidt, projection and Ritz
  products and element updates in parallel; every sum is still added serially
  in its original order. The solver first confirms that every worker shares
  the caller's MPFR exponent range.
- Matrix construction evaluates quadrature node terms, prime-power mode sums,
  archimedean and prime matrix cells and the component sum in parallel. Each
  entry keeps its operation sequence, and results are scanned in row-major
  order, so the first error or unresolved rounding is the one the serial loop
  reported.
- Decimal scalars are validated in place instead of being copied first.
- Large cached payloads (Tau, prime component, parity sectors, eigenpair) are
  decoded and validated once per process for identical payload bytes and an
  identical validator context, then reused from a bounded in-memory memo that
  is never persisted. Every use still reads and hashes the payload, selects
  its manifest, records access and stages it for publication. Validation
  contexts include the MPFR exponent range under which the payload was
  parsed. The dependency closure walk reads each exact identity once.
- Interval multiplication with point operands uses two or four directed
  products instead of eight; directed sine, cosine, hyperbolic sine and
  `expm1` evaluate one bound and derive the other from MPFR's exactness flag;
  mode integrals evaluate sine and cosine of one phase together. Enclosures are
  unchanged.
- Full-Tau residual bounds run their rows in parallel and are evaluated once
  per eigenpair validation instead of up to four times. Interval inertia no
  longer copies the updated triangle after each pivot.
- Research capture runs cutoff-free assembly, arithmetic input preparation,
  operator-cluster loops, trial-vector forms and components, profile pairs and
  verified-matrix state errors in parallel. The certificate replay recognizes
  the assembly already produced in the same process by its exact digests;
  contour endpoints are evaluated once; certificates and external research
  inputs are serialized and validated once per capture. Arb evaluations keep
  their calling thread and original order, because Arb caches constants per
  thread.
- Six Arb-free finite diagnostics (`continuous_l1_bound`,
  `finite_section_transfer`, `finite_tail_bound`, `spectral_cluster_bound`,
  `trial_vector_energy`, `trial_vector_parity`) may be computed ahead on one
  background lane once their inputs are final, but only those a caller has
  declared with `set_lookahead_requests`. Look-ahead work reads no cache and
  writes no file; diagnostics with local checkpoints are never computed
  ahead. A precomputed result is used only when its exact inputs match the
  capture's own; cache access, staging, receipts, progress lines and errors
  occur at the capture's place in the serial order.
- Gauss-Legendre recurrences multiply and divide by exact machine integers
  where these are exact at the working precision; the full-rule check after a
  root-parallel construction runs in parallel. Eigenfunction profile values
  and the deviation decomposition's auxiliary series are evaluated in
  parallel and consumed in their original order.
- Retained trial components, finite-diagnostic and energy inputs and external
  research input files share one fixed byte limit,
  `capture_runtime::RESEARCH_INPUT_MAXIMUM_BYTES` (4 GiB), instead of 48 MB
  and 64 MiB. The declared working budget still decides whether the work may
  run. Large configurations (about N >= 170) therefore compute trial-vector
  energy and its dependants instead of omitting them; smaller ones are
  unchanged.
- `XC_TARGET_PROVIDER_PURE=1` declares the authorized runtime-target provider
  pure, so its successful replies are reused within the process; see
  [runtime targets](RUNTIME_TARGETS.md). Without it nothing is reused.
- Publication fetches the destination manifests and batch records that its
  already-present checks may read in two batched requests per family instead
  of one request per document. Every document is still read, hashed and
  validated, and a failed prefetch only falls back to individual reads.
- The `Auto` eigenstate route depends only on the request: legacy inverse
  iteration up to the Krylov guard size, otherwise shift-invert Krylov, with
  legacy only after Krylov's deterministic refusal. Previously a cached legacy
  eigenpair above the guard size was returned in place of the Krylov result,
  so a warm cache could yield different eigenpair bytes than a cold one.
- Operator-cluster feedback uses a midpoint-preconditioned verified solve
  instead of directed interval elimination, whose widths compound and could not
  resolve large complements. Enclosures differ from earlier records, so the
  `operator_cluster` identity records `complement_solve`; earlier records are
  recomputed once.
- The automatic finite-matrix diagnostics (`directional_error_bound`,
  `finite_tail_bound`, `spectral_cluster_bound`) no longer stop at a fixed
  120 MiB serialized-input limit. The declared working-byte budget governs
  them, the convergence solver accepts inputs up to
  `convergence::MAXIMUM_INPUT_BYTES` (16 GiB) instead of 128 MiB, and a
  result stopped by a resource limit is reported as blocked and never
  retained. Their identities record `automatic_matrix_admission`, so earlier
  blocked records are not reused. The solver's 512-dimension limit is
  unchanged.
- Finite convergence checks (`xc_solver::convergence`) count inertia by
  interval LDL with symmetric diagonal pivoting, eliminating the largest
  rigorously separated pivot (`symmetric_inertia::inertia_stable`), instead of
  the first-pivot order. The first-pivot order divided by tiny early pivots and
  its Schur widths hid later signs: at dimension 501 the automatic
  `spectral_cluster_bound` and `directional_error_bound` reported "shifted
  inertia pivot unresolved" at 3450 bits, and a first-signed-pivot
  reproduction of the same shifted forms stayed unresolved at 4410 bits,
  while the pivoting route resolves them at 3450. Inertia does not depend on the pivot order, so counts
  resolved before are unchanged; report semantics advance to
  `finite-convergence-witnesses-v3`.
- The automatic finite-matrix diagnostics also retry an unresolved pivot or
  Gram bound at 256 and then 1024 guard bits above the source precision, the
  ladder the primary ground-index proof uses. Results resolved at 64 guard
  bits are unchanged. Finite-diagnostic capture semantics advance to
  `ccm-finite-diagnostic-capture-v7` and the automatic identities record
  `automatic_matrix_precision`, so records made with the old route are
  recomputed.
- The sector-gap certificate proves full-matrix positive definiteness with a
  new portable inertia schema 4 (`build_portable_interval_inertia_certificate_mpfr_stable`),
  which uses and replays the same pivoting route. Schema 2 left 481 of 1001
  pivots unresolved on the positive definite N=500 matrix at 3386 and at 4410
  bits; schema 4 proves all 1001 at 3386. The cutoff-free inertia semantics
  advance to `mpfr-directed-interval-ldlt-stable-pivot-v2`; earlier schema-2
  certificates remain replayable.
- The operator-cluster complement solve continues its guard ladder to 16,384
  extra bits (previously 4,096). Its feedback entries are required to the
  requested relative precision after cancelling terms as large as the
  complement condition number, which can exceed 4,096 bits at dimension 1001
  (an estimate, to be confirmed by the large reruns). The producer ladder, the
  request's `maximum_cluster_operator_guard_bits` and report admission share
  one definition: the recorded arithmetic precision must be the requested
  precision plus one ladder guard. Vector scratch is admitted per guard, so a
  guard that exceeds the working-byte budget is not tried; the report is
  budget-limited, with or without an earlier measurement, and is never
  retained, so a later run with a larger budget computes instead of reusing
  it. The same holds for a partial report stopped by the complement
  factorization workspace, whose reason now names the working-byte budget
  (previously such a partial report was retained and reused). Results resolved within 4,096 bits are unchanged;
  the identity records `complement_guard_bits`, so earlier unresolved records
  are recomputed. An unresolved record names the step that failed (workspace
  or scratch budget, the solve bound, or the feedback precision) and the
  precision reached; a rank or narrowness failure before the solve is still
  reported generically.
- The reply memo of a provider declared pure (`XC_TARGET_PROVIDER_PURE=1`)
  keys entries by a SHA-256 digest of the provider, target input and
  precision instead of the serialized target input itself, and is bounded by
  entry count and by a logical budget of 512 MiB of key and value text (string
  lengths, not allocator or process memory); a reply larger than the whole
  budget is returned without being remembered. Each key
  previously embedded the whole input (megabytes at high precision): runtime
  target sampling at cutoff 100 and 1000 digits grew the process by about
  44 GB. Provider replies and every result are unchanged.
- Large results are held fewer times in memory, with identical bytes and
  digests. Measurements recorded by reference are privacy-checked in place and
  digested by streaming their canonical JSON (`research_digest_value`,
  `validate_secret_free_value`) instead of being copied into further JSON
  trees and a full canonical string. Within the JSON round-trip gate on
  produced and reused payloads, one typed value and at most one re-encoding are
  alive at a time besides the caller's payload, and the final re-encoding is
  compared by streamed SHA-256 and length
  (`finite_json::digest`). `ContentDigest::sha256_json` and
  `sha256_finite_json` hash a value as it is written; the portable inertia
  certificate identifier and matrix digest no longer clone or buffer the
  matrix. Sector-gap certification releases the assembled cutoff-free matrix
  and its full-dimension interval copies as soon as they have been used, and
  serializes evidence bytes only for a staging sink. Validating a retained
  certificate keeps at most two full-dimension matrix representations alive
  and digests its interval records by streaming.
- Runtime-target research sampling evaluates a provider declared pure in
  several provider processes at once, by default as many as the Rayon worker
  count with a cap of 64 (`XC_TARGET_PROVIDER_WORKERS` overrides it). Values
  are combined in point order, so samples, sums and identities are unchanged.
  The stage previously ran one provider call at a time: at N=800 that is
  12,801 sequential evaluations.
- Further research stages that ran on one or two cores now run in parallel,
  with unchanged results:
  - Target comparison evaluates its grid through the same pure-provider
    workers and accumulates each projection coefficient in point order.
  - The certified contour evaluates segments in parallel waves that its
    traversal consumes in order.
  - Streamed trial energy (`trial_vector_energy`, `trial_vector_parity`)
    parses each stream block in parallel and gives each output coordinate to
    one task that adds its terms in stream order. Every partial sum, rational
    bit-growth check, operation count and failure is the sequential one, at
    any thread count and block size, and no per-thread copies of the
    accumulators are kept.
  - The continuous weighted L1 bound converts each profile's coefficients once
    and evaluates its grid nodes in parallel.
- When the automatic eigenstate policy's shift-invert Krylov route refuses
  (no unambiguous converged target), the refusal is recorded with the
  workstation's research checkpoints, bound to the exact Krylov eigenpair
  identity, and never published. A rerun with the same inputs goes straight
  to the legacy inverse-iteration fallback, whose eigenpair is unchanged,
  instead of repeating every restart.
- Before its first restart, the shift-invert Krylov route counts the stored
  source's eigenvalues within a quarter of its boundary-cluster tolerance of
  the target. When more than the requested number lie there, acceptance is
  impossible (any boundary that passes the cluster test encloses them all),
  so the route refuses at once and the automatic policy falls back as above,
  even on a first run. A Krylov run that can succeed is unaffected; accepted
  Krylov eigenpairs and their identities are unchanged.
- Research analyses, finite diagnostics, retained-prefix, reduction and
  state-geometry results identify each parent by its kind, semantic digest
  and content digest, not by its store-local logical key. A parent resolved
  from a remote shard by identity carries a synthetic `closure/...` key, so a
  workstation that had not computed the parents itself formed new identities
  for the same inputs, recomputed every research analysis and published
  duplicates. Extended diagnostics bind their eigenstate by the same identity
  instead of its manifest tags, which carry storage and transport provenance.
  A locally stored prefix or reduction child accepts the same complete parent
  set under other store labels. A published child keeps its exact canonical
  ancestry check; when parents computed on the workstation cannot establish
  it, the child is a cache miss and is recomputed (required reuse reports the
  miss), while conflicting ancestry is still rejected. The identities of these results change once;
  manifests keep their resolvable parent keys, and research records list
  parents by identity.
- A warm run spends less time outside computation. Results, identities and
  published sets are unchanged.
  - Publication checks the GitHub credential for every destination repository
    right after reading the shard layout, before the dependency preflight, so
    a missing or read-only grant fails in seconds rather than after minutes of
    destination reads.
  - The dependency preflight fetches, in one batch per destination shard,
    the manifests and index partitions its exact existence checks read, and
    each family's destination check fetches its index partitions in one batch.
    Historical batch records are fetched together after their listing. Every
    document is still read, hashed and validated individually at the same
    revision, so each decision is unchanged; a failed batch only costs time.
    Absent paths in a batch are skipped (`prefetch_present_committed_paths`).
  - A reused sector spectrum takes its transform's admitted similarity
    allowance instead of proving it a second time. The full O(n^3) transform
    proof still runs where the transform is produced and under explicit
    verification.
  - The polynomial basis of the retained arithmetic preparation is formed per
    lattice mode in parallel, and finite reference jets per root; both are
    assembled, with the first error, in the serial order.
- Capture no longer forms comparison cohorts. Previously each run registered
  its state under the managed cache's `research-cohorts` directory and bound
  every compatible eigenstate it found in the machine's local cache into its
  external research input, so the same configuration received different
  research identities on different machines or at different times, and about
  thirty dependent analyses were recomputed instead of reused. A run's research
  now depends on its configuration and explicit inputs alone; without supplied
  comparisons, configuration comparison and the dimension/precision budget are
  retained as awaiting a cohort. Cross-run comparison is a separate step once
  the intended runs are complete, over a declared frozen set of retained states
  supplied as `completion.comparisons` or an explicit refinement cohort.
  `XC_RESEARCH_COHORT_DIR` and the `ccm::research_cohort` module are removed;
  existing `research-cohorts` directories are no longer read and may be
  deleted. The research identities of runs that had discovered a cohort change
  once.
- A capture diagnostic stopped by a declared limit of its configured
  arithmetic is reported as blocked, with its reason, instead of failed. The
  limits are a transform or arithmetic left unresolved within its guard bits,
  and an exact polynomial or vector over the rational workspace budget. Large
  configurations meet them routinely on smaller machines; for example, λ²=1000
  at N=800 leaves the indexed and signed transforms unresolved and exceeds the
  workspace for the exact secular polynomial. Every other error is still a
  failure.
- A sector-gap certificate that remains inconclusive after every bracket
  expansion and proof precision is recorded as an unresolved measurement
  with its reason, not a failed capture: it certifies neither a simple
  finite ground state nor positive definiteness. A bracket that encloses
  several eigenvalues, and every other certification error, still fails.
- Sector analysis reports each conclusion on its own: depths, GapLog,
  difference depth, ordering and even simplicity. Previously one eigenvalue
  without eight resolved relative bits discarded the whole sector analysis,
  and with it natural evenness and the sector-gap certificate attempt.
  - `CcmSectorGapHp` fields that may be unresolved are now `Option`
    (`ordering: Option<i8>`). `even_simple` is `false` when not established,
    and `unresolved` lists the reasons.
  - Unresolved values are `null` in the sector-gap payload, including a depth
    whose point value is zero (for example, equal ground point estimates with
    separated source enclosures). A fully resolved record keeps its earlier
    bytes and identity.
  - Coverage counts a record with unresolved conclusions as unresolved, and
    evenness reports a resolution limit when the ordering or the even ground
    state is unresolved.
- `HighPrecConfig::ground_index_policy` (`CcmGroundIndexPolicy`) adds an opt-in
  `RecordOutcome` admission for configurations whose lowest stored eigenvalues
  are unresolved at the working precision. The ground-index proof still runs.
  A state whose proof fails or stays inconclusive is retained, and the outcome
  and reason are recorded in the eigenpair payload and identity, instead of
  aborting the run. The default `Require` is unchanged, as are its identities
  and payloads. `HighPrecResult::ground_index_admission` (and the portable
  primary result) reports the recorded outcome, cold or reused. It is absent
  under `Require`. A failed proof is now remembered for identical inputs within
  a thread, like a successful one, so admission replays it without recounting
  the inertia.
- Capture preflight and the transform enclosure receive the run's sector-gap
  certificate by reference instead of a copy of the external input with a
  copy of the certificate inserted. Identities, outputs and the precedence of
  a certificate embedded in the input are unchanged.
- The sector-gap certificate measurement is digested by streaming
  (`research_digest_streamed`), and the capture holds only the certificate
  without its two matrix fields, from which coverage is computed
  (`CapturedDiagnostic::by_reference_omitting`,
  `finite_json::to_value_omitting`). Receipts are unchanged.
  - Precondition: the value must serialize repeatably, including its keys,
    values, variants and traversal order, and must have unique object keys.
    Within that domain the streamed digest equals `research_digest`, with the
    same secret screen and map-key conversion.
  - Duplicate object keys are rejected, where `research_digest` keeps the last
    value. Some detected shape changes are rejected too, but the writer does
    not verify repeatability or guarantee rejection of every violation.
    Derived serialization alone does not ensure repeatability when a field has
    a stateful custom serializer or the data changes concurrently.
  - Omission requires a top-level struct or map. It refuses any field that
    coverage reads, so a view's coverage equals the full value's.
- Independent root certification counts and isolates roots with a directed
  pole-gap census when the exact secular numerator exceeds its rational
  workspace budget, instead of leaving every ordinal uncertified. Sources that
  fit the budget keep the exact FLINT/Arb route and unchanged certificates;
  each certificate records and replays its route. The root certification
  report identity advances, so earlier reports are recomputed once.

### Integrity repairs

This release repairs additional formula, rounding, validation and API-contract
defects. These repairs align CCM discovery pole spacing with
refinement, apply the CCM basis phase before Sonin compression, make mixed energy
component selection explicit, and decide resolution acceptance from losslessly
retained measurements with conservative arithmetic. Changed discovery, resolution
and energy identities prevent reuse under obsolete request semantics.

Root discovery preserves sampled endpoint zeros. Native Maynard adapters reject
nonzero exact values lost during binary64 conversion or action arithmetic.
Shift-invert callbacks must return finite values at the required precision.
Eigenpair reports distinguish residual convergence, local Ritz separation and
full-space numerical target ordering; none implies a new interval certificate.

Cache repairs enforce dependency quality and revocation across reuse paths,
reject cycles, bind capacity to the actual repository, and account for ledger
bytes before admission. Root-only payload checks report Root; Full validation
requires a completed matching dependency closure. Reader sessions clean their
owned temporary Git state, with measured resource checks after fetch. Cache
writes and staging metadata use atomic replacement and bounded decoding.

Assurance requires explicit accepted comparison evidence for CrossChecked.
Quadrature callers handle an optional persisted manifest. Archive receipts use
valid calendar timestamps, exact fractional ordering and artifact-bound
provenance digests. Independent PARI/GP eigenvalue fixtures are included.

Historical research outputs require replay where affected; this repair does not certify
all past results or establish universal numerical correctness.

The standalone Gauss-Legendre, tau, Weil-eigenvector and prolate caches now
live under `$XC_CACHE_ROOT`, or the per-user cache root shared with the managed
cache when that variable is unset. They previously defaulted to `data/` under
the working directory, so runs started inside a checkout wrote cache files
into it. Existing files there are not migrated; they are recomputed on first
use. Tests create their scratch directories outside the checkout and remove
them when they finish.

The research working-memory cap (`XC_RESEARCH_WORKING_BYTES`) is not part of
artifact identity. A diagnostic that the cap leaves unresolved is returned in
the capture but not retained, so a later run with a larger cap computes it, and
a complete result is reused whatever cap produced it.

Every Ultra measurement reports numerical coverage rather than unassessed:
distance profiles, rules, refinements, verdicts and projections; evenness;
sector gap and spectra; prefix ladder and checkpoints; retained reduction; root
band and conditioning; prime-power and u-flow responses; operator energy; state
geometry; assembly error; reference projections; the sector-gap certificate;
and target comparison. Each row is counted as resolved, qualified or
unresolved, and a result reported without countable rows is unassessed. Rule
construction and the distance captures report progress. A runtime-target provider that answers with another
protocol version is named in the error.

Prepared arithmetic inputs place the lattice origin mode (z = 0) in its own
partition: the origin's mass is reported without an inverse moment, and the
nonzero modes keep finite inverse moments instead of being left unresolved. The
directional-response memory estimate counts the perturbation and derivative
scalars it holds rather than every byte of the serialized research input. New
shard ledgers name the producing Toolkit version in their initialization commit. Gauss--Legendre
rules built by the distance captures and the concentration matrix use the same
planned root schedule as the operator precompute, so they compute roots in
parallel when GL root parallelism is enabled instead of always serially.

A requested sector-gap certificate is resolved once per run and supplies the
source assembly certificate to capture preflight and the transform enclosure
(bound to their identity by its manifest, checked to be that manifest's
payload, and never copied into the external input artifact). Its sector and
certification options are fixed by the first request of a retained run; a
different request requires a new run. The capture receipt records the certificate by reference, like the
root certificate, instead of embedding a second copy. Research reports write
exact integers (counts, byte sizes, availability flags) as integers.
Exact-form eigenvalue and gap bounds in `ccm_assembly_error_analysis` are
exported with the precision of their internal enclosure (outward rounding), and
resolved digits are computed from the exported bounds with directed logarithm
rounding; previously the endpoints kept 20 significant digits while the digits
were reported from the narrower internal enclosure. The dense HP generalized
solver verifies its result in the original pair from exact products of the
stored inputs, rounding each residual component once, so inputs finer than the
working precision and small terms beside large ones are no longer lost before
acceptance. Acceptance uses an upper bound of the residual norm and a lower bound
of its scale, each from directed rounding with every component scaled before
squaring; residual products keep mantissas and exponents apart, so no
intermediate product leaves the exponent range, and the metric normalization
diagnostic is an upper bound. The shared HP residual norm scales every
component before squaring and reports an upper bound of the residual over a
lower bound of its scale for all HP generalized solvers. The dense HP reference
eigensolver verifies its returned pair against the stored matrix in the same
way (exact products, directed component enclosures, an upper residual bound
over lower denominator bounds) instead of from working-precision images; its
orthogonality diagnostic is an upper bound of the exact |v^T v - 1|. The regularized Yakaboylu matrix element keeps a representable real
component when the squared offset underflows (binary64 and MPFR) instead of
returning it as zero.

## 0.15.2 (2026-09-28)

Adaptive root cache validation replays its directed witness at the recorded
verification precision and binds the stored correction to that verified value.
This fixes valid high-cancellation root replays being rejected and inconsistent
correction diagnostics being accepted. Automatic polynomial preparation streams
exact head coefficients, preserving its rounding checks while avoiding excessive
aggregate coefficient storage.

Release source digests now include Cargo configuration, when present, and
toolchain files.

The consolidated release also includes the following repairs. Native symmetric eigensystems pair eigenvalues with their own columns
and verify residuals and orthogonality. HP inverse iteration checks the requested
eigenvalue pairing and retries with a smaller shift; retained solver semantics
advance to the pairing-aware v4/v5 identities. Selected eigenvector recovery
carries the validated Sturm interval uncertainty through residual and pairing
checks; recovery for a supplied point eigenvalue retains its strict gate.
Generalized solvers use successive
iterates for stability and report inadequate dense backward accuracy as approximate.
The dense generalized reference exposes a configurable backward-error tolerance.

Quadrature validation checks per-node Newton corrections and absolute weight
defects while preserving the earlier diagnostic fields. Gap certificates require
adjacent, consistently indexed clusters and reject index-count overflow. Native
CCM root discovery searches multiple roots per pole gap and the exterior window;
its binary64 estimates remain exploratory and do not certify completeness.

Conditional tail energy perturbation budgets now use exact stored Gram algebra
and upward rounding. They assume the supplied tail spectral-norm error and do
not include numerical eigensolve or source assembly error. Publication metadata
also binds the actual source-content hash, including uncommitted changes, beside
the Git base revision.

Logarithms are rounded from the exact declared cutoff, including cutoffs close
to one. Roots, conditioning, and point-source certificates share one documented
stored-length and pole-spacing convention; new certificate schemas and cache
identities reject obsolete arithmetic. Legacy response repair preserves its
original pole geometry. Finite tail-model matrix products retain cancellation.

Finite matrix assembly now uses directed transcendental bounds and exact stored
component sums. Integral, prime, and Tau cache identities require v0.15.2;
standalone Tau files require schema 3 and the current arithmetic stamp.
Automatic polynomial preparation uses convention v4, correctly rounded point
stages, and an exact dyadic head-plus-tail decomposition. Representation precision
may increase to preserve that decomposition; this does not add source accuracy.

Publication attempts now carry fresh OS-backed identifiers so concurrent identical
commits cannot silently bypass an expected-revision lease. Blob prefetch checks
per-path and aggregate payload limits, and prepared publication inputs are
revalidated before staging. Git payload admission limits are distinct from a
byte-exact network traffic quota.

U-flow derivatives now retain directed bounds through component summation,
with exact symmetry grouping to preserve canceled components. Retained matrix
admission rejects invalid precision stamps, mutable sources and overflowing
shapes. A checked certificate root-selection accessor is available.

Prime response actions and research aggregate-prime matrices now use directed
transcendental bounds with exact coefficient grouping and final rounding checks.
Exact-cutoff research aggregate-prime edges remain zero, and small near-edge
contributions are preserved. HP matrix components instead use their documented
stored-length point stages; these contracts are distinct.
Affected response/research identities require v0.15.2; unresolved rounding and
resource exhaustion return errors. These point guarantees do not certify
quadrature truncation or total operator source error.

This release collects mathematics, precision, validation, and cache-integrity
repairs. Native Windows HP/FLINT and 32-bit execution are not validated.
Successful finite checks do not establish a universal defect-free guarantee.

Repairs include exact-source boundary handling, robust eigenvalue and root
calculations, correctly rounded response arithmetic, conservative residual
acceptance, retained artifact identity checks, and Git blob/size and revision
validation. Numerical outputs and cache arithmetic identities can change.
Existing evidence is preserved; historical payloads are not relabeled as
results of the corrected algorithms. See [numerical compatibility](NUMERICAL_COMPATIBILITY.md).

Default HP independent root discovery now isolates the exact stored rational
source throughout the requested finite window. Exact decimal endpoint membership,
repeated-root rejection, representable distinct seeds, and root assignment checks
replace the sampled scan; old discovery payloads cannot satisfy the new identity.

Standalone Tau and eigenvector saves validate shape, finite values, and source
precision before replacing data. Compressed parts have verified immutable content
identities; a manifest and file locks coordinate complete generations. Compatible legacy ZIP
inputs remain readable when no new generation is present; obsolete numerical
arithmetic identities require recomputation. Obsolete generations
are retained for reader safety and may require offline disk cleanup.

Research Schur and root-transfer reports use schema 2 and identify their exact
stored-point arithmetic. Schur prefixes are bounded to 256 directions with a
64 Mbit rational workspace budget. Outputs can change where previous arithmetic
lost input bits or cancellation terms. Exact finite algebra does not bound source
assembly error or certify continuum claims. Saved f64 observations now reject
wrapped dimensions, nonfinite digest inputs, and nonpositive spectral entries.

## 0.15.1

Generic Gaussian target series now use a remaining-tail bound for each
component. Normalization no longer makes HP early stopping scale-dependent;
HP term-budget exhaustion returns an error, and a binary64 polynomial zero
cannot prematurely terminate a series. Gaussian target identities change,
including external targets with a Gaussian auxiliary profile.

Generic binary64 root refinement now keeps finite extreme brackets finite.
Overflow-safe midpoint and discovery interpolation prevent false infinite
roots and missed windows; nonfinite discovery values are reported as errors.
Optional derivative diagnostics contain only finite values.

Stable HP Archimedean derivative evaluation now has a distinct u-flow v4
identity and reader floor 0.15.1. This prevents exact-replay conflicts with
legacy v3 actions after stable gamma evaluation changes low-order bits.
Root-only repairs preserve legacy derivative semantics; current u-flow
production requires fresh actions and tangents. Original evidence is retained.

Publication now retains every exact parent identity required by a staged child,
including directly observed parents, coalesced aliases, and dependencies in other
cache families. Equivalent numerical content cannot substitute for that identity.
Ordinary publication preserves equal-or-newer live entries while adding required
historical parents; explicit refresh/replacement keeps its existing behavior.
Exact historical lookup and publication preflight also honor quarantine and
revocation of the named manifest instead of bypassing them through old batch proof.

The f64 archimedean origin guard now uses the correct off-diagonal limit
`-1/L`, with direct-integrand and quadrature-reachability regressions. The
guard is inactive for integer cutoffs `C>=2` but can be
reached at fractional cutoffs near 1. That origin-limit fix did not change
the HP matrix builder.

Checkpoint I/O is quiet by default, with stage heartbeats and errors retained.
Comparison discovery follows authenticated published factor/sector ancestry.
Applications can explicitly prepare sampled target data and a finite Fourier
projection and its finite transform jets from their configured runtime evaluator.
Weighted atoms, a polynomial arithmetic-tail form, model energy/band, and Fourier
block allowances are derived from the current retained state and matrix plus the
bundled ordinate table. Finite scope and unresolved bound conditions remain
explicit; no previously computed result is required. Finite contour
enclosures use centered Taylor coefficients with an integral remainder to reduce
interval dependency loss; acceptance still requires every boundary segment.

Ultra capture authenticates published canonical parent identities when local
adapter dependency lists are empty. This repairs retained-state ancestry,
root diagnostics, component lookup, and reused prefix/reduction checks without
changing numerical source bytes. Reusing a larger root window now notifies
the capture observer. Checkpoint progress abbreviates long display labels while
preserving exact storage keys. Missing external inputs remain explicit.

Provider evaluation errors now retain their original diagnosis through distance,
crossing and residual calculations. Checked point-evaluation APIs are available
alongside scalar callbacks. Successful values and target identities are unchanged.

Reference data and tooling have explicit checkout-independent byte policies.
The bundled ordinate table now uses its existing committed LF bytes on every
platform, with one shared pinned digest checked by the library and production
example. Ordinates are unchanged. Existing artifacts retain their original
reference provenance; new reference-seeded identities can differ from historical
Windows CRLF-based identities. No old artifact is relabeled or deleted.
Complete qualification enforces committed sources and raw-byte checks, and both
compact-export consumers reject malformed field policies consistently.

Hardening applies parent visibility uniformly at publication routing, binds
local checkpoints to source/build identity, always replays supplied source certificates,
and distinguishes finite enclosures in receipt coverage. Scoring-root ordering/count,
Arb failure paths, frozen input bytes and same-size Git-object mutations are checked.
Per-diagnostic schemas retain required measurements and versioned request contracts.
Complete local qualification now runs through one command; local operational-store
retention is documented. Existing primary scientific payloads are preserved.
Publication test fixtures use short paths independent of checkout location.
Release qualification discloses source differences from Git, guards all 34 schemas,
and rejects optimized Python. Compact exports and queries share one field policy;
band cutoff failures propagate as errors, and successful coverage notes are clean.

Authenticated chunked atom inputs remove fixed table-count ceilings under explicit
resource policies. Ultra's existing weighted-tail, band and tail-model kinds add
signed per-ordinal kernels, structured band coverage and fixed cutoff ladders.
The band recurrence has bounded basis storage, per-degree restart and deterministic
parallel contractions. Compact scalar exports and offline research/publication
query tools preserve exact values and source identities. See [usage](ATOM_RESEARCH.md).

- Verified archive import avoids redundant Git compression; unchanged verified
  loose blobs reuse digest checks on Unix; other platforms reverify fully. Durable per-attempt operational reports retain
  publication timings, reuse and remaining batches without changing scientific keys.
- Existing model artifacts now retain three band inverse moments, tail-on/off
  energy, Gram diagnostics, a model vector/residual and signed energy contributions.
  Explicit root/reference joins enable spacing-based diagnostics. These three
  producers use new semantics while old reports remain preserved.
- README now leads with setup, capture interpretation and recovery. Detailed
  cache/target configuration and historical release material have dedicated guides.

- Publication lease renewal preserves monotone heartbeat timestamps during a
  backward wall-clock correction, while retaining the existing atomic fencing
  checks and rejecting invalid starting lock records.

- Ultra v6 requests preflight inventory, independent component consistency,
  independent configuration comparisons, signed-functional band reconstruction,
  finite transform enclosures and reference projection. Capture receipts separate
  retained records from resolved numerical rows and conditional/unknown coverage.
- Reusable external reference files prepare sampled values, finite transform jets,
  projection inputs and optional finite moment models without embedding a target
  formula. Verified local cohorts supply comparisons without primary recomputation.
- Resource limits, progress heartbeats, integrity-checked row-block checkpoints,
  shared complement factorization and contour-segment checkpoints support recovery
  of the new diagnostics. Arb enclosures can incorporate an exact-replayed finite
  source certificate; failed hypotheses remain qualified outcomes.

- Ultra v6 adds complex transform and contour samples, full signed root transport,
  operator-cluster coupling and feedback, all parent-derived Fourier prefixes,
  fixed-basis tail-model solves, and observable error budgets. Automatic compact
  actions and retained-source reuse reduce duplicate work. Missing external
  models and unresolved denominators remain explicit; old plans are preserved.

- External target providers use versioned request/reply IDs and explicit working
  precision declarations. Duplicated or mismatched replies fail closed. Executable
  rechecks and optional private stderr logs harden the runtime boundary; point
  values remain point measurements, not accuracy certificates.

- [Extended retained diagnostics](EXTENDED_RESEARCH.md) add external numerical references, analytic compactness quantities, weighted projections, signed transform channels, arithmetic and directional energy, weighted tails, cluster comparisons, and conditional resolution/energy budgets. Ultra v6 preserves old capture plans.
- Additive backfill supports all thirty kinds, freezes external file hashes, and preserves prior target measurements. External campaign evaluators are independently supplied and explicitly authorized by the caller.

- Thirty new managed [retained](RETAINED_RESEARCH.md) and [extended research artifact kinds](EXTENDED_RESEARCH.md)
  preserve state geometry, indexed finite transforms, total operator energy,
  root-window statistics, explicit references/datasets, finite projections,
  cohort comparisons and attributed observation imports.
- New shared Ultra plans add retained-source and extended diagnostic groups.
  Reference-dependent groups require external inputs; stabilization requires a cohort.
  Failed or unresolved measurements remain visible and independent work survives.
- An [offline additive backfill command](RESEARCH_BACKFILL.md) authenticates
  retained inputs, freezes each batch, preserves successful output, and records
  retry history without rerunning primary calculations or overwriting old data.
- Compact reports, fixed-order parallel reductions, borrowed live matrices and
  metadata-only ancestry checks limit duplicate work. Warm validation does not
  repeat the new numerical kernels. No new campaign timing claim is made.
- New kinds require v0.15.1 readers/producers. Existing numerical identities,
  old capture plans and source artifacts remain compatible. Both registry
  lanes receive matching schemas and their appropriate kind registrations.
- These are finite observations and
  software checks, not a proof of CCM convergence or RH. The remaining
  proof-dependent proposals are listed in the coverage guide.

## 0.15.0

- Artifact publication avoids Git delta searches on compressed archives and
  reports batch sizes, reused bytes, push timings and 30-second Git progress
  heartbeats. Local packing work is reduced with identical pack bytes;
  network transfer is outside its scope. Existing numerical
  artifacts and publication recovery remain compatible. See
  [publication performance](PUBLICATION_PERFORMANCE.md).

- Response generation and replay prepare fixed root derivatives once, reuse MPFR
  reduction storage and parallelize independent events, roots and phase values.
  Optional denominator storage has an explicit memory bound. Large response
  phases print progress. Fresh responses bind their already-checked computation
  to exact payload bytes, avoiding an immediate duplicate numerical replay;
  cache reads and explicit verification retain their numerical checks. Artifact
  bytes and identities are unchanged. See [response performance](CCM_RESPONSE_PERFORMANCE.md).

- Fixed managed publication of closures containing local, private and public
  aliases of the same canonical artifact. Equivalent aliases publish once per
  destination; remapped dependencies are sorted and deduplicated, while distinct
  historical closures, assurance requirements and evidence are retained. Invalid
  transport bindings remain errors. Numerical payloads and semantic versions
  are unchanged; existing caches and published artifacts remain usable.
- Fixed reuse of managed research receipts and evaluations from published shards
  and locally retained shard copies. Validation now checks the authenticated
  canonical dependency graph, including exact source content and quality,
  without reading source payloads. Existing receipt identities and bytes remain
  reusable; no artifact repair or numerical rerun is required for this reader fix.
- Added an offline retained-response repair path and explicit additive publisher.
  It rebuilds affected root velocities from original eigenpairs and stored L2
  tangents, updates embedded capture measurements and their dependency digests,
  and preserves failed outcomes and original visibility. No claim rerun or
  matrix solve is required when the retained inputs are available. See the
  [repair guide](CCM_RESPONSE_REPAIR.md).

- Prime-power and cutoff-flow root velocities now use the L2 state and tangent
  directly, avoiding catastrophic cancellation from a tiny CCM boundary sum.
  New response semantics preserve historical artifacts and require corrected
  children and receipts without replacing their source matrices or roots. See
  [numerical compatibility](NUMERICAL_COMPATIBILITY.md#root-response-normalization).
- Added `RetainedCcmRun` for applications that save a primary claim result once
  and attempt supplemental diagnostics independently. Failed measurements leave
  the retained source available, while each successful measurement supplies its
  exact source manifests to the shared receipt runner.
- Fixed retained capture of newly computed artifacts when a ZIP cache uses
  encoded publication staging. Selected diagnostic payloads now reach the
  receipt observer while dependency transports keep their encoded reuse path.
  Existing numerical artifact identities and bytes are unchanged; reruns can
  add a complete receipt while retaining an earlier incomplete record.
- Eigenfunction profiles can now be retained without a target specification.
  Their identities and payload bytes agree with the existing distance route.
  Natural/adaptive primary states are preserved and cannot silently become
  even-state response or checkpoint sources.

The v0.15.0 tag is updated with the managed capture and evaluation APIs described
below. Consumers of an earlier v0.15.0 checkout should refresh the Git dependency
and lockfile. Retain the resolved Git commit for reproducible experiments.

Complete positive movable-root discovery is available through the Arb-enabled
API. It isolates roots beyond the last retained pole from the exact even
point-source numerator, with distinct root identities and explicit incomplete
outcomes. Adaptive refinement remains separately configurable. See the
[acquisition and migration guide](CCM_COMPLETE_ROOT_DISCOVERY.md).

This release adds source-bound research evidence, corrected numerical routes
and more precise diagnostic persistence for reproducible finite experiments.

- Typed observables and cohort compatibility, seven explicit resolution axes,
  immutable hypothesis specifications, directed-MPFR finite-domain scoring,
  signed correction/stabilization helpers, capture completeness receipts, and
  replayable evaluation packets with embedded selected observation bytes.
- Managed `research_capture_receipt` and `research_hypothesis_evaluation`
  artifacts, exact source dependencies, private-only publication, and warm
  identity/replay validation. The capture runner records every requested group,
  continues independent work after returned failures, and can include an
  explicitly budgeted reduction check in the same receipt.
- Retained-source prefix ladders, inverse moments, normalized checkpoint
  vectors, overlaps, and post-serialization export checks; budgeted stable
  reduction reports now support managed caching and exact parent dependencies.
- Prefix v2 adds two-mode gap and corrected eigenvalue estimates, innovation
  cancellation measurements, and typed cancellation observables. The gap model
  requires a dominant second inverse mode; two moments alone do not determine
  the spectral gap. See [convergence and precision guidance](PREFIX_CONVERGENCE.md).
- A bounded offline shard reader verifies canonical metadata, active index
  bindings, ordered parts and decoded payloads. The retained-prefix example
  accepts canonical manifest paths and records exact nesting comparisons with
  explicitly supplied smaller matrices, preserving both source identities.
- Extended prefix policies retain the third inverse moment, its scalar
  consistency checks and stronger moment endpoints, plus a two-mode T2/T3 fit
  with an independent T1 closure residual. New Ultra plans request these data.
  Cancellation capture can be omitted explicitly. The model does not identify
  an arbitrary spectrum from three moments.
- Stable Householder sector reductions and corrected interleaved-pivot selected
  vectors use new cache identities. Historical solver APIs remain available.
- HP roots reject nonfinite evaluations and collapsed working-precision brackets;
  safeguarded Newton accepts exact endpoint roots and falls back on unusable derivatives.
- Quadrature readers check finite ordered interior nodes, positive weights, and
  higher moments. An explicit budgeted verifier checks every Legendre root and
  derivative-weight identity. Cached LU factors receive three deterministic
  solve-backward-error probes.
- Prolate managed spectra key the actual finite input and its precision. Nearby
  cutoffs cannot alias, nonintegral inputs participate in RequireReuse, and trial
  subspace forms reject inconsistent even grids.
- Primary profile/distance exports round-trip at declared precision. Resolution,
  residual, and decomposition children bind the actual retained parents and have
  new identities. Cold/backfill/refresh/reuse returns agree exactly in regression
  coverage; incomplete refinement is returned explicitly.
- 4Q-only evaluations are deferred until needed. Existing allocation, shared
  evaluation, and linear-storage solver improvements are included.
- Public/private evidence catalogs and shared reduction payload schema are
  synchronized. Source-only publication eligibility is checked at production,
  routing, staging, and remote read boundaries. Target-derived kinds stay private.

Capture now accepts validated-or-stronger source grades, retains secret-screened
error details, and groups attempts by plan digest. Prefix working precision,
pivot margin and export policy can be overridden in the resolved plan.
The prefix builders enable capture in any order; known precision conflicts
are rejected during plan validation, with explicit source-bound validation
available when precision is inherited.
Equivalent tolerance spellings share identities. A scheduled stabilization API
retains realized quadrature identities when order grows with N. Standalone
prolate zip caching supports exact noninteger inputs as well as the historical
exact-integer compatibility route.

Retained reduction checks parallelize independent rows and reuse MPFR product
storage. Prefix factorization, independent innovation solves and moment accumulation
run in separate phases. Gram cross terms run in indexed parallel blocks with reusable
MPFR leaves while preserving the fixed pairwise tree. Long factor inner sums
use parallel blocks when needed; sufficiently large multi-worker factorizations
also distribute independent entries within each column, preserving every
entry's arithmetic and ordered pivot stops. Independent innovation columns run on separate workers
with serial inner sums. No fused multiply-add replaces separately rounded
operations.
Release qualification now includes successful checkpoint eigenstate exports,
per-eigenvalue errors, a dense rational reflector fixture with distinct known
eigenvalues, and separate prefix, Householder, assessment and QR timings.
The retained CCM precision comparison records signed, absolute and relative
differences and empirical decimal agreement at every common prefix.

The cutoff-free zero-mode endpoint correction can change certified ground
parity. Schema-2 sector-gap certificates must be recomputed before use as
current evidence. The schema-3 verifier reconstructs the interval operator and
replays its interval certificates; midpoint discovery guides are checked for
valid structure and retained as provenance, without replaying the discovery
eigensolve. New assembly and certificate semantics and prefix/certificate
reader floors use 0.15.0. Pre-release artifacts carrying 0.14.4 remain
distinct historical identities.

Upgrading an existing campaign requests new sector and distance chains; old
objects remain available for deliberate historical replay. Directly changed
identities and their descendants are distinct from artifacts affected by the
known certificate defect. Size a campaign from per-kind counts and measured
dimension/precision costs; root/Tau/eigenstate kind identities are not broadly
invalidated.
Extended prefix policies use v3 identities so old reports cannot silently omit
new measurements. Fresh Ultra plans request the full policy; old serialized
plans preserve their requests. Two-moment/cancellation-enabled v2 children
remain byte-reusable. Computation must be allowed to backfill new children.
Existing v1 scalar observations remain readable. No new artifact kind or
public/private shard schema is needed for this extension.

See [numerical compatibility](NUMERICAL_COMPATIBILITY.md)
and [capture integration](CAPTURE_LEVELS.md).
Applications adopt `execute_with_receipt` to run primary and retained phases
with automatic managed outcome recording. Reduction and full quadrature checks
remain explicitly budgeted requests.


## 0.14.3

Version 0.14.3 adds backward-compatible rollover for registry-managed cache
families. A family document may name an `active_writable_shard` while retaining
its legacy `current_writable_shard` pointer. Rollover-aware readers search the
active shard first and then every declared predecessor from newest to oldest;
managed publication and exact dependency preflight use the active shard while
accepting dependency proofs retained in historical shards. A semantic identity
named by the active shard shadows older copies, preserving revocation, reader-
floor, and assurance decisions. Released single-shard readers continue to use
the unchanged legacy pointer and therefore retain access to the predecessor.

This routing release does not change artifact semantic keys or logical payload
schemas. Existing artifacts remain readable. Newly computed manifests record
producer version 0.14.3 in the normal release-bound way; artifacts reused from
an earlier release retain their verified canonical manifest identities.

## 0.14.2

Version 0.14.2 is a cache-reuse performance and correctness release. It removes
the remaining avoidable overhead of runs that reuse already cached artifacts
and hardens the new fast paths against identity ambiguity, corrupt local state,
concurrent resource overcommit, and interrupted staging. Existing 0.14.1
artifacts remain readable. No semantic or payload schema version is raised by
these cache changes. Newly produced canonical manifests record producer
version 0.14.2, so their manifest identities change in the normal release-bound
way even when their logical payload and transport bytes are unchanged. Every
fast path remains closed by a digest check before anything becomes visible
locally or enters Git.

- Cold multipart GitHub reuse now resolves all missing part blobs up front and
  hydrates them in bounded batches before the existing download workers stream
  the immutable objects concurrently. This removes the hidden one-network-
  fetch-per-part serialization that made a 14-part matrix package appear
  parallel in the in-memory test while remaining serial on a cold Git shard.
  Complete local packages and already retained local parts are removed from
  the prefetch set before Git preparation begins. Bulk blob-presence checks
  use one `git cat-file --batch-check` process per batch. Its input is now
  written concurrently with output draining, preventing the pipe deadlock
  that large (roughly 300-or-more-object) batches could trigger; individual
  object reads retain their separate exact-type check.
  Reused local parts are SHA-256 checked during the reconstruction copy instead
  of in a separate preliminary full-file pass; the package and decoded logical
  payload checks are unchanged. A reused regular file whose size or bytes no
  longer match is moved aside within the part store and downloaded again
  exactly once, instead of failing the run identically on every attempt. The
  quarantine scratch file is removed on a best-effort basis when the operation
  exits; an operating-system cleanup lock produces a warning and a later drop
  retry rather than invalidating an otherwise verified result. Symlinks and
  non-regular files remain hard failures. A corrupt
  retained complete package is removed after its failed verification so the
  next attempt can rebuild it from verified parts, and concurrent processes
  completing the same immutable package verify and reuse the winner.
  Temporary-disk accounting is shared by every in-flight repository operation
  of one transport, does not double-count bytes after they land, takes
  repository/session locks before reserving, and releases reservations on
  success, error, or unwind. Metadata-only Git fetches now reserve a bounded
  allowance. Immutable-path digest reads reserve the exact blob size when Git
  can expose it and otherwise the 100 MB GitHub hard-file boundary, never the
  20 GiB--2 TiB transfer ceiling; hydrated and read sizes are checked exactly.
  Batched part prefetch uses each caller's exact retained-part size as the
  fallback when a filtered tree cannot expose the size, so closure-scale
  preparation does not multiply a 100 MB reservation across small objects.
  Large-artifact logs split fetch, reconstruction, and verification/decode
  time.
- Local ZIP reuse returns the verified encoded object from the same pass that
  verifies and decodes its logical payload, avoiding a second complete hash of
  the compressed ZIP before workstation adoption. Compressed objects up to
  90 MiB (the split part size) are read from disk once, hashed from that
  bounded buffer, and then inflated from memory, within an aggregate 256 MiB allowance shared
  by every concurrent read in the process; a read that does not fit streams
  as before, without waiting. `XC_CACHE_SINGLE_PASS_ZIP_BYTES` and
  `XC_CACHE_IN_MEMORY_ZIP_BYTES` override the two limits. Valid overrides are
  1 byte through 16 GiB; zero, overflow, and larger values keep the default.
  The single-pass reader also checks the regular-file type
  and exact declared size before reading, bounds the read to that size, and
  rejects a trailing byte, so a corrupt or concurrently enlarged file cannot
  exceed the reservation. Immutable remote metadata is retained by repository
  revision for the process. Resolved remote state is keyed by the exact
  canonical manifest digest rather than the logical payload digest, so two
  published artifacts with identical payload bytes and different dependency
  closures can never exchange encodings or parts.
- The workstation cache maintains a persistent identity inventory
  (`identities/<prefix>/<semantic-digest>.json`) on every write. Exact
  published-identity lookups read that inventory instead of walking the
  artifact directory tree. A cache written before the inventory existed, or
  by an older toolkit, is repaired by one bounded scan per semantic digest per
  process. The in-process memo revalidates against the inventory file, so an
  artifact written by another process into the same cache is visible without
  a restart, and a signature change during a query is reread before the result
  can be memoized. Writable legacy stores scan once per semantic digest and
  repair the inventory; read-only legacy stores rescan on each inventory miss
  so one identity cannot hide another under the same digest. Inventory paths
  reject drive-qualified and non-normal components. Every inventory candidate revalidates the retained canonical
  manifest against the adapter's semantic key, logical payload bytes and
  provenance before it may satisfy an exact identity lookup.
- The unchanged single-entry workstation/publication encoder retains the V1
  profile and therefore preserves every existing transport identity. The
  file-backed packager uses V2 only for envelopes with multiple items, because
  that is the route whose bytes changed to require ZIP64 metadata on every
  entry. Verification checks
  the claimed V2 local-header property. The exact profile is persisted with
  each workstation object and must match before staging adopts its encoded
  bytes. Legacy unprofiled objects remain valid logical cache hits but are
  decoded and re-encoded as V1 for publication. A retained single-entry object
  from the superseded pre-release V2 profile is relabeled V1 only when doing so
  exactly reproduces a transport digest authorized by the retained V1 manifest.
- Publication closure traversal can continue from the validated canonical
  manifest of an already staged draft without resolving and decoding that
  payload again. It still traverses every parent, including after reopening an
  incomplete staging directory, so the resume correctness guarantee is
  preserved. Completed closure subtrees are memoized for the current process,
  exact sibling dependencies are progressively prepared in bounded batches,
  and per-repository Git locks permit independent shards to hydrate
  concurrently. A dependency whose verified encoded object a cache layer
  already holds is staged from that object and its retained parts without
  inflating the logical payload at all; parts this process did not itself
  verify are hashed before they are linked, and a regular file of the wrong
  size or with the wrong digest falls back to splitting the verified package
  (a symlink or non-regular file fails closed). Staging adopts an already
  verified deterministic ZIP when one is available and hard-links verified
  content-addressed parts directly (or performs a verified copy across
  filesystems). Reopening a staging directory and resuming an existing draft
  check part structure and size only; every staged part is still hashed by the
  publisher immediately before it enters Git. A resumed run answers an already
  staged identity dependency from the staging directory before consulting any
  cache layer, but only when its recorded source quality satisfies the current
  dependency edge; older drafts without that quality field are resolved again.
  Draft lookups by identity are constant time. Source lookups retain every
  match and deterministically select the strongest source quality, then the
  lexicographically smallest source-manifest digest. Assurance requirements
  and attestations name the shared source key and bytes, so they update every
  colliding canonical closure rather than silently promoting only one. Draft directories include the source-manifest digest
  in addition to semantic and canonical-payload digests, so manifests that
  differ only in producer identity coexist. On the canonical staging route the reuse path hands its payload to
  staging instead of copying it, and a freshly computed artifact is staged
  from its verified store object; the payload-carrying queue sink still
  receives its own copy. An adopted hard link is hash-verified before its
  descriptor is exposed, decoded ZIP output is bounded by its declared logical size, and
  transport records reject duplicate repository paths. Retained canonical identity is evaluated
  before the local source-key shortcut, so artifacts with identical source
  keys and logical bytes but different dependency closures remain distinct.
  Reopening accepts both the current source-manifest-namespaced layout and the
  fully bounded two-level layout written by v0.14.1, so persistent author
  staging roots remain resumable after the upgrade.
- Fixed the closure walk selecting the newest candidate under a dependency's
  semantic key and then rejecting it because the content digest differed. Any
  newer artifact under the same key in a higher-precedence layer broke
  publication of every child that named the older one. Dependencies now
  resolve by exact key, content digest, and required quality, selecting the
  same candidate that dependency prefetch prepares.

## 0.14.1

Version 0.14.1 is an amended maintenance release for CCM research capture,
root refinement, finite-sector evidence, and managed cache publication.

This release also moves research-target definitions out of the public toolkit:
target-
dependent work now consumes a private runtime specification, binds only its
opaque SHA-256 identity into artifacts, and is restricted to private cache
publication.

- Fixed managed publication rejecting the closure of artifacts reused from a
  shard. An adopted artifact carries an empty key-based dependency list --
  its dependencies are named by published identity in its retained
  canonical manifest -- so closure staging stopped one level below any
  reused artifact, and publishing to a destination that did not already
  hold the grandparents failed after all computation with "managed
  publication closure is missing exact dependency". Staging now also walks
  retained canonical identity lists, resolving each member from the local
  cache first and any configured shard layer otherwise, so first
  publication to a new destination requires no recomputation. Cache layers
  gained identity-based candidate lookup (local directory scan; shard
  index lookup filtered to the exact canonical manifest digest). Exact
  shard lookup also falls back to the immutable canonical manifest and its
  validated repository-batch proof when an authorized replacement has moved
  the live semantic index to a newer manifest. This preserves old dependency
  closure without allowing historical artifacts to win ordinary semantic
  reuse. Destination preflight now applies the same rule: when a child names
  an exact manifest superseded in the live index, it validates the retained
  manifest and its canonical publication-batch proof instead of falsely
  reporting a missing dependency after computation. Historical inventories
  are read once per shard revision and remain bounded. Regression tests cover
  both the reused-parent/unstaged-grandparent shape and the superseded-index
  dependency case.
- Reopened publication staging is completed rather than trusted: closure
  walks traverse the dependencies of already-staged artifacts and suppress
  only their re-recording, so a staging directory left by an interrupted or
  pre-fix run gains its missing closure members on the next attempt.
- The staging sink deduplicates by published identity in addition to source
  key, so an artifact reached through both the key-based and identity-based
  walks -- in either order -- stages exactly once.
- Identity-first dedup now persists the later validated real cache key over
  the temporary `closure/...` adapter provenance. This lets a freshly staged
  child bind its key-addressed dependency to the already staged canonical
  draft instead of failing after reuse with a false "canonical dependency
  draft is missing" error.
- Canonical staging directories are keyed by semantic digest and full
  canonical-payload digest, not by the raw `payload.json` item digest. An
  historical manifest and its active replacement may intentionally retain
  identical numerical bytes while naming different dependency closures; both
  exact identities can now coexist in one publication run without colliding.
  If a new destination lacks both identities, the family batch publishes
  closure-only and older variants first and leaves the newest key-addressable
  replacement as the final live index entry. If the destination already has
  an equal-or-newer live entry, an older closure member is committed only as
  immutable dependency material with its batch proof; it does not replace or
  downgrade that live entry. Non-closure downgrade attempts remain rejected.
- Dependency identities are validated before any index path construction or
  digest slicing, and retained canonical manifests are validated and bound to
  their adapter manifests before their dependency lists are trusted.
- Author publication now stages validated cache-reuse hits as well as fresh
  computations, preserving their exact adapter manifest and payload identity
  and walking the same complete dependency closure. This includes
  `XC_CACHE_MODE=require_reuse`: the mode still never computes a miss, but a
  workstation-only hit can no longer vanish from a successful publication
  run. Destination indexes, canonical manifests, and batch records are checked
  before mutation, so an artifact already published at the requested target is
  a verified no-op rather than a redundant commit.
- `XC_PUBLISH_EXECUTE=true` is fail-closed when the current process observed no
  artifacts, and incomplete execution reports now fail the run after retaining
  their resumable journals. A stale or empty staging directory can therefore
  no longer produce a vacuous publication success.
- Long family publication scans now refresh GitHub write evidence immediately
  before candidate authorization and pass that refreshed session into the
  authorization bundle. Previously the batch path refreshed a local session
  but accidentally prepared candidates from the original family-wide session;
  a scan lasting more than five minutes therefore failed before mutation with
  a stale-permission error. Mutation still performs its independent final
  refresh. This changes no artifact identity or payload bytes.

- Distance/profile capture resolves completed artifacts before constructing an
  eigenstate, sampling a profile, or running quadrature. Refresh, verification,
  and cache-disabled modes retain eager compute-and-compare behavior.
- Distance, profile, residual, resolution, decomposition, and inter-
  discretization artifacts now resolve the canonical managed
  `ccm_weil_eigenpair` and retain it as an exact dependency. The eigenpair
  content digest is part of each affected semantic identity, and retained
  target-distance eigenvalues must exactly equal the canonical eigenvalue.
  Previously these paths independently requested the midpoint of a selected-
  sector Sturm enclosure whose absolute tolerance was too coarse; near the
  HP-200 floor the midpoint could have the wrong sign. The numerical claim path
  was unaffected. All
  affected artifact semantic versions are advanced, so no legacy profile or
  distance payload can be reused under the corrected identities.
- A target-distance capture resolves one managed `gauss_legendre_rule` artifact for each
  unique `(points, working precision)` request and reuses the exact table
  across configurations, distance, norm, and signed-residual analysis. The
  norm replays the bit-identical eigenfunction values recorded by the distance
  pass while retaining its established reduction order.
- Root refinement constructs the HP secular-pole vector once per root window
  and shares it across seeds.
- Root refinement keeps the historical fixed-guard v6/v7 policy as the
  default, preserving existing claim-script arithmetic, identities, and payload
  bytes. Adaptive v9 is explicitly selected with
  `HighPrecConfig::with_adaptive_root_precision()`. It holds the requested
  accuracy fixed, widens only the inexpensive secular-root arithmetic when the
  initial 64-bit reserve is insufficient, and accepts convergence only after a
  wider-precision correction replay at the exact stored root. The payload
  records evaluation/verification precision, escalation count, correction,
  stopping reason, and the explicit `exact_stored_point_source` scope. The key
  binds the exact secular-source digest.
- An adaptive miss always starts from the request's identity-bound seeds. It
  does not use a v6/v7 artifact as a warm start because iterations and adaptive
  escalation evidence are payload fields; allowing a cache-dependent start
  would produce different bytes under one semantic key. Reuse, refresh, and
  verification therefore share one canonical v9 computation path. Strict
  `RequireReuse` mode does not compute a missing v9 artifact.
- Zero and overflowing capture resolutions fail before HP work. Reuse-mode
  payload validation binds schema, shapes, normalization, alpha, ordered rule
  metadata, finite scalar values, and profile ordering to the exact request.
- The `maximum` capture documentation now distinguishes capture volume from
  independent certification or cross-checked assurance.
- Maximum capture adds `ccm_distance_resolution_evidence`: fixed coefficient-
  tail diagnostics at `1e-15`, `1e-30`, and `1e-45`, and same-rule Q/2Q
  refinement of each uniform grid. A deterministic 4Q continuation runs only
  when the `1e-8` relative tolerance is missed. Gauss--Legendre remains the
  independent-family measurement in `ccm_target_distance` and is not doubled.
  Left/right/trapezoid refinements reuse values from Q in 2Q and from 2Q in 4Q
  only at binary-identical MPFR abscissae; midpoint grids bypass this exact
  optimization because they are not nested.
- Maximum capture also adds `ccm_target_residual_analysis`. For every retained
  distance rule it records signed, positive, and negative weighted residual
  mass; on the retained profile grid it records the sign sequence, extrema,
  and strict sign-change brackets. This is diagnostic retention only: it does
  not introduce crossing-refined or piecewise integration.
- Maximum capture adds `ccm_root_conditioning_analysis` in the existing
  `ccm-evidence` family. It records each returned root's signed secular
  derivative, absolute secular-term sum, reciprocal derivative, magnitude
  condition estimate, neighboring retained poles, nearest-pole distance,
  normalized isolation margin, and interval position. The computation is one
  parallel direct pole-sum pass; it does not invoke FLINT, Arb, interval
  Newton, matrix construction, or root refinement. Reuse replays both the term
  sum and derivative from the exact source.
- A current canonical-eigenpair-bound profile and distance can supply missing
  resolution, residual, or decomposition children on a later reuse-first
  capture. Legacy unbound profiles and distances are deliberately not accepted
  under the corrected identities; the canonical eigenpair can still be reused
  without repeating its eigensolve.
- Existing root-range and secular-source/eigenpair artifacts can likewise
  supply a missing root-conditioning child on a later maximum run. Its cache
  identity binds both parent content digests and the exact returned-root
  selection, so existing root keys and payloads do not move.
- Explicit prime-response capture adds
  `ccm_prime_power_response_analysis` to the existing `ccm-evidence` family.
  It is excluded from `maximum` and enabled only through
  `capture_prime_power_response` or `.with_prime_power_response()`. The artifact
  isolates every active prime power's analytic contribution to `dQ/du`, shares
  one reduced-even-sector bordered factorization across the event solves, and
  retains eigenvalue, full eigenvector, and selected-root responses with
  replayable residuals. Schema/semantics v2 binds disjoint indexed HP Sturm
  enclosures for the lowest two even eigenvalues and records the positive gap,
  selected-state residual, and residual-to-gap bound. Unresolved crossings and
  non-even-sector state routes fail closed. At an event edge the response
  reduces to the exact rank-one derivative jump. Existing Tau, eigenpair,
  root-range, and secular-source artifacts are unchanged and act as exact
  parents; the even-sector matrix and indexed eigenvalues are additional exact
  dependencies. Unguarded v1 response payloads are not reusable as v2.
- Explicit complete-flow capture adds `ccm_u_flow_response_analysis` to the
  existing `ccm-evidence` family. It is excluded from `maximum` and enabled by
  `capture_u_flow_response` or `.with_u_flow_response()`. The artifact retains
  analytic pole, archimedean, aggregate-prime, and total Tau-velocity channels;
  full selected-eigenstate transport; fixed-pole root responses; isolated
  secular-pole motion; and the final combined root response. Its analytic
  derivatives are checked against same-family two-sided Tau refinement rather
  than against any single external event formula. It shares the same v2
  same-sector Sturm-isolation precondition, reduced solve, explicit crossing
  failure, and cache separation from unguarded v1 payloads as prime response.
- Explicit finite-sector certification adds `ccm_sector_gap_certificate` to
  the existing `ccm-evidence` family. It is excluded from `maximum` and enabled
  with `.with_sector_gap_certification(...)` on a capture that also retains at
  least two parity-sector eigenpairs. The certified child binds the numerical
  even/odd spectra and GapLog manifests, independently assembles the cutoff-free
  Arb interval matrix and first certifies the raw full matrix's inertia with
  exact-rational interval LDLT. Positive definiteness is therefore
  assumption-free. It separately intersects transpose/reflection symmetry
  orbits and replays exact shifted inertia for the lowest two even eigenvalues
  and lowest odd eigenvalue. Exact separation reports the finite ground parity
  as `even`, `odd`, or `unresolved`; parity, sector ordering, and sector
  simplicity explicitly depend on the recorded premise that the exact
  closed-form CCM matrix is centrosymmetric. Both ordinary numerical guides and
  native cutoff-free midpoint guides are retained for research, but neither is
  trusted by offline proof replay. Existing sector artifacts can parent a later
  opt-in certificate, while a cache miss still pays the interval assembly and
  proof cost. The scope is one finite `(c, N)` matrix, not continuum parity or
  convergence.
- Explicit deviation-decomposition capture adds `ccm_deviation_decomposition`
  to the existing `ccm-distance` family. It is excluded from every named
  capture level and enabled only through `capture_deviation_decomposition` or
  `.with_deviation_decomposition()`. It records the amplitude of a private
  runtime-supplied auxiliary profile in the deviation, with the deviation,
  auxiliary-profile and residual norms and the relative residual, under both readings of
  the distance weight; both are retained because they are not equivalent and
  an amplitude without its metric is not recoverable. A vanishing amplitude
  at a crossing is recorded rather than rejected. The artifact reads only the
  retained profile, so it backfills onto older profile captures without an
  eigensolve, and adds a new artifact without mutating existing records.
- `crate::target` gains generic runtime-supplied base and auxiliary profile
  evaluation in `f64` and high precision. The private specification is loaded
  from `XC_TARGET_SPEC_FILE`; only its SHA-256 digest is retained.
  `crate::deviation` adds the projection those artifacts use.
- Target-derived distance, resolution, and residual artifacts use
  schema/semantics v2; the deviation decomposition uses schema/semantics v3,
  which supersedes a pre-release v2 layout. All four bind the opaque
  target-specification digest. Managed publication withholds these kinds from
  every public leg (see the mixed-visibility routing entry below), and public
  bootstrap layers ignore them. Eigenfunction profiles and inter-discretization
  distances remain target-independent and may still be published publicly.
- Corrected the prolate chi-squared asymptotic predictor. The prefactor
  carried `sqrt(2*pi)` where `2^14*sqrt(2)*pi^5/3` belongs, leaving it low by
  `pi^(9/2) = 172.65`. Fuchs' constant `4*sqrt(pi)*8^4/4!*(2*pi)^(9/2)` is
  `2^15*sqrt(2)*pi^5/3` and governs the concentration deficiency
  `1 - lambda_4`; the predictor is for `1 - chi_2`, and `chi_2^2 = lambda_4`
  gives `1 - chi_2 ~ (1 - lambda_4)/2`, so the retained prefactor is half of
  Fuchs' constant. The corrected prefactor reproduces the
  published `C_0 = 6.373563` and is pinned by a regression test. The value
  is an in-memory research observable and is not serialized into any
  artifact payload or semantic key, so no cache identity moves and no
  retained record changes.
- Fixed `ccm_target_residual_analysis` rejecting every payload it produced.
  The one-sided masses were derived from unrounded working-precision values
  while the reader re-derives them from the retained decimals and requires
  exact string equality; `decimal` emits two digits fewer than an exact
  round trip needs, so no payload could validate. The masses are now derived
  from the values as retained. No artifact of this kind had ever been
  successfully written, so nothing existing is affected. A regression test
  covers a genuinely two-sided residual, which the previous one-sided
  coverage could not exercise.
- The standalone Gauss-Legendre node cache now resolves to
  `$XC_CACHE_ROOT/gl_cache`, falling back to `<cwd>/data/gl_cache` only when
  that variable is unset. It previously always wrote relative to the working
  directory, so a run started inside a checkout deposited binary cache files
  there rather than on the operator's chosen cache volume.

Historical fixed-guard root payloads retain their v6/v7 keys and bytes.
Runtime-target artifacts intentionally receive new identities (v2, and v3 for
the deviation decomposition) and do not reuse earlier embedded-target records. Adaptive root refinement
is a new opt-in v9 identity and schema-5 payload, and the added secular term
scale is a v2 root-conditioning identity and schema-2 payload. The sector-gap
certificate uses its corrected v2 semantic identity and schema-2 payload;
other new evidence kinds retain independent v1 identities and the v0.14.1
producer/reader floor.

- The persisted Weil eigenpair is computed from the canonical initial
  state. Automatic lower-N continuation seeding and cross-N sweep seed
  threading were removed: a seeded solve retained different bytes under the
  same semantic identity, which content addressing forbids. An explicitly
  offered seed is ignored at the compute boundary, and a regression test
  pins byte equality across the seed-absent, seed-available,
  explicit-seed, and refresh paths.

- Mixed-visibility publication routes instead of failing: under a `both`
  target, private-only runtime-target-derived kinds ride the private leg and
  are withheld from the public one, public-eligible kinds publish to both, and
  an empty public leg is skipped. The only remaining hard failure is an
  explicit public-only request in which nothing is public-eligible. The
  staging, planning, and bootstrap guards remain hard backstops.

## 0.14.0

Version 0.14.0 introduced a research-measurement layer that is superseded by
the amended private runtime-target interface in 0.14.1.

- `xc_spectral::target` supplies binary64 and arbitrary-MPFR evaluation for a
  normalized runtime target. In the amended release its research definition is
  private input rather than public source.
- `xc_numerics::grid_integral` adds deterministic uniform-grid integration
  (left/right Riemann, midpoint, trapezoid) on grids uniform in `u` or `ln u`,
  at binary64 and HP. The scheme and grid variable are explicit arguments, and
  tests verify each rule's documented error order.
- `WeightedIntegrationRule` selects between the uniform-grid family and
  Gauss--Legendre for every weighted norm and distance. The two are peers: the
  toolkit fixes no node count and blesses no rule. Gauss--Legendre converges
  spectrally on smooth integrands, but the distance integrand carries an
  absolute value and loses that advantage at any interior residual sign
  change, so the choice belongs to the integrand rather than to convention.
  The rule is part of the retained artifact identity.
- `xc_spectral::distance` reconstructs the normalized even CCM eigenfunction
  (`f(1) = 1`) from `V_n` coefficients and measures weighted `alpha`-norms,
  inter-discretization distances `D_alpha(N, M; lambda)`, and the distance to
  target `d(N, lambda)`. Every result carries the integration rule, grid
  variable, resolution, `alpha`, and precision that produced it.
  `ccm_distance_to_target_hp` measures `d(N, lambda)` end to end from cached or
  computed CCM ground states.
- `xc_spectral::ccm::hp` exports the even and odd parity-sector eigenvector
  expansions with their normalization documented and tested as an isometry.
  `xc_spectral::prolate` gains an eigenvector `xi_l2` norm, making the
  scale-free relative distance recoverable, and an end-to-end prolate
  comparison `ccm_prolate_distance_hp`.
- `ccm_discretization_distance_hp` measures `D_alpha(N, M; lambda)` end to
  end for two discretizations of one `lambda^2`. It needs no target function.
  `WeilEigenfunction::from_normalized_coefficients` rebuilds an eigenfunction
  from the coefficients a retained profile carries, so a published artifact is
  usable without repeating the eigensolve. `target_crossings_f64` reports where
  the target residual changes sign: each interior crossing is a derivative
  kink of its absolute value, which is what decides whether Gauss--Legendre keeps its spectral
  advantage for a given configuration.
- A new `ccm-distance` artifact family retains eigenfunction profiles
  (`ccm_eigenfunction_profile`), target-distance measurements
  (`ccm_target_distance`), and inter-discretization distances
  (`ccm_discretization_distance`). Retention is opt-in: it is absent at the `claim`,
  `research`, and `gap` capture levels, is requested explicitly through
  `CcmDistanceCaptureOptions`, and is included by
  `CcmResearchCaptureOptions::maximum`. A capture records **several rules at
  once** and the default spans both families, so a retained measurement always
  shows its convention spread instead of a single unqualified number; the whole
  rule list is part of the semantic key. The retained profile additionally
  carries the normalized `V_n` coefficients, which are lossless: a consumer can
  evaluate the eigenfunction at any abscissa and apply any rule at any
  resolution, rather than being limited to the rules captured here.
- The `target_distance` example prints a cross-check card for line-by-line
  comparison between independent implementations.

### Persistence correctness

Persisted high-precision decimal scalars now carry guard digits sufficient
for exact round-trip. The previous width, the bare ceiling of
`bits * log10(2)`, is one digit short of unique recovery, so a stored root
decoded up to one ulp away from the computed root; replay validation of the
stored residual, which is cancellation-dominated, then failed on every cache
reuse even though the stored mathematics was correct. Root refinement
payloads and eigenpair diagnostics now use the same exact-round-trip width
the deterministic-reduction encoding has always used, and regression tests
pin both the width formula and bit-exact round-trip at the claim precisions.

Root and eigenvector payload values were verified to already round-trip
exactly; the affected surfaces are certification interval strings and solver
diagnostics. An ignored diagnostic test replays a published root-range
payload against its published eigenpair through the production functions, so
a reuse-validation failure can be attributed to a specific artifact rather
than reasoned about.

### Compatibility

Additive release. No existing mathematical semantic key, artifact schema, cache
payload, or compatibility floor is repurposed. Existing claim scripts retain
their distance and fixed-guard root behavior. Root-producing scripts opt into
adaptive v9 with `HighPrecConfig::with_adaptive_root_precision()`.

The `ccm-distance` family retains its 0.14.0 floor; only
`ccm_distance_resolution_evidence`, `ccm_target_residual_analysis`, and
`ccm_deviation_decomposition` start at 0.14.1. All three kinds are registered in the existing family and its existing
public/private shards, so no previously published artifact is affected. Which
lane a measurement reaches remains a publication-time decision.

`ccm_root_conditioning_analysis` starts at 0.14.1 and is routed through the
existing `ccm-evidence` family. Its secular-scale extension is separately keyed
as v2 and does not alter an existing v1 record. Adaptive root schema 5 remains
in the existing `ccm-roots` family; it reuses upstream matrices, eigenpairs, and
secular sources while retaining a distinct source-bound identity.

`ccm_prime_power_response_analysis`, `ccm_u_flow_response_analysis`, and
`ccm_sector_gap_certificate` start at 0.14.1 in the same existing
`ccm-evidence` family. Each has an independent semantic key and payload, and
none requires a new artifact repository. Both response kinds ship directly as
schema/semantics v2; the earlier unguarded development identity is superseded
and cannot satisfy the released request. The sector certificate also has a
0.14.1 reader floor because older readers do not know its exact replay schema.

Published cache batches no longer carry a hardcoded commit identity. Every
site that constructs the Git transport for publication resolves the author
name and email the same way, defaulting to the authenticated principal and its
GitHub no-reply address, so published commits are attributed to that account
instead of appearing as an unlinked author. This covers the private
publication lease ledger carried on the coordination branch, which is written
by a different path from the family batches. `XC_PUBLISH_AUTHOR_NAME` and
`XC_PUBLISH_AUTHOR_EMAIL` override both; an account whose no-reply address
carries a numeric user prefix should set the latter so published commits match
its other commits exactly.

The dependency-preflight transport only reads refs and never publishes, so it
carries an explicitly invalid address and cannot mint a commit that resembles
a published one. A regression test asserts that no hardcoded publication
identity appears anywhere in the publishing module.

Cache acceptance no longer compares an artifact's producer version against the
running toolkit's release line. That comparison, introduced in the v0.13.0
rebuild, was redundant with the explicit compatibility machinery and would have
invalidated every v0.13.x artifact at this version bump. Producer age is
governed where it always was originally: the per-family
`minimum_producer_version` floors enforced during canonical manifest
validation, and each artifact's own declared reader range. This restores the
pre-0.13 floor-based contract — an artifact remains valid under every later
toolkit until a floor is deliberately raised. Artifacts produced by v0.13.x
therefore remain reusable under 0.14.0 without migration, and artifacts
produced by 0.14.0 retain the established minimum reader version.

## 0.13.5

Version 0.13.5 is a payload-preserving performance and observability release.

- High-precision CCM component construction writes directly into final matrix
  storage. This removes full-size intermediate coordinate and result
  collections without changing the established MPFR operation order.
- `XC_PERF_REPORT` enables a process-wide JSON timing sidecar for controlled
  performance studies. Reporting is lazy when disabled, aggregates nested and
  concurrent work, and remains outside cache identity, payloads, manifests,
  publication, and validation evidence.
- An opt-in Gauss--Legendre root schedule can use idle Rayon capacity when a
  cold precompute batch contains too few independent tables. The owning planner
  selects table-level or root-level parallelism, never both.
- Experimental root-level scheduling fails closed on WSL, Windows, and macOS.
  It remains disabled by default and requires native-Linux qualification before
  production use.

### Compatibility

The release does not alter mathematical semantic keys, artifact schemas,
precision targets, solver selection, convergence rules, or default scheduling.
The new runtime-policy field defaults to `false` and is omitted from serialized
policy in that state. Existing compatible cache artifacts and established
default provenance therefore remain reusable without migration.

Exact reference tests compare the optimized component paths with their frozen
materializing counterparts at multiple precisions and Rayon worker counts.
`XC_CACHE_MODE=verify` remains the release authority for exact artifact-payload
comparison during production qualification.

See [Performance reporting](PERFORMANCE_REPORTING.md) for controlled benchmark
guidance and the scope of recorded diagnostics.

Managed resource policies now propagate through cache reads, staging and publication. Exact retained-object recovery supports publication without numerical recomputation; see [the recovery guide](PUBLICATION_RECOVERY.md). Mathematical identities and serialized numerical payloads are unchanged.
