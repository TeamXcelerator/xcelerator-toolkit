# Cache schema principles

This document is the public schema contract implemented by manifests,
validators, resolvers, transport, transactions, trust policy, durability, and
recovery behavior.

## Artifact granularity

An artifact is the smallest expensive result with an independently meaningful semantic key, dependency set, validation rule, durability policy, and reuse boundary. Examples include a quadrature rule, compact archimedean integral primitives, an expensive prime-component matrix, an assembled matrix, a parity-reduced operator, a factorization, a selected eigenpair, a CCM spectral source, a bounded root range, a completed spectral window, a solver checkpoint, or a certificate bundle. Cheap prime enumeration and analytic pole data remain properties of their consuming artifacts; they are not separate remotely fetched objects.

A request is expanded into an artifact-plan DAG before execution. Every node declares its exact dependencies and admissible load, derive, recompute, or certify candidates. Planner policy supplies a complete deterministic preference order over trust, precision, locality, transfer cost, recomputation cost, and action preference, plus cumulative resource ceilings. Planning proceeds dependency-first, rejects unavailable, revoked, incompatible, under-precision, under-assurance, dependency-incomplete, disabled, or over-budget candidates, and records every reason. The plan identifies the selected route for each satisfiable node and remains an explainable nonmutating forecast; execution revalidates the selected identities and policy at use time.

## Four identity layers

For an input used by a numerical child, define which fields the calculation
consumes. Keep the exact producing manifest and raw payload digest as its
dependency. If equivalent serializations are admitted, apply the same value
digest to every occurrence of that input in the child's request and ordered
input list. Sorting JSON object keys recursively preserves array order and
the exact spelling of high-precision decimal strings.

Schema-2 Fourier reference records use compact UTF-8 JSON with recursively
sorted object keys. Projection requests compute the canonical reference digest
after authenticating the supplied bytes. Both the main reference and each
ordered basis member use this rule. Changing a coefficient or exchanging two
distinct basis members changes the projection key.

Compact sector-gap consumers use the proof digest described in
[compact sector certificates](CCM_COMPACT_SECTOR_CERTIFICATES.md). Receipts
continue to identify the specific records and producing builds used in a run.
An equivalent numerical input grants no additional publication rights.

Fresh high-precision secular-source, root-discovery and root-refinement
envelopes identify their default scalar backend as `rug_mpfr`. Staging an
already authenticated remote record preserves its recorded envelope.

The schema never overloads one hash with multiple meanings:

1. **Semantic identity** hashes the canonical mathematical request, algorithm semantics version, and material configuration.
2. **Canonical payload identity** hashes the logical unencoded payload envelope. Schema 2 binds representation, dimensions, precision and ordered item paths, lengths and exact content digests. Exact producer ancestry is authenticated separately by the manifest. Schema 1 retains its original dependency-inclusive hash unchanged.
3. **Transport identity** hashes a specific encoding and its ordered byte objects, such as deterministic ZIP/ZIP64 metadata and split parts.
4. **Attestation identity** hashes a validation, certification, publication, revocation, or receipt statement about another identity.

One semantic artifact may have multiple payload revisions only when their semantic-equivalence policy permits it, and one canonical payload may have multiple transport encodings. Byte objects are immutable and addressed by SHA-256. Derived indexes and ledgers may be rebuilt from canonical manifests, Git reachability, and attestations.

## Canonical manifest

An artifact manifest includes at least:

- schema, artifact family, and semantic versions;
- the complete canonical semantic-key envelope and its verified digest;
- resolved mathematical-configuration digest;
- the complete canonical logical-payload envelope, its verified digest, ordered logical items, and logical byte count;
- ordered transport encodings and object digests;
- exact dependency semantic, manifest, and payload identities;
- mathematical claim scope and assumptions;
- producer toolkit version, requested assurance, and reader compatibility;

The canonical payload envelope records scalar backend, optional exact precision in bits, scalar representation, dimensions, endianness, special-value encoding, and deterministic logical items. Schema 1 also includes exact dependency identities in that envelope; schema 2 authenticates them separately in the manifest. The producer toolkit version is identity-bearing manifest metadata and is repeated in its digest-bound attestation. Execution provenance can be retained in schema-2 manifest annotations or linked receipts. Actor, event time, location, achieved assurance, validation evidence and publication facts live in linked attestations or state records. Changing those linked statements need not change numerical request or payload identity.

One central compatibility policy supplies the minimum producer version, reader range, and accepted manifest schemas for every artifact family/kind pair. Floors are independently adjustable by kind: a defect in tau construction can invalidate `ccm_tau_matrix` and its dependent closure without invalidating unaffected quadrature or prolate artifacts. Raising a producer floor makes older entries inadmissible cache hits, so normal execution treats them as misses and recomputes them. The same policy is shared by managed remote resolution and every direct numerical cache reader.

Toolkit 0.16.0 restarted the artifact repositories from a clean slate and sets the producer and reader floor of every managed family and kind to 0.16.0 (`CLEAN_SLATE`). Artifacts produced by earlier releases are misses and are recomputed, and readers released before 0.16.0 refuse 0.16.0 artifacts instead of misreading their changed formats. Each new manifest records at least its kind's reader floor. Floors named in the version-specific sections below are historical.

Toolkit 0.17.1 retains the V1 single-item and V2 multi-item transport profiles:
ZIP 2.4.2, flate2 1.1.9 and miniz_oxide 0.8.9 at level 6, fixed timestamps,
Unix creator metadata and mode 0644. These writer settings also apply on
native Windows. These transport settings require no new transport profile or
transport reader-floor increase; the separate canonical schema-2 capability and
reader requirement are described below.
Immutable encoder fixtures check both decoding and exact re-encoding bytes.

The compressor is selected explicitly. Cargo features unify across consumers;
adding another flate2 backend changes the encoder graph and is outside this
profile. Preserve the locked dependency graph and resolved features when
reproducing package bytes. Source authentication, canonical payload validation
and immutable transport checks continue to apply.

Publication first searches every readable shard for an admissible existing result. The producer's version must satisfy its explicit kind floor, supported schema and reader window; it need not equal or exceed the newly staged producer version. An already satisfied request is a no-op. A real index replacement remains producer-version monotonic, and the atomic discoverability phase repeats that check against the latest head. Revoked or quarantined entries do not block a valid replacement.

Certificates, validation reports, and publication-ready exports are separate ordinary artifacts. A canonical `ArtifactLinkSet` attaches any number of their exact semantic, manifest, and payload identities to a numerical subject without embedding report bytes in its payload or changing the subject identity. Link roles and identities are uniquely ordered and digest-bound.

Unknown required fields, ambiguous semantics, missing dependency closure, revoked evidence, or untrusted attestations fail closed.

The manifest is deliberately self-contained for identity rebuild and decoded validation: a reader recomputes both the semantic digest and canonical payload digest from their embedded canonical envelopes. A digest-only payload pointer is insufficient because it would allow transport verification but not verification of decoded paths, sizes, content hashes, or dependencies after a selective remote fetch.

## Schema 2 content and producer contract

New managed producers use canonical manifest schema 2. Its wire format contains
`canonical_payload` (a schema-2 logical envelope), a separate exact `dependencies`
array, and `provenance`. The latter contains a disclosure classification, optional
producer annotations, and exact producer receipt references. The manifest digest
binds all of them. Two admissible producers can identify the same numerical
payload while retaining different exact ancestry and attribution.

A semantic key binds the consumed inputs, their ordered roles and meaning, and
value-affecting precision, normalization, basis, arithmetic, coverage and evidence
scope. Toolkit releases, provider executable hashes, source attribution, local
paths, cache visibility and successful-run scheduling budgets are provenance or
admission policy. They do not change the numerical request. A preflight report
that actually reports a budget, or an evidence receipt describing acquisition,
legitimately has different content when that reported fact changes.

The [kind contract catalog](CACHE_KIND_CONTRACTS.md) lists all nine families and
95 registered kinds, including registration-only and reserved routes. Each active
kind declares its codec and producer. Revised retained research records use
schema 2 and per-kind value revisions, with requests and exact producer ancestry
outside their numerical/evidence data. Seeded root records use explicit payload
schemas 7/8 and bind the consumed seeds and ordinals; whole-reference-table
attribution lives in manifest metadata. Independent root formats remain 5/6.

New canonical records require at least reader 0.17.1 **and schema-2 capability**.
A release version alone does not imply support: an older binary bearing the same
version must reject the unknown format. Existing schema-1 records retain their
original bytes, hashes and decoding rules. A warm hit preserves the original
producer. No automatic reindexing, migration or republication occurs. Changed
semantic keys for superseded mathematics are recomputed;
there is no broad equality-based fallback that silently changes provenance.

Retained-observation JSON schemas are published separately as `-v1.schema.json`
and `-v2.schema.json` under `docs/schemas`. The v1 files preserve the legacy
request/ancestry wrapper; v2 validates the corresponding observation data and
its per-kind value revision, with optional expected-row coverage. Requests and
producer dependencies belong in the authenticated manifest. These observation
schemas are not substitutes for the numerical validators of separate finite,
cohort or target-preparation APIs that share an artifact kind.

Public publication requires artifact-aware admission before payload or metadata
writes. The checked permit binds the exact transaction and destination. Every
required ancestor must be independently public-admissible and compatible; missing
or unclassified ancestry fails closed. Target-related kinds are always private,
and required private inputs propagate that restriction to derived products.
Matching numerical bytes do not authorize disclosure. Independent matrices remain
eligible when a private target diagnostic consumes them. Resume reconstructs
admission and checks metadata/batch/discovery document plans before writing.

Publication reuse validates the **selected** producer's exact dependency graph,
including compatibility and revocation across readable shards. It never replaces
a revoked ancestor with another producer just because their payloads match.
Transport encodings and deterministic ZIP profiles are unchanged; schema 2 is
unrelated to the transport profile named V2.

## Independent state axes

Artifact state is a product of independent axes, not a single promotion ladder:

| Axis | Representative values |
|---|---|
| Completion | planned, in-progress, partial, complete, failed, abandoned |
| Assurance | unchecked, structurally validated, computed, cross-checked, certified |
| Disposition | active, deprecated, quarantined, revoked |
| Storage location | process, workstation, project-private, team-private, public, export bundle |
| Publication target | planned, uploading, batch-verified, remote-verified, receipt-complete, failed, abandoned |
| Durability | ephemeral, local-durable, remote-single, mirrored, archive-pinned |
| Compatibility | current, quarantined, rejected |
| Trust | unverified, trusted, revoked, expired |

Structural and numerical validation details, requested assurance, achieved assurance, and rejection reasons are typed evidence linked to the assurance axis. Changing location does not increase assurance. Publication does not imply certification. A certified artifact may remain private, and a correctly labeled computed or cross-checked artifact may be public when policy permits. Policy evaluates the necessary axes for the requested operation.

## Dependencies and resolution

A manifest names exact dependency identities and the minimum evidence required of each. Resolution searches the configured overlays, normally local, private, then public, but accepts the first artifact satisfying all requested semantics, schema, dependency, assurance, trust, revocation, durability, and execution-compatibility policy. A higher-precedence artifact may be skipped for an admissible lower-precedence artifact.

Implementation status: the uniform seven-facet reuse gate described in the next paragraph is planned. Production reuse currently invokes producer-specific domain validators; complete registry coverage, uniform facet execution, and content-addressed invariant evidence remain to be connected to those routes.

Every declared artifact family/kind pair must have exactly one `ArtifactValidatorRegistration`. Registry coverage validation fails when a declared type is unregistered. `validate_for_reuse` emits ordered evidence for all seven mandatory facets: schema versions, canonical structure, artifact-specific mathematical invariants, decoder-observed backend/precision/dimensions, exact dependency identities, decoded logical-item sizes/hashes, and toolkit-reader compatibility. Reuse is permitted only when every facet passes; invariant callbacks must return content-addressed evidence, and each failed facet retains a specific reason.

Contributor-reviewed publication additionally requires typed `ContributorPublicationEvidence`. It names the contributor and owner authorizer, records whether the grant is written authorization or an approved contributor agreement, scopes that grant to exact destinations and repositories, identifies the fork or non-main contribution branch and immutable 40-hex head, and links a nonzero pull-request number plus authorization and pull-request evidence digests. Reviewer approvals count only when made by a different principal and bound to that exact pull-request number and head. Owner-direct publication retains its no-pull-request path under the existing owner policy and live target write-permission proof.

Each target journal receives immutable `TargetPublicationAuditEvidence` before execution begins. The per-target receipt records the authenticated actor and permission evidence, authority mode, policy ID and digest, target visibility/repository/shard/branch, semantic/manifest/payload/transport identities, validator evidence, optional contributor authorization, full reviewer approval records, payload and batch-record commit IDs, metadata commit, exact remote-verification results, and verification/publication time. Reviewer approvals may be empty only for owner-direct authority. Because a receipt cannot name the Git commit that contains itself, `build_publication_inventory` joins remotely completed receipts with the final journal and adds the discoverability commit, receipt digest, all commit IDs, and explicit success/failure state for every requested target.

Metadata resolution checks declared dependency identities and admission policy. Payload-closure validation is a separate Full operation described below; a metadata hit is not evidence that every dependency payload was read. A stale or corrupt derived index can cause a miss but cannot make an invalid artifact admissible.

Fast validation proves trusted metadata and exact dependency identities without payload staging and is never sufficient for Certified consumption. Root validation additionally verifies the selected artifact payload and records its identity, without claiming that dependency payloads were verified. CLI fetch and ordinary typed reuse report Root for that scope. Full validation walks the resolved graph dependency-first, de-duplicates exact semantic/manifest identities, rejects cycles, selectively retrieves every artifact transport, reconstructs each package, and verifies deterministic encoding plus every decoded logical item and canonical payload identity. The result explicitly records every validated dependency and closure completion.

Every lookup also produces a `CacheAccessProvenance` record suitable for attachment to `SolverProvenance`. It retains the operation and semantic identity, configured overlay order, hit or miss, reuse or recomputation decision, exact selected repository/revision/document paths, all rejected candidates and reasons, validation mode/outcome/detail, and the identities validated by full closure materialization. These records are operational provenance and never alter canonical mathematical identity. `cache_duplication_audit` deterministically reports every semantic identity recomputed despite an admissible hit.

Deduplication planning is backend-local and privacy scoped. `plan_deduplication` accepts only inventories the caller has already been authorized to observe and never performs discovery. Reports keep logical payload reuse, exact-target-repository physical reuse, cross-repository copies, and new uploads as separate byte/object totals. Matching bytes in another GitHub repository remain a copy, never a physical-dedup claim. Public planning structurally rejects private, team, or local target inventories and observations, and reports zero private-store probes.

## Registry and shard ownership

The public and private top-level registries contain topology only: artifact-family routes, ordered shard candidates, shard status, successor relations, and policy/trust anchors. They do not enumerate every semantic key, object hash, or routine data-repository change.

Each shard owns its artifact inventory, partitioned semantic indexes, manifests, encodings, objects, validation and publication attestations, revocations, capacity ledger, transaction journals, and receipts. Normal artifact publication updates only the selected shard. The registry changes when topology changes, such as shard creation, retirement, or family rerouting.

## Repository layout

```text
shard.json
schemas/
indexes/<family>/<partition>.json
manifests/<semantic-prefix>/<manifest-digest>.json
encodings/<payload-prefix>/<encoding-digest>.json
objects/sha256/<prefix>/<object-digest>.part
attestations/validation/<digest>.json
attestations/publication/<digest>.json
revocations/<digest>.json
revocations/indexes/<identity-prefix>.json
ledger/capacity.json
transactions/<transaction-id>/plan.json
transactions/<transaction-id>/batches/<sequence>.json
transactions/<transaction-id>/receipt.json
```

Partition indexes are replaceable projections. Canonical manifests, immutable objects, signed attestations, revocations, and committed receipts are the reconstructable source material.

Every shard-index entry names the stable publication transaction that introduced it. A resolver uses that identity to fetch `transactions/<transaction-id>/receipt.json` and verifies that the same atomic discoverability commit binds the index partition, manifest, and transport record. An index entry without a matching canonical receipt cannot satisfy a cache lookup.

Dependency identities contain the dependency artifact family in addition to exact semantic, manifest, and payload digests, allowing bounded recursive resolution through family-only topology. Revocation lookup uses two-hex-digit identity partitions. Records are canonically ordered by scope and identity, retain reason, effective time, replacement, incident reference, and authorizing-evidence digest, and are evaluated before a candidate is returned.

Ordinary corrections use separate two-hex-digit supersession partitions under `supersessions/indexes/`. Each immutable edge binds the exact prior and replacement semantic, manifest, and payload digests together with its reason, effective time, and authorizing evidence. Both manifests must already exist at the same exact shard revision before an edge can be planned. Canonical merging is idempotent but rejects changing an established edge. Consumers can follow a bounded, cycle-checked chain without changing or losing the original pinned identity.

## Deterministic encoding and hard size rules

Logical payloads are streamed through a deterministic ZIP/ZIP64 encoder and byte-split without holding the full archive in memory. Encoding metadata fixes entry order, normalized paths, timestamps, permissions, compression method and level, ZIP implementation version, ZIP64 behavior, and split size. The unchanged single-entry workstation/publication encoder retains profile V1 and remains byte-for-byte identical across its in-memory and file-backed routes. The corrected file-backed writer uses profile V2 only when an envelope contains multiple items and requires ZIP64 local-header metadata on every V2 entry. Each workstation manifest persists the exact byte-affecting encoder profile. Staging adopts encoded bytes only when that provenance is present and supported; unprofiled legacy objects remain readable logical cache hits but are re-encoded as V1 for publication. For a retained single-entry object, V1 and the superseded pre-release V2 label may be interchanged only when the resulting transport digest is already authorized by the retained manifest.

Project hard rules are:

- every Git-managed file is strictly below 100 MB;
- the default byte-split part size is 90 MiB;
- no publication batch, commit, or push introduces more than 1,000,000,000 new payload bytes;
- a shard cannot accept a transaction when projected reachable repository payload would exceed 100,000,000,000 bytes.

Large placement and materialization preflight uses a separate canonical cost-governance document. Each candidate declares logical size, backend-local unique addition, transfer size, destination, retention class, operational suitability, and a digest-bound currency/storage/transfer estimate. Policy enforces explicit quotas and allowed retention, with GitHub public/private storage first while free and suitable. Paid external storage requires approval bound to the exact backend, cost estimate, governance-policy digest, approver, cost ceilings, justification, and evidence; overriding an available suitable GitHub destination must be authorized explicitly.

The publisher verifies every part digest and reconstructs and verifies the canonical payload before making an index entry visible.

## No-full-clone remote access

Resolvers and publishers use GitHub repository/ref, tree, blob, and commit operations or an equivalent bounded transport. They fetch only topology, relevant index partitions, manifests, encodings, receipts, revocation projections, and selected objects. Neither reading nor publishing requires a persistent full shard clone. For a multipart cache miss, the Git transport resolves the immutable part paths up front and hydrates the missing blob set in bounded batches; the already-existing download workers then stream the local immutable blobs concurrently. Dependency prefetch excludes complete local packages and individually retained local parts before issuing any Git preparation. When a filtered tree omits a blob size, batched prefetch reserves the exact maximum supplied by the retained part record, capped at GitHub's 100 MB file boundary; an ordinary bounded read likewise uses its effective caller limit. `XC_CACHE_DOWNLOAD_CONCURRENCY` controls those workers and `XC_CACHE_PREFETCH_CONCURRENCY` controls independent repository preparation (both default 4, range 1--8, further capped by `ResourcePolicy.maximum_threads`; download batches also respect aggregate part scratch and copy-buffer limits). This batching changes neither transport identity nor verification: every downloaded part is still size- and SHA-256-checked, reused parts are checked during the one-pass reconstruction copy, the concatenated package is checked before atomic visibility, and every decoded logical item is checked against the canonical payload envelope embedded in the manifest. A reused local part that is a regular file of the wrong size, or that fails its reconstruction digest check, is moved aside within the part store as `<part>.corrupt-<pid>-<nanos>` and fetched again exactly once; quarantine scratch cleanup is best-effort and warns rather than invalidating a verified result when the operating system temporarily holds a file, a second fetch failure is reported unchanged and leaves no visible package, and a symlink or non-regular file fails closed without repair. A corrupt retained complete package is removed only after a verification error proves corruption—not cancellation—so a later attempt can reconstruct it, and concurrent reconstructors verify and reuse the same immutable winner. Bulk blob-presence checks use one `git cat-file --batch-check` process per batch, with stdin writing and stdout/stderr draining performed concurrently; individual blob reads retain exact-type checks. Git tree reads accept only regular-file modes, never symlink blobs. Every in-flight repository operation of one transport holds a reservation in a shared temporary-disk ledger. Repository/session locks are acquired before reservation, landed bytes are not counted twice, and success, error, and unwind all release the reservation. Admission includes other in-flight estimates and the filesystem reserve. Metadata fetches reserve a bounded allowance; actual retained bytes are checked after revision fetch and before successful path reads. These admission/postchecks do not constitute an operating-system hard peak quota: an external Git fetch can temporarily exceed its estimate, particularly when a server ignores partial-clone filtering, and then fail the measured check. Immutable-path digest reads reserve an exact available blob size or the 100 MB GitHub hard-file boundary when a filtered clone cannot know the size before hydration; they never reserve the much larger run-wide transfer ceiling, and then verify the hydrated and streamed sizes exactly. Resolved remote state is keyed by the exact canonical manifest digest, never by the logical payload digest alone, because identical payload bytes under different dependency closures are different artifacts with different transports. A valid existing package can be reused without a remote object read. Immutable registry/index/manifest/encoding/receipt documents are cached only for the pinned repository revision and never across revision identities.

Typed I/O boundaries apply size, cancellation, retry, and hash checks. External Git subprocesses can delay cancellation and can temporarily exceed estimated disk admission; a strict process-wide peak disk guarantee requires an operating-system quota. Successful bounded reads must pass actual retained-byte checks.

Bootstrap readers use an exclusively created `sessions/.reader-<pid>-<sequence>` directory beneath their configured cache root. Git objects, downloaded parts, and reconstructed packages are temporary for that store's lifetime; `finish` reports cleanup errors, and Drop attempts cleanup and reports failures. Returned verified transport paths must be adopted into durable storage before the reader is dropped. Only the small continuation inventory remains outside the session. Construction failure also removes the newly owned session. A linked or noncanonical sessions parent is rejected before creating reader state. Existing historical transport directories are not silently deleted, and abrupt process termination can leave an abandoned session requiring explicit maintenance. Before and after payload materialization, admission accounts for retained session bytes plus new package/part bytes against the configured temporary and permanent limits. Durable publication journals and completed artifact staging have separate recovery/retention ownership; reader cleanup does not delete that evidence.

`package_and_stream_split_zip64` is the bounded production boundary between canonical logical files and an upload/checkpoint sink. The deterministic ZIP writer uses one seekable temporary archive under the temporary-disk budget; the splitter then holds at most one configured-size part in memory and synchronously transfers ownership to the sink. The packager never retains split parts, so an upload implementation need not hold the archive and a second complete part set simultaneously. The archive is removed on success, cancellation, or sink failure. A sink acknowledges a part only after durable immutable upload/checkpoint; already acknowledged parts remain resumable but cannot become discoverable until the later metadata/index/receipt phases complete.

Every remote overlay and publication route carries a `RemoteFabricTrustPolicy` in addition to topology generation/digest pinning. It allowlists trust anchors and policy digests and names exact registry/shard repository, owner, branch, and revision rules. A rule either pins one 40-hex revision or carries a digest-bound ancestry statement naming the trusted ancestor and observed descendant. A separately digest-bound protected-branch statement must match that same repository, branch, and head; prohibit force pushes; restrict writers; use an approved trust anchor; and remain current at the request evaluation time. Resolution verifies the registry root before reading topology, then its policy, then every shard head. Publication planning and every resume revalidation apply the same checks before capacity reads or mutation.

## Offline and archival bundles

An export bundle is a portable directory-local cache overlay. Canonical `bundle.json` declares a uniquely ordered root set, every exact dependency-complete artifact record, achieved assurance, disposition, self-contained manifest, selected transport encoding, and optional origin receipt. Original manifest-directed part paths are retained beneath `parts/`, preserving transport identity; duplicate content may use local hard links without changing logical bytes. Bundle identity is the canonical manifest digest and excludes its filesystem location.

`resolve_semantic_artifact` is the backend-neutral read boundary. It takes one `RemoteSemanticQuery` and an explicitly ordered set of local-filesystem, export-bundle, private-GitHub, and public-GitHub sources. Every source also carries exactly one ordered policy class: process-local, workstation-local, project-private, team-private, public-published, or optional-remote. The resolver rejects a class-order inversion, retains both the complete source-name order and class order in its report, and reads through independent roots/repositories without copying them into a common cache. Local canonical directories use the verified `bundle.json`/`parts` layout, so they retain the same four identity layers as disconnected bundles and remote shards. The normalized result always returns overlay class, source kind/name/location, immutable backend revision, semantic and manifest digests, assurance, disposition, and the canonical manifest; changing storage backend cannot change the semantic key. Backend validation failures become structured source rejections, while cancellation remains terminal.

The semantic query carries typed consumption minima in addition to identity: achieved assurance, allowed scalar backends, minimum precision, optional exact resolved-configuration digest, required receipt-linked provenance evidence digests, accepted publication policies, disposition permission, and toolkit reader compatibility. The resolver checks representation/configuration immediately after the canonical manifest and provenance requirements immediately after the canonical receipt, before transport materialization. An absent precision is below every positive minimum. A Certified assurance minimum filters the artifact's recorded assurance; it does not itself trigger dependency-payload reads. Certified run preflight requires Full cache validation, and `cache validate` rejects Fast with a Certified minimum. `cache fetch` and ordinary typed reuse report their actual Root scope and do not provide the Full-closure evidence required for Certified consumption.

Export is streaming, resource-bounded, cancellable, and atomically visible. It rejects missing dependencies, artifacts outside the declared root closure, dependency cycles, conflicting path identities, symlinks, corrupt part or package bytes, and manifest/encoding/receipt drift. Transport verification hashes every part and concatenated package. Full verification also reconstructs each package in caller-provided scratch space outside the immutable bundle and validates deterministic ZIP metadata and every decoded logical item against the canonical payload envelope. Offline consumption rechecks the bundle, reader compatibility, assurance, disposition, and dependency closure, then fully validates the selected artifact without any remote lookup. Quarantined and revoked entries remain archivable but cannot be consumed.

Local pruning is plan-first and fail closed. A candidate must use a local location class and name one exact regular non-symlink file by path, length, and SHA-256. Policy evaluates age, reachability, pins, active transactions, assurance, disposition, recomputation cost, receipt-complete required targets, verified copies, failure-domain independence, and archive requirements after excluding that copy. Confirmed execution recomputes the plan, streams and verifies the unchanged file with cancellation polling, and only then removes it. Remote locations are structurally invalid prune candidates.

## Transactional publication

Publication requires an explicit resolved request naming `private`, `public`, or `both`, plus authenticated principal, authority, validation policy, durability, and cleanup policy. No flag means no remote mutation.

Repository deployment names follow `xcelerator-cache-<visibility>-registry` for registries and `xcelerator-cache-<visibility>-<family-id>-<sequence>` for shards, where visibility is `private` or `public` and sequence is a four-digit, one-based number beginning at `0001`. This grammar is validated during bootstrap and rollover. It is not a routing shortcut: readers and publishers still obtain the exact repository from the trusted visibility-specific registry, and private and public shard histories and writable pointers remain independent.

For each family, the registry names one ordered shard inventory and exactly one
active writable shard. Managed publication targets only that writable shard.
Resolution checks the active shard first and then historical shards from newest
to oldest, applying the same manifest, index, receipt, reader-version, and
assurance validation in every repository. Exact dependency preflight follows the
same inventory, so a new child can safely name a parent that remains in a
read-only predecessor after rollover. The optional family-level
`active_writable_shard` permits a backward-compatible transition: the root and
family `current_writable_shard` fields can stay on the predecessor so released
single-shard readers continue to find existing objects, while rollover-aware
clients publish to and read from the successor.

Owner-direct publication may automatically validate and publish when authority and policy permit. Contributors stage privately and use a review branch or fork plus approval attestations for public publication. Public manifests pass a disclosure policy and reviewed-field checks. A public
`reference` accepts a SHA-256 digest, DOI or arXiv identifier. A string `dataset`
accepts 1 to 64 lowercase ASCII letters, digits or underscores. A structured
dataset accepts the producer's numerical evaluation-point schema with fixed
attribution. Public formulas and semantic target labels use reviewed values.
For certificate requests, `prefix.count`, `index_range.first` and
`index_range.last` are unsigned JSON integers. Height-window bounds accept
finite decimal strings or JSON numbers. Custom producers must supply
identifiers and numerical values appropriate for public disclosure.

The transaction protocol is:

1. resolve policy and authority;
2. freeze semantic manifests and dependency closure;
3. validate, sanitize, encode, split, and hash locally;
4. for a private destination, atomically acquire that physical shard's renewable publication lease;
5. re-read the exact shard head, live indexes, and capacity ledger after lease acquisition, then reserve projected capacity against that state;
6. upload immutable payload objects in batches containing no more than 1,000,000,000 new payload bytes, updating the ledger to the exact committed batch boundary;
7. publish the immutable manifest, transport record, validation attestations, repository-level transaction record, and live index only after every referenced object is reachable;
8. for a private destination, atomically update the cache branch and renew the lease in the same Git push; for a public destination, retain expected-head compare-and-swap;
9. verify the committed files and end-to-end resolution from the accepted ref;
10. release the private lease and temporary state according to durability policy.

Transaction IDs and batch digests make retry idempotent. Existing identical objects are reused. Concurrent ref changes cause re-read, revalidation, and retry; conflicting semantic publication fails visibly. For dual publication, private and public have separate journals and receipts. One target may succeed while the other remains resumable or failed, and that partial outcome is never collapsed into success.

### Private-shard publication coordination

A writable private shard has an orphan `xcelerator-coordination` branch only while a publication holds it, or after a publication was interrupted. The branch contains only `coordination/state.json` and, while a publisher holds the shard, `coordination/publication-lock.json`; it does not share history with or add lock commits to `main`. A publisher that finds no branch creates it with an atomic create-if-absent operation.

One lease covers one physical private repository. Different private shards therefore publish concurrently, while configurations targeting the same shard wait with bounded exponential backoff and visible owner, generation, and remaining-lease status. The lock records a non-secret run identity, authenticated principal, toolkit version, hashed instance identity, process ID, observed cache head, acquisition/heartbeat/expiry times, and a fencing generation that increases with every takeover while the branch exists. It never records credentials, local paths, or raw machine account names.

Acquisition, renewal, takeover, and release are compare-and-swap state transitions on the coordination branch. A crashed publisher's lease becomes eligible for takeover only after its expiry and clock-skew grace period. Every private repository batch uses one atomic two-ref push: `main` advances to the batch commit and `xcelerator-coordination` advances to the renewed lease commit. If either expected head changed, Git accepts neither update. A stale publisher therefore cannot advance the cache or ledger after another server takes over.

The capacity ledger is committed with every cache batch and represents exactly the new immutable and metadata bytes reachable at that boundary. Identical existing paths are omitted from retries, a different payload at an immutable object path fails closed, and live metadata is ordered after payload objects so an interrupted transfer cannot expose an index entry whose objects are absent. A clean release deletes the coordination branch with a compare-and-swap on the holder's exact head, so no branch remains between publications and no manual cleanup is needed. Fencing does not depend on the generation surviving: every renewal, batch and release names exact commit identities, which a recreated branch never matches, so a stale publisher still cannot advance `main`. A crashed publisher's branch remains until a later publisher takes it over after expiry and releases it. Transports without compare-and-swap ref deletion instead commit the released state, removing the lock document. Private coordination needs no additional repository, PAT, workflow, or consumer configuration.

## Capacity, rollover, and rebuild

The shard ledger reports logical artifact bytes, unique reachable object bytes, projected new bytes, reachable Git payload, estimated history/overhead, reserve, and remaining safe capacity. Admission is serialized against the current ref so concurrent publishers cannot both consume the same reserve.

When admission would exceed the hard ceiling or governance requires separation, an authorized topology transaction creates and validates a successor shard, updates the family route atomically, and marks the old shard read-only. The family inventory retains both repositories: new writes go only to the successor while existing artifacts and dependency proofs remain resolvable from the predecessor. A failed rollover leaves the old route valid.

Successor activation is fail closed. `SuccessorShardReadinessEvidence` binds repository ownership and visibility, branch protection, trust metadata, a read/write health check, reviewer approval, and a clean exact-revision audit. The successor must be empty, have no audit issues or unreferenced state, and expose a canonical initial ledger with the approved 100,000,000,000-byte hard capacity and complete history coverage. The registry replacement increments generation, binds the prior topology digest, marks the old writer read-only, and activates only its next-sequence declared successor. Registry mutation rechecks both head and path digest and uses one remotely verified compare-and-swap commit.

Index and ledger rebuild scans canonical manifests, encodings, objects, attestations, revocations, receipts, append-only payload-batch records, and Git reachability. The bounded ordinary audit enumerates tree paths without downloading payload blobs, validates every batch record and receipt binding, reconstructs complete discoverable index entries, and reports missing or unreferenced paths. When every reachable payload object has one consistent first-introduction record, it reconstructs exact first-seen bytes—including incomplete transactions—and compares them with the ledger's completed-plus-abandoned payload accounting. Missing, corrupt, or conflicting coverage is reported explicitly and never used to guess reclaimed capacity. The rebuilt projection must reconcile with remote hashes before writers resume.

Index repair is a distinct explicit transaction. A canonical bounded plan names the audited revision, each observed index digest, each reconstructed replacement digest and byte count, and whether entries would be removed. Entry removal and repair with unresolved integrity errors require separate policy authorization. Execution requires explicit confirmation, fresh write permission for the network-registry-bound endpoint, unchanged observed digests and branch head, one compare-and-swap commit, and remote verification. Ref conflict invalidates the plan. Capacity-ledger repair is not inferred from index repair and may proceed only when the audit proves every accounting component required by the selected ledger policy.

## Durability, trust, and revocation

Artifact plans declare one typed durability class: recomputable, expensive-reproducible, irreplaceable-source, or publication-or-certificate-record. The family policy explicitly states the minimum verified-copy count, minimum independent failure-domain count, allowed locations, and whether an archive copy is mandatory. Each copy carries payload identity, locator, failure domain, verification evidence, revocation state, and an immutable publication or placement/deposit receipt for remote locations. Multiple repositories in the same failure domain count as multiple copies but only one independent domain.

Local cleanup planning removes the candidate copy from the evidence set before assessing durability. It also evaluates age, pins, dependency reachability, assurance, disposition, recomputation cost, active transactions, and receipt completion for every requested publication target. Cleanup may remove local working copies only after all gates pass. Essential research artifacts retain immutable archive evidence and cannot rely only on a mutable live index. Remote pruning is never implicit.

The topology protocol checks registry generations and pinned digests with its trust policy. The managed bootstrap reader can pin exact registry and shard revisions. Set `XC_CACHE_TRUST_POLICY` to a local JSON `RemoteFabricTrustPolicy` to require approved repository roles, current branch-protection evidence, an exact or attested descendant revision, and an approved publication policy. Revocation is an immutable signed overlay; objects are not rewritten. Emergency repair publishes corrected manifests or indexes plus an audit attestation.

Author refresh and replacement are explicit operations. `XC_CACHE_MODE=refresh` bypasses every local and remote candidate but retains normal validation, local storage, dependency recording, packaging, and publication. When `XC_PUBLISH_REPLACE=true` is combined with author mode and enabled publication, each discoverability commit removes prior entries for the affected semantic identity and installs the fresh entry as its sole current selection. After all artifacts are published, the toolkit audits each exact affected shard revision and issues a separate compare-and-swap cleanup commit removing only unreferenced current-tree manifests, transport encodings, and payload objects. Shared objects and historical receipts remain. Capacity is never decremented because the removed blobs remain in Git history.

Ordinary author publication is destination-aware. Before obtaining a private publication lease or staging repository files, the publisher reads each required destination index partition once and confirms exact active artifacts against their canonical repository-batch records. Confirmed artifacts are excluded from the new batch without reading their manifests, encodings, attestations, ZIP parts, or payload objects. Their index entries and original publication transaction identifiers remain unchanged. Only missing or no-longer-proven artifacts enter the new transaction; a destination for which every candidate is already proven produces no shard commit and no coordination-branch lock activity. `XC_PUBLISH_REPLACE=true` deliberately bypasses this no-replay behavior.

Repository-permission evidence is time-bounded. A family batch refreshes its live GitHub write session after destination inspection and uses that exact refreshed session when authorizing prepared candidates; it refreshes again immediately before sidecar creation and every remote commit. A long existing-family scan therefore cannot feed stale family-wide evidence into a later authorization bundle, while every mutation retains an independent freshness check.

Live semantic indexes govern ordinary reuse and name only the current admissible selection. Published dependency closure is different: it names an exact semantic, manifest, and payload identity that remains immutable when a later author replacement advances the live index. Identity resolution first uses an exact live-index entry; if that entry has been superseded, it reads the exact retained canonical manifest and requires a matching canonical repository-batch proof from the same authorized shard revision before materialization. Historical entries never participate in key-based selection, and a missing or mismatched manifest, payload, transport, destination, repository, or batch proof fails closed.

Destination publication preflight applies the same historical-identity rule. An exact dependency need not remain the active semantic-index selection, but its retained manifest must reproduce the requested family, semantic, manifest, and payload digests and a bounded scan of canonical batches must prove publication to the exact destination, family, repository, branch, and manifest path. The validated historical inventory is cached per immutable shard revision for the duration of the publication run. This prevents a legitimate superseded parent from being reported missing while keeping unproven orphan manifests ineligible.

A compact certificate can have an active producer and a separately stored exact producer cited by a child. If a repeat needs the exact identity or a higher assurance than the active entry provides, the publisher first replays both compact proofs. A successful historical lookup requires the exact manifest, a matching destination batch at the requested assurance, admissible ancestry, unrevoked publication evidence and the verified transport parts. This lookup spans readable shards and preserves the live index.

Local publication staging namespaces drafts by semantic digest, canonical-payload digest, and source-manifest digest. The raw logical-item digest is insufficient: two canonical manifests can intentionally carry identical `payload.json` bytes while retaining different exact dependency envelopes, and otherwise identical canonical manifests can differ by producer identity. Distinct identities coexist as distinct drafts; retained canonical identity is checked before any local source-key shortcut, while exact manifest/payload identity still deduplicates the identity-based and key-based walks of the same published artifact. Source-key lookup retains all matching drafts and deterministically selects the strongest source quality and then the lexicographically smallest source-manifest digest. A reopened or same-process staging sink uses an already validated draft's canonical manifest to continue walking its parents without resolving and decoding that payload again, but it re-resolves a key-based edge when the retained draft lacks a recorded source quality or does not meet the edge's required quality. Staging presence never suppresses traversal, so an interrupted directory containing a child but missing an ancestor is repaired on the next walk. A successful transitive walk is memoized only for the current process; that memo deliberately does not survive a restart. The workstation cache answers exact published-identity queries from a persistent inventory, `identities/<prefix>/<semantic-digest>.json`, that every write maintains under a process lock and an advisory file lock. The inventory only grows, so its byte length is a change signature: the in-process memo of a query is reused only while the inventory file is unchanged, which makes an artifact written by another process visible without a restart; a signature change during a query is reread before the result is memoized. Each inventory candidate revalidates the retained canonical manifest against the adapter's semantic key, logical payload bytes and provenance; a forged adapter cannot satisfy or pollute an exact identity lookup, and drive-qualified or otherwise non-normal manifest paths are rejected. An identity absent from a writable store's inventory triggers one bounded scan of that semantic digest's manifest directories per process, which also repairs caches written before the inventory existed. A read-only store cannot persist that repair and therefore rescans on every inventory miss. Before closure payloads are consumed, exact sibling dependencies are resolved as metadata and their immutable transports are prepared in bounded repository batches. A dependency whose selected layer retains a provenance-bound verified encoded object is staged as metadata only: the logical payload is never inflated, the encoded object is split and hashed, and the result is bound either by decoding it against the manifest's logical digest (an unpublished artifact) or by the retained canonical manifest's transport digest (a published one). When materialization also verified the original split parts, staging hard-links those immutable content-addressed parts directly, with a verified copy fallback for a different filesystem; an adopted hard link is hash-verified before its descriptor is exposed, parts that the process did not itself verify are hashed before they are linked, and if the part proof is unavailable, its files were pruned, or a regular part file has the wrong size or digest, staging safely splits the verified complete package (a symlink, including a broken symlink, or non-regular file fails closed). Reopening validates that the deserialized parts path is under its canonical semantic/payload/storage-identity draft root and checks that every part is a regular file of the recorded size; the publisher hashes every staged part immediately before it enters Git, so that check is not duplicated at reopen. The unchanged single-entry encoder retains profile V1 and existing transport identities; profile V2 is emitted only by the corrected multi-item writer and verification requires ZIP64 local-header metadata on every V2 entry. Workstation ZIP objects up to 90 MiB are read once into a bounded buffer, hashed from that buffer, and then inflated from memory, within a process-wide 256 MiB in-memory allowance shared by all concurrent reads; a read that does not fit streams through the two-pass path without waiting. `XC_CACHE_SINGLE_PASS_ZIP_BYTES` and `XC_CACHE_IN_MEMORY_ZIP_BYTES` accept 1 byte through 16 GiB; invalid or zero values retain their defaults. Before allocation, the reader requires a regular non-symlink file of exactly the declared size, bounds the compressed read to that size, and rejects trailing data; before inflation it requires the ZIP entry's declared size to equal the manifest and refuses output beyond that bound. Transport records accept only the named V1/V2 profiles and reject duplicate repository paths. When several variants for one semantic identity are absent from a destination, one family batch commits every immutable manifest and transport, orders closure-only and older variants first, and leaves the newest key-addressable dependency-complete variant as the live index selection. If an equal-or-newer discoverable entry is already live, an older closure-only variant is still committed with its immutable manifest, encoding, objects, and repository-batch proof but does not mutate the live semantic index. This exception applies only to exact dependency closure; an ordinary publication cannot downgrade a discoverable producer.

Assurance requirements and attestations are keyed by source artifact and
logical content rather than canonical closure, so staging applies them to
every colliding canonical draft and reports retained assurance only when all
such drafts agree. Reopen path validation also accepts the bounded v0.14.1
two-level `semantic/payload/{draft.json,parts}` layout in addition to the
current source-manifest-namespaced layout; paths outside either exact shape
remain invalid.

## Domain reuse

Publication-enabled lookup checks dependency metadata before adopting a cache
candidate. For example, a diagnostic may have the same numerical key after
its roots are recomputed under a revised contract. Its published manifest
still identifies the exact earlier roots. If that ancestry is unavailable or
ineligible, the reader tries the remaining candidates. Prefer-reuse can then
recompute the diagnostic against the current roots. Require-reuse returns a
miss. The publisher checks the ancestry of the existing destination record
before counting it as already present. If another artifact also needs the
regenerated diagnostic, its new manifest becomes the live entry when the
same-version predecessor has equivalent values and ineligible ancestry.
The two manifests can share the same stored numerical payload.

CCM preserves the full assembled tau matrix as the first and fastest ordinary cache hit. On a full-matrix miss it independently resolves compact alpha/beta/gamma archimedean integrals and the expensive prime-component matrix, reconstructs the analytic pole and archimedean matrices, assembles and validates tau, and records the exact component dependencies. The default `even-sector` policy retains every established v0.13 identity and reuses an orthonormal even-sector matrix plus its solver-specific LU factorization. The `natural` policy uses the full matrix without projection. The `adaptive-even` policy also uses the full matrix but applies the historical conditional even projection during inverse iteration. Natural and adaptive work may share the same full-matrix factorization, but their selected eigenpairs and all eigenpair-derived artifacts are semantically disjoint. Explicit sector research additionally derives the historical odd basis `(e_k-e_-k)/sqrt(2)`, computes independently addressable low even and odd spectra, and derives GapLog from those exact spectrum artifacts. Selected natural, adaptive-even, and even-sector ground states, parity spectra, secular sources, configuration evidence, and optional certificates remain independent artifacts.

The concrete CCM execution graph and shard placement are:

| Artifact | Family | Runtime role |
| --- | --- | --- |
| `ccm_archimedean_integrals` | `ccm-components` | Reusable compact alpha/beta/gamma source data |
| `ccm_prime_component` | `ccm-components` | Reusable expensive prime-component matrix, including prime-content metadata |
| `ccm_tau_matrix` | `ccm-matrices` | Preferred full-matrix hit and assembly boundary |
| `ccm_even_sector_matrix` | `ccm-matrices` | Orthonormal parity reduction used by forced-even solves |
| `ccm_odd_sector_matrix` | `ccm-matrices` | Historical orthonormal odd-parity reduction used by sector research |
| `ccm_factorization` | `ccm-matrices` | Full or even LU factors used directly by inverse iteration |
| `ccm_weil_eigenpair` | `weil-states` | Natural, adaptive-even, or even-sector selected state |
| `ccm_sector_spectrum` | `weil-states` | Ordered low eigenpairs for one explicitly named even or odd sector |
| `ccm_secular_source` | `ccm-roots` | Stable identity for the normalized eigenpair-derived secular equation |
| `ccm_root_count_window` | `ccm-roots` | Exact finite-source root count for one rational height window |
| `ccm_root_discovery_window` | `ccm-roots` | Reference-free computed or certified root window with explicit discovery provenance |
| `ccm_root_refinement` | `ccm-roots` | Bounded, one-based indexed root range with exact seeds and solver policy |
| `ccm_spectral_window` | `ccm-roots` | Reference-free discovered window with count reconciliation and optional root certificates |
| `ccm_convergence_diagnostics` | `ccm-evidence` | Per-configuration result and convergence summary |
| `ccm_root_conditioning_analysis` | `ccm-evidence` | Per-root secular term scale, derivative conditioning, and retained-pole geometry |
| `ccm_prime_power_response_analysis` | `ccm-evidence` | Opt-in per-event `dQ/du` transport through an isolated lowest-even eigenvalue, full eigenvector, and retained roots; v2 binds same-sector Sturm-gap evidence |
| `ccm_u_flow_response_analysis` | `ccm-evidence` | Opt-in decomposed pole/archimedean/prime/total `u`-flow through an isolated lowest-even state and moving secular roots; v2 binds same-sector Sturm-gap evidence |
| `ccm_target_distance` | `ccm-distance` | Private-only weighted distance to a runtime-supplied target; schema v2 binds the opaque definition digest |
| `ccm_distance_resolution_evidence` | `ccm-distance` | Private-only tail and same-rule refinement evidence for runtime target distance |
| `ccm_target_residual_analysis` | `ccm-distance` | Private-only signed and crossing diagnostics for a runtime target residual |
| `ccm_target_comparison_analysis` | `ccm-distance` | Private-only runtime target diagnostics |
| `ccm_deviation_decomposition` | `ccm-distance` | Private-only opt-in projection onto a runtime-supplied auxiliary profile, with residuals under both readings of the distance weight; schema v3 binds the opaque definition digest |
| `ccm_eigenfunction_profile` | `ccm-distance` | Target-independent sampled CCM eigenfunction and normalized coefficients; public-eligible |
| `ccm_discretization_distance` | `ccm-distance` | Target-independent distance between two discretizations; public-eligible |
| `ccm_validation_record` | `ccm-evidence` | Natural-versus-forced evenness evidence |
| `ccm_sector_gap` | `ccm-evidence` | Even/odd ground-state depths, `GapLog=D_even-D_odd`, direct difference, ordering, and simplicity margin |
| `ccm_sector_gap_certificate` | `ccm-evidence` | Opt-in exact cutoff-free finite-sector enclosures, parity outcome, simplicity gap, and positivity result |
| `ccm_post_discovery_comparison` | `ccm-evidence` | External-reference comparison attached only after independent discovery is complete |

Cheap prime enumeration and the analytic pole formula are embedded in the semantic identity or payload metadata of their consumers. They are deliberately not fetched as separate objects. Every matrix or state cache hit is checked against its exact dependency: parity matrices are reconstructed from tau, factorizations pass a deterministic solve residual, and eigenpairs replay the tau residual and their structured inverse-iteration stopping evidence. That evidence records the configured limit, steps used, unshifted convergence, final Rayleigh change, shifted-refinement outcome, and final relative residual. Root ranges must be finite, positive, ordered, and identity-bound, and evidence values must equal the results produced by their dependencies.

Response payload schema v2 is fail-closed. Both response kinds require the
`even-sector` state route, depend on the even-sector matrix and indexed
even-sector eigenvalues, and retain the disjoint HP Sturm enclosures for
indices zero and one, their positive gap lower bound, and the selected state's
absolute and relative residual plus residual-to-gap bound. The bordered solve
is performed in the reduced even sector and lifted back to the full coefficient
layout for retained root transport. If the same-sector gap cannot be resolved,
or the selected state cannot be associated with the isolated lowest branch,
capture stops with `unresolved_near_crossing`; a small bordered residual alone
cannot admit the artifact. The v2 semantic key and dependencies prevent reuse
of unguarded v1 response payloads.

Roots are stored as bounded ordered windows, not one remote object per scalar root. Independent discovery and reference-seeded refinement are different artifact kinds and cannot satisfy one another's semantic requests. An independent range records its one-based bounds assigned by cumulative finite-source counts, discovery/count methods, `reference_seeds_used=false`, each value's explicit convergence status, per-root iterations, final MPFR correction, residual, achieved-digit estimate, root-precision policy, and exact secular-source dependency. A refinement range records its exact supplied starting points and `reference_seeds_used=true`. Fixed-guard v6/v7 payload formats remain the default with the historical 64-bit requested-accuracy reserve. The algorithm identity now includes `confirmed_retained_correction_v2`: every retained fixed-guard outcome stores a correction replayed with bounded additional guards 64 through 4096 (first finite enclosure), while the convergence sign witness remains at p+64, and a small correction alone does not imply convergence without the sign witness. Adaptive v9 is opt-in, binds the exact secular-source content digest, and retains the target, resource ceiling, evaluation and verification precisions, escalation count, wider stored-point correction, and stopping reason under the explicit `exact_stored_point_source` scope. Cache replay recomputes the achieved-digit estimate and secular residual; v9 additionally recomputes the wider correction from the exact stored source and root. Computed assurance retains finite, ordered `stagnated` and iteration-limited `approximate` values without relabeling them as converged; a failed outcome with no value invalidates the window. Cross-checked or certified assurance requires every root to be fully converged. A v9 miss always starts from the identity-bound request seeds; it never promotes or warm-starts from v6/v7, because path-dependent iterations and escalation evidence are part of the payload. `RequireReuse` never computes a missing v9 child. The run-evidence artifact carries the same mode, index bounds, exact root dependency, and separate outcome counts. This keeps research data directly accessible without allowing child-object counts or remote lookup overhead to dominate the numerical calculation.

Ordinary positive independent windows retain the v6 semantic identity, JSON
shape, and reader floor established by earlier v0.13.x releases. Advanced
signed or finite-shortfall requests use v7 numerical artifacts with a
v0.13.3 reader floor. A v7 numerical artifact is identified by its actual
finite-source root domain and complete discovered window, never by the
caller's requested count or permission to accept a shortfall. The requested
count, returned projection, selected canonical ordinals, and shortfall policy
are stored in a separate compact convergence-evidence artifact. A larger
canonical advanced window can therefore satisfy a contained request without
duplicating numerical payloads, while an older reader continues to resolve
only the unchanged v6 artifacts it understands.

For reference-seeded refinement the starting points and first ordinal identify
the requested window. When using the bundled reference dataset, a writable
resolver can populate this exact entry from a compatible cached prefix. Its numerical dependency is the same secular
source used for direct refinement. The wider payload digest is recorded in the
producer receipts. Retained diagnostics and journals reference the exact entry.

The exact FLINT numerator certificate proves the roots of the stored point-valued finite secular source. It must not be relabeled as an end-to-end interval certificate for the mathematical finite CCM operator unless Tau uncertainty, selected-eigenvalue simplicity and gap, eigenvector error, normalization, and residue intervals have all been propagated. Artifact claim scope records this distinction; an exact stored-point surrogate remains valuable rigorous software evidence but is not the stronger finite-operator claim.

The Tau/Weil spectrum and the roots of the eigenpair-derived secular equation are separate mathematical objects. The ordinary CCM reproduction route uses the lowest even Tau eigenpair as the secular source; higher Tau eigenpairs are not interpreted as successive zeta zeros. Extending a finite calculation beyond the first root prefix therefore means requesting additional indexed secular-root windows while increasing `N`, precision, and cutoff according to convergence evidence. No finite artifact is labeled as containing “all zeros.”

Sector GapLog is also separate from a secular-root gap. For the lowest algebraic eigenvalue in each parity block, the stored definition is `D_even=-log10(abs(lambda_even))`, `D_odd=-log10(abs(lambda_odd))`, and `GapLog=D_even-D_odd=log10(abs(lambda_odd)/abs(lambda_even))`. The raw point difference `lambda_odd-lambda_even` and `-log10(abs(lambda_odd-lambda_even))` are retained as distinct diagnostics. The categorical ordering instead follows the disjoint source intervals, so a point estimate cannot override the established stored-matrix ordering. At least the first two eigenpairs per sector are retained so the even ground-state simplicity margin is independently available.

Ordinary sector spectrum schema 2 carries directed indexed eigenvalue bounds
for the exact stored parity matrix. These combine isolating Sturm counts with
the verified Householder similarity allowance. Warm reuse reconstructs those
bounds from the matrix, tridiagonal, and transform dependencies, with the
allowance the transform was admitted with: its full proof where the transform
is produced or explicitly verified, otherwise the allowance that proof recorded,
after the retained-transform checks. Gap schema 2
retains a directed GapLog interval; its ordering and simplicity decisions require
disjoint eigenvalue intervals. The GapLog representative is kept inside its
published enclosure: an unsupported direct point estimate is replaced by an
interval midpoint, and the enclosure includes its final rounding. The raw
point difference and point simplicity margin remain separately labeled.
Logarithmic point diagnostics require at least
eight resolved relative bits and otherwise report a sector resolution limit.
Each conclusion is reported on its own. A depth whose eigenvalue lacks eight
relative bits is `null`, and so is the GapLog that needs it. A depth whose
point value is zero is `null` too; a retained point estimate may lie outside
its source enclosure, so equal point estimates can leave only the difference
depth unresolved, while the GapLog then uses its source-interval midpoint. An ordering whose
enclosures overlap is `null`, and simplicity is `false` when not established.
The reasons are listed in `unresolved`, while the sector spectra and every
resolved quantity are retained. Coverage counts such a record as unresolved.
A fully resolved record has no `unresolved` field and keeps its earlier bytes
and identity. Evenness derived from the sectors requires a resolved ordering
and, for an even natural state, a resolved even simplicity.
This minimum admission floor does not promise that every displayed digit is
accurate: consumers should use the retained bounds. These bounds exclude
quadrature and assembly error relative to the unrounded finite CCM form.

The default `EvenSector` source is the minimum in the even subspace; its
ground-index proof makes no global ordering claim against the odd block.
`HighPrecConfig::ground_index_policy` decides what happens when that proof does
not succeed. The default, `Require`, rejects the state. `RecordOutcome` is for
configurations whose lowest stored eigenvalues are known to be unresolved at the
working precision. The proof still runs, and the eigenpair payload records its
outcome as `ground_index: {established, reason}`. The identity gains
`ground_index_admission: "record_outcome_v1"`, so such a state is never reused as
a proven ground state. A verifying reuse replays the proof and requires the same
outcome. `HighPrecResult::ground_index_admission` reports the outcome on cold
and reused runs. Results derived from such a state describe the selected stored
state, not a proven ground state; when the outcome is not established, the
eigenvalue is not established as the smallest. Default identities and payloads are unchanged.
`HighPrecResult::stored_eigenvalue_accuracy()` reports directed residual error
for the selected stored eigenvalue and leaves assembly error explicitly unknown.
Krylov sources are polished with the retained LU, checked against a numerical
storage-floor residual, and subjected to the independent index gate. Their
payload distinguishes Krylov stopping evidence from actual polishing diagnostics.
If a polishing phase stops on Rayleigh stagnation before meeting the residual
floor, a new phase continues from the best retained state within the same total
unshifted-step budget. Its step count is cumulative; convergence, Rayleigh
change, and shifted-refinement outcome describe the final phase. The recorded
residual is recomputed for the retained state.
Sector bisection refines each requested index independently. A representational
stall may retain a previously validated enclosure, without bypassing subsequent
source-relative accuracy gates. Response inversion uses a distinct cache
identity: index zero must remain simple, while the index-one enclosure may
include a repeated higher cluster. Its lower endpoint still bounds the entire
remaining spectrum. Public individual-eigenvector requests retain strict
isolating counts for each index, and cannot reuse that response-only artifact.
Ordinary evenness evidence schema 2 records whether it describes stored full Tau
or the stored parity matrices, with no known assembly-error bound. Neither that
scope nor a positive/negative stored eigenvalue establishes the corresponding
claim for the unrounded finite form.

`ccm_sector_gap_certificate` is a separate schema-2 certified child and never
relabels `ccm_sector_gap`. Its semantic identity binds the even-spectrum,
odd-spectrum, and numerical gap parent digests, the Arb backend, precision,
cutoff-free assembly policy, and bracket policy. The payload retains the full
raw exact-rational Tau interval matrix, its assumption-free interval-LDLT
inertia certificate, a derived reflection-orbit canonical matrix, and the
component-evidence digest. Positive definiteness is true only when the raw
full-matrix inertia proof is conclusive and all pivots are positive. Separately,
replay intersects transpose/reflection symmetry orbits, rebuilds the
orthonormal parity blocks, replays exact shifted-inertia boundaries for the
lowest two even eigenvalues and lowest odd eigenvalue, and recomputes the
even-sector simplicity gap. Those parity, ordering, and sector-simplicity
claims explicitly record the premise that the exact closed-form CCM matrix is
centrosymmetric; positivity does not depend on it. Signed lower and upper bounds for
`lambda_odd-lambda_even` determine a finite parity outcome of `even`, `odd`, or
`unresolved`; no outcome is assumed in advance. Ordinary retained
sector values and cutoff-free midpoint values are recorded as search guides,
not proof inputs. This artifact is routed to the existing `ccm-evidence`
public/private shards and has a 0.14.1 producer and reader floor.

Mk assigns separate artifacts to exact moments, basis and symmetry data, transformations, dense fixtures, matrix-free or structured operators, approximation bounds, adaptive-space histories, checkpoints, candidates, and quotient certificates. Corrected construction semantics invalidate only their dependent closure.

## v0.15.0 retained evidence

The evidence family adds `ccm_retained_reduction_check` (producer/reader floor
0.15.0), and both visibility catalogs register it alongside `ccm_prefix_analysis`.
The logical reduction payload shape is specified in
[schemas/ccm-retained-reduction-check-v1.schema.json](schemas/ccm-retained-reduction-check-v1.schema.json).
The registry and transport protocols retain schema version 1; no existing
objects or shard pointers are rewritten by type registration.

For these source-only children, `source_parents_are_public` is an identity-bearing
boolean derived by the retained-source producer. Public routing/staging/reads
require true; historical records lacking the field remain private. The usual
private-only target-kind rules still apply. See [numerical compatibility](NUMERICAL_COMPATIBILITY.md) for the
new sector, prolate and distance semantic keys and warm numerical-validation scope.


## Managed research records

The `ccm-evidence` family includes private-only `research_capture_receipt` and
`research_hypothesis_evaluation` kinds. Capture receipts require a producer
version of at least 0.17.2 and the `capture-receipt-completion-v2` contract.
Hypothesis evaluations have a producer floor of 0.16.0. Both use the family's
0.16.0 reader floor and honor any higher minimum in the manifest. Their
content-addressed identities bind the source evidence. Receipts record every
requested outcome and measurement. Evaluations embed selected observation
bytes and replay their frozen score.

For a source with a validated semantic key, the record uses
`identity/<semantic digest>` as its portable label. Publication staging
resolves this reference by artifact kind, semantic digest, exact logical
content digest and required quality. Copies under different local labels
can satisfy the same edge when they identify the same canonical manifest.
If qualified copies identify different canonical manifests, the portable
reference alone is ambiguous and staging reports an error. The resulting
edge records the exact manifest and payload digests. A repeated reference
to that same parent contributes one entry to the manifest's dependency list.

From v0.16.0 a measurement whose value is exactly the payload of retained
artifacts is recorded by reference: `value_reference` names those artifacts
(one, or an ordered array), binds the value with a digest and keeps its
numerical coverage summary. The data is stored once in its own shard, and
`measurement_value` reconstructs and verifies it. Wrapped or derived
measurements remain embedded.

v0.16.0 adds `ccm_root_certification_report` (per-root certified and
computed-but-not-certified outcomes with embedded replayable certificates),
`ccm_assembly_error_analysis` (stored-minus-exact finite-form bounds and
exact-form eigenvalue enclosures) and `ccm_checkpoint_spectra` (leading-block
low-spectrum enclosures) to the `ccm-evidence` family, each with floor 0.16.0. Exact source dependencies are
retained for publication closure. Neither record upgrades source assurance.

The assembly-error key `ccm-assembly-error-exact-form-v4` binds the ordered
ordinal and full-precision point value of every retained root used for enclosure.
Failed refinements contribute no row. Their positions determine the ordinals
of later points. When the primary state or second even-sector enclosure is
absent, the computation uses no root points. On reuse the reader checks the
rows against the requested inputs, including their order and values. Earlier
assembly-error keys omitted this information and are ineligible for reuse.

Reference-seeded requests whose converged points lie within the pole span
retain the report identity `ccm-reference-label-to-certified-finite-rank-v1`.
If a requested converged point exceeds the final positive pole, the report
uses `ccm-reference-label-to-complete-positive-rank-v1`. An exact Cauchy
bound covers the entire positive numerator spectrum. The certificate records
all positive movable roots before matching the requested labels. The reference
values do not enter the independent count or isolation.
Each row's `ordinal` identifies the reference used to select its point.
When the converged point lies inside a unique certified enclosure and the
assignments are in increasing order, `computed_matches_certified_ordinal`
records the independently counted positive root rank of that enclosure.
A missing assignment leaves the report partial. The embedded certificates
can be replayed against the finite secular source.

Both registries carry identical portable shape schemas. Public catalogs exclude
these two full-record kinds, and public routing, staging and reads reject them.
Under publication to both lanes they are admitted only to the private lane.
Existing source-only prefix/reduction eligibility and ordinary Tau/eigenstate/root
compatibility floors remain unchanged. Prefix analysis and corrected sector-gap
certificates require 0.15.0 readers/producers. See [capture integration](CAPTURE_LEVELS.md)
and [evaluation replay](RESEARCH_EVIDENCE.md#managed-evaluation-and-replay).

## Rollover topology invariants

A family lists every shard in consecutive sequence order, including archived
predecessors. Exactly one descriptor is writable, and it must be the final
listed shard. `active_writable_shard` selects that destination. If absent, the
family's `current_writable_shard` is used. The registry-level route must equal
the family document's legacy `current_writable_shard`; it need not equal the
active pointer when preserving access for older single-shard readers. Update
the corresponding public and private topology documents consistently.

A complete dependency closure needs every listed predecessor and rollover shard
in each dependency visibility; unresolved manifest digests remain an explicit
coverage gap even when every repository is present. The main branch does not
include unpublished local drafts. The `xcelerator-coordination` branch, present only during or after an
interrupted publication, stores publication synchronization state, not artifact manifests; it can help
investigate incomplete publication but cannot fill a dependency gap by itself
and is not an artifact shard.

## Retained state geometry

`ccm_state_geometry_analysis` uses `ccm-evidence`, with producer and reader floor
v0.15.1. Its identity binds the exact source dependency, grid and precision
policy, Fourier normalization, and parent publication eligibility.
[Geometry documentation](STATE_GEOMETRY.md) and its
[payload schema](schemas/ccm-state-geometry-analysis-v1.schema.json) define the
measurement scope. Registration is additive in both registry and shard lanes;
historical objects and indexes are not rewritten.

## Retained research records in v0.15.1

The nine kinds in the [coverage guide](RETAINED_RESEARCH.md) use producer and
reader floors of 0.15.1. Older mathematical artifacts keep their existing floors
and identities. `ccm_reference_source` belongs to `prolate`, projection to
`ccm-distance`, and the other new kinds to `ccm-evidence`. Reference sources,
projections and imported observation packets are private-only under the
existing target/import policy. Both registry lanes carry their shape schemas;
public catalogs exclude the restricted kinds. Eligible source-only children
require public parents and complete authenticated dependency closure before
public publication. Registration alone creates no payload or publication.


## Legacy quality adaptation

The compatibility `CacheQuality` enum must be tested with `satisfies`, not its
sorting rank. `Published` describes disposition and only satisfies an explicit
Published requirement; it cannot satisfy Computed/Validated, CrossChecked, or
Certified requirements. A legacy Published record cannot be promoted back to a
mathematical grade without recovering its original assurance evidence.
Quarantined and Deprecated do not satisfy validation requirements. Canonical
artifacts retain assurance and disposition separately.

Bootstrap adaptation preserves Unchecked as Staged. StructurallyValidated and
Computed map to operational Validated, whose meaning is the declared
producer/reader checks rather than numerical certification. Both ordinary and
historical exact-identity reads enforce the publication batch's Policy revocation
alongside semantic, payload, manifest, repository, and transport revocations.

A journaled discoverability replan may atomically replace its uncommitted local
index, ledger, and receipt projections after a ref conflict. Recorded plans and
immutable artifact metadata still reject conflicting staged bytes.

### Accuracy and reuse contracts

The Tau producer identity is `ccm-weil-form-source-bound-assurance-v3`. Optional higher assurance requires an independently enclosed finite-form error no larger than `max(abs(stored entries))*2^-(p-32)`. The report records the exact scale, error, allowance, and policy; zero scale requires zero error. This threshold is an acceptance policy, not a promise that ordinary quadrature achieves it. Ordinary Computed matrices still have no assembly error certificate.

Direct full-matrix and spectrum APIs use a local-only managed cache for JsonZip, recording component and quadrature dependencies. They do not acquire remote artifacts or publish. Off/JsonOnly compute without these cache reads. The old standalone files remain preserved, but their structural checks do not prove formula accuracy and public direct matrix APIs no longer admit them. Legacy scalar readers require canonical precision-specific round-trip decimals; damaged content-addressed chunks can be replaced under their writer lock.

The prime response identity `ccm-prime-power-response-exact-event-edge-v3` compares exact numeric cutoff values for event-edge flags. Historical repair replay preserves original flags and identities; it does not silently upgrade them. Sector CrossChecked means QR/Sturm agreement on the shared reduced matrix plus the separately retained source-reduction enclosure. It does not independently certify matrix assembly.

Empty explicitly admitted root windows retain run evidence with `root_count=0`, `last_root_index=first_root_index-1`, and separate requested count/shortfall fields. Wider cached windows apply convergence requirements to the requested slice after validating the complete retained source.

Typed JSON execution rejects nonfinite floating-point values before serialization
and returns the validated decoded representation on both cold and warm paths.
Encoding must remain stable across a typed round trip. This checks the declared
wire contract; it cannot prove that custom serialization preserves hidden Rust
state. It also cannot reconstruct an earlier nonfinite value already saved as
`null`. Historical nullable payloads with uncertain producer behavior require
source review or recomputation; a readable cache entry alone does not resolve
that ambiguity.

Schema-2 retained research payloads keep declared `expected_rows` as evidence
coverage, while omitting the full request and exact producer wrapper. Coverage
readers accept the explicit field and the legacy schema-1 request field. Missing
rows therefore remain visible after content/provenance separation.

### Local refresh and publication admission

Ordinary local lookups use the current hashed key directories. Quality and
producer policy rank compatible manifests first. Ties use the most recent
committed index update, including writes in the same second. A malformed
derived index can be reconstructed from individually validated manifests.
Historical exact content remains addressable in the current layout.

Automatic publication selects the artifacts observed in its session and their
exact staged dependencies. Completed claim retries authenticate their retained
inventory. A distinct primary payload under the same semantic key and producer
version requires an explicit correction. Live index updates travel with their
publication evidence in the final commit. Offline shard reads check the matching
repository batch and the snapshot's revocation partitions.

For a reproducible remote read, set XC_CACHE_READ_PINS to a JSON file mapping
each registry and shard repository URL to its full Git commit ID. The reader
uses those immutable revisions for the session and refuses an unlisted
repository. Without an explicit pin set the reader freezes each repository on
its first read. Pins describe a snapshot chosen by the operator.

### Workstation lookup and publication retry

For a managed artifact, the workstation index uses the artifact kind and the
digest of the validated semantic key. A caller can give the same inputs a
different logical label and still reuse the payload. The index retains write
order to select the newest equally qualified local result. An exact dependency
continues to request its original content digest. Untyped local records use
their supplied key.

A managed family publication serializes local preparation for each family and
destination, binds retry evidence to the request and authorized repository, and
records each committed batch and Git revision. Retry checks the current remote
index, policy and payload evidence before using previous work.

Public publication checks the field names in numerical requests, source roles,
producer annotations, and dependency-version evidence against the reviewed
producer schema. Changes that introduce a public field must update this schema
and its tests. Private target inputs and their descendants retain their
disclosure restrictions.

Managed publication checks the public drafts' manifest and encoding metadata
before starting destination writes. The bundled reference-zero table's logical
resource identifier is accepted in its typed provenance annotation when its
digest, record count and precision match the bundled table. A custom public
table can supply a plain resource identifier. Local paths are refused.

For a compact sector-gap certificate, the content digest identifies its exact
serialized producer and the proof digest identifies its replayed mathematics.
When a same-version publication encounters different certificate bytes, the
publisher authenticates both archives, checks each proof against its semantic
key and replays analytic assembly and inertia. This requires the linked
`xc-spectral/arb` verifier. Equal proofs preserve the active certificate.
Exact references in capture receipts continue to resolve to their producer.

During assembly and replay, the Toolkit hashes the row-major exact interval
records in bounded batches. It releases component matrices before the inertia
proof and transfers the completed replay workspace to the retained matrix
charge. Each batch contributes its records to the same canonical byte stream.

The ordinary conflict check applies to other numerical payloads. The historical
`ccm_secular_source` backend labels `canonical_json` and `rug_mpfr` describe
the same value only when the logical items and all other numerical envelope
fields agree.
