# Felix — Agent Instructions

Felix (`felix-dic`) is an experimental native Zig digital image correlation (DIC) engine, developed in a private repository as a translation and greenfield performance optimisation of the existing pyvale DIC engine. The long-term objective is complete feature parity with pyvale DIC, not an approved replacement of the existing engine. Prioritise **numerical correctness, performance, explicit memory semantics and simplicity for users** together.

## 1. Development workflow — mandatory stage gates

**Default to Stage 1. Never advance stages without explicit user direction.**

### Stage 1 — Zig translation and optimisation (default)

- Inspect the relevant pyvale DIC implementation and establish intended behaviour before translating a subsystem. Record the reference revision.
- Translate behaviour, not architecture. Develop native Zig types, algorithms, interfaces, tests and demos freely; do not reproduce foreign-language implementation details without a concrete reason.
- Work incrementally by subsystem. Establish a verified baseline before optimising a kernel.
- Default to Debug, f64 and SIMD enabled where supported for focused tests. Benchmark performance changes in an appropriate optimised build.
- Keep implementation changes within Felix. Do not modify pyvale, add bindings or publish the private repository.

### Stage 2 — Zig consolidation and full verification

- Enter only when the user requests consolidation, comprehensive verification or release-readiness assessment.
- Verify supported behaviour against the pinned pyvale DIC reference and independent analytical or manufactured cases where practical.
- Run the full relevant suite in ReleaseSafe, f64, with SIMD on and off where supported. Check representative optimised benchmarks and package-boundary consumption.
- Review the feature-parity inventory, record remaining gaps and deliberate deviations, and investigate numerical discrepancies without silently changing references.
- Remain within Zig; passing tests does not authorise integration or publication.

### Stage 3 — Language bindings and integration

- Enter only after explicit user approval of the Zig implementation and an instruction to integrate it.
- Agree integration scope, public interfaces and compatibility requirements before implementing bindings or modifying pyvale.
- Keep C ABI and Python interfaces minimal; add focused integration tests against the built library and exercise error paths and ownership.
- Do not remove, replace or deprecate the existing pyvale DIC engine, or publish Felix, without separate explicit approval.

**Passing tests, completing a feature or finishing a plan does not authorise advancing stages.**

Use actual Felix build targets and options. Do not assume Riley, Feebee or Lagomath commands exist in Felix.

## 2. Documentation and codebase exploration

- **Project documentation:** `dev/README.md` and relevant documents in `dev/`, where present, define Felix's architecture, assumptions and verification procedures.
- **Organisation standards:** Follow the [CAVL Performance Oriented Software Guide](https://github.com/Computer-Aided-Validation-Laboratory/styleguides/blob/main/guides/performance_oriented_software_guide.md) and [CAVL Zig Style Guide](https://github.com/Computer-Aided-Validation-Laboratory/styleguides/blob/main/guides/zig_style_guide.md).
- **Read selectively:** For routine work, use these instructions and consult relevant documentation sections only. For substantial feature design or subsystem architecture changes, review the applicable project documents and both style guides in detail, reading the Performance Guide first.
- **Focused exploration:** Inspect user-specified reference modules or demos first. Otherwise inspect a narrowly scoped related implementation. Expand only when a concrete dependency or problem requires it.
- **Minimise context:** Use targeted searches, avoid unnecessary file reads and do not repeatedly read unchanged code or documentation already available in context.

## 3. Felix-specific engineering rules

1. **Engineering, not formal proof.** Work within documented DIC input and numerical assumptions. Do not add complexity for arbitrary pathologies outside the supported contract.
2. **Validate once, upstream.** Check image dimensions, subset definitions, configuration and external buffers at preparation boundaries. Use established invariants or assertions inside hot kernels; avoid repeated per-sample validation.
3. **Performance is a design requirement.** Consider data layout, cache traffic, branches, SIMD, threading and allocations from the start. Measure representative workloads.
4. **Keep hot paths lean.** Avoid allocation, I/O, logging, unnecessary indirection and repeated work inside subset, pixel and iterative solver loops. Allocate reusable worker scratch storage during preparation.
5. **Respect numerical conventions.** Preserve image coordinates, pixel centres, displacement signs, shape-function parameter ordering, interpolation, objective normalisation, convergence criteria and output semantics as established by the reference.
6. **Prefer simple, cohesive code.** Avoid speculative generality, gratuitous single-use helpers and elaborate fallback machinery. Keep readable control flow together.
7. **Preserve subsystem boundaries.** Separate image preparation, interpolation, subset sampling, correlation objectives, deformation models, optimisation, initialisation, scheduling and result assembly where supported by the actual engine. Do not impose a speculative architecture.
8. **Allow API evolution.** Prefer clean native Zig APIs over compatibility shims and legacy paths. Preserve reference behaviour, not internal API structure; public Python compatibility is a Stage 3 concern.
9. **Verify numerical changes.** Add deterministic tests and independent references where possible. Exercise supported configurations and failure cases. Do not blindly regenerate gold outputs.
10. **Report evidence.** Distinguish measured results from hypotheses and state what was not tested.

## 4. Reference implementation and feature parity

- Treat pyvale DIC as a read-only behavioural reference. Locate the actual source revision, tests, examples and configuration definitions; do not invent paths or assume undocumented behaviour.
- Establish an inventory of supported features from the reference, including input preparation, interpolation, correlation criteria, deformation/shape functions, optimisation and initialisation strategies, masks, boundary handling, convergence/failure reporting, output fields and supported workflows, where present. These are inspection categories, not assertions about existing capabilities.
- Track each feature as unimplemented, implemented, verified or deliberately divergent. Record reference locations, relevant tests and known limitations. Do not claim complete parity until the inventory is verified.
- Preserve supported defaults, parameter semantics, coordinate conventions and failure behaviour. Compare numerical outputs using justified tolerances rather than assuming bitwise equality is always necessary.
- Default to f64. Do not silently reduce precision, enable relaxed floating-point semantics, change stopping criteria or loosen tolerances to improve performance.
- Where the reference appears incorrect, document the discrepancy and seek approval before deliberately changing agreed behaviour. Use independent analytical or manufactured tests to distinguish reference defects from translation defects.
- Track provenance, attribution and applicable licensing obligations. Do not imply that Felix supersedes the original maintainers' work.
- Reuse Lagomath for general mathematical primitives where suitable. Respect its value/view ownership and layout contracts. Reuse Luca only for genuinely shared image or rendering primitives with matching numerical semantics; do not make Felix depend on Riley or Feebee or introduce rendering dependencies without a concrete need.
- Do not modify upstream dependencies or downstream consumers without explicit scope approval. Report missing shared functionality rather than silently duplicating it or expanding another repository.

## 5. DIC verification and performance

- Verify interpolation and gradients, deformation mapping, objective evaluation, derivatives and solver updates independently where applicable. Use finite-difference derivative checks with justified step sizes where appropriate.
- Use manufactured image pairs with known displacements and deformation fields, including subpixel translations, representative deformation modes, image boundaries and supported intensity changes. Avoid relying exclusively on the same interpolation implementation to generate and recover reference displacements.
- Exercise supported subset sizes, image sizes, texture conditions, initial guesses, convergence and non-convergence, masks and invalid inputs. Test supported configurations against pyvale DIC using equivalent inputs and settings.
- Compare displacement and other supported output errors, validity/status fields, convergence behaviour and iteration counts where meaningful. Do not conceal failed subsets by excluding them silently from aggregate metrics.
- Separate image preparation and reusable precomputation from correlation. Allocate reusable buffers and per-worker scratch storage outside iterative hot loops. Respect ownership, aliasing and thread safety.
- Evaluate cache locality, contiguous access, AoS/SoA/AoSoA, SIMD across samples or subsets, and chunk scheduling using representative workloads. Do not assume an optimisation helps merely because it reduces arithmetic.
- Profile before major optimisation. Record baseline and modified results under equivalent settings and verify correctness after changes. Preserve scalar paths where supported; do not inherit Lagomath's separate SIMD approval gate for Felix's rendering-independent DIC kernels.
- Compare against pyvale DIC using equivalent image pairs, subset definitions, interpolation, objectives, deformation models, initialisation, tolerances, precision and thread counts. Explicitly report unavoidable differences.
- Report preparation, correlation-only and end-to-end timings separately where measurable. Include throughput, thread scaling and numerical accuracy; use repeated runs and report a representative statistic and variability.
- Record hardware, compiler/build configuration, reference revisions, precision, SIMD settings and workload. Do not claim speedups from reduced convergence requirements, omitted work or incomparable timings.
- Keep performance targets as experimental objectives, not permission to compromise the numerical contract.

## 6. Agent execution efficiency

- Follow the task specification and implementation plan; revisit agreed architectural decisions only for concrete reasons.
- Prefer coherent implementation and refactoring batches over repeated small edits and checks.
- Use deterministic scripts for large mechanical transformations where practical.
- Capture verbose compiler, test and benchmark output in local logs. Report concise results and relevant failure details.
- Avoid unnecessary repeated checks, broad repository searches and unsolicited polishing.
- Never regenerate existing gold references without explicit approval. Follow `dev/TESTING.md` where present for reference generation and review.
- **Do not update documentation, unrelated demos or docstrings unless explicitly requested.** Documentation consolidation is a separate development activity.
- Keep communication concise. Summarise changes, verification and outstanding issues without narrating routine operations.
- Stop when the requested work is complete.

## 7. Zig Style Guide Summary

These rules summarise the [CAVL Zig Style Guide](https://github.com/Computer-Aided-Validation-Laboratory/styleguides/blob/main/guides/zig_style_guide.md). Apply them to all Zig code.

### Types and architecture

1. **Use meaningful types.** Prefer enums, optionals and tagged unions over strings, manual tags, loosely coupled flags and redundant booleans.
2. **Model variants explicitly.** Use `union(enum)` for closed runtime variants with different data representations; enums for named states and `?T` for optional values.
3. **Express ownership and mutability.** Prefer `[]const T` and `[]T` for borrowed arrays; `*const T` and `*T` for objects. Use const inputs wherever possible.
4. **Choose dispatch deliberately.** Prefer compile-time dispatch for compile-time-known implementations, tagged unions or enums for closed runtime variants, and function pointers only for genuinely dynamic implementations.
5. **Avoid unnecessary abstraction.** Do not introduce runtime interfaces, indirection or generic machinery without a concrete need. Prefer direct, explicit implementations.

### Memory and resource management

6. **Allocation must be explicit.** Pass allocators to operations that allocate, resize or free. Do not store allocators in application types or hide allocation.
7. **Respect allocator lifetimes.** Use `outer_alloc` for returned memory and `local_alloc` for scratch memory. Never return memory backed by a local allocator.
8. **Keep cleanup local.** Use `defer` and `errdefer` around resource acquisition. Make ownership transfers and cleanup responsibilities obvious.
9. **Keep hot paths allocation-free.** Avoid unnecessary copies, temporary buffers, indirect calls and unpredictable memory access in performance-critical kernels.

### Errors and correctness

10. **Distinguish failures from programming errors.** Use Zig errors for legitimate runtime failures, `std.debug.assert` for internal invariants, and `unreachable` only for impossible states.
11. **Fail explicitly.** Do not use `catch unreachable`, silent fallbacks or fabricated defaults to conceal legitimate runtime failures.
12. **Validate before expensive work.** Check cheap preconditions before allocation or computation; rely on established invariants within validated kernels.

### Performance and specialisation

13. **Use `comptime` deliberately.** Specialise types, dimensions, policies and kernels when compile-time knowledge improves generated code. Avoid excessive specialisation.
14. **Use SIMD deliberately.** Prefer `@Vector` when the data layout and algorithm suit vectorisation. Consider memory access, alignment, vector width and generated code.
15. **Restrict `inline`.** Use `inline` and `inline for` only when compile-time semantics or demonstrated performance justify expansion.
16. **Measure performance.** Do not assume an optimisation helps. Benchmark representative workloads when evaluating performance changes.

### Modules and interfaces

17. **Keep imports direct.** Follow `dev/FILESTRUCTURE.md` where present for declaration ownership, module naming, imports and public reexports. Avoid accidental reexport chains.
18. **Keep C ABI boundaries explicit.** When Stage 3 is authorised, export only C-compatible representations. Keep native Zig internals behind the boundary.
19. **Use explicit I/O and concurrency.** Pass `std.Io` to I/O operations and prefer its concurrency facilities unless direct `std.Thread` control is justified.

### Naming, structure and testing

20. **Use descriptive names and simple expressions.** Functions are verbs; types are nouns. Follow `dev/ABBREVIATIONS.md` where present. Avoid ambiguous names, unnecessary casts and deeply nested expressions.
21. **Organise files consistently.** Follow `dev/FILESTRUCTURE.md` where present for file and declaration ordering. Run `zig fmt` on modified files.
22. **Test meaningful behaviour.** Use local deterministic tests, `std.testing.allocator`, `std.testing.io` when required, and tests for deliberately returned errors. Add regression tests for reproducible bugs.
