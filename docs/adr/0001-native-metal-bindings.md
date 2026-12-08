# 0001: Narrow Metal API bindings

Status: Accepted

## Context

The general `metal` 0.29 binding unconditionally depends on `block`
0.1.6 for Objective-C callbacks. The synchronous renderer does not use
callbacks. The legacy block crate declares an uninhabited static that
Rust warns will become a hard compilation error. Metal 0.32 has the same
block dependency.

## Decision

Use a private Rust binding to the installed macOS Metal and Foundation
frameworks, retaining the existing `objc` runtime crate. Implement only
the device, shared buffers, library compilation, compute pipelines,
command queue/buffer, encoder and diagnostics needed by this renderer.
Use SDK signatures and ownership rules: own +1 results, retain +0
results, release on drop; keep per-command and mutable option objects
non-Sync. Preserve the synchronous, retained-reference command model,
shader sources and dispatch order. Handle nil allocations and Metal
errors rather than dereferencing null results.

## Alternatives and consequences

Updating `metal` alone does not remove `block`. A patched dependency
would retain unnecessary code and maintenance; suppressing the warning
would leave the future compiler incompatibility. A general replacement
binding or graphics framework is unnecessary for the current API set.
The narrow binding removes nine Cargo packages without adding any, but
we now own the correctness of its Objective-C ABI and reference counts.
Tests cover actual GPU dispatch, reference lifetimes, compiler errors
and missing functions. New API use must be checked against SDK headers.
Full-generation and performance qualification remain separate from
this dependency change.
