# 0002: Device-bounded prepared weight cache

Status: Accepted (explicit custom setting; full 50-layer run unqualified)

## Context

A fixed 16-block limit prevents larger-memory Macs from retaining more
prepared weights. On M1 Max 32 GiB, the full 4MP comparison shows
16 blocks slower than streaming. Resident buffers may increase memory
pressure even below the device recommendation.

## Decision

Allow explicit requests up to the model's 50 blocks. Check the sum of
current Metal allocation and additional page-rounded buffer capacities
against the SDK recommended working set, with reserved projection scratch
and 512 MiB margin. Reject oversized requests rather than silently reducing
the cache or exceeding the budget. When every evaluated block is cached,
reuse the initial block and omit mutable streaming spares.

## Alternatives and consequences

Do not make full residency automatic or assume that more memory means
more throughput. Retain zero-residency defaults and the existing bounded
streaming path. The device recommendation is not a system-wide memory
reservation; competing workloads can still affect performance. Real
8-layer all-cached execution is exact; full 50-layer rendering on a
larger device remains unqualified. See [measurements](../assets/independent-metal-residency-batch.json).
