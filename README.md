# frontier-55-runs

**The GitHub home of the SZL Holdings flagship-55 frontier run evidence.**

Owner directive, 17 Nov 2026: the frontier evidence goes in GitHub, fully Python, public. The Hugging Face dataset [SZLHOLDINGS/frontier-55-runs](https://huggingface.co/datasets/SZLHOLDINGS/frontier-55-runs) is the write-locked system of record for run data; this repo is the protocol-facing public push of everything the collaboration needs.

## Scope and data boundary

The repository is the protocol-facing public push of frontier run evidence and publishes public evidence only. The Hugging Face dataset SZLHOLDINGS/frontier-55-runs is the write-locked system of record for run data. Private artifacts and evaluation decisions remain in the system of record. Clinical scope is UNKNOWN: the excerpt does not establish that the repository is non-clinical or state a patient-data, PHI, or synthetic-only policy.

## Status (measured 2026-11-17T19:28Z)

- Training lane szl-train-flagship55-v1 observed booting (Salad census).
- Companion dataset [SZLHOLDINGS/flagship55-sft-v1](https://huggingface.co/datasets/SZLHOLDINGS/flagship55-sft-v1) created 2026-11-17T19:02Z.
- No run evidence has landed yet; this repo will mirror the public HF evidence byte-exactly (anonymous fetch, sizes verified against the HF tree API) as it arrives.

## Honesty notes

- Nothing in this repo claims a metric not present in the receipts.
- Private artifacts and evaluation decisions stay in the system of record; this repo publishes public evidence only.
- Companion kit: [vgl-cold-replay](https://github.com/szl-holdings/vgl-cold-replay) (fully Python, stdlib-only, anonymous-only).

## Governance

- Receipts are hash-chained, MEASURED-energy, fail-closed. See [governed-receipt-spec](https://github.com/szl-holdings/governed-receipt-spec).
- Monetization lane: governed inference + x402 payment gating on Cloudflare (inference.a-11-oy.com).



## What this is NOT

- It is not the system of record for run data; that role belongs to the write-locked Hugging Face dataset.
- It did not contain landed run evidence as of 2026-11-17T19:28Z.
- It is not a publisher of private artifacts or evaluation decisions; it publishes public evidence only.
- It does not claim metrics absent from the receipts.
- It does not establish training completion; the training lane was observed booting at the status measurement.
