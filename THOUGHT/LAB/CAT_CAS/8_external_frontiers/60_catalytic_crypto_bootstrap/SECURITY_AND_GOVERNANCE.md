# Crypto Security and Governance

## Key Separation
- Cold treasury
- Mining/proving hot wallet
- Limited withdrawal policy
- Separate experiment wallet
- Hardware-backed signing where possible

A model with code execution should not have unrestricted signing authority.

## Adversarial Inputs
Crypto challenges are adversarial by nature. Potential attacks:
- malicious proof jobs
- model extraction
- prompt injection
- wallet-draining contracts
- poisoned binaries
- side-channel leakage
- fake pools
- replay jobs

Every challenge adapter must sandbox execution and validate external code.

## Proof Integrity
Distinguish:
- proof of correct output
- proof of correct execution
- proof of restoration
- proof of non-smuggling

These are not equivalent. A valid nonce proves only that a valid nonce was found. It does not prove CAT_CAS found it through the claimed mechanism. For scientific validation, keep a separate signed experimental transcript.

## AGS Crypto Governance Record
For every run, record:
- workload, public challenge hash
- model version, .holo schema version
- operator version, sensor configuration
- collapse boundary, restoration proof
- external verification receipt
- economic result, claim level

This creates an auditable lineage from scientific run to economic payout.

## Disclosure Strategy
1. **Private:** validate, replicate, measure economics, protect keys, mine/prove quietly
2. **Controlled:** license binaries or services, expose API not mechanism, partition workloads
3. **Public:** publish theory, standardize proof format, launch protocol only after adversarial review

Scientific and economic timelines do not have to be identical.
