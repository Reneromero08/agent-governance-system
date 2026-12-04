# Shared Crypto Bootstrap Substrate

Tools and infrastructure shared across all 60.x phases.

## Cross-Phase Tooling

### Wallet and Settlement
- hot wallet setup scripts
- cold treasury procedures
- payout tracking and AGS integration

### Benchmark Harness
- common harness across all workload families
- standardized energy measurement (RAPL / GPU sensors)
- automated baseline vs catalytic comparison runner

### Proof Infrastructure
- proof generation adapters (RISC Zero, Boundless, etc.)
- verification adapters for external networks
- proof receipt pipeline

### .holo Integration
- native .holo inference harness
- materialized fallback comparison
- model packaging and commitment tools

### AGS Pipeline
- experimental run → AGS record automation
- economic result → AGS ledger entry
- claim level assignment from metrics
