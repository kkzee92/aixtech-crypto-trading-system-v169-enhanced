# Security Policy

This is a research/educational paper-only system. No real funds, no live trading, no withdrawal scopes.

Report issues via GitHub issues. Secrets must never be committed. Use environment variables and vault patterns.

Zero-trust principles: least privilege, encrypt at rest/transit stubs, immutable signed audits with HMAC and Merkle, anomaly gates before signals, adaptive rate limiting, circuit breakers with half-open recovery, expanded secret redaction (keys, mnemonics, addresses, tokens, passwords, JWTs, hex private keys, AWS keys, PEM keys), input validation with OHLC checks, integrity verification.

All outputs are redacted. Audit logs are append-only, sequence-protected, and integrity-checked via HMAC + Merkle.
