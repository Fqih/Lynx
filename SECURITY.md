# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting:
<https://github.com/Fqih/Lynx/security/advisories/new>

Include the affected version or commit, reproduction steps, and the impact.
You can expect an acknowledgement within a few days.

## Supported versions

Only the latest release and `main` receive fixes.

## Operator notes

- Set `SECRET_KEY` and change all example credentials from `.env.example`.
- Run behind HTTPS with `COOKIE_SECURE=true`.
- Never expose PostgreSQL, Memgraph, or Prometheus publicly.
- The LLM pipeline sends transaction context to a third-party API (DeepSeek).
  Do not use real customer data without a data-processing agreement.
