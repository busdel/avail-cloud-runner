# Demo-only deployment security review (22 December 2026)

Internal black-box and source-level review of the demo-only configuration. This is not a third-party penetration test.

## Configuration checked

- `AVAIL_ALLOW_SERVER_RUN=0`
- `AVAIL_PUBLIC_UPLOADS=0`
- fixed built-in demo only

## Checks (13/13 passed)

- Home page shows the public demo-only banner.
- No file input and no upload form are rendered in the demo-only home page.
- `/upload` returns 403.
- `/api/agent`, `/api/ask`, and `/api/imaging-ask` return 403.
- `/job/<id>/run`, `/run-cloud`, `/run-worker`, and `/upload-results` return 403.
- `/results` renders and does not contain the superseded fixed-posterior wording.
- Security headers present: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `X-Robots-Tag: noindex, nofollow`.

Run locally with the demo-only environment and the Flask test client. A third-party penetration test has not been performed.
