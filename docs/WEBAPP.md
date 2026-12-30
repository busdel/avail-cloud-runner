# Web application overview

## Access
- Public landing: `https://busdel.github.io/avail-cloud-runner/`
- Username: `avail`; password is provided in the cover letter.
- The public landing has no upload and no compute. The workspace is a static,
  password-protected showcase.
- `/demo` is intentionally not available (HTTP 404).

## What the workspace contains
- **Analyze**: fixed reference run, four-cohort fusion benchmark, example report, and
  explanation of what the full pipeline returns.
- **Public demo**: fixed reference results and illustrative screenshots.
- **Documentation / Tutorial**: generic AVAIL layout, run-it-yourself path,
  Docker, and Colab instructions.
- **Dr. AVAIL / Imageomics**: research-only assistant and imaging context.
- **Fusion advisor**: deterministic `fusion-advise` / `fusion-run` commands; `fusion-run --inner-cv` tunes beta and epsilon by inner 5-fold CV on the supplied labeled table; `fusion-run --fold-internal` computes reliability and rule selection inside each outer training fold
  for choosing between equal-weight SimpleMean and reliability-weighted
  availability fusion. The advisor is the central object; RWAF is a shrinkage
  family, not a universal winner. The public demo does not execute them.
- **Local Gemma explanation**: optional `AVAIL_LLM_PROVIDER=gemma` path through
  Ollama, with no API key and no data leaving the machine.
- **Clinical-advice guardrail**: present in the package-level chat agent. The
  hosted web deployment did not include this guardrail at the time of the
  2026-12 audit; do not describe the web chat as clinically guarded.

If the workspace shows `AI unavailable: No LLM API key found`, only the
optional AI layer is disabled. Set `AVAIL_LLM_API_KEY` in the deployment, or
run the app on the same host as Ollama with `AVAIL_LLM_PROVIDER=gemma`. A
cloud deployment cannot reach a laptop's `127.0.0.1:11434`.
- **Download / About / References**: package, data-protection statement, and
  citations.

## Privacy model
- Public uploads are disabled (`AVAIL_ALLOW_SERVER_RUN=0` in the public
  deployment profile).
- The public demo is synthetic/de-identified and fixed.
- Real analysis runs in the package, local Docker/Colab, or a bring-your-own
  compute worker.
- No account is created by the public landing; no user data is used for model
  training. Research use only; not a medical device.

## Screenshots
![Public landing](assets/webapp/01_public_landing.png)
![Protected Analyze tab](assets/webapp/02_platform_analyze.png)
![Tutorial tab](assets/webapp/04_platform_tutorial.png)

## Demo notes
- The Figures tab shows the same reference figures as the research
  package; it does not generate figures from visitor data.
- The Analyze tab is a fixed illustrative reference run, not a live result for
  any visitor.
- The platform is a communication/demo layer; the reproducible computation is
  the Python package and its command line.
