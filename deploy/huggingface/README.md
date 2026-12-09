---
title: FilingLens
emoji: 📑
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
---

# Free public demo on Hugging Face Spaces

Hugging Face Spaces runs Docker images on a free CPU tier (no card needed), which is enough for
FilingLens with the default extractive generator.

1. Create a new Space, SDK **Docker**, hardware **CPU basic (free)**.
2. In the Space repo, add one file named `Dockerfile` with:

   ```dockerfile
   FROM ghcr.io/<your-github-user>/filinglens:latest
   ENV PORT=8000 FILINGLENS_RATE_LIMIT_PER_MINUTE=10 FILINGLENS_RATE_LIMIT_BURST=5
   ```

   and copy this file's front matter into the Space's `README.md`.
3. Push. The Space pulls the image published by `.github/workflows/publish.yml` and serves the UI.

Leave `FILINGLENS_LLM_PROVIDER` unset (extractive) so the public demo can never spend money. If you
want LLM answers there, use a free-tier OpenAI-compatible endpoint via `FILINGLENS_LLM_PROVIDER=openai_compat`
and Space secrets; the extractive generator remains the fallback if that endpoint fails or rate-limits.
