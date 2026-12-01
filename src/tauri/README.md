# VoiceRT — Tauri GUI

Fresh rewrite with Tailwind CSS, from the floating-cards-over-wallpaper template:
black icon rail left,chat transcript + composer center, Get Started / model /
Copy&Run cards right.

Desktop release builds spawn the bundled backend (`backend-dist`) and stop it
on exit. Development builds skip the spawn and expect `src.server` on `:8004`.

```bash
# 1) backend (development, one GPU process at a time)
PYTHONPATH=. .venv/bin/python -m src.server  # :8004

# 2) UI
cd src/tauri && npm install && npm run dev
# optional: VITE_VOICE_BRIDGE=http://127.0.0.1:8004 npm run dev

# 3) desktop shell (needs Rust + WebKitGTK)
cd src/tauri && npm run tauri:dev

# 4) release installer with the bundled backend
python packaging/build_backend.py --target linux
cd src/tauri && npm run tauri:build
```

Checks: `npm run typecheck`, `npm run build`.
