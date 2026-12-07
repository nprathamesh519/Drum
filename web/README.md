# GestureDrum Vision — Browser Edition

Static HTML/CSS/JS version of GestureDrum Vision using MediaPipe Tasks Vision (`@mediapipe/tasks-vision`), HTML5 `<canvas>`, and Web Audio API with the project's WAV drum kit samples.

## Run Locally

Webcam and ES modules require `http://localhost` (not `file://`). From the project root:

```powershell
.\venv\Scripts\python.exe -m http.server 8080 --directory web
```

Then open `http://localhost:8080` in Chrome or Edge.

## Deploy as a Live Website

This `web/` folder is a pure static site (no server required). Note that browsers require HTTPS for webcam (`getUserMedia`) access — all four platforms below provide HTTPS automatically:

1. **Vercel** (uses root `vercel.json`)
   - Push to GitHub and import the repo on vercel.com, or run `npx vercel --prod` from the project root.
2. **Netlify** (uses root `netlify.toml`)
   - Drag and drop the `web/` folder at app.netlify.com/drop, or connect your GitHub repo.
3. **Cloudflare Pages**
   - Connect your GitHub repo and set **Build output directory** to `web` (leave build command blank).
4. **GitHub Pages**
   - Publish the contents of `web/` via GitHub Actions or a `gh-pages` branch.
