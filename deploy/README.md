# Running the booth unattended

Three systemd **user** units keep the booth running and restart whatever fails:

| Unit | Runs | Restarts when |
|------|------|---------------|
| `snapgo-backend.service` | camera backend (uvicorn, port 8000) | it exits, or stops pinging the watchdog (event loop or camera read hung for 30 s) |
| `snapgo-frontend.service` | `booth-app/build` on port 3000 | it exits |
| `snapgo-kiosk.service` | full-screen Chrome (`npm run kiosk`) | the browser exits or crashes |

The units assume the projects live in `~/Projects/Booth` and the Python environment is `~/.pyenv/versions/Booth`;
edit the paths in the unit files if not.

## Install

```sh
# Static server for the app build, and the build itself. The build reads REACT_APP_* settings from
# booth-app/.env.production (or .env.production.local): copy the backend URLs over from .env.development
# first, e.g. REACT_APP_API_BASE_URL and REACT_APP_CAMERA_WEBSOCKET_URL, or the app can't reach the camera.
npm install -g serve@14
(cd ~/Projects/Booth/booth-app && npm run build)

# Camera, printer and udev access for the booth user (log out and back in afterwards)
sudo usermod -aG video,plugdev,lpadmin "$USER"

mkdir -p ~/.config/systemd/user
cp ~/Projects/Booth/camera-controller/deploy/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now snapgo-backend snapgo-frontend snapgo-kiosk

# Keep the user units running without an open login session (the kiosk still needs the desktop session)
sudo loginctl enable-linger "$USER"
```

`lpadmin` lets the backend re-enable a printer queue that CUPS stopped after an error (paper out, jam).

## Stable camera device paths

Device numbers (`/dev/video0`, `/dev/video2`) can change when a device is replugged or the order of USB
enumeration changes. Point `WEBCAM_DEVICE` / `LIVE_VIEW_USB_DEVICE_ID` in `.env` at the stable path instead:

```sh
ls -l /dev/v4l/by-id/
# e.g. WEBCAM_DEVICE=/dev/v4l/by-id/usb-EMEET_SmartCam_C960-video-index0
```

## Checking on it

```sh
systemctl --user status snapgo-backend
journalctl --user -u snapgo-backend -f
curl -s localhost:8000/api/health
```

`/api/health` reports the camera, live view, printer and free disk space; `status` is `degraded` when any of
them needs attention. The booth's Settings screen shows the same.

## Settings related to availability (`.env`)

| Variable | Default | |
|----------|---------|---|
| `MIN_FREE_DISK_MB` | `2048` | Below this, health reports the disk as low |
| `RETENTION_DAYS`, `ARCHIVE_DIR` | off | Move photos and prints older than this many days into `ARCHIVE_DIR` (e.g. a USB drive). Nothing is ever deleted |
| `CAPTURE_FALLBACK_TO_STREAM` | `false` | If the DSLR fails twice, save the live view frame instead (lower resolution than the DSLR) rather than failing the shot |
| `RENDER_ENGINE` | `composite` | `cairo` switches prints back to the original renderer |
