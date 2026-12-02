# STT Wayland Daemon - Quick Usage Guide

## Setup

1. **Configure API key**:
   ```bash
   cp .env.example .env
   # Edit .env and add your GEMINI_API_KEY
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Verify installation**:
   ```bash
   uv run stt-daemon --help
   # You should see an error about GEMINI_API_KEY (expected without .env configured)
   ```

## Running the Daemon

### Start daemon (batch mode, default):
```bash
uv run stt-daemon
```

### Start daemon (live streaming mode):
```bash
uv run stt-daemon --live
# Or via environment variable:
STT_MODE=live uv run stt-daemon
```

Live mode is opt-in (default remains `STT_MODE=batch`). It streams raw 16 kHz mono 16-bit PCM directly from `pw-record`/`parecord` to the Gemini Live API (`v1beta` bidirectional WebSocket with `input_audio_transcription`) without writing a WAV file to disk, typing incremental deltas via `wtype` as you speak.

Live mode (`--live` or `STT_MODE=live`) cannot be combined with batch-only post-processing flags (`--refine`, `--format`, `--instruction-keyword`, `--ask-keyword`); doing so exits with an error.

The daemon will:
- Create PID file at `$XDG_RUNTIME_DIR/stt-wayland.pid`
- Wait for SIGUSR1 signal to toggle recording
- Log to stdout and `~/.local/share/stt-wayland/stt-daemon.log`

### Toggle recording:
```bash
# Send signal to toggle recording on/off
pkill -USR1 stt-daemon

# Or using PID file:
kill -USR1 $(cat $XDG_RUNTIME_DIR/stt-wayland.pid)
```

### Stop daemon:
```bash
# Graceful shutdown
pkill -TERM stt-daemon

# Or using PID file:
kill -TERM $(cat $XDG_RUNTIME_DIR/stt-wayland.pid)
```

## Sway Integration

Add to `~/.config/sway/config`:

```sway
# Auto-start STT daemon (batch mode)
exec uv run --directory /home/myakove/git/stt-wayland stt-daemon

# Or auto-start in live streaming mode
# exec uv run --directory /home/myakove/git/stt-wayland stt-daemon --live

# Bind Super+R to toggle recording
bindsym $mod+r exec pkill -USR1 stt-daemon
```

Reload Sway: `Super+Shift+C`

## Workflow Example

### Batch mode (default)

1. Press `Super+R` -> Recording starts (notification)
2. Speak: "Hello world, this is a test"
3. Press `Super+R` -> Recording stops, transcription begins
4. Wait ~1-2 seconds -> Text is automatically typed at cursor

### Live mode (`--live` or `STT_MODE=live`)

1. Press `Super+R` -> Streaming starts over Gemini Live API (notification)
2. Speak: "Hello world, this is a test" -> Incremental text deltas are typed at cursor as you speak
3. Press `Super+R` -> Streaming stops, remaining deltas are finalized
4. Optional: if `STT_LIVE_CLIPBOARD=true`, the full accumulated transcript is copied to the clipboard when recording stops

## Troubleshooting

### Check if daemon is running:
```bash
ps aux | grep stt-daemon
cat $XDG_RUNTIME_DIR/stt-wayland.pid
```

### View logs:
```bash
# If running in terminal, logs go to stdout
# For background daemon, redirect to file:
uv run stt-daemon > /tmp/stt-daemon.log 2>&1 &
tail -f /tmp/stt-daemon.log
```

### Test audio recording:
```bash
# Record 5 seconds with pw-record
pw-record --rate 16000 --channels 1 /tmp/test.wav &
sleep 5
pkill pw-record

# Play back
pw-play /tmp/test.wav
```

### Test wtype:
```bash
# Focus a text editor, then run:
echo "Hello from wtype" | wtype -
```

## Development

### Run linter:
```bash
uvx ruff check src/
uvx ruff format src/
```

### Type check:
```bash
uvx --with python-dotenv --with google-genai mypy src/stt_wayland
```

### Test imports:
```bash
uv run test_import.py
```

## Architecture Overview

Batch mode:

```
SIGUSR1 Signal
     ↓
State Machine: IDLE
     ↓ (toggle)
State Machine: RECORDING (pw-record writes WAV)
     ↓ (toggle)
State Machine: TRANSCRIBING (Gemini API call)
     ↓ (auto)
State Machine: TYPING (wtype output)
     ↓ (auto)
State Machine: IDLE (ready for next recording)
```

Live mode (`--live` / `STT_MODE=live`):

```
SIGUSR1 Signal
     ↓
State Machine: IDLE
     ↓ (toggle)
State Machine: RECORDING (pw-record streams raw 16 kHz PCM -> Gemini Live API -> incremental wtype output)
     ↓ (toggle)
State Machine: TRANSCRIBING (finalize remaining deltas; optional wl-copy if STT_LIVE_CLIPBOARD=true)
     ↓ (auto)
State Machine: IDLE (ready for next recording)
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GEMINI_API_KEY` | Yes | - | Google Gemini API key |
| `STT_MODE` | No | `batch` | Transcription mode: `batch` or `live` |
| `STT_MODEL` | No | `gemini-2.5-flash` | Gemini model for batch mode |
| `GEMINI_LIVE_MODEL` | No | `gemini-2.5-flash-native-audio-latest` | Gemini Live API model for live mode. Default streams word-by-word `input_transcription` deltas in real time while speaking; other Live models such as `gemini-3.5-transcribe-live` or `gemini-4-live` buffer finalized transcripts until pauses or end-of-speech. |
| `STT_LANGUAGE` | No | - | Optional BCP-47 language hint for live mode (e.g., `en-US`) |
| `STT_LIVE_CLIPBOARD` | No | `false` | Copy full accumulated live transcript to clipboard on stop (`true`/`false`) |
| `STT_MAX_RECORDING` | No | `300` | Maximum recording duration in seconds before auto-stop |
| `XDG_RUNTIME_DIR` | No | `/tmp` | Runtime directory for PID file |

## System Dependencies

### Fedora/RHEL:
```bash
sudo dnf install pipewire-utils wtype wl-clipboard
```

### Debian/Ubuntu:
```bash
sudo apt install pipewire-audio wtype wl-clipboard
```
