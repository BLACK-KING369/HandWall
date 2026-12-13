# HandWall

Write in the air with your finger and see it glow like neon, erase with an open palm,
and explore 3D models with hand gestures. You can even type the name of any object and
an AI builds a 3D model of it that you can rotate, zoom into and look inside.

Built with Python, OpenCV and MediaPipe.

## Features

- **Neon air writing**: write with your index finger, 6 neon colors, adjustable thickness
- **Eraser**: hold an open palm for 1 second to erase everything, or use the finger eraser
- **Dwell menu**: hold your finger on a button for 3 seconds to select it
- **3D viewer**: pinch to rotate, two hands to zoom, zoom far enough to look inside
- **AI model generator**: type "bicycle" and an AI (Gemini, Mistral, OpenRouter or OpenAI) builds it from simple shapes

## Setup

Requires Python 3.9 to 3.12 and a webcam.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

## AI model generator (optional)

Create a `.env` file next to `main.py`:

```
AI_MODE=single
AI_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-flash-latest
```

Other supported keys: `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`.
Set `AI_MODE=team` to let several models build in parallel and review each other.
Never commit your `.env` file.

Check that your key works:

```
python test_ai.py bicycle
```

## Run

```
python main.py
```

## Controls

| Gesture / key | Action |
|---|---|
| Index finger only | Write |
| Index + middle finger | Move without writing |
| Open palm for 1 s | Erase everything |
| Finger on a button for 3 s | Select it |
| Pinch or fist, move hand | Rotate the 3D model |
| Pinch or fist with both hands | Zoom the 3D model |
| `m` | Switch between write and 3D mode |
| `t` | Type an AI model name (3D mode), `Enter` to build |
| `f` / `Esc` | Full screen on / off |
| `q` | Quit |

## Project structure

```
main.py            app and command handling
config.py          all settings
core/              camera, hand tracking, gestures
modules/           air writing and 3D viewer
ai/                AI model generator
ui/                menu, overlay, text box, theme
```

## License

MIT
