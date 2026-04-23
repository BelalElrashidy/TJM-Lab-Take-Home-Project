# Vision-Based Desktop Automation with Dynamic Icon Grounding

> **Note:** This project was developed as a recruitment task for **TJM Lab**.

This project automates Notepad on Windows by grounding the desktop icon from screenshots, extracting data via API, and writing the first 10 posts from JSONPlaceholder directly into Notepad.

## What it implements

- **Intelligent Icon Detection**: Uses multiple strategies (Standard Template Matching and Masked Template Matching) to accurately identify icons against wildly varying backgrounds without hardcoding absolute coordinates.
- **Multiple Icon Resolution (Bonus Feature)**: Cross-references visual template candidates with underlying Windows OS-level Desktop ListView coordinates. This guarantees the automation clicks the real Notepad shortcut even if multiple Notepad icons or images are present on the screen.
- **Dynamic Icon Sizing (Bonus Feature)**: Automatically iterates through a wide array of image scales (50% to 200%) to gracefully handle different Windows Desktop Icon sizes (Small, Medium, Large) without requiring manual template adjustments.
- **Network Resilience**: Seamlessly handles corporate network TLS fingerprinting/SSL blocking by routing through plain HTTP. It also features a complete fallback to local offline data if the JSONPlaceholder API is unreachable.
- **Coordinate Output**: Resolves the exact icon center point for clicking.
- **Retry Logic**: Includes configurable retry logic (3 attempts, 1s delay by default) for robust execution.
- **Notepad Verification**: Uses window-title polling to verify Notepad launch.
- **Safe Handling**: Employs conflict-safe filename suffixes to avoid overwriting existing documents.
- **Local GUI**: A fully-featured UI mode containing a template picker, output path selection, visual diagnostic testing buttons, live logging, and run controls.

## Requirements

- Windows 10/11
- Desktop resolution target: 1920x1080
- A Notepad shortcut icon present on the desktop before running
- Python 3.11+

## Setup

```powershell
uv sync
```

If `uv` is unavailable, a local virtual environment also works:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
```

## Running the Application

To run the application with the full Graphical User Interface (GUI):

```powershell
uv run tjm-vision --ui
```

### Local UI Controls

The UI allows you to test the vision algorithms completely safely without triggering any mouse or keyboard inputs. 
- **Test Basic**: Uses standard image template matching to find the icon.
- **Test Mask**: Uses an alpha-channel mask to isolate the icon shape, ignoring the desktop background color.
- **Test API**: Tests the connection to JSONPlaceholder to ensure your network is allowing traffic.
- **Start Full Automation**: Initiates the full mouse/keyboard automation flow.

### Command Line Interface

If you prefer to run the automation headless via the CLI:

```powershell
uv run tjm-vision
```

Safe detection-only test (no mouse/keyboard automation):

```powershell
uv run tjm-vision --detect-only
```

Useful CLI flags:

```powershell
uv run tjm-vision --post-limit 10 --retries 3 --retry-delay 1.0
uv run tjm-vision --confidence-threshold 0.25
uv run tjm-vision --template-threshold 0.72 --grid-size 100
uv run tjm-vision --template-path assets/templates/notepad_icon.png
uv run tjm-vision --output-dir "$HOME/Desktop/tjm-project"
```

## Output Locations

- **Saved posts**: `Desktop/tjm-project/`

## Grounding Strategy Details

### Visual Grounding (Primary)
The application captures a full desktop screenshot, splits it into square regions, and performs template matching in each square using multi-scale template variants.

### Name-Based Cross-Referencing (Secondary)
To ensure absolute precision, visual candidates are spatially verified against the OS's internal Desktop ListView elements to ensure that the vision model isn't being tricked by a background image. If visual grounding fails entirely, it can fall back purely to these semantic OS coordinates.

## Known Limitations

- Desktop ListView fallback depends on accessibility APIs being available.
- Heavy occlusion can still fail if the icon is fully hidden under a window.
- Save dialog keyboard behavior can vary by OS language/settings.

## Interview Discussion Prep

- **Why this method**: It provides highly deterministic local behavior without the overhead of massive neural network/VLM downloads, keeping performance snappy and predictable.
- **Failure cases**: Full icon occlusion, multiple identical shortcuts with the exact same name, or an inaccessible Desktop ListView.
- **Performance**: Grid scan cost scales linearly based on resolution, scale count, and grid size.
