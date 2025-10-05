# CardVision — Color & Motion Detection

CardVision is a modern, real-time computer vision application designed to detect colored objects (including white) and track their motion using a webcam. Built with **Python**, **OpenCV**, and **Flet**, this application provides a futuristic, interactive interface for live monitoring of colored objects.

---

## Features

- **Real-time Color Detection**: Detects red, green, blue, yellow, and white objects.
- **Motion Tracking**: Monitors motion per color and shows status as **Moving** or **Still**.
- **RGB Analysis**: Displays the RGB values of detected objects.
- **FPS Display**: Shows real-time frames per second for performance monitoring.
- **Camera Selection**: Easily switch between multiple connected cameras.
- **Modern UI**: Futuristic and clean dark-themed interface built with Flet.
- **Thread-safe**: Optimized for smooth performance using multithreading.

---

## Requirements

- Python 3.10+
- OpenCV
- NumPy
- Flet

Install dependencies:

```bash
pip install opencv-python-headless numpy flet
