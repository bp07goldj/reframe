#!/usr/bin/env python3

import os
import sys
import json
import subprocess
import logging
import socket
from logging.handlers import RotatingFileHandler
from time import sleep

# Lazy-loaded by _lazy_import_pil() on first use
Image = None
ImageEnhance = None

def _lazy_import_pil():
    """Import PIL only when needed for image processing."""
    global Image, ImageEnhance
    if Image is None:
        from PIL import Image, ImageEnhance
    return Image, ImageEnhance

from picamera2 import Picamera2

from typing import Optional, Dict, Any

np = None

def _lazy_import_numpy():
    """Import NumPy only when image processing/display conversion needs it."""
    global np
    if np is None:
        import numpy as _np
        np = _np
    return np

# Lazy-loaded by _lazy_import_fastapi() on first use
_API_AVAILABLE = None
FastAPI = None
HTTPException = None
Request = None
uvicorn = None

def _lazy_import_fastapi():
    """Import FastAPI/uvicorn only when needed."""
    global _API_AVAILABLE, FastAPI, HTTPException, Request, uvicorn
    if _API_AVAILABLE is None:
        try:
            from fastapi import FastAPI, HTTPException, Request
            import uvicorn
            _API_AVAILABLE = True
        except Exception:
            _API_AVAILABLE = False
            FastAPI = None
            HTTPException = None
            Request = None
            uvicorn = None
    return _API_AVAILABLE

import queue
import threading
import time
import struct
from datetime import datetime, timedelta, timezone

# ═══════════════════════════════════════════════════════════════════
# HARDWARE: Display — defaults to Waveshare 4" ePaper Spectra 6
# The driver lives in waveshare_epd/. To use a different e-ink display,
# update the DISPLAY_* constants, ImageProcessor palette/buffer mapping, and
# the EInkDisplay adapter class below.
# ═══════════════════════════════════════════════════════════════════
libdir = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), 'lib')
if os.path.exists(libdir):
    sys.path.append(libdir)

# Constants for file paths
BASE_PATH = os.path.dirname(os.path.realpath(__file__))
SAVE_PATH = os.path.join(BASE_PATH, "photos")
PROCESSED_PATH = os.path.join(BASE_PATH, "dithered_photos")
# Atkinson, Stucki and effect versions of each new photo (camera only, not backed up)
EXTRAS_PATH = os.path.join(PROCESSED_PATH, "extras")
EXTRA_DITHERS = ("atkinson", "stucki")
EXTRA_EFFECTS = ("vignette", "rgb_split", "pixel_sort", "strips")  # names in effects.EFFECTS
EXTRAS = EXTRA_DITHERS + EXTRA_EFFECTS
DEFAULT_TONE_CURVE = "lift_shadows_strong"  # matches dithering.DEFAULT_TONE_CURVE
RUNTIME_PATH = os.path.join(BASE_PATH, ".runtime")
LOOK_PREVIEWS_PATH = os.path.join(RUNTIME_PATH, "look_previews")
LOOK_PREVIEWS_KEPT = 120  # oldest previews are deleted beyond this
UPLOAD_MAX_BYTES = 15 * 1024 * 1024
UPLOAD_MAX_PIXELS = 50_000_000
UPLOAD_SIZE = (1200, 800)  # same as a normal capture's lores stream
DIAGNOSTICS_PATH = os.path.join(RUNTIME_PATH, "diagnostics.json")
LOG_PATH = os.path.join(RUNTIME_PATH, "reframe.log")
HDR_HELPER_PATH = os.path.join(BASE_PATH, "scripts", "enable_hdr.sh")
ORIGINAL_CAPTURE_EXTENSION = "jpg"
# Full-resolution originals: all the detail of the Camera Module 3's HDR sensor
# mode (2304x1296), cropped to the same 3:2 framing as the display. The sensor's
# 12MP mode would need HDR off.
FULL_RES_CAPTURE_SIZE = (1944, 1296)
FULL_RES_JPEG_QUALITY = 90
DISPLAY_IMAGE_WIDTH = 600
DISPLAY_IMAGE_HEIGHT = 400
DISPLAY_PANEL_WIDTH = 400
DISPLAY_PANEL_HEIGHT = 600
DISPLAY_IMAGE_SIZE = (DISPLAY_IMAGE_WIDTH, DISPLAY_IMAGE_HEIGHT)
DISPLAY_PANEL_SIZE = (DISPLAY_PANEL_WIDTH, DISPLAY_PANEL_HEIGHT)
BUTTON_POLL_INTERVAL_SECONDS = 0.025

os.makedirs(RUNTIME_PATH, exist_ok=True)
_log_handlers = [logging.StreamHandler()]
try:
    _log_handlers.append(RotatingFileHandler(LOG_PATH, maxBytes=100_000, backupCount=1))
except OSError:
    pass
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=_log_handlers,
    force=True,
)

_diagnostics_lock = threading.Lock()
_diagnostics = {"issues": {}, "last_activity": None}


def update_diagnostics(component=None, issue=None, activity=None):
    """Persist current issues and one useful recent activity."""
    with _diagnostics_lock:
        changed = False
        if component:
            if issue:
                _diagnostics["issues"][component] = issue
                changed = True
            else:
                changed = _diagnostics["issues"].pop(component, None) is not None
        if activity:
            _diagnostics["last_activity"] = activity
            changed = True

        if not changed:
            return

        temp_path = f"{DIAGNOSTICS_PATH}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as diagnostic_file:
                json.dump(_diagnostics, diagnostic_file)
            os.replace(temp_path, DIAGNOSTICS_PATH)
        except OSError as error:
            logging.warning("Could not persist diagnostics: %s", error)


def get_diagnostics():
    with _diagnostics_lock:
        return json.loads(json.dumps(_diagnostics))


# ═══════════════════════════════════════════════════════════════════
# HARDWARE: Busy light — the Pi's green ACT LED
# While reFrame runs, the LED is off when idle and on while capturing,
# saving or refreshing the display. reframe.service gives the gpio group
# write access to the LED and restores its normal trigger on stop.
# ═══════════════════════════════════════════════════════════════════
class BusyLight:
    """Reference-counted busy indicator, safe to use from several threads."""

    LED_PATHS = ("/sys/class/leds/ACT", "/sys/class/leds/led0")

    def __init__(self):
        self._lock = threading.Lock()
        self._count = 0
        self._brightness_path = None

    def start(self):
        """Take the LED over from the kernel and switch it off."""
        for led_path in self.LED_PATHS:
            if not os.path.isdir(led_path):
                continue
            try:
                with open(os.path.join(led_path, "trigger"), "w") as trigger_file:
                    trigger_file.write("none")
                self._brightness_path = os.path.join(led_path, "brightness")
                self._write(0)
                logging.info("Busy light ready: %s", led_path)
            except OSError as error:
                logging.warning("Busy light unavailable: %s", error)
            return

    def _write(self, value):
        try:
            with open(self._brightness_path, "w") as brightness_file:
                brightness_file.write(str(value))
        except OSError as error:
            logging.warning("Busy light disabled after write failure: %s", error)
            self._brightness_path = None

    def acquire(self):
        with self._lock:
            self._count += 1
            if self._count == 1 and self._brightness_path:
                self._write(1)

    def release(self):
        with self._lock:
            self._count = max(0, self._count - 1)
            if self._count == 0 and self._brightness_path:
                self._write(0)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc_info):
        self.release()


busy_light = BusyLight()


_CAMERA_ERROR_MARKERS = (
    "no cameras available",
    "camera __init__ sequence did not complete",
    "failed to acquire camera",
    "pipeline handler",
    "libcamera",
)


def _is_camera_init_error(error):
    lowered = str(error).lower()
    return any(marker in lowered for marker in _CAMERA_ERROR_MARKERS)


def record_service_failure(error):
    """Classify common startup failures into useful physical checks."""
    lowered = str(error).lower()

    if _is_camera_init_error(error):
        component = "camera"
        message = (
            "Camera not detected. Check that the ribbon cable is fully seated "
            "and facing the correct direction at both ends."
        )
    elif any(marker in lowered for marker in ("i2c", "smbus", "/dev/i2c")):
        component = "button"
        message = "Shutter button hardware is unavailable. Check the PiSugar connection and I2C."
    elif any(marker in lowered for marker in ("spi", "epd", "e-ink", "eink")):
        component = "display"
        message = "Display hardware failed to initialize. Check the display connection and SPI."
    else:
        component = "service"
        message = "Camera service failed to start."

    update_diagnostics(
        component,
        message,
        "Camera service stopped unexpectedly",
    )

# Color palettes for dithering. We blend between the two to create a saturated look while preserving details.
# Idea from https://github.com/pimoroni/inky
DESATURATED_PALETTE = [
    [0, 0, 0],          # Black
    [255, 255, 255],    # White
    [0, 255, 0],        # Green
    [0, 0, 255],        # Blue
    [255, 0, 0],        # Red
    [255, 255, 0],      # Yellow
]

SATURATED_PALETTE = [
    [57, 48, 57],       # Muted Black
    [255, 255, 255],    # White
    [40, 91, 58],       # Muted Green
    [0, 128, 255],      # Muted Blue
    [156, 72, 75],      # Muted Red
    [208, 190, 71],     # Muted Yellow
]

def get_dashboard_access_info(hostname=None, ip_address=None):
    """Build the friendly dashboard URLs for this device."""
    if hostname is None:
        hostname = socket.gethostname()
    hostname = (hostname or "reframe").split(".")[0]

    if ip_address is None:
        ip_address = get_lan_ip_address()

    primary_url = f"http://{hostname}.local"
    fallback_url = f"http://{ip_address}" if ip_address else None
    marker = f"{primary_url}|{fallback_url or ''}"
    return {
        "hostname": hostname,
        "ip_address": ip_address,
        "primary_url": primary_url,
        "fallback_url": fallback_url,
        "marker": marker
    }


def get_lan_ip_address():
    """Return wlan0's usable IPv4 address, if it has one."""
    try:
        result = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "dev", "wlan0", "scope", "global"],
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0:
            fields = result.stdout.split()
            for index, field in enumerate(fields[:-1]):
                if field != "inet":
                    continue
                ip_address = fields[index + 1].split("/", 1)[0]
                if _is_usable_lan_ip(ip_address):
                    return ip_address
    except Exception:
        pass

    return None


def _is_usable_lan_ip(ip_address):
    return (
        ip_address
        and "." in ip_address
        and not ip_address.startswith("127.")
        and not ip_address.startswith("169.254.")
    )


def _enable_camera_hdr():
    """Enable Camera Module 3 HDR after imports but before Picamera2 opens it."""
    if not os.path.isfile(HDR_HELPER_PATH):
        logging.warning("HDR helper not found at %s; continuing without HDR", HDR_HELPER_PATH)
        return

    try:
        result = subprocess.run([HDR_HELPER_PATH], timeout=4, check=False)
        if result.returncode != 0:
            logging.warning("HDR helper exited with status %s", result.returncode)
    except subprocess.TimeoutExpired:
        logging.warning("HDR helper timed out; continuing without HDR")
    except Exception as e:
        logging.warning("Could not run HDR helper: %s", e)


def _notify_systemd_ready(status):
    """Tell systemd startup capture dispatch is complete."""
    notify_socket = os.environ.get("NOTIFY_SOCKET")
    if not notify_socket:
        return

    address = notify_socket
    if address.startswith("@"):
        address = "\0" + address[1:]

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            notifier.connect(address)
            notifier.send(f"READY=1\nSTATUS={status}".encode("utf-8"))
        logging.info("Notified systemd: %s", status)
    except Exception as e:
        logging.error("Could not notify systemd that startup is ready: %s", e)


def _auto_display_enabled(settings_path):
    """Read only the startup display flag before CameraManager is constructed."""
    try:
        with open(settings_path, "r") as settings_file:
            settings = json.load(settings_file)
        display_settings = settings.get("display", {})
        if isinstance(display_settings, dict):
            return display_settings.get("auto_display", True)
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return True


def render_dashboard_qr_image(access_info):
    """Render a dashboard QR screen for the ePaper display."""
    Image, _ = _lazy_import_pil()
    from PIL import ImageDraw
    import qrcode

    primary_url = access_info["primary_url"]
    fallback_url = access_info.get("fallback_url")

    qr_url = fallback_url or primary_url
    qr = qrcode.QRCode(border=2, box_size=8)
    qr.add_data(qr_url)
    qr.make(fit=True)
    qr_image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    qr_image = qr_image.resize((250, 250))

    canvas = Image.new("RGB", DISPLAY_IMAGE_SIZE, "white")
    canvas.paste(qr_image, (30, 75))

    draw = ImageDraw.Draw(canvas)
    x = 315
    draw.text((x, 90), "reFrame dashboard", fill="black")
    draw.text((x, 125), primary_url, fill="black")
    if fallback_url:
        draw.text((x, 170), "If that does not open:", fill="black")
        draw.text((x, 200), fallback_url, fill="black")
    draw.text((x, 255), "Scan with your phone", fill="black")
    draw.text((x, 285), "to open photos.", fill="black")

    return canvas

def render_camera_error_image():
    """Render a minimal centered camera-not-detected screen for the ePaper display."""
    Image, _ = _lazy_import_pil()
    from PIL import ImageDraw, ImageFont

    font = ImageFont.load_default()
    w, h = DISPLAY_IMAGE_WIDTH // 2, DISPLAY_IMAGE_HEIGHT // 2
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)

    lines = [
        ("Camera not detected", "red"),
        ("", "black"),
        ("Check the camera ribbon cable:", "black"),
        ("1. Power off before touching cables.", "black"),
        ("2. Reseat both ends (Pi and camera).", "black"),
        ("3. Make sure the ribbon is not flipped.", "black"),
    ]
    line_height = 16
    y = (h - len(lines) * line_height) // 2

    for text, color in lines:
        if text:
            try:
                left, _, right, _ = draw.textbbox((0, 0), text, font=font)
                width = right - left
            except (AttributeError, TypeError):
                width = draw.textsize(text, font=font)[0]
            draw.text(((w - width) // 2, y), text, fill=color, font=font)
        y += line_height
    return canvas.resize(DISPLAY_IMAGE_SIZE, Image.NEAREST)


def _show_camera_error_once_per_boot(display):
    """Display the camera ribbon error card at most once per boot."""
    marker_path = os.path.join(RUNTIME_PATH, "camera_error_boot_id")
    try:
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as f:
            boot_id = f.read().strip()
    except OSError:
        boot_id = "unknown"

    try:
        if os.path.exists(marker_path):
            with open(marker_path, "r", encoding="utf-8") as f:
                if f.read().strip() == boot_id:
                    return
    except OSError:
        pass

    try:
        display.display_image(render_camera_error_image())
        with open(marker_path, "w", encoding="utf-8") as f:
            f.write(boot_id)
    except Exception as e:
        logging.warning("Could not display camera error screen: %s", e)


class CameraManager:
    """Picamera2 camera adapter.

    To support a different camera stack, keep this public surface compatible:
    load/reload settings, configure/start the camera, capture a PIL RGB image,
    optionally save a file capture, and expose timeout/shutdown helpers used by
    CameraSystem. The rest of the app only expects capture_image_with_metadata()
    to return (result_dict, PIL_image).
    """

    def __init__(self, settings_path="settings.json"):
        self.settings_path = settings_path
        self.settings = self.load_settings()
        self.picam2 = Picamera2()
        self.camera_model = str((getattr(self.picam2, "camera_properties", None) or {}).get("Model") or "unknown")
        self.last_activity_monotonic = time.monotonic()
        self._has_captured = False  # Track if we've taken at least one photo (for adaptive AF)
        self.full_res_active = False
        self.ev_offset = 0  # added by the dial's current look
        self.configure_camera()

    def load_settings(self):
        """Load camera settings from JSON file."""
        try:
            with open(self.settings_path, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logging.warning(f"Could not load settings from {self.settings_path}: {e}")
            # Return default settings
            return {
                "camera": {
                    "resolution": {"width": 1200, "height": 800},
                    "exposure_value": 0,
                    "sharpness": 3,
                    "autofocus_mode": 2
                },
                "processing": {
                    "saturation": 0.6,
                    "brightness_factor": 1.1,
                    "color_factor": 1.4,
                    "dithering_method": "floyd_steinberg",
                    "bayer_size": 4,
                    "threshold_scale": 1.0,
                    "tone_curve": DEFAULT_TONE_CURVE,
                    "date_stamp": "bottom_right",
                    "date_stamp_colour": "red"
                },
                "display": {
                    "auto_display": True,
                    "display_timeout": 0,
                    "fast_refresh": False,
                    "info_strip": True
                },
                "system": {
                    "auto_refresh_interval": 30,
                    "auto_timeout_minutes": 10,
                    "auto_timeout_enabled": True,
                    "capture_on_startup": True,
                    "show_dashboard_qr_on_wifi_connect": True
                },
                "dial": {
                    "enabled": False
                }
            }

    def reload_settings(self):
        """Reload settings from file and reconfigure camera."""
        old_settings = self.settings.copy()
        self.settings = self.load_settings()

        # Only reconfigure if camera settings changed
        camera_changed = old_settings.get("camera", {}) != self.settings.get("camera", {})
        if camera_changed:
            logging.info("Camera settings changed, reconfiguring...")
            self.configure_camera()

        return self.settings

    def apply_camera_settings(self, camera_settings=None):
        """Apply specific camera settings without full reconfiguration."""
        if camera_settings is None:
            camera_settings = self.settings.get("camera", {})

        # Update only the controls that can be changed while running
        controls = {}

        if "exposure_value" in camera_settings:
            controls["ExposureValue"] = camera_settings["exposure_value"] + self.ev_offset
        if "sharpness" in camera_settings:
            controls["Sharpness"] = camera_settings["sharpness"]
        if "autofocus_mode" in camera_settings:
            controls["AfMode"] = camera_settings["autofocus_mode"]

        # Apply controls one by one to handle unsupported controls gracefully
        for control_name, control_value in controls.items():
            try:
                self.picam2.set_controls({control_name: control_value})
                logging.info(f"Applied {control_name}: {control_value}")
            except Exception as e:
                logging.warning(f"Could not set {control_name}: {e}")

    def effective_ev(self):
        """The dashboard's exposure value plus the dial look's change."""
        ev = self.settings.get("camera", {}).get("exposure_value", 0)
        return (ev if isinstance(ev, (int, float)) else 0) + self.ev_offset

    def set_ev_offset(self, offset):
        """Called by the dial when the look changes, never during capture."""
        if offset == self.ev_offset:
            return
        self.ev_offset = offset
        try:
            self.picam2.set_controls({"ExposureValue": self.effective_ev()})
            logging.info("Exposure value: %s (dial %+g)", self.effective_ev(), offset)
        except Exception as e:
            logging.warning(f"Could not set ExposureValue: {e}")

    def capture_photo_with_metadata(self, file_path=None, fast_mode=False):
        """Capture a photo and return metadata like the dashboard API."""
        if file_path is None:
            # Use FileManager to get consistent naming
            file_manager = FileManager(SAVE_PATH, PROCESSED_PATH)
            file_path = file_manager.get_new_file_path(SAVE_PATH, ORIGINAL_CAPTURE_EXTENSION)

        try:
            self.capture_photo(file_path, fast_mode=fast_mode)

            # Get file info
            file_size = os.path.getsize(file_path)

            return {
                "success": True,
                "photo_id": os.path.splitext(os.path.basename(file_path))[0],
                "original_path": file_path,
                "processed_path": None,  # Will be set after processing
                "file_size": file_size,
                "message": "Photo captured successfully"
            }
        except Exception as e:
            logging.error(f"Error capturing photo: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": f"Photo capture failed: {str(e)}"
            }

    def capture_image_with_metadata(self, file_path=None, fast_mode=False):
        """Capture a PIL image in memory and return metadata for async saving."""
        if file_path is None:
            file_manager = FileManager(SAVE_PATH, PROCESSED_PATH)
            file_path = file_manager.get_new_file_path(SAVE_PATH, ORIGINAL_CAPTURE_EXTENSION)

        try:
            image, capture_metadata = self.capture_image_and_metadata(fast_mode=fast_mode)
            return {
                "success": True,
                "photo_id": os.path.splitext(os.path.basename(file_path))[0],
                "original_path": file_path,
                "processed_path": None,
                "file_size": None,
                "capture_metadata": capture_metadata,
                "message": "Photo captured successfully"
            }, image
        except Exception as e:
            logging.error(f"Error capturing photo: {e}")
            update_diagnostics("camera", "Camera capture failed", "Photo capture failed")
            return {
                "success": False,
                "error": str(e),
                "message": f"Photo capture failed: {str(e)}"
            }, None


    def configure_camera(self):
        """Configure the camera settings."""
        camera_settings = self.settings.get("camera", {})
        resolution = camera_settings.get("resolution", {"width": 1200, "height": 800})

        # Safely stop the camera before reconfiguring to avoid runtime errors
        try:
            self.picam2.stop()
        except Exception:
            pass

        self.full_res_active = False
        full_res_requested = (
            camera_settings.get("full_resolution_originals", True) is not False
            and hasattr(self.picam2, "capture_request")
        )
        if full_res_requested and self._configure_full_res(camera_settings, resolution):
            self.full_res_active = True
            self.picam2.start()
            return

        camera_config = self.picam2.create_still_configuration(
            main={"size": (resolution["width"], resolution["height"])}
        )

        # Build controls dictionary from settings
        controls = {
            "ExposureValue": camera_settings.get("exposure_value", 0) + self.ev_offset,
            "Sharpness": camera_settings.get("sharpness", 3)
        }


        camera_config["controls"] = controls

        try:
            self.picam2.configure(camera_config)
        except Exception as e:
            logging.error(f"Error configuring camera: {e}")
            # Try with basic configuration without custom controls
            basic_config = self.picam2.create_still_configuration(
                main={"size": (resolution["width"], resolution["height"])}
            )
            self.picam2.configure(basic_config)
            logging.info("Using basic camera configuration")

        # Set autofocus mode safely
        try:
            af_mode = camera_settings.get("autofocus_mode", 2)
            self.picam2.set_controls({"AfMode": af_mode})
        except Exception as e:
            logging.warning(f"Could not set autofocus mode: {e}")

        self.picam2.start()

    def _configure_full_res(self, camera_settings, resolution):
        """Full-res YUV main stream for the original, lores stream for the display.

        Returns False (and the caller uses the normal setup) if the camera
        cannot provide both streams.
        """
        try:
            camera_config = self.picam2.create_still_configuration(
                main={"size": FULL_RES_CAPTURE_SIZE, "format": "YUV420"},
                lores={"size": (resolution["width"], resolution["height"]), "format": "YUV420"},
            )
            camera_config["controls"] = {
                "ExposureValue": camera_settings.get("exposure_value", 0) + self.ev_offset,
                "Sharpness": camera_settings.get("sharpness", 3)
            }
            self.picam2.configure(camera_config)
            self.picam2.set_controls({"AfMode": camera_settings.get("autofocus_mode", 2)})
            logging.info("Full-resolution originals: %dx%d", *FULL_RES_CAPTURE_SIZE)
            return True
        except Exception as e:
            logging.warning("Full-resolution originals unavailable, using %dx%d: %s",
                            resolution["width"], resolution["height"], e)
            update_diagnostics("camera", activity="Full-resolution originals unavailable")
            return False

    def update_activity_time(self):
        """Update the last activity timestamp."""
        self.last_activity_monotonic = time.monotonic()

    def get_inactivity_seconds(self):
        """Return elapsed inactivity without being affected by clock corrections."""
        return max(0, time.monotonic() - self.last_activity_monotonic)

    def is_timeout_enabled(self):
        """Check if auto-timeout is enabled in settings."""
        return self.settings.get("system", {}).get("auto_timeout_enabled", True)

    def get_timeout_minutes(self):
        """Get the timeout duration in minutes from settings."""
        return self.settings.get("system", {}).get("auto_timeout_minutes", 10)

    def is_timeout_exceeded(self):
        """Check if the timeout period has been exceeded."""
        if not self.is_timeout_enabled():
            return False

        timeout_seconds = self.get_timeout_minutes() * 60
        elapsed = self.get_inactivity_seconds()
        return elapsed > timeout_seconds

    def shutdown_system(self):
        """Safely shutdown the entire Raspberry Pi system to save battery."""
        try:
            timeout_minutes = self.get_timeout_minutes()
            logging.info(f"System has been inactive for {timeout_minutes} minutes. Shutting down to save battery...")
            logging.info("To use the camera again, manually power on the Raspberry Pi")
            # Give a moment for logging to flush
            time.sleep(2)
            # Execute system shutdown command
            subprocess.run(["sudo", "shutdown", "-h", "now"], check=True)
            return True
        except Exception as e:
            logging.error(f"Error shutting down system: {e}")
            return False

    def capture_photo(self, file_path, fast_mode=False):
        """Capture a photo and save it to the specified file path."""
        self._settle_autofocus(fast_mode)
        self.picam2.capture_file(file_path)  # Capture the photo
        logging.info(f"Photo saved to {file_path}")

    def capture_image(self, fast_mode=False):
        """Capture a photo into memory as a PIL image."""
        image, _ = self.capture_image_and_metadata(fast_mode=fast_mode)
        return image

    def capture_image_and_metadata(self, fast_mode=False):
        """Capture a PIL image and camera metadata for EXIF tagging."""
        self._settle_autofocus(fast_mode)
        frame_meta = {}
        full_res_request = None
        if hasattr(self.picam2, "capture_request"):
            request = self.picam2.capture_request()
            try:
                frame_meta = request.get_metadata() or {}
                if self.full_res_active:
                    lores_size = self.picam2.camera_config["lores"]["size"]
                    image = ImageProcessor.yuv420_to_half_size_rgb(request.make_array("lores"), *lores_size)
                    # The background save encodes the full-res frame, then releases it.
                    full_res_request = request
                else:
                    image = request.make_image("main")
            finally:
                if full_res_request is None:
                    request.release()
        else:
            image = self.picam2.capture_image("main")

        exp_us = frame_meta.get("ExposureTime")
        a_gain = frame_meta.get("AnalogueGain")
        d_gain = frame_meta.get("DigitalGain", 1.0)
        ev = self.effective_ev()
        gain = (a_gain * (d_gain if isinstance(d_gain, (int, float)) and d_gain > 0 else 1.0)) if isinstance(a_gain, (int, float)) and a_gain > 0 else None

        capture_metadata = {
            "captured_at": datetime.now(timezone.utc),
            "capture_monotonic": time.monotonic(),
            "camera_model": self.camera_model,
            "exposure_time_s": exp_us / 1_000_000.0 if isinstance(exp_us, (int, float)) and exp_us > 0 else None,
            "iso": max(1, int(round(gain * 100))) if gain is not None else None,
            "exposure_bias": float(ev) if isinstance(ev, (int, float)) else None,
            "full_res_request": full_res_request,
        }
        logging.info("Photo captured to memory")
        return image, capture_metadata

    def _settle_autofocus(self, fast_mode=False):
        """Give autofocus a short settle window before capture."""
        self.update_activity_time()
        autofocus_mode = self.settings.get("camera", {}).get("autofocus_mode", 2)
        if fast_mode:
            sleep(0.1)  # Shorter autofocus for startup
            logging.info("Fast autofocus mode: 0.1s delay")
        elif self._has_captured and autofocus_mode == 2:
            logging.info("Continuous autofocus already active: no settle delay")
        elif self._has_captured:
            sleep(0.1)  # Sensor already focused from previous capture
            logging.info("Adaptive autofocus: 0.1s delay (sensor pre-focused)")
        else:
            sleep(0.3)  # First capture needs full autofocus settle time
        self._has_captured = True

class ImageProcessor:
    """Handles image processing, including resizing, dithering, and saving."""

    @staticmethod
    def palette_blend(saturation, dtype='uint8'):
        """Blend between desaturated and saturated palettes based on saturation."""
        palette = []
        color_indices = [0, 1, 5, 4, 0, 3, 2]
        for i in color_indices:
            rs, gs, bs = [c * saturation for c in SATURATED_PALETTE[i]]
            rd, gd, bd = [c * (1.0 - saturation) for c in DESATURATED_PALETTE[i]]
            if dtype == 'uint8':
                palette += [int(rs + rd), int(gs + gd), int(bs + bd)]
            elif dtype == 'uint24':
                palette += [(int(rs + rd) << 16) | (int(gs + gd) << 8) | int(bs + bd)]
        return palette

    @staticmethod
    def prepare_for_dither(image, brightness_factor=1.1, color_factor=1.4, tone_curve="none",
                           grade=None, mono=False, effect=None, seed=None):
        """Brightness, colour and tone curve: the RGB image every dither method starts from.
        grade (a dithering.apply_grade() dict), effect (a name in effects.EFFECTS)
        and mono come from the dial's looks. seed fixes an effect's random
        pattern (the dashboard's look previews); without it each photo differs."""
        _, ImageEnhance = _lazy_import_pil()
        import dithering

        if image.mode != "RGB":
            image = image.convert("RGB")
        image = ImageEnhance.Brightness(image).enhance(brightness_factor)
        image = ImageEnhance.Color(image).enhance(color_factor)
        image = dithering.apply_tone_curve(image, tone_curve)
        if grade:
            image = dithering.apply_grade(image, **grade)
        if effect:
            import effects
            # A new pattern for every photo.
            image = effects.apply(effect, image, seed or f"dial-{time.time_ns()}")
        if mono:
            image = image.convert("L").convert("RGB")
        return image

    # Dither palette index of each ink, for looks that use only some of them.
    INK_INDICES = {"black": 0, "white": 1, "yellow": 2, "red": 3, "blue": 5, "green": 6}

    @staticmethod
    def ink_palette(saturation, inks=None):
        """palette_blend(), with inks not in `inks` replaced by black so the
        indices (and the panel mapping) stay the same."""
        palette = ImageProcessor.palette_blend(saturation)
        if inks:
            keep = {ImageProcessor.INK_INDICES[ink] for ink in inks}
            for i in range(len(palette) // 3):
                if i not in keep:
                    palette[i * 3:i * 3 + 3] = palette[0:3]
        return palette

    @staticmethod
    def palette_image(saturation, inks=None):
        """A palette-mode PIL image holding the blended dither palette."""
        Image, _ = _lazy_import_pil()
        palette = ImageProcessor.ink_palette(saturation, inks)
        palette_image = Image.new("P", (1, 1))
        palette_image.putpalette(palette + [0, 0, 0] * (256 - len(palette) // 3))
        return palette_image

    @staticmethod
    def indices_to_image(indices, saturation):
        """Wrap an array of palette indices as a palette PIL image."""
        Image, _ = _lazy_import_pil()
        output_image = Image.fromarray(indices, mode="P")
        output_image.putpalette(ImageProcessor.palette_image(saturation).getpalette())
        return output_image

    @staticmethod
    def apply_dithering(image, saturation=0.6, brightness_factor=1.1, color_factor=1.4,
                       dithering_method="floyd_steinberg", bayer_size=4, threshold_scale=1.0,
                       tone_curve="none", grade=None, mono=False, inks=None, effect=None, seed=None):
        """Applies brightness, color enhancement, tone curve and dithering.

        bayer_size and threshold_scale are no longer used; "ordered" (the old
        Bayer method) now means Knoll pattern dithering. "atkinson" (the dial's
        Crisp look) needs Numba and falls back to Floyd-Steinberg until it has
        loaded, so the shutter never waits for it. grade, mono and inks come
        from the dial's looks.
        """
        Image, _ = _lazy_import_pil()
        image = ImageProcessor.prepare_for_dither(image, brightness_factor, color_factor, tone_curve,
                                                  grade, mono, effect, seed)

        if dithering_method == "atkinson":
            import dithering
            if dithering.numba_ready.is_set():
                np = _lazy_import_numpy()
                start_time = time.monotonic()
                pal = np.array(ImageProcessor.ink_palette(saturation, inks), dtype=np.float32).reshape(-1, 3)
                output_image = ImageProcessor.indices_to_image(
                    dithering.error_diffusion(image, pal, "atkinson"), saturation)
                logging.info(f"Atkinson dithering completed in {(time.monotonic() - start_time)*1000:.0f}ms")
                return output_image
            logging.info("Atkinson needs Numba, still loading: using Floyd-Steinberg")

        if dithering_method in ("knoll", "ordered"):
            np = _lazy_import_numpy()
            import dithering
            start_time = time.monotonic()
            pal = np.array(ImageProcessor.ink_palette(saturation, inks), dtype=np.float32).reshape(-1, 3)
            output_image = ImageProcessor.indices_to_image(dithering.knoll(image, pal), saturation)
            logging.info(f"Knoll dithering completed in {(time.monotonic() - start_time)*1000:.0f}ms "
                         f"(numba={dithering.numba_ready.is_set()})")
            return output_image

        # Default Floyd-Steinberg dithering
        return image.quantize(palette=ImageProcessor.palette_image(saturation, inks), dither=Image.FLOYDSTEINBERG)

    @staticmethod
    def dither_to_display_buffer(image, saturation=0.6, brightness_factor=1.1, color_factor=1.4,
                                  dithering_method="floyd_steinberg", bayer_size=4, threshold_scale=1.0,
                                  tone_curve="none", screen_overlay=None, grade=None, mono=False,
                                  inks=None, effect=None):
        """Dither an image and produce the packed display buffer in one step.

        Returns a tuple of (display_buffer, dithered_pil_image):
        - display_buffer: bytearray ready to send to epd.display()
        - dithered_pil_image: the palette PIL image (for saving as PNG for the dashboard)

        screen_overlay, if given, takes the dithered image and returns a copy
        with something drawn on it for the screen only (the info strip).

        This eliminates the redundant img2buffer() conversion by mapping dither
        palette indices directly to hardware nibble indices during the dither step.
        """
        np = _lazy_import_numpy()
        Image, _ = _lazy_import_pil()
        import time
        start_time = time.monotonic()

        # Mapping from dither palette indices to hardware nibble indices.
        # Dither palette: 0:black, 1:white, 2:yellow, 3:red, 4:black, 5:blue, 6:green
        # Hardware panel:  0:black, 1:white, 2:yellow, 3:red, (skip 4), 5:blue, 6:green
        # Indices 7-255 are black padding in the palette, so they map to hw black (0).
        DITHER_TO_HW = np.zeros(256, dtype=np.uint8)  # default=0 (black) for all padding
        DITHER_TO_HW[0] = 0   # black  → hw black
        DITHER_TO_HW[1] = 1   # white  → hw white
        DITHER_TO_HW[2] = 2   # yellow → hw yellow
        DITHER_TO_HW[3] = 3   # red    → hw red
        DITHER_TO_HW[4] = 0   # black  → hw black (duplicate)
        DITHER_TO_HW[5] = 5   # blue   → hw blue
        DITHER_TO_HW[6] = 6   # green  → hw green

        # Step 1: run the normal dithering to get the palette image
        dithered_image = ImageProcessor.apply_dithering(
            image, saturation, brightness_factor, color_factor,
            dithering_method, bayer_size, threshold_scale, tone_curve,
            grade, mono, inks, effect
        )

        dither_time = time.monotonic()

        screen_image = dithered_image
        if screen_overlay is not None:
            try:
                screen_image = screen_overlay(dithered_image)
            except Exception as e:
                logging.warning(f"Screen overlay failed: {e}")

        # Step 2: extract pixel indices and rotate if needed.
        # The processed image is landscape; the current panel expects portrait.
        imwidth, imheight = screen_image.size
        if (imwidth, imheight) == DISPLAY_IMAGE_SIZE:
            display_image = screen_image.rotate(90, expand=True)
        elif (imwidth, imheight) == DISPLAY_PANEL_SIZE:
            display_image = screen_image
        else:
            logging.warning(f"dither_to_display_buffer: unexpected size {imwidth}x{imheight}")
            display_image = screen_image.rotate(90, expand=True)

        # Step 3: map palette indices → hardware nibbles and pack
        src_indices = np.frombuffer(display_image.tobytes('raw'), dtype=np.uint8)
        hw_pixels = DITHER_TO_HW[src_indices]
        buf = (hw_pixels[0::2].astype(np.uint8) << 4) + hw_pixels[1::2].astype(np.uint8)
        display_buffer = bytearray(buf.astype(np.uint8))

        buffer_time = time.monotonic()
        logging.info(f"dither_to_display_buffer: dither={((dither_time - start_time)*1000):.0f}ms, "
                     f"buffer={((buffer_time - dither_time)*1000):.0f}ms, "
                     f"total={((buffer_time - start_time)*1000):.0f}ms")

        return display_buffer, dithered_image

    @staticmethod
    def yuv420_to_half_size_rgb(array, width, height):
        """Planar YUV420 from make_array() -> RGB image at half width and height.

        Averaging each 2x2 block of Y gives the same result as reduce(2) on the
        RGB image, and the chroma planes are already half size, so the display
        image is built without converting the full lores frame.
        """
        Image, _ = _lazy_import_pil()
        stride = array.shape[1]
        y_plane = Image.fromarray(array[:height, :width].copy()).reduce(2)
        u_plane = array[height:height + height // 4].reshape(height // 2, stride // 2)[:, :width // 2]
        v_plane = array[height + height // 4:height + height // 2].reshape(height // 2, stride // 2)[:, :width // 2]
        return Image.merge("YCbCr", (
            y_plane,
            Image.fromarray(u_plane.copy()),
            Image.fromarray(v_plane.copy()),
        )).convert("RGB")

    @staticmethod
    def encode_yuv420_jpeg(array, width, height, quality=FULL_RES_JPEG_QUALITY):
        """Encode a planar YUV420 frame straight to JPEG, without an RGB copy."""
        import simplejpeg
        import numpy as np
        stride = array.shape[1]
        y_plane = np.ascontiguousarray(array[:height, :width])
        u_plane = np.ascontiguousarray(array[height:height + height // 4].reshape(height // 2, stride // 2)[:, :width // 2])
        v_plane = np.ascontiguousarray(array[height + height // 4:height + height // 2].reshape(height // 2, stride // 2)[:, :width // 2])
        return simplejpeg.encode_jpeg_yuv_planes(y_plane, u_plane, v_plane, quality=quality)

    @staticmethod
    def resize_image(image, size=DISPLAY_IMAGE_SIZE):
        """Resizes the image to the specified size."""
        Image, _ = _lazy_import_pil()
        if image.size == (size[0] * 2, size[1] * 2) and hasattr(image, "reduce"):
            # Preserve the 2x source capture and average each 2x2 block before
            # dithering. This is faster than generic scaling and still provides
            # a properly filtered high-resolution source.
            return image.reduce(2)

        # Pillow >= 10 moved filters under Image.Resampling; older Pi builds keep them on Image.
        resampling_attr = getattr(Image, "Resampling", Image)
        resample_filter = getattr(resampling_attr, "BILINEAR", Image.BILINEAR)
        return image.resize(size, resample_filter)

    @staticmethod
    def img2buffer(image, width=DISPLAY_PANEL_WIDTH, height=DISPLAY_PANEL_HEIGHT):
        """Converts an image to a format suitable for the e-ink display."""
        np = _lazy_import_numpy()
        imwidth, imheight = image.size
        if imwidth == width and imheight == height:
            image_temp = image
        elif imwidth == height and imheight == width:
            image_temp = image.rotate(90, expand=True)
        else:
            logging.warning(f"Invalid image dimensions: {imwidth}x{imheight}, expected {width}x{height}")
            return None

        # Ensure PIL is available for palette operations in this function
        Image, _ = _lazy_import_pil()

        # Map any palette indices or RGB values to the panel's fixed nibble indices.
        # Hardware palette indices expected by the panel (nibbles):
        # 0:black, 1:white, 2:yellow, 3:red, 4:clear/duplicate-black (do not use), 5:blue, 6:green
        # We'll map every pixel to the closest of {0,1,2,3,5,6} and never emit 4.
        try:
            # Ensure we have a palette image to read indices from
            if image_temp.mode != 'P':
                pal_image = Image.new('P', (1, 1))
                # Build palette matching driver order so indices match hardware mapping
                pal_image.putpalette([
                    0, 0, 0,      # 0 black
                    255, 255, 255,# 1 white
                    255, 255, 0,  # 2 yellow
                    255, 0, 0,    # 3 red
                    0, 0, 0,      # 4 duplicate black (panel clear)
                    0, 0, 255,    # 5 blue
                    0, 255, 0,    # 6 green
                ] + [0, 0, 0] * (256 - 7))
                # Quantize without dithering to preserve the existing pattern as much as possible
                image_temp = image_temp.convert('RGB').quantize(palette=pal_image, dither=Image.NONE)

            # Build source palette -> hardware index map using nearest color, excluding index 4
            pal = image_temp.getpalette()
            if pal is None:
                raise ValueError('Palette missing after conversion to P')
            src_colors = [pal[i:i+3] for i in range(0, min(len(pal), 256 * 3), 3)]

            # Hardware color set (exclude index 4)
            hw_indices = np.array([0, 1, 2, 3, 5, 6], dtype=np.uint8)
            hw_colors = np.array([
                [0, 0, 0],
                [255, 255, 255],
                [255, 255, 0],
                [255, 0, 0],
                [0, 0, 255],
                [0, 255, 0],
            ], dtype=np.float32)

            # Create a 256-element map from source palette index to hardware nibble index
            idx_map = np.zeros(256, dtype=np.uint8)
            for s_idx in range(256):
                if s_idx < len(src_colors):
                    r, g, b = src_colors[s_idx]
                    color_vec = np.array([[float(r), float(g), float(b)]], dtype=np.float32)
                    dists = np.sum((hw_colors - color_vec) ** 2, axis=1)
                    mapped = int(hw_indices[int(np.argmin(dists))])
                    # Never allow 4; nearest set excludes 4 already. Keep mapped as is.
                    idx_map[s_idx] = np.uint8(mapped)
                else:
                    # Uninitialized palette slots default to white
                    idx_map[s_idx] = 1

            # Apply mapping to pixel indices and pack nibbles
            src_indices = np.frombuffer(image_temp.tobytes('raw'), dtype=np.uint8)
            hw_pixels = idx_map[src_indices]
            # Double safety: remap any stray 4 -> 0
            if (hw_pixels == 4).any():
                hw_pixels = np.where(hw_pixels == 4, 0, hw_pixels).astype(np.uint8)
            buf = (hw_pixels[0::2].astype(np.uint8) << 4) + hw_pixels[1::2].astype(np.uint8)
            buf = buf.astype(np.uint8).tolist()
            return buf
        except Exception as e:
            logging.warning(f"img2buffer: palette mapping fallback due to: {e}")
            # Fallback: direct indices with 4 -> 0 remap
            buf_6color = np.frombuffer(image_temp.tobytes('raw'), dtype=np.uint8)
            try:
                buf_6color = buf_6color.copy()
                buf_6color[buf_6color == 4] = 0
            except Exception:
                buf_6color = np.where(buf_6color == 4, 0, buf_6color).astype(np.uint8)
            buf = (buf_6color[0::2] << 4) + buf_6color[1::2]
            buf = buf.astype(np.uint8).tolist()

        return buf

    @staticmethod
    def build_exif_bytes(capture_metadata=None, processing_settings=None, base_exif=None):
        """Build EXIF bytes; dithering info is written only when processing_settings is passed."""
        Image, _ = _lazy_import_pil()
        exif = Image.Exif()
        exif_ifd = {}

        if base_exif is not None:
            for tag in (0x010F, 0x0110, 0x0131, 0x0132):
                if tag in base_exif:
                    exif[tag] = base_exif[tag]
            try:
                base_sub = base_exif.get_ifd(0x8769)
                for tag in (0x9003, 0x9004, 0x9010, 0x9011, 0x9012, 0x829A, 0x8827, 0x9204):
                    if tag in base_sub:
                        exif_ifd[tag] = base_sub[tag]
            except Exception:
                pass

        meta = capture_metadata or {}
        exif.setdefault(0x010F, "reFrame")
        if meta.get("camera_model"):
            exif[0x0110] = str(meta["camera_model"])
        exif.setdefault(0x0131, "reFrame")

        captured_at = meta.get("captured_at")
        if isinstance(captured_at, datetime):
            dt = captured_at.astimezone(timezone.utc).strftime("%Y:%m:%d %H:%M:%S")
            exif[0x0132] = dt
            exif_ifd.update({0x9003: dt, 0x9004: dt, 0x9010: "+00:00", 0x9011: "+00:00", 0x9012: "+00:00"})

        for key, tag, cast in (("exposure_time_s", 0x829A, float), ("iso", 0x8827, int), ("exposure_bias", 0x9204, float)):
            if meta.get(key) is not None:
                exif_ifd[tag] = cast(meta[key])

        if isinstance(processing_settings, dict):
            method = processing_settings.get("dithering_method", "floyd_steinberg")
            sat = processing_settings.get("saturation", 0.6)
            bright = processing_settings.get("brightness_factor", 1.1)
            color = processing_settings.get("color_factor", 1.4)
            curve = processing_settings.get("tone_curve", DEFAULT_TONE_CURVE)
            name = {"knoll": "Knoll blue noise", "ordered": "Knoll blue noise",
                    "atkinson": "Atkinson"}.get(method, "Floyd-Steinberg")
            exif[0x010E] = f"{name} (sat {sat}, bright {bright}, color {color}, curve {curve})"
            if processing_settings.get("look"):
                exif[0x010E] += f", look {processing_settings['look']}"

        if exif_ifd:
            exif[0x8769] = exif_ifd
        return exif.tobytes()

    @staticmethod
    def patch_jpeg_exif_lossless(jpeg_path, exif_bytes):
        """Replace/insert the JPEG APP1 EXIF segment without re-encoding."""
        if not exif_bytes or not os.path.exists(jpeg_path):
            return False
        with open(jpeg_path, "rb") as f:
            data = f.read()
        if len(data) < 4 or data[:2] != b"\xff\xd8":
            return False

        app1 = b"\xff\xe1" + struct.pack(">H", len(exif_bytes) + 2) + exif_bytes
        out, pos, inserted = bytearray(b"\xff\xd8"), 2, False
        while pos + 4 <= len(data) and data[pos] == 0xFF:
            marker = data[pos + 1]
            if marker in (0xDA, 0xD9):
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                out.extend(data[pos:pos + 2])
                pos += 2
                continue
            seg_len = struct.unpack(">H", data[pos + 2:pos + 4])[0]
            seg_end = pos + 2 + seg_len
            if seg_len < 2 or seg_end > len(data):
                break
            if marker == 0xE1 and data[pos + 4:seg_end].startswith(b"Exif\x00\x00"):
                pos = seg_end
                continue
            if marker == 0xE0 and not inserted:
                out.extend(data[pos:seg_end])
                out.extend(app1)
                inserted = True
            else:
                if not inserted:
                    out.extend(app1)
                    inserted = True
                out.extend(data[pos:seg_end])
            pos = seg_end

        if not inserted:
            out.extend(app1)
        out.extend(data[pos:])
        tmp_path = f"{jpeg_path}.exif.tmp"
        with open(tmp_path, "wb") as f:
            f.write(out)
        os.replace(tmp_path, jpeg_path)
        return True

    @staticmethod
    def patch_png_exif(png_path, exif_bytes):
        """Update PNG EXIF metadata losslessly."""
        if not exif_bytes or not os.path.exists(png_path):
            return False
        Image, _ = _lazy_import_pil()
        tmp_path = f"{png_path}.exif.tmp"
        with Image.open(png_path) as img:
            img.save(tmp_path, format="PNG", exif=exif_bytes)
        os.replace(tmp_path, png_path)
        return True

    @staticmethod
    def process_photo_with_settings(original_path, output_path, processing_settings):
        """Process a photo with specific settings and save it."""
        try:
            Image, ImageEnhance = _lazy_import_pil()

            # Load original image and preserve its EXIF metadata
            original_image = Image.open(original_path)
            base_exif = None
            try:
                base_exif = original_image.getexif()
            except Exception:
                base_exif = None

            # Resize image
            resized_image = ImageProcessor.resize_image(original_image)

            # Apply processing with settings
            dithered_image = ImageProcessor.apply_dithering(
                resized_image,
                saturation=processing_settings.get("saturation", 0.6),
                brightness_factor=processing_settings.get("brightness_factor", 1.1),
                color_factor=processing_settings.get("color_factor", 1.4),
                dithering_method=processing_settings.get("dithering_method", "floyd_steinberg"),
                bayer_size=processing_settings.get("bayer_size", 4),
                threshold_scale=processing_settings.get("threshold_scale", 1.0),
                tone_curve=processing_settings.get("tone_curve", DEFAULT_TONE_CURVE)
            )

            # Save processed image as PNG (keep palette if present) with EXIF
            dithered_exif = ImageProcessor.build_exif_bytes(
                processing_settings=processing_settings,
                base_exif=base_exif,
            )
            dithered_image.save(output_path, format="PNG", exif=dithered_exif)
            logging.info(f"Processed image saved to {output_path}")

            return {
                "success": True,
                "original_path": original_path,
                "processed_path": output_path,
                "message": "Photo processed successfully"
            }

        except Exception as e:
            logging.error(f"Error processing photo: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": f"Photo processing failed: {str(e)}"
            }

    @staticmethod
    def reprocess_photo_by_id(photo_id, processing_settings, photos_path=SAVE_PATH, output_path=PROCESSED_PATH):
        """Reprocess an existing photo by ID with new settings."""
        # Find the original photo
        original_path = None
        for ext in ['png', 'jpg', 'jpeg']:
            test_path = os.path.join(photos_path, f"{photo_id}.{ext}")
            if os.path.exists(test_path):
                original_path = test_path
                break

        if not original_path:
            return {
                "success": False,
                "error": "Original photo not found",
                "message": f"Could not find original photo for ID: {photo_id}"
            }

        # Generate output path
        output_file_path = os.path.join(output_path, f"{photo_id}_dithered.png")

        return ImageProcessor.process_photo_with_settings(original_path, output_file_path, processing_settings)


class FileManager:
    """Handles file saving and directory management."""

    def __init__(self, save_path, processed_path):
        self.save_path = save_path
        self.processed_path = processed_path
        os.makedirs(save_path, exist_ok=True)
        os.makedirs(processed_path, exist_ok=True)
        self._id_lock = threading.Lock()
        self._next_photo_index = self._find_next_photo_index()

    def _find_next_photo_index(self):
        """Seed the monotonic photo counter from numeric filenames on disk."""
        highest_index = -1
        try:
            for filename in os.listdir(self.save_path):
                stem, extension = os.path.splitext(filename)
                if extension.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                if stem.isdigit():
                    highest_index = max(highest_index, int(stem))
        except OSError as e:
            logging.warning(f"Could not scan existing photo IDs: {e}")
        return highest_index + 1

    def get_new_file_path(self, folder, extension="png"):
        """Generates a new unique file path in the specified folder."""
        if os.path.abspath(folder) != os.path.abspath(self.save_path):
            raise ValueError("Photo IDs can only be allocated in the original photo directory")

        with self._id_lock:
            index = self._next_photo_index
            self._next_photo_index += 1
        return os.path.join(folder, f"{str(index).zfill(5)}.{extension}")

    def save_image(self, image, folder, extension="png"):
        """Saves the image to a unique file in the specified folder."""
        file_path = self.get_new_file_path(folder, extension)
        # Always save PNG by default
        image.save(file_path, format="PNG")
        logging.info(f"Image saved to {file_path}")
        return file_path

    def get_photo_info(self, photo_id):
        """Get information about a specific photo by ID."""
        # Find original photo
        original_path = None
        for ext in ['png', 'jpg', 'jpeg']:
            test_path = os.path.join(self.save_path, f"{photo_id}.{ext}")
            if os.path.exists(test_path):
                original_path = test_path
                break

        if not original_path:
            return None

        try:
            # Check for dithered version
            dithered_path = os.path.join(self.processed_path, f"{photo_id}_dithered.png")
            has_dithered = os.path.exists(dithered_path)

            extras = {}
            for kind in EXTRAS:
                extra_path = os.path.join(EXTRAS_PATH, f"{photo_id}_{kind}.png")
                if os.path.exists(extra_path):
                    extras[kind] = extra_path

            # Get file stats
            original_stat = os.stat(original_path)

            return {
                "id": photo_id,
                "original_path": original_path,
                "dithered_path": dithered_path if has_dithered else None,
                "has_dithered": has_dithered,
                "extras": extras,
                "file_size": original_stat.st_size,
                "created_at": original_stat.st_mtime,
                "filename": os.path.basename(original_path)
            }
        except OSError as e:
            logging.warning(f"Could not stat photo {photo_id} (may be mid-write): {e}")
            return None

    def list_all_photos(self):
        """List all photos with their information."""
        photos = []

        # Get all files from the save directory
        try:
            files = os.listdir(self.save_path)
            photo_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            for filename in sorted(photo_files, reverse=True):  # Newest first
                photo_id = os.path.splitext(filename)[0]
                photo_info = self.get_photo_info(photo_id)
                if photo_info:
                    photos.append(photo_info)

        except Exception as e:
            logging.error(f"Error listing photos: {e}")

        return photos

    def delete_photo(self, photo_id):
        """Delete both original and processed versions of a photo."""
        deleted_files = []

        # Delete original
        for ext in ['png', 'jpg', 'jpeg']:
            original_path = os.path.join(self.save_path, f"{photo_id}.{ext}")
            if os.path.exists(original_path):
                os.remove(original_path)
                deleted_files.append(original_path)
                break

        # Delete processed version
        # Delete processed version (both png and legacy jpg)
        dithered_png = os.path.join(self.processed_path, f"{photo_id}_dithered.png")
        dithered_jpg = os.path.join(self.processed_path, f"{photo_id}_dithered.jpg")
        extras = [os.path.join(EXTRAS_PATH, f"{photo_id}_{kind}.png") for kind in EXTRAS]
        previews = look_previews.files_for(photo_id)
        for p in (dithered_png, dithered_jpg, *extras, *previews):
            if os.path.exists(p):
                os.remove(p)
                deleted_files.append(p)

        if deleted_files:
            logging.info(f"Deleted photo {photo_id}: {deleted_files}")
            return {"success": True, "deleted_files": deleted_files}
        else:
            return {"success": False, "error": "Photo not found"}


# ═══════════════════════════════════════════════════════════════════
# HARDWARE: Display driver wrapper
# This class adapts the Waveshare epd4in0e driver to the rest of reFrame.
# To use another display, keep this public surface compatible:
# prepare_async(), is_busy(), display_image(), display_buffer(),
# display_buffer_async(), display_photo_by_id(), clear_display(),
# display_dashboard_qr(), and sleep().
#
# Also update DISPLAY_* constants and the dither palette/mapping in
# ImageProcessor if the panel has a different resolution, orientation, color
# order, or buffer format.
# ═══════════════════════════════════════════════════════════════════
class EInkDisplay:
    """Waveshare ePaper display adapter with lazy initialization."""

    MIN_PLAUSIBLE_REFRESH_SECONDS = 2.0
    MIN_PLAUSIBLE_BUSY_SECONDS = 0.5

    def __init__(self, settings_path="settings.json"):
        # Don't initialize e-ink hardware at startup — takes 5-10s
        self.settings_path = settings_path
        self.epd = None
        self._initialized = False
        self._display_busy = False  # True while the panel is mid-refresh
        self._display_thread = None
        self._display_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._init_thread = None
        logging.info("E-ink display: Lazy initialization enabled")

    def _ensure_initialized(self):
        """Initialize e-ink display only when first needed."""
        with self._init_lock:
            if self._initialized:
                return
            try:
                logging.info("Initializing e-ink display hardware...")
                import time
                from waveshare_epd import epd4in0e
                start_time = time.monotonic()

                self.epd = epd4in0e.EPD()
                init_result = self.epd.init()
                if init_result != 0:
                    raise RuntimeError(f"e-ink driver init() returned {init_result}")

                init_time = time.monotonic() - start_time
                logging.info(f"E-ink display ready in {init_time:.2f}s")
                self._initialized = True
            except Exception as error:
                self._record_display_error(error, "Display initialization")
                raise

    def prepare_async(self):
        """Start e-ink hardware initialization in the background."""
        if self._initialized:
            return
        if self._init_thread and self._init_thread.is_alive():
            return
        self._init_thread = threading.Thread(target=self._ensure_initialized, daemon=True)
        self._init_thread.start()

    def is_busy(self):
        """Check if the display is currently in the middle of a refresh cycle."""
        return self._display_busy

    def _fast_refresh_enabled(self):
        """Snapshot the saved preference before a refresh, never mid-waveform."""
        try:
            with open(self.settings_path, 'r') as settings_file:
                settings = json.load(settings_file)
            display_settings = settings.get("display", {}) if isinstance(settings, dict) else {}
            return isinstance(display_settings, dict) and display_settings.get("fast_refresh") is True
        except (OSError, ValueError):
            return False

    def _record_display_error(self, error, operation="Display refresh"):
        """Log a display error and update diagnostics."""
        if isinstance(error, TimeoutError):
            logging.error("%s timed out: %s", operation, error)
            update_diagnostics(
                "display",
                "Display timed out waiting for BUSY pin. Check the ribbon cable, HAT power, and SPI.",
                f"{operation} timed out",
            )
        else:
            logging.error("%s failed: %s", operation, error)
            update_diagnostics(
                "display",
                f"{operation} failed. Check the display connection and SPI.",
                f"{operation} failed",
            )

    def _check_refresh_health(self, refresh_time, operation="Display refresh"):
        """Confirm BUSY was held long enough for a real Spectra 6 refresh."""
        busy_s = getattr(self.epd, "last_refresh_busy_s", None)
        if refresh_time < self.MIN_PLAUSIBLE_REFRESH_SECONDS or (
            busy_s is not None and busy_s < self.MIN_PLAUSIBLE_BUSY_SECONDS
        ):
            logging.warning(
                "%s finished too fast (total=%.2fs, busy=%s) — check FPC ribbon, HAT switches, power, and SPI.",
                operation,
                refresh_time,
                f"{busy_s:.2f}s" if busy_s is not None else "n/a",
            )
            update_diagnostics(
                "display",
                "Display did not report a refresh cycle (BUSY stayed idle). Check the FPC ribbon cable, HAT switches, power, and SPI.",
                f"{operation} may not have reached the panel",
            )
            return False

        logging.info("%s completed in %.1fs (busy=%.1fs)", operation, refresh_time, busy_s if busy_s is not None else refresh_time)
        update_diagnostics("display", activity=f"{operation} completed")
        return True

    def display_image(self, image):
        """Displays the provided image on the e-ink display."""
        buffer = ImageProcessor.img2buffer(image)
        return self.display_buffer(buffer)

    def display_buffer(self, buffer):
        """Send a pre-built display buffer to the e-ink panel (blocking)."""
        self._ensure_initialized()
        if buffer:
            refresh_start = time.monotonic()
            with busy_light:
                self.epd.display(buffer, fast_refresh=self._fast_refresh_enabled())
            refresh_time = time.monotonic() - refresh_start
            return self._check_refresh_health(refresh_time, operation="Display refresh")
        return False

    def display_buffer_async(self, buffer):
        """Send a pre-built display buffer to the e-ink panel in a background thread.

        Sets _display_busy=True before starting and clears it when the refresh
        cycle completes. The caller should check is_busy() before starting a
        new capture to avoid invisible captures with no feedback.
        """
        if not buffer:
            return

        with self._display_lock:
            # If a previous refresh is somehow still running, log a warning
            if self._display_busy:
                logging.warning("display_buffer_async: previous refresh still in progress, skipping")
                return
            self._display_busy = True
        # Taken before the thread starts so the light stays on from capture
        # straight through the refresh without flickering off in between.
        busy_light.acquire()

        def _refresh():
            try:
                self._ensure_initialized()
                logging.info("Display refresh started (background)")
                refresh_start = time.monotonic()
                self.epd.display(buffer, fast_refresh=self._fast_refresh_enabled())
                refresh_time = time.monotonic() - refresh_start
                self._check_refresh_health(refresh_time, operation="Display refresh")
            except Exception as e:
                self._record_display_error(e, "Display refresh")
            finally:
                with self._display_lock:
                    self._display_busy = False
                busy_light.release()

        self._display_thread = threading.Thread(target=_refresh, daemon=True)
        self._display_thread.start()

    def display_photo_by_id(self, photo_id, file_manager, prefer_dithered=True, extra=None):
        """Display a photo by ID on the e-ink screen.

        extra names one of the photo's extras (e.g. "pixel_sort") to show instead.
        """
        try:
            photo_info = file_manager.get_photo_info(photo_id)
            if not photo_info:
                return {
                    "success": False,
                    "error": "Photo not found",
                    "message": f"Could not find photo with ID: {photo_id}"
                }

            # Choose which version to display
            if extra and extra in photo_info.get("extras", {}):
                image_path = photo_info["extras"][extra]
                version = extra
            elif prefer_dithered and photo_info["has_dithered"]:
                image_path = photo_info["dithered_path"]
                version = "dithered"
            else:
                image_path = photo_info["original_path"]
                version = "original"

            # Load and display the image
            Image, ImageEnhance = _lazy_import_pil()
            image = Image.open(image_path)

            # If displaying original, we need to process it first
            if version == "original":
                resized_image = ImageProcessor.resize_image(image)
                # Use default processing settings for display
                display_image = ImageProcessor.apply_dithering(resized_image)
                healthy = self.display_image(display_image)
            else:
                # Dithered image can be displayed directly (just resize if needed)
                if image.size != DISPLAY_IMAGE_SIZE:
                    image = ImageProcessor.resize_image(image)
                healthy = self.display_image(image)

            if not healthy:
                return {
                    "success": False,
                    "photo_id": photo_id,
                    "version_displayed": version,
                    "image_path": image_path,
                    "error": "Display did not report a refresh cycle (BUSY stayed idle)",
                    "message": "Display did not respond to refresh. Check the FPC ribbon cable, HAT switches, power, and SPI."
                }

            logging.info(f"Displayed {version} version of photo {photo_id} on e-ink screen")

            return {
                "success": True,
                "photo_id": photo_id,
                "version_displayed": version,
                "image_path": image_path,
                "message": f"Photo {photo_id} displayed successfully"
            }

        except Exception as e:
            self._record_display_error(e, "Display refresh")
            return {
                "success": False,
                "error": str(e),
                "message": f"Failed to display photo {photo_id}: {str(e)}"
            }

    def clear_display(self):
        """Clear the e-ink display."""
        self._ensure_initialized()  # Initialize only when first used
        try:
            refresh_start = time.monotonic()
            with busy_light:
                self.epd.Clear(fast_refresh=self._fast_refresh_enabled())
            if not self._check_refresh_health(time.monotonic() - refresh_start, operation="Display clear"):
                return {"success": False, "error": "Display did not report a refresh cycle (BUSY stayed idle)"}
            return {"success": True, "message": "Display cleared"}
        except Exception as e:
            self._record_display_error(e, "Display clear")
            return {"success": False, "error": str(e)}

    def display_dashboard_qr(self, access_info):
        """Display a QR code that opens the dashboard."""
        try:
            image = render_dashboard_qr_image(access_info)
            self.display_image(image)
            logging.info("Displayed dashboard QR code: %s", access_info.get("primary_url"))
            update_diagnostics("display", activity="Dashboard QR displayed")
            return {
                "success": True,
                "message": "Dashboard QR displayed",
                "access": access_info
            }
        except Exception as e:
            logging.error(f"Error displaying dashboard QR: {e}")
            update_diagnostics("display", "Display refresh failed", "Display refresh failed")
            return {
                "success": False,
                "error": str(e),
                "message": f"Failed to display dashboard QR: {str(e)}"
            }

    def sleep(self):
        """Puts the e-ink display to sleep."""
        if self._initialized and self.epd:
            self.epd.sleep()


class BatteryMonitor:
    """Keeps the PiSugar battery level fresh in the background, so the screen's
    info strip never waits for it."""

    def __init__(self):
        self.level = None
        self.charging = False

    def start(self, interval=60):
        threading.Thread(target=self._run, args=(interval,), daemon=True, name="battery").start()

    @staticmethod
    def _ask(command):
        with socket.create_connection(("127.0.0.1", 8423), timeout=2) as conn:
            conn.sendall(f"{command}\n".encode())
            reply = conn.recv(256).decode().strip()
        return reply.split(":", 1)[1].strip()

    def _run(self, interval):
        while True:
            try:
                self.level = float(self._ask("get battery"))
                self.charging = self._ask("get battery_charging") == "true"
            except Exception as e:
                logging.debug(f"Battery level unavailable: {e}")
            time.sleep(interval)


battery_monitor = BatteryMonitor()


class DitherExtras:
    """Makes Atkinson, Stucki and effect versions of each new photo in the background.

    They are saved to dithered_photos/extras/ after the photo itself, in a
    low-priority thread, so they never delay the shutter or the screen. The
    effects (vignette and glitches) are applied before Floyd-Steinberg
    dithering. Atkinson and Stucki need Numba (loaded about 15 s after
    start-up); without it only the effects are made.
    Photos that missed their extras because the camera was switched off are
    caught up at the next start, but only photos taken since this feature
    first ran.
    """

    def __init__(self):
        self._queue = queue.Queue()
        self._enabled = False
        self._kinds = EXTRA_EFFECTS

    def start(self, get_processing_settings, delay=10):
        self._get_processing_settings = get_processing_settings
        self._enabled = True
        threading.Thread(target=self._run, args=(delay,), daemon=True, name="dither-extras").start()

    def add(self, photo_id, image, processing_settings):
        if self._enabled:
            self._queue.put((photo_id, image, dict(processing_settings)))

    def _run(self, delay):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass
        time.sleep(delay)
        import dithering
        start = time.monotonic()
        if dithering.warm_up():
            self._kinds = EXTRAS
            np = _lazy_import_numpy()
            saturation = self._get_processing_settings().get("saturation", 0.6)
            dithering.preload(np.array(ImageProcessor.palette_blend(saturation), dtype=np.float32).reshape(-1, 3))
            logging.info(f"Dither extras ready ({time.monotonic() - start:.1f}s to load Numba)")
        try:
            os.makedirs(EXTRAS_PATH, exist_ok=True)
            marker = os.path.join(EXTRAS_PATH, ".since")
            if not os.path.exists(marker):
                open(marker, "w").close()
            self._catch_up(os.path.getmtime(marker))
        except Exception as e:
            logging.error(f"Dither extras catch-up failed: {e}")
        while True:
            self._make(*self._queue.get())

    def _catch_up(self, since):
        """Queue photos taken since `since` that are missing an extra."""
        Image, _ = _lazy_import_pil()
        for name in sorted(os.listdir(PROCESSED_PATH)):
            if not name.endswith("_dithered.png"):
                continue
            photo_id = name[:-len("_dithered.png")]
            mtime = os.path.getmtime(os.path.join(PROCESSED_PATH, name))
            # Older photos are skipped; very new ones are already queued.
            if mtime < since or time.time() - mtime < 60:
                continue
            if all(os.path.exists(os.path.join(EXTRAS_PATH, f"{photo_id}_{kind}.png")) for kind in self._kinds):
                continue
            original = os.path.join(SAVE_PATH, f"{photo_id}.{ORIGINAL_CAPTURE_EXTENSION}")
            try:
                with Image.open(original) as img:
                    image = ImageProcessor.resize_image(img.convert("RGB"))
            except Exception as e:
                logging.warning(f"Dither extras: could not read {original}: {e}")
                continue
            self._make(photo_id, image, self._get_processing_settings())

    def _make(self, photo_id, image, processing_settings):
        import dithering
        import effects
        np = _lazy_import_numpy()
        todo = [kind for kind in self._kinds
                if not os.path.exists(os.path.join(EXTRAS_PATH, f"{photo_id}_{kind}.png"))]
        # Skip photos deleted since they were taken.
        if not todo or not os.path.exists(os.path.join(PROCESSED_PATH, f"{photo_id}_dithered.png")):
            return
        busy_light.acquire()
        try:
            saturation = processing_settings.get("saturation", 0.6)
            prepared = ImageProcessor.prepare_for_dither(
                image,
                brightness_factor=processing_settings.get("brightness_factor", 1.1),
                color_factor=processing_settings.get("color_factor", 1.4),
                tone_curve=processing_settings.get("tone_curve", DEFAULT_TONE_CURVE),
            )
            pal = np.array(ImageProcessor.palette_blend(saturation), dtype=np.float32).reshape(-1, 3)
            Image, _ = _lazy_import_pil()
            for kind in todo:
                start = time.monotonic()
                if kind in EXTRA_DITHERS:
                    output = ImageProcessor.indices_to_image(dithering.error_diffusion(prepared, pal, kind), saturation)
                else:
                    output = effects.apply(kind, prepared, photo_id).quantize(
                        palette=ImageProcessor.palette_image(saturation), dither=Image.FLOYDSTEINBERG)
                path = os.path.join(EXTRAS_PATH, f"{photo_id}_{kind}.png")
                output.save(f"{path}.tmp", format="PNG")
                os.replace(f"{path}.tmp", path)
                logging.info(f"Dither extra saved: {path} ({(time.monotonic() - start)*1000:.0f}ms)")
        except Exception as e:
            logging.error(f"Dither extras failed for {photo_id}: {e}")
        finally:
            busy_light.release()


dither_extras = DitherExtras()
dial_control = None  # dial.Dial, set up in main()


class LookPreviews:
    """Renders a saved photo in any dial look, for the dashboard.

    Made from the original on request, one at a time in a low-priority
    thread and outside _operation_lock, so they never hold up the shutter.
    Effects use the photo id as their seed, so a preview looks the same each
    time. Results are kept in .runtime/look_previews/ (named after the
    settings used, so changing settings makes new ones), oldest deleted first.
    Exposure can't be changed after the fact, so Bright +1 is approximated
    by brightening the image.
    """

    def __init__(self):
        import concurrent.futures
        self._worker = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="look-previews", initializer=self._lower_priority)

    @staticmethod
    def _lower_priority():
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass

    @staticmethod
    def files_for(photo_id):
        try:
            return [os.path.join(LOOK_PREVIEWS_PATH, name) for name in os.listdir(LOOK_PREVIEWS_PATH)
                    if name.startswith(f"{photo_id}_")]
        except OSError:
            return []

    @staticmethod
    def settings_for(look, processing_settings):
        settings = dict(processing_settings)
        settings.update(look["processing"])
        if look.get("ev"):
            # Roughly what one stop more exposure does to a gamma-encoded image.
            settings["brightness_factor"] = settings.get("brightness_factor", 1.1) * 2 ** (look["ev"] / 2.2)
        return settings

    def render(self, photo_id, look, processing_settings, timeout=90):
        """Path of a PNG of photo_id in `look`, rendering it if needed."""
        import hashlib
        import dithering
        settings = self.settings_for(look, processing_settings)
        key = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]
        path = os.path.join(LOOK_PREVIEWS_PATH, f"{photo_id}_{look['id']}_{key}.png")
        if os.path.exists(path):
            os.utime(path)
            return path
        # Atkinson falls back to Floyd-Steinberg until Numba loads: don't keep that one.
        keep = settings.get("dithering_method") != "atkinson" or dithering.numba_ready.is_set()
        return self._worker.submit(self._make, photo_id, settings, path, keep).result(timeout=timeout)

    def _make(self, photo_id, settings, path, keep):
        if os.path.exists(path):
            return path
        original = next((os.path.join(SAVE_PATH, f"{photo_id}.{ext}") for ext in ("jpg", "jpeg", "png")
                         if os.path.exists(os.path.join(SAVE_PATH, f"{photo_id}.{ext}"))), None)
        if original is None:
            raise FileNotFoundError(photo_id)
        Image, _ = _lazy_import_pil()
        start = time.monotonic()
        with Image.open(original) as img:
            img.draft("RGB", DISPLAY_IMAGE_SIZE)  # decode a JPEG at half size: plenty for 600x400
            image = ImageProcessor.resize_image(img.convert("RGB"))
        output = ImageProcessor.apply_dithering(
            image,
            saturation=settings.get("saturation", 0.6),
            brightness_factor=settings.get("brightness_factor", 1.1),
            color_factor=settings.get("color_factor", 1.4),
            dithering_method=settings.get("dithering_method", "floyd_steinberg"),
            tone_curve=settings.get("tone_curve", DEFAULT_TONE_CURVE),
            grade=settings.get("grade"),
            mono=settings.get("mono", False),
            inks=settings.get("inks"),
            effect=settings.get("effect"),
            seed=photo_id,
        )
        os.makedirs(LOOK_PREVIEWS_PATH, exist_ok=True)
        if not keep:
            path = os.path.join(LOOK_PREVIEWS_PATH, f".unkept_{os.path.basename(path)}")
        output.save(f"{path}.tmp", format="PNG")
        os.replace(f"{path}.tmp", path)
        logging.info(f"Look preview saved: {path} ({(time.monotonic() - start)*1000:.0f}ms)")
        self._prune()
        return path

    @staticmethod
    def _prune():
        try:
            names = [os.path.join(LOOK_PREVIEWS_PATH, n) for n in os.listdir(LOOK_PREVIEWS_PATH)
                     if n.endswith(".png")]
            names.sort(key=os.path.getmtime)
            for old in names[:-LOOK_PREVIEWS_KEPT]:
                os.remove(old)
        except OSError as e:
            logging.warning(f"Could not tidy look previews: {e}")


look_previews = LookPreviews()


def prepare_uploaded_picture(data):
    """Check an uploaded picture and make it 1200x800: rotated as the phone
    shows it, then cropped from the centre to fill 3:2 landscape."""
    from io import BytesIO
    from PIL import ImageOps
    Image, _ = _lazy_import_pil()
    if not data:
        raise ValueError("No picture was sent")
    if len(data) > UPLOAD_MAX_BYTES:
        raise ValueError("That picture is too large (15 MB at most)")
    try:
        img = Image.open(BytesIO(data))
        if img.width * img.height > UPLOAD_MAX_PIXELS:
            raise ValueError("That picture has too many pixels")
        img = ImageOps.exif_transpose(img).convert("RGB")
    except ValueError:
        raise
    except Exception:
        raise ValueError("That file isn't a picture the camera can read")
    resampling = getattr(Image, "Resampling", Image)
    return ImageOps.fit(img, UPLOAD_SIZE, method=resampling.LANCZOS)


class CameraSystem:
    """Complete camera system that implements dashboard-like functionality."""

    def __init__(self, settings_path="settings.json", eink_display=None):
        self.eink_display = eink_display if eink_display is not None else EInkDisplay(settings_path)
        self.camera_manager = CameraManager(settings_path)
        self.file_manager = FileManager(SAVE_PATH, PROCESSED_PATH)
        self.timeout_thread = None
        self.timeout_running = False
        self._timeout_started = False
        self._timeout_stop_event = threading.Event()
        self.dashboard_qr_thread = None
        self._dashboard_qr_monitor_started = False
        self.dashboard_qr_running = False
        logging.info("Timeout monitor initialization deferred for fast startup")

    def start_timeout_monitor(self):
        """Start the background timeout monitoring thread."""
        if not self._timeout_started and self.camera_manager.is_timeout_enabled():
            self.timeout_running = True
            self._timeout_stop_event.clear()
            self.timeout_thread = threading.Thread(target=self._timeout_monitor_loop, daemon=True)
            self.timeout_thread.start()
            self._timeout_started = True
            timeout_minutes = self.camera_manager.get_timeout_minutes()
            elapsed = self.camera_manager.get_inactivity_seconds()
            logging.info(f"Auto-timeout monitor started: {timeout_minutes} minutes timeout, last activity was {elapsed:.1f}s ago")

    def start_timeout_monitor_deferred(self):
        """Start the timeout monitor after first photo for faster startup."""
        if not self._timeout_started:
            logging.info("Starting deferred timeout monitor...")
            self.start_timeout_monitor()

    def stop_timeout_monitor(self):
        """Stop the background timeout monitoring thread."""
        self.timeout_running = False
        self._timeout_stop_event.set()
        if self.timeout_thread and self.timeout_thread.is_alive():
            self.timeout_thread.join(timeout=2)
        self._timeout_started = False

    def _timeout_monitor_loop(self):
        """Background loop that checks for timeout and shuts down system."""
        # Wait a bit before starting to check for timeout to avoid false triggers on startup
        if self._timeout_stop_event.wait(60):
            return

        while self.timeout_running and not self._timeout_stop_event.is_set():
            try:
                if self.camera_manager.is_timeout_exceeded():
                    logging.info("Timeout exceeded, initiating system shutdown")
                    self.camera_manager.shutdown_system()
                    # If we reach here, shutdown failed, so stop monitoring
                    break

                # Check every 30 seconds
                for _ in range(30):
                    if self._timeout_stop_event.wait(1):
                        break

            except Exception as e:
                logging.error(f"Error in timeout monitor: {e}")
                if self._timeout_stop_event.wait(10):
                    break

    def update_activity(self):
        """Update activity time."""
        self.camera_manager.update_activity_time()

    def get_dashboard_access_api(self):
        """API-style dashboard access information."""
        return {
            "success": True,
            "access": get_dashboard_access_info()
        }

    def display_dashboard_qr_api(self):
        """API-style dashboard QR display."""
        access_info = get_dashboard_access_info()
        if not access_info.get("ip_address"):
            return {
                "success": False,
                "message": "No usable LAN IP address found yet",
                "access": access_info
            }

        result = self.eink_display.display_dashboard_qr(access_info)
        return result

    def start_dashboard_qr_monitor(self):
        """Watch for usable network changes for the lifetime of the process."""
        if self._dashboard_qr_monitor_started:
            return

        self._dashboard_qr_monitor_started = True
        self.dashboard_qr_running = True
        self.dashboard_qr_thread = threading.Thread(target=self._dashboard_qr_monitor_loop, daemon=True)
        self.dashboard_qr_thread.start()

    def stop_dashboard_qr_monitor(self):
        self.dashboard_qr_running = False
        if self.dashboard_qr_thread and self.dashboard_qr_thread.is_alive():
            self.dashboard_qr_thread.join(timeout=1)

    def _dashboard_qr_monitor_loop(self):
        last_connection_ip = None
        was_enabled = False
        while self.dashboard_qr_running:
            try:
                system_settings = self.camera_manager.settings.get("system", {})
                enabled = system_settings.get(
                    "show_dashboard_qr_on_wifi_connect",
                    system_settings.get("show_dashboard_qr_on_first_network", True)
                )
                if not enabled:
                    last_connection_ip = get_lan_ip_address()
                    was_enabled = False
                    time.sleep(5)
                    continue

                access_info = get_dashboard_access_info()
                ip_address = access_info.get("ip_address")
                if not ip_address:
                    last_connection_ip = None
                    was_enabled = True
                elif not was_enabled or ip_address != last_connection_ip:
                    if self.eink_display.is_busy():
                        time.sleep(5)
                        continue
                    logging.info(
                        "Wi-Fi connected at %s; displaying dashboard QR",
                        ip_address
                    )
                    with _operation_lock:
                        result = self.display_dashboard_qr_api()
                    if result.get("success"):
                        last_connection_ip = ip_address
                        was_enabled = True
            except Exception as e:
                logging.warning(f"Dashboard QR monitor error: {e}")
            time.sleep(5)

    def _schedule_startup_rtc_exif_backfill(self, photo_path, dithered_path, capture_metadata, processing_settings, save_done_event):
        """Backfill startup photo EXIF timestamps once post-boot RTC sync steps the clock."""
        if not capture_metadata or "capture_monotonic" not in capture_metadata:
            return
        baseline_wall, baseline_mono = time.time(), time.monotonic()

        def _watch():
            deadline = baseline_mono + 35.0
            while time.monotonic() < deadline:
                time.sleep(0.5)
                if abs((time.time() - baseline_wall) - (time.monotonic() - baseline_mono)) > 5.0:
                    save_done_event.wait(timeout=15.0)
                    try:
                        elapsed = max(0.0, time.monotonic() - capture_metadata["capture_monotonic"])
                        true_at = datetime.now(timezone.utc) - timedelta(seconds=elapsed)
                        updated = {**capture_metadata, "captured_at": true_at}
                        ImageProcessor.patch_jpeg_exif_lossless(photo_path, ImageProcessor.build_exif_bytes(updated))
                        ImageProcessor.patch_png_exif(dithered_path, ImageProcessor.build_exif_bytes(updated, processing_settings))
                        ts = true_at.timestamp()
                        for path in (photo_path, dithered_path):
                            if os.path.exists(path):
                                os.utime(path, (ts, ts))
                        logging.info("Backfilled startup photo EXIF after clock sync: %s", true_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
                    except Exception as e:
                        logging.warning("Failed to backfill startup photo EXIF: %s", e)
                    return

        threading.Thread(target=_watch, daemon=True).start()

    def capture_photo_api(self, fast_mode=False, backfill_on_clock_sync=False):
        """API-style photo capture with optimized display pipeline.

        Pipeline: capture to memory → dither+buffer → async display → background file save.
        This minimizes the delay between shutter press and the display starting to refresh.
        """
        busy_light.acquire()
        full_res_held = [False]
        save_started = False
        try:
            photo_path = self.file_manager.get_new_file_path(SAVE_PATH, ORIGINAL_CAPTURE_EXTENSION)
            logging.info(f"Capturing photo to: {photo_path}")

            display_settings = self.camera_manager.settings.get("display", {})
            look = dial_control.current_look() if dial_control else None
            if display_settings.get("auto_display", True):
                # Hide first-use GPIO/SPI initialization behind capture and
                # image processing instead of delaying the physical refresh.
                self.eink_display.prepare_async()

            pipeline_start = time.monotonic()
            result, original_image = self.camera_manager.capture_image_with_metadata(photo_path, fast_mode=fast_mode)

            if result["success"]:
                capture_time = time.monotonic()
                logging.info(f"Photo captured successfully: {result['photo_id']} "
                             f"({((capture_time - pipeline_start)*1000):.0f}ms)")
                update_diagnostics("camera", activity="Photo captured successfully")

                processing_settings = dict(self.camera_manager.settings.get("processing", {}))
                if look:
                    processing_settings.update(look["processing"])
                    processing_settings["look"] = look["name"]
                capture_metadata = result.pop("capture_metadata", None)
                full_res_request = capture_metadata.pop("full_res_request", None) if capture_metadata else None
                # The camera frame stays held until the full-res JPEG is encoded.
                full_res_held[0] = full_res_request is not None
                dithered_path = os.path.join(PROCESSED_PATH, f"{result['photo_id']}_dithered.png")

                resized_image = ImageProcessor.resize_image(original_image)
                captured_at = (capture_metadata or {}).get("captured_at")
                taken_local = captured_at.astimezone() if isinstance(captured_at, datetime) else datetime.now()
                screen_overlay = None
                if display_settings.get("info_strip", True):
                    import overlays
                    screen_overlay = lambda img: overlays.add_info_strip(
                        img, battery_monitor.level, battery_monitor.charging, taken_local,
                        look["name"] if look else None)

                # Combined dither + buffer: produces display-ready buffer AND the dithered image
                display_buffer, dithered_image = ImageProcessor.dither_to_display_buffer(
                    resized_image,
                    saturation=processing_settings.get("saturation", 0.6),
                    brightness_factor=processing_settings.get("brightness_factor", 1.1),
                    color_factor=processing_settings.get("color_factor", 1.4),
                    dithering_method=processing_settings.get("dithering_method", "floyd_steinberg"),
                    bayer_size=processing_settings.get("bayer_size", 4),
                    threshold_scale=processing_settings.get("threshold_scale", 1.0),
                    tone_curve=processing_settings.get("tone_curve", DEFAULT_TONE_CURVE),
                    screen_overlay=screen_overlay,
                    grade=processing_settings.get("grade"),
                    mono=processing_settings.get("mono", False),
                    inks=processing_settings.get("inks"),
                    effect=processing_settings.get("effect"),
                )

                process_time = time.monotonic()
                logging.info(f"Dither+buffer complete ({((process_time - capture_time)*1000):.0f}ms)")

                # Send to display ASAP (async — screen starts blinking immediately)
                if display_settings.get("auto_display", True):
                    logging.info("Sending to display (async)")
                    self.eink_display.display_buffer_async(display_buffer)

                display_sent_time = time.monotonic()
                logging.info(f"Total button-to-display: {((display_sent_time - pipeline_start)*1000):.0f}ms")

                # Save files in background after the display refresh has been dispatched.
                result["processed_path"] = dithered_path
                save_done_event = threading.Event()
                def _save_outputs():
                    try:
                        jpg_exif = ImageProcessor.build_exif_bytes(
                            capture_metadata=capture_metadata,
                            processing_settings=None,
                        )
                        png_exif = ImageProcessor.build_exif_bytes(
                            capture_metadata=capture_metadata,
                            processing_settings=processing_settings,
                        )
                        if full_res_request is not None:
                            width, height = FULL_RES_CAPTURE_SIZE
                            jpeg = ImageProcessor.encode_yuv420_jpeg(full_res_request.make_array("main"), width, height)
                            full_res_request.release()
                            full_res_held[0] = False
                            with open(photo_path, "wb") as jpeg_file:
                                jpeg_file.write(jpeg)
                            ImageProcessor.patch_jpeg_exif_lossless(photo_path, jpg_exif)
                        else:
                            original_image.save(photo_path, format="JPEG", exif=jpg_exif)
                        result["file_size"] = os.path.getsize(photo_path)
                        logging.info(f"Original JPEG saved: {photo_path}")
                        saved_image = dithered_image
                        corner = processing_settings.get("date_stamp", "bottom_right")
                        # Skip the stamp if the clock hasn't been set yet.
                        if corner != "off" and taken_local.year >= 2024:
                            import overlays
                            saved_image = overlays.add_date_stamp(
                                dithered_image, taken_local, corner,
                                processing_settings.get("date_stamp_colour", "red"))
                        saved_image.save(dithered_path, format="PNG", exif=png_exif)
                        logging.info(f"Dithered PNG saved: {dithered_path}")
                        dither_extras.add(result["photo_id"], resized_image, processing_settings)
                        update_diagnostics("storage")
                    except Exception as e:
                        logging.error(f"Error saving photo outputs: {e}")
                        update_diagnostics(
                            "storage",
                            "Captured photos could not be saved",
                            "Photo save failed",
                        )
                    finally:
                        if full_res_held[0]:
                            full_res_request.release()
                            full_res_held[0] = False
                        save_done_event.set()
                        busy_light.release()

                busy_light.acquire()
                save_thread = threading.Thread(target=_save_outputs, daemon=True)
                save_thread.start()
                save_started = True

                if backfill_on_clock_sync:
                    self._schedule_startup_rtc_exif_backfill(
                        photo_path,
                        dithered_path,
                        capture_metadata,
                        processing_settings,
                        save_done_event,
                    )

            return result

        except Exception as e:
            logging.error(f"Error in capture_photo_api: {e}")
            update_diagnostics("camera", "Photo capture failed", "Photo capture failed")
            return {
                "success": False,
                "error": str(e),
                "message": f"Photo capture failed: {str(e)}"
            }
        finally:
            if full_res_held[0] and not save_started:
                full_res_request.release()
            busy_light.release()

    def display_photo_api(self, photo_id, extra=None):
        """API-style photo display."""
        return self.eink_display.display_photo_by_id(photo_id, self.file_manager, extra=extra)

    def upload_picture_api(self, data, bold=False):
        """Save a picture sent from the dashboard as a new photo, then show it.

        It becomes a numbered photo like any other (original JPEG, dithered
        PNG and extras), so the gallery, deleting and Immich treat it the same.
        bold dithers it with no tone curve, which keeps solid blacks (for
        drawings such as anime). Called outside _operation_lock; only sending
        it to the screen takes the lock, and that is skipped if the screen is
        busy. The picture is saved either way.
        """
        image = prepare_uploaded_picture(data)
        busy_light.acquire()
        try:
            photo_path = self.file_manager.get_new_file_path(SAVE_PATH, ORIGINAL_CAPTURE_EXTENSION)
            photo_id = os.path.splitext(os.path.basename(photo_path))[0]
            processing_settings = dict(self.camera_manager.settings.get("processing", {}))
            if bold:
                processing_settings["tone_curve"] = "none"
            processing_settings["look"] = "Uploaded"
            metadata = {"captured_at": datetime.now(timezone.utc)}
            image.save(photo_path, format="JPEG", quality=FULL_RES_JPEG_QUALITY,
                       exif=ImageProcessor.build_exif_bytes(capture_metadata=metadata))
            resized_image = ImageProcessor.resize_image(image)
            display_buffer, dithered_image = ImageProcessor.dither_to_display_buffer(
                resized_image,
                saturation=processing_settings.get("saturation", 0.6),
                brightness_factor=processing_settings.get("brightness_factor", 1.1),
                color_factor=processing_settings.get("color_factor", 1.4),
                dithering_method=processing_settings.get("dithering_method", "floyd_steinberg"),
                tone_curve=processing_settings.get("tone_curve", DEFAULT_TONE_CURVE),
            )
            dithered_path = os.path.join(PROCESSED_PATH, f"{photo_id}_dithered.png")
            dithered_image.save(dithered_path, format="PNG", exif=ImageProcessor.build_exif_bytes(
                capture_metadata=metadata, processing_settings=processing_settings))
            dither_extras.add(photo_id, resized_image, processing_settings)
            logging.info(f"Uploaded picture saved as photo {photo_id}")
        finally:
            busy_light.release()

        shown = False
        # Don't wait: a photo or a refresh in progress means the screen is busy.
        if not self.eink_display.is_busy() and _operation_lock.acquire(blocking=False):
            try:
                self.update_activity()
                self.eink_display.display_buffer_async(display_buffer)
                shown = True
            finally:
                _operation_lock.release()
        return {
            "success": True,
            "photo_id": photo_id,
            "shown": shown,
            "message": "Picture saved and sent to the screen" if shown
                       else "Picture saved; the screen was busy, so it isn't showing yet",
        }

    def reprocess_photo_api(self, photo_id, processing_settings=None):
        """API-style photo reprocessing."""
        if processing_settings is None:
            processing_settings = self.camera_manager.settings.get("processing", {})

        return ImageProcessor.reprocess_photo_by_id(photo_id, processing_settings)

    def list_photos_api(self):
        """API-style photo listing."""
        return self.file_manager.list_all_photos()

    def get_photo_info_api(self, photo_id):
        """API-style photo info retrieval."""
        return self.file_manager.get_photo_info(photo_id)

    def delete_photo_api(self, photo_id):
        """API-style photo deletion."""
        return self.file_manager.delete_photo(photo_id)

    def reload_settings_api(self):
        """API-style settings reload."""
        return self.camera_manager.reload_settings()

    def apply_settings_api(self, camera_settings=None):
        """API-style settings application."""
        if camera_settings:
            self.camera_manager.apply_camera_settings(camera_settings)
        return {"success": True, "message": "Settings applied"}

    def get_system_status_api(self):
        """API-style system status."""
        import shutil

        try:
            # Get disk usage
            total, used, free = shutil.disk_usage(SAVE_PATH)

            # Count photos
            all_photos = self.list_photos_api()
            original_count = len(all_photos)
            dithered_count = sum(1 for p in all_photos if p["has_dithered"])

            return {
                "success": True,
                "storage": {
                    "total_gb": round(total / (1024**3), 2),
                    "used_gb": round(used / (1024**3), 2),
                    "free_gb": round(free / (1024**3), 2),
                    "usage_percent": round((used / total) * 100, 1)
                },
                "photos": {
                    "original_count": original_count,
                    "dithered_count": dithered_count,
                    "total_count": original_count
                },
                "camera_active": True,
                "display_active": True,
                "diagnostics": get_diagnostics(),
            }
        except Exception as e:
            logging.error(f"Error getting system status: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "Could not get system status"
            }


# Shared camera system and operation lock for both button loop and API
camera_system: Optional[CameraSystem] = None
_operation_lock = threading.Lock()

# FastAPI application exposing hardware control over localhost (lazy initialized)
app = None  # Will be created when API server starts

def _create_fastapi_routes():
    """Create FastAPI app and routes when API server starts."""
    global app
    if not _lazy_import_fastapi():
        return None

    app = FastAPI(title="Reframe Hardware API")
    from fastapi.responses import FileResponse
    import dial

    def find_look(look_id):
        look = next((look for look in dial.LOOKS if look["id"] == look_id), None)
        if look is None:
            raise HTTPException(status_code=404, detail="No such look")
        return look

    def render_look(photo_id, look_id):
        if not photo_id.isdigit():
            raise HTTPException(status_code=404, detail="Photo not found")
        look = find_look(look_id)
        try:
            return look_previews.render(photo_id, look, camera_system.camera_manager.settings.get("processing", {}))
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Photo not found")

    @app.post("/api/capture")
    def api_capture():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        if camera_system.eink_display.is_busy():
            return {"success": False, "error": "display_busy", "message": "Display is refreshing, please wait"}
        with _operation_lock:
            camera_system.update_activity()
            result = camera_system.capture_photo_api()
        return result

    @app.post("/api/display/{photo_id}")
    def api_display(photo_id: str, version: Optional[str] = None):
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        if version and version.startswith("look:"):
            # Rendered before taking the lock, so the shutter isn't held up.
            path = render_look(photo_id, version[len("look:"):])
            Image, _ = _lazy_import_pil()
            with _operation_lock:
                camera_system.update_activity()
                with Image.open(path) as image:
                    healthy = camera_system.eink_display.display_image(image)
            if not healthy:
                return {"success": False, "message": "Display did not respond to refresh"}
            return {"success": True, "photo_id": photo_id, "version_displayed": version,
                    "message": f"Photo {photo_id} displayed successfully"}
        try:
            with _operation_lock:
                camera_system.update_activity()
                result = camera_system.display_photo_api(photo_id, extra=version if version in EXTRAS else None)
            return result
        except Exception as e:
            logging.error(f"Error displaying photo {photo_id}: {e}")
            return {"success": False, "error": str(e), "message": f"Failed to display photo: {str(e)}"}

    @app.post("/api/reprocess/{photo_id}")
    async def api_reprocess(photo_id: str, request: Request):
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        try:
            body: Dict[str, Any] = await request.json()
            processing_settings = body.get("processing_settings") if isinstance(body, dict) else None
        except Exception:
            processing_settings = None
        with _operation_lock:
            result = camera_system.reprocess_photo_api(photo_id, processing_settings)
        return result

    @app.get("/api/photos")
    def api_list_photos():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        camera_system.update_activity()
        try:
            return camera_system.list_photos_api()
        except Exception as e:
            logging.warning(f"Error listing photos (may be mid-processing): {e}")
            return []  # Return empty list; dashboard will retry

    @app.get("/api/photos/{photo_id}")
    def api_get_photo(photo_id: str):
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        try:
            info = camera_system.get_photo_info_api(photo_id)
            if not info:
                raise HTTPException(status_code=404, detail="Photo not found")
            return info
        except HTTPException:
            raise
        except Exception as e:
            logging.warning(f"Error getting photo info for {photo_id}: {e}")
            raise HTTPException(status_code=404, detail="Photo not found or being processed")

    @app.get("/api/photos/{photo_id}/looks/{look_id}")
    def api_photo_look(photo_id: str, look_id: str):
        """The photo in one of the dial's looks (see LookPreviews)."""
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        return FileResponse(render_look(photo_id, look_id), media_type="image/png")

    @app.get("/api/looks")
    def api_looks():
        """The dial's looks and the one picked for the next photo."""
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        current = dial_control.current_look() if dial_control else None
        return {
            "enabled": current is not None,
            "current": current["id"] if current else None,
            "looks": [{"id": look["id"], "name": look["name"], "ev": look["ev"],
                       "led": "#%02x%02x%02x" % tuple(look["led"])} for look in dial.LOOKS],
        }

    @app.post("/api/looks/{look_id}")
    def api_choose_look(look_id: str):
        """Pick the look for the next photo from the dashboard, as turning the dial does."""
        if camera_system is None or dial_control is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        look = find_look(look_id)
        if not dial_control.enabled():
            raise HTTPException(status_code=409, detail="The dial is switched off in settings")
        dial_control.choose(look_id)
        camera_system.update_activity()
        return {"success": True, "current": look["id"], "message": f"{look['name']}, from the next photo"}

    @app.post("/api/upload")
    async def api_upload(request: Request, bold: bool = False):
        """Save a picture sent from the dashboard (the raw file as the body)."""
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        data = await request.body()
        import asyncio
        try:
            # Off the event loop, and outside _operation_lock until it reaches the screen.
            return await asyncio.to_thread(camera_system.upload_picture_api, data, bold)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/photos/{photo_id}")
    def api_delete_photo(photo_id: str):
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        with _operation_lock:
            return camera_system.delete_photo_api(photo_id)

    @app.post("/api/settings/reload")
    def api_reload_settings():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        with _operation_lock:
            result = camera_system.reload_settings_api()
            # Restart timeout monitor if settings changed
            camera_system.stop_timeout_monitor()
            camera_system.start_timeout_monitor()
            return result

    @app.post("/api/settings/apply")
    async def api_apply_settings(request: Request):
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        try:
            body: Dict[str, Any] = await request.json()
            camera_settings = body.get("camera_settings") if isinstance(body, dict) else None
        except Exception:
            camera_settings = None
        with _operation_lock:
            return camera_system.apply_settings_api(camera_settings)

    @app.get("/api/status")
    def api_status():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        try:
            return camera_system.get_system_status_api()
        except Exception as e:
            logging.warning(f"Error getting system status: {e}")
            return {"success": False, "error": str(e), "message": "Could not get system status"}

    @app.get("/api/dashboard/access")
    def api_dashboard_access():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        return camera_system.get_dashboard_access_api()

    @app.post("/api/dashboard/qr")
    def api_dashboard_qr():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        with _operation_lock:
            return camera_system.display_dashboard_qr_api()

    @app.post("/api/timeout/reset")
    def api_reset_timeout():
        """Reset the timeout timer (extend the timeout period)."""
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")

        camera_system.update_activity()
        return {"status": "success", "message": "Timeout timer reset"}

    @app.get("/api/timeout/status")
    def api_get_timeout_status():
        """Get current timeout status and remaining time."""
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")

        timeout_enabled = camera_system.camera_manager.is_timeout_enabled()
        timeout_minutes = camera_system.camera_manager.get_timeout_minutes()

        if timeout_enabled:
            elapsed = camera_system.camera_manager.get_inactivity_seconds()
            remaining_seconds = max(0, (timeout_minutes * 60) - elapsed)
            remaining_minutes = remaining_seconds / 60
        else:
            remaining_seconds = None
            remaining_minutes = None

        return {
            "timeout_enabled": timeout_enabled,
            "timeout_minutes": timeout_minutes,
            "remaining_seconds": remaining_seconds,
            "remaining_minutes": remaining_minutes,
            "last_activity": time.time() - camera_system.camera_manager.get_inactivity_seconds()
        }

    @app.post("/api/display/clear")
    def api_clear_display():
        global camera_system
        if camera_system is None:
            raise HTTPException(status_code=503, detail="Camera system not initialized")
        with _operation_lock:
            return camera_system.eink_display.clear_display()

    return app


def _start_api_server_in_background(host: str = "127.0.0.1", port: int = 8077):

    app = _create_fastapi_routes()
    if app is None:
        logging.warning("FastAPI/uvicorn not available; hardware API will not be started")
        return
    def _run():
        try:
            uvicorn.run(app, host=host, port=port, log_level="warning")
        except Exception as e:
            logging.error(f"Failed to start API server: {e}")
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()


def main():
    global camera_system, dial_control

    busy_light.start()
    startup_settings_path = os.path.join(BASE_PATH, "settings.json")
    startup_display = EInkDisplay(startup_settings_path)
    if _auto_display_enabled(startup_settings_path):
        startup_display.prepare_async()

    # Python/Picamera2 imports happen before this point, overlapping the cold
    # boot wait for the camera subdevice. HDR is still applied before the
    # Picamera2 constructor opens the camera.
    _enable_camera_hdr()
    try:
        camera_system = CameraSystem(eink_display=startup_display)
    except Exception as error:
        if _is_camera_init_error(error):
            _show_camera_error_once_per_boot(startup_display)
        raise
    try:
        os.remove(os.path.join(RUNTIME_PATH, "camera_error_boot_id"))
    except OSError:
        pass
    logging.info("Camera system initialized")
    import dial
    dial_control = dial.Dial(
        os.path.join(RUNTIME_PATH, "dial_look.json"),
        lambda: camera_system.camera_manager.settings,
        camera_system.camera_manager.set_ev_offset,
        camera_system.update_activity,
    )
    # The saved look's exposure applies to the startup photo too.
    camera_system.camera_manager.set_ev_offset(dial_control.current_ev())
    dither_extras.start(lambda: camera_system.camera_manager.settings.get("processing", {}))
    battery_monitor.start()
    capture_on_startup = camera_system.camera_manager.settings.get("system", {}).get("capture_on_startup", True)
    startup_status = "Camera ready"
    try:
        if capture_on_startup:
            logging.info("Taking startup photo...")
            startup_status = "Camera initialized; startup capture failed"
            with _operation_lock:
                result = camera_system.capture_photo_api(fast_mode=True, backfill_on_clock_sync=True)

            if result.get("success"):
                logging.info("Startup photo captured: %s", result.get("photo_id", "unknown"))
                if camera_system.camera_manager.settings.get("display", {}).get("auto_display", True):
                    logging.info("Startup photo sent to display")
                logging.info("System ready")
                startup_status = "Startup photo dispatched"
            else:
                logging.warning("Failed to capture startup photo: %s", result.get("message", "unknown error"))
        else:
            logging.info("Startup photo skipped (capture_on_startup is disabled)")
            startup_status = "Camera ready (startup capture disabled)"

        camera_system.update_activity()
        camera_system.start_timeout_monitor_deferred()
    except Exception as e:
        logging.error("Error during startup: %s", e)
    finally:
        # reframe.service is Type=notify. Dashboard startup waits for this, but
        # does not wait for the e-ink panel's long physical refresh.
        _notify_systemd_ready(startup_status)
    dial_control.start()

    # ═══════════════════════════════════════════════════════════════
    # HARDWARE: Button — PiSugar 3 via I2C
    # The PiSugar 3 exposes a button register at I2C address 0x57.
    # This is a direct hardware read (no PiSugar library needed).
    # To use a different button/trigger, replace is_power_button_pressed().
    # Long press (≥2s) is ignored here — PiSugar handles shutdown natively.
    # See: https://github.com/PiSugar/PiSugar/wiki/PiSugar-3-I2C-Datasheet
    # ═══════════════════════════════════════════════════════════════
    I2C_ADDRESS = 0x57
    BUTTON_REGISTER = 0x02
    import smbus2
    bus = smbus2.SMBus(1)
    button_read_healthy = None
    last_button_error_log = 0.0

    def is_power_button_pressed():
        nonlocal button_read_healthy, last_button_error_log
        try:
            reg_val = bus.read_byte_data(I2C_ADDRESS, BUTTON_REGISTER)
            if button_read_healthy is not True:
                if button_read_healthy is False:
                    logging.info("Shutter button I2C connection recovered")
                    update_diagnostics(
                        "button",
                        activity="Shutter button connection recovered",
                    )
            button_read_healthy = True
            return bool(reg_val & 0x01)  # Check the least significant bit
        except Exception as e:
            now = time.monotonic()
            if button_read_healthy is not False:
                update_diagnostics(
                    "button",
                    "Shutter button is not responding. Check the PiSugar connection and I2C.",
                    "Shutter button stopped responding",
                )
            if button_read_healthy is not False or now - last_button_error_log >= 60:
                logging.error("Failed to read shutter button over I2C: %s", e)
                last_button_error_log = now
            button_read_healthy = False
            return False

    prev_state = False
    button_press_start_time = None
    LONG_PRESS_THRESHOLD = 2.0  # 2 seconds threshold for long press

    # Start API server in background
    try:
        port = int(os.environ.get("REFRAME_API_PORT", "8077"))
    except Exception:
        port = 8077
    _start_api_server_in_background(host="127.0.0.1", port=port)
    camera_system.start_dashboard_qr_monitor()

    logging.info("System initialized. API server running. Waiting for button press to capture photo...")
    logging.info(f"Button protection: Long press (>={LONG_PRESS_THRESHOLD}s) will not trigger photo capture")

    try:
        while True:
            current_state = is_power_button_pressed()

            # Button press started
            if current_state and not prev_state:
                button_press_start_time = time.monotonic()
                logging.info("Button pressed - monitoring for long press protection...")
                update_diagnostics(activity="Button press detected")

            # Button released
            elif not current_state and prev_state:
                if button_press_start_time is not None:
                    press_duration = time.monotonic() - button_press_start_time

                    if press_duration < LONG_PRESS_THRESHOLD:
                        # Block captures while display is mid-refresh to avoid
                        # invisible captures with no visual feedback
                        if camera_system.eink_display.is_busy():
                            logging.info(f"Short press detected ({press_duration:.1f}s) - display busy, ignoring")
                            update_diagnostics(
                                activity="Button press ignored while the display was refreshing",
                            )
                        else:
                            logging.info(f"Short press detected ({press_duration:.1f}s) - capturing photo...")
                            with _operation_lock:
                                result = camera_system.capture_photo_api()
                            if result.get("success"):
                                logging.info("Photo captured%s.", " and sent to display" if camera_system.camera_manager.settings.get("display", {}).get("auto_display", True) else "")
                            else:
                                logging.error("Capture failed: %s", result.get("message", "unknown error"))
                    else:
                        logging.info(f"Long press detected ({press_duration:.1f}s) - ignoring for photo capture")
                        update_diagnostics(
                            activity="Long press detected; no photo capture was requested",
                        )

                    button_press_start_time = None

            prev_state = current_state
            sleep(BUTTON_POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        logging.info("Program interrupted by user. Exiting...")
    finally:
        bus.close()
        try:
            # Stop timeout monitor and put display to sleep if initialized inside CameraSystem
            if camera_system:
                camera_system.stop_timeout_monitor()
                camera_system.stop_dashboard_qr_monitor()
                if camera_system.eink_display:
                    camera_system.eink_display.sleep()
        except Exception:
            pass


def demo_api_usage():
    """Demonstrate the new API-style functionality."""
    print("Initializing Camera System...")
    camera_system = CameraSystem()

    print("\n=== System Status ===")
    status = camera_system.get_system_status_api()
    print(f"Storage: {status['storage']['free_gb']}GB free")
    print(f"Photos: {status['photos']['total_count']} total")

    print("\n=== Capturing Photo ===")
    capture_result = camera_system.capture_photo_api()
    if capture_result["success"]:
        photo_id = capture_result["photo_id"]
        print(f"Captured photo: {photo_id}")

        print("\n=== Reprocessing with Different Settings ===")
        new_settings = {
            "dithering_method": "knoll",
            "saturation": 0.8
        }
        reprocess_result = camera_system.reprocess_photo_api(photo_id, new_settings)
        print(f"Reprocessing result: {reprocess_result['success']}")

        print("\n=== Displaying Photo ===")
        display_result = camera_system.display_photo_api(photo_id)
        print(f"Display result: {display_result['success']}")

    print("\n=== Listing All Photos ===")
    photos = camera_system.list_photos_api()
    print(f"Found {len(photos)} photos")
    for photo in photos[:3]:  # Show first 3
        print(f"  {photo['id']}: {photo['filename']} ({'dithered' if photo['has_dithered'] else 'original only'})")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        # Run the API demo
        try:
            demo_api_usage()
        except KeyboardInterrupt:
            print("\nDemo interrupted. Exiting...")
        except Exception as e:
            print(f"Demo error: {e}")
    else:
        # Run the original main loop
        try:
            main()
        except KeyboardInterrupt:
            logging.info("Program interrupted. Exiting...")
            epd4in0e.epdconfig.module_exit(cleanup=True)
        except Exception as error:
            logging.exception("Camera service stopped unexpectedly")
            record_service_failure(error)
            raise
