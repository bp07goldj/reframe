"""Rotary dial that picks a look for the next photo.

Hardware: Pimoroni RGB Encoder Breakout (PIM522) on I2C bus 1 at 0x0F, shared
with the PiSugar 3. INT is not wired, so the dial is polled. Clockwise counts up.

Turning steps through LOOKS, one look per click, wrapping at either end. The
knob's LED shows the look's colour while turning and for LED_ON_SECONDS after
the last click, then goes dark. The look is kept in .runtime/dial_look.json so
it survives a restart. Nothing here runs unless settings dial.enabled is true,
and nothing here is on the shutter path: capture only reads current_look().
The dashboard can also pick the look (choose()); the last one picked wins.
"""
import json
import logging
import os
import threading
import time

I2C_ADDRESS = 0x0F
POLL_SECONDS = 0.05
LED_ON_SECONDS = 3.0
RETRY_SECONDS = 10.0
# Encoder and LED pins on the breakout's IO expander (from Pimoroni's example).
ENC_A, ENC_B, ENC_C = 12, 3, 11
LED_R, LED_G, LED_B = 1, 7, 2
LED_PERIOD = 510  # PWM period; colour values 0-255 give half brightness

# Each look: processing settings that replace the dashboard's for the next
# photo, and an exposure change in EV added to the dashboard's.
LOOKS = (
    {"id": "standard", "name": "Standard", "led": (255, 255, 255), "processing": {}, "ev": 0},
    {"id": "punchy", "name": "Punchy", "led": (255, 0, 0),
     "processing": {"tone_curve": "s_curve_strong", "color_factor": 1.5}, "ev": 0},
    {"id": "bright", "name": "Bright +1", "led": (255, 160, 0), "processing": {}, "ev": 1},
    # Atkinson error diffusion: cleaner, sparser dots. Floyd-Steinberg until
    # Numba has loaded (15-25 s after power-on).
    {"id": "crisp", "name": "Crisp", "led": (0, 255, 255),
     "processing": {"dithering_method": "atkinson", "tone_curve": "s_curve_gentle"}, "ev": 0},
    {"id": "bw", "name": "Black and white", "led": (40, 40, 40),
     "processing": {"tone_curve": "s_curve_strong", "mono": True, "inks": ["black", "white"]}, "ev": 0},
    {"id": "warm_negative", "name": "Warm negative", "led": (255, 60, 0),
     "processing": {"color_factor": 1.0, "grade": {"gains": (1.12, 1.02, 0.82), "lift": 26}}, "ev": 0},
    {"id": "slide", "name": "Slide film", "led": (255, 0, 160),
     "processing": {"color_factor": 1.5, "tone_curve": "s_curve_strong",
                    "grade": {"gains": (0.98, 1.0, 1.04), "black": 12}}, "ev": 0},
    # The effects the camera already saves as extras (effects.py).
    {"id": "vignette", "name": "Vignette", "led": (0, 255, 0), "processing": {"effect": "vignette"}, "ev": 0},
    {"id": "rgb_split", "name": "RGB split", "led": (0, 0, 255), "processing": {"effect": "rgb_split"}, "ev": 0},
    {"id": "pixel_sort", "name": "Pixel sort", "led": (0, 90, 255), "processing": {"effect": "pixel_sort"}, "ev": 0},
    {"id": "melting", "name": "Melting", "led": (120, 0, 255), "processing": {"effect": "melting"}, "ev": 0},
    {"id": "matrix", "name": "Matrix", "led": (0, 50, 0),
     "processing": {"effect": "matrix", "inks": ["black", "white", "green"]}, "ev": 0},
)


class Dial:
    def __init__(self, state_path, get_settings, set_ev_offset, on_activity):
        self._state_path = state_path
        self._get_settings = get_settings
        self._set_ev_offset = set_ev_offset
        self._on_activity = on_activity
        self._index = self._load_index()
        self._ioe = None
        self._enabled = False
        self._chosen = False  # a look picked on the dashboard, for the LED

    def enabled(self):
        return self._get_settings().get("dial", {}).get("enabled") is True

    def current_look(self):
        """The look for the next photo, or None when the dial is off."""
        return LOOKS[self._index] if self.enabled() else None

    def current_ev(self):
        look = self.current_look()
        return look["ev"] if look else 0

    def choose(self, look_id):
        """Pick a look from the dashboard. The last one picked wins, whether by
        dial or dashboard. Only the dial thread talks to the knob, so it
        lights the LED."""
        self._index = next(i for i, look in enumerate(LOOKS) if look["id"] == look_id)
        self._set_ev_offset(LOOKS[self._index]["ev"])
        self._save_index()
        self._chosen = True

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="dial").start()

    def _load_index(self):
        try:
            with open(self._state_path) as f:
                look_id = json.load(f).get("look")
            return next(i for i, look in enumerate(LOOKS) if look["id"] == look_id)
        except (OSError, ValueError, StopIteration, AttributeError):
            return 0

    def _save_index(self):
        tmp = self._state_path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump({"look": LOOKS[self._index]["id"]}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._state_path)
        except OSError as e:
            logging.warning("Could not save the dial look: %s", e)

    def _connect(self):
        import ioexpander as io
        ioe = io.IOE(i2c_addr=I2C_ADDRESS)
        ioe.enable_interrupt_out(pin_swap=True)
        ioe.setup_rotary_encoder(1, ENC_A, ENC_B, pin_c=ENC_C)
        ioe.set_pwm_period(LED_PERIOD)
        ioe.set_pwm_control(divider=2)
        for pin in (LED_R, LED_G, LED_B):
            ioe.set_mode(pin, io.PWM, invert=True)
        return ioe

    def _led(self, rgb):
        for pin, value in zip((LED_R, LED_G, LED_B), rgb):
            self._ioe.output(pin, value)

    def _run(self):
        last_count = None
        last_turn = None  # monotonic time of the last click while the LED is lit
        error_logged = False
        while True:
            try:
                enabled = self.enabled()
                if enabled != self._enabled:
                    self._enabled = enabled
                    self._set_ev_offset(self.current_ev())
                    logging.info("Dial %s", "on: look %s" % LOOKS[self._index]["name"] if enabled else "off")
                    if not enabled and self._ioe is not None:
                        self._led((0, 0, 0))
                        last_turn = None
                if not enabled:
                    time.sleep(1)
                    continue
                if self._ioe is None:
                    self._ioe = self._connect()
                    last_count = self._ioe.read_rotary_encoder(1)
                    self._led((0, 0, 0))
                    logging.info("Dial connected")
                    error_logged = False

                if self._chosen:
                    self._chosen = False
                    last_turn = time.monotonic()
                    self._led(LOOKS[self._index]["led"])
                count = self._ioe.read_rotary_encoder(1)
                if count != last_count:
                    self._index = (self._index + count - last_count) % len(LOOKS)
                    last_count = count
                    last_turn = time.monotonic()
                    look = LOOKS[self._index]
                    self._led(look["led"])
                    self._set_ev_offset(look["ev"])
                    self._on_activity()
                    logging.info("Dial look: %s", look["name"])
                elif last_turn is not None and time.monotonic() - last_turn >= LED_ON_SECONDS:
                    self._led((0, 0, 0))
                    last_turn = None
                    self._save_index()
                time.sleep(POLL_SECONDS)
            except Exception as e:
                if not error_logged:
                    logging.error("Dial not responding (I2C 0x0F): %s", e)
                    error_logged = True
                self._ioe = None
                if last_turn is not None:
                    self._save_index()
                    last_turn = None
                time.sleep(RETRY_SECONDS)
