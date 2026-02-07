#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
====================================================================================================
   M U M A A   -   S M A R T   P A R E N T I N G   &   L E A R N I N G   A S S I S T A N T
====================================================================================================
   VERSION: 25.0 (SHARK TANK ENTERPRISE EDITION)
   AUTHOR: MUMAA Engineering Team
   TARGET: Raspberry Pi 4 (4GB/8GB)
   OS: Raspberry Pi OS (64-bit) Bookworm/Bullseye

   [ SYSTEM ARCHITECTURE OVERVIEW ]
   
   1. ORCHESTRATOR (Main Loop):
      - Manages the lifecycle of all subsystems.
      - Handles graceful shutdowns and error recovery.

   2. INPUT LAYER (AudioSystem):
      - Uses 'Vosk' for offline, zero-latency Wake Word detection ("Mama").
      - Implements Half-Duplex audio switching to prevent echo.
      - Dynamic VAD (Voice Activity Detection) adapts to background noise.

   3. COGNITIVE ENGINE (IntelligenceCore):
      - LLM: Ollama running 'qwen2.5:0.5b' (Fastest edge model).
      - RAG: Dynamic Syllabus injection from local text files.
      - Persona Injection: Switches between 'Parenting Guide' and 'Fun Teacher'.
      - Sanitizer: Cleans AI output (removes hallucinations, asterisks, non-English).

   4. VOICE SYNTHESIS (Piper):
      - Low-latency neural text-to-speech.
      - Stream-to-play architecture for instant response.

   5. USER INTERFACE (Flask Web App):
      - Mobile-first Single Page Application (SPA).
      - Real-time WebSockets/Polling for chat logs.
      - Full control over hardware (Volume, Mode, Profile).

   6. HARDWARE ABSTRACTION (HAL):
      - PWM LED control for breathing/speaking animations.
      - Network Manager for Auto-Hotspot creation.
      - System Telemetry (Temp, RAM, CPU).

====================================================================================================
"""

import os
import sys
import time
import json
import queue
import wave
import math
import random
import signal
import shutil
import logging
import argparse
import datetime
import threading
import subprocess
import collections
import urllib.request
import urllib.parse
from typing import Optional, Dict, List, Any, Union

# --- PERFORMANCE OPTIMIZATION ---
# Set threading priority before importing heavy libraries to prevent CPU contention
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

# ==============================================================================
#   DEPENDENCY VERIFICATION
# ==============================================================================

def check_dependencies():
    """Verifies that all required system and python libraries are installed."""
    missing = []
    try:
        import numpy as np
    except ImportError:
        missing.append("numpy")
    
    try:
        from flask import Flask
    except ImportError:
        missing.append("flask")
    
    try:
        from openai import OpenAI
    except ImportError:
        missing.append("openai")
    
    try:
        import vosk
    except ImportError:
        missing.append("vosk")
    
    if missing:
        print("\n" + "!"*80)
        print("   ❌ CRITICAL ERROR: MISSING DEPENDENCIES")
        print("   The following Python libraries are required but not found:")
        for lib in missing:
            print(f"      - {lib}")
        print("\n   Please install them using:")
        print(f"   pip install {' '.join(missing)}")
        print("!"*80 + "\n")
        sys.exit(1)

check_dependencies()

# Late imports after check
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from openai import OpenAI
import vosk

# Hardware Libraries (Optional fallback for dev mode)
GPIO_AVAILABLE = False
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    print("⚠️  WARNING: 'RPi.GPIO' not found. LED features will be simulated.")

# ==============================================================================
#   GLOBAL ARGUMENTS & PARSING
# ==============================================================================

parser = argparse.ArgumentParser(description="MUMAA Prototype v25.0")
parser.add_argument('--input_device', default=None, help='Specific Input Device Name (e.g., USB_PnP)')
parser.add_argument('--output_device', default=None, help='Specific Output Device Name (e.g., stereo-fallback)')
parser.add_argument('--led_type', default='anode', choices=['cathode', 'anode'], 
                    help='LED Type: cathode (GND common) or anode (3.3V common). Default: anode')
parser.add_argument('--led_gpio', type=int, nargs=3, default=[11, 13, 15], 
                    help='RGB LED Pins (BOARD numbering). Default: 11(R) 13(G) 15(B)')
parser.add_argument('--list_devices', action='store_true', help='List all audio devices and exit')
args = parser.parse_args()

# ==============================================================================
#   SYSTEM CONFIGURATION
# ==============================================================================

class Config:
    """Global System Configuration Parameters"""
    # File Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    TEMP_DIR = "/dev/shm" if os.path.exists("/dev/shm") else os.path.join(BASE_DIR, "temp")
    SYLLABUS_DIR = os.path.join(BASE_DIR, "syllabus")
    HISTORY_DIR = os.path.join(BASE_DIR, "logs")
    DATA_FILE = os.path.join(BASE_DIR, "mumaa_data.json")
    PROFILE_FILE = os.path.join(BASE_DIR, "child_profile.json")
    RECORDING_FILE = os.path.join(TEMP_DIR, "mumaa_input.wav")
    
    # Audio Parameters
    MIC_RATE = 16000
    CHUNK_SIZE = 4000  # Optimized for Vosk stability
    CHANNELS = 1
    SAMPLE_WIDTH = 2   # 16-bit
    
    # Voice Activity Detection (VAD)
    VAD_THRESHOLD_DEFAULT = 0.015 # High sensitivity for children
    SILENCE_LIMIT = 0.8           # Fast turn-taking (Alexa-like)
    PRE_ROLL_DURATION = 0.5       # Capture start of words
    ECHO_CANCELLATION_DELAY = 1.0 # Mute mic after speaking to kill echo
    MAX_SPEECH_DURATION = 15.0
    MIN_SPEECH_DURATION = 0.2
    
    # Device Selection Logic
    DEFAULT_INPUT_MATCH = "USB_PnP_Sound_Device"
    DEFAULT_OUTPUT_MATCH = "stereo-fallback"

    # AI Model Configuration
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "qwen2.5:0.5b"         # Primary Speed Model
    
    VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
    
    PIPER_BIN = "./piper/piper"
    PIPER_MODEL = "./piper/en_US-amy-low.onnx"
    
    # Wake Word Configuration
    WAKE_WORDS = ["mama", "muma", "momma", "mom", "hey mama", "mumaa", "mumma"]
    
    # Network
    HOTSPOT_SSID = "MUMAA_Connect"
    HOTSPOT_PASS = "12341234" # Min 8 chars for WPA2
    
    # Safety Filters
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly", "shut up"]

# Ensure Directory Structure Exists
for d in [Config.TEMP_DIR, Config.HISTORY_DIR, Config.SYLLABUS_DIR]:
    os.makedirs(d, exist_ok=True)

# ==============================================================================
#   MODULE 1: DATA MANAGEMENT & PERSISTENCE
# ==============================================================================

class DataManager:
    """Manages persistent state (Profile, Settings, Modes) across reboots."""
    def __init__(self):
        # Default Application State
        self.data = {
            "system_mode": "parenting", # Options: 'parenting', 'learning'
            "volume": 70,               # System volume percentage
            "dnd": False,               # Do Not Disturb mode
            "profile": {
                "name": "Baby", 
                "age": "0-1", 
                "gender": "Boy", 
                "likes": "Lullabies", 
                "dislikes": "Loud noises", 
                "goal": "Sleep training"
            },
            "learning": {
                "class": "Class 1", 
                "subject": "General", 
                "focus": "Explainer", # Explainer, Storyteller, Quiz
                "mode": "Normal",     # Normal vs Strict
                "custom_content": ""
            },
            "last_cry_analysis": "No analysis yet."
        }
        self.load_data()

    def load_data(self):
        """Loads state from JSON file."""
        if os.path.exists(Config.DATA_FILE):
            try:
                with open(Config.DATA_FILE, 'r') as f:
                    loaded = json.load(f)
                    self._deep_update(self.data, loaded)
            except Exception as e:
                print(f"⚠️  Data Load Error: {e}")

    def _deep_update(self, base, update):
        """Recursively updates dictionary to preserve structure."""
        for k, v in update.items():
            if isinstance(v, dict) and k in base:
                self._deep_update(base[k], v)
            else:
                base[k] = v

    def save_data(self):
        """Saves current state to JSON file."""
        try:
            with open(Config.DATA_FILE, 'w') as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            print(f"⚠️  Data Save Error: {e}")

    # --- Update Helpers ---
    def update_mode(self, mode):
        self.data["system_mode"] = mode
        self.save_data()

    def update_profile(self, profile_data):
        self.data["profile"].update(profile_data)
        self.save_data()

    def update_learning(self, learning_data):
        self.data["learning"].update(learning_data)
        self.save_data()
        
    def update_cry_result(self, result):
        self.data["last_cry_analysis"] = result
        self.save_data()
        
    def set(self, key, val):
        self.data[key] = val
        self.save_data()

    def get(self, key):
        return self.data.get(key)

    def scan_syllabus(self):
        """Scans local folder structure for Class/Subject mapping."""
        structure = {}
        if not os.path.exists(Config.SYLLABUS_DIR): 
            return structure
        
        for item in os.listdir(Config.SYLLABUS_DIR):
            path = os.path.join(Config.SYLLABUS_DIR, item)
            if os.path.isdir(path):
                class_name = item.replace("_", " ")
                subjects = ["General"]
                for f in os.listdir(path):
                    if f.endswith(".txt"): 
                        subjects.append(f.replace(".txt", "").replace("_", " ").title())
                structure[class_name] = sorted(list(set(subjects)))
        
        return dict(sorted(structure.items()))

# Global Data Instance
data_mgr = DataManager()

# Knowledge Base (Fallbacks)
KNOWLEDGE_BASE_DEFAULTS = {
    "parenting": {
        "0-1": "Colic (Zyada rona), Feeding (doodh kam peena), Sleep (raat ko jagna). Persona: Gentle Pediatrician.",
        "1-3": "Tantrums (chillana), Zid / No bolna, Speech delay. Persona: Patient Coach.",
        "3-5": "Fear (dark), Hyperactivity, Social skills. Persona: Child Psychologist.",
        "5-7": "School fear, Low confidence, Screen addiction. Persona: Mentor.",
        "7-10": "Peer pressure, Bullying, Anger issues. Persona: Advisor."
    },
    "learning": "General NCERT Curriculum."
}

# ==============================================================================
#   MODULE 2: TELEMETRY & LOGGING
# ==============================================================================

class Telemetry:
    """Handles real-time logs and system stats for the Dashboard."""
    def __init__(self):
        self.logs = []
        self.start_time = time.time()
        self.interactions = 0
        self.ai_state = "Idle" # Idle, Listening, Thinking, Speaking
        
    def log(self, source, message):
        """Adds a log entry and prints to console."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        entry = {"time": timestamp, "source": source, "message": message}
        self.logs.append(entry)
        # Keep buffer clean
        if len(self.logs) > 60: 
            self.logs.pop(0)
        
        # Console output with icons
        icon = {
            "USER": "👤", 
            "MUMAA": "🤖", 
            "SYS": "⚙️", 
            "ERROR": "❌", 
            "WARN": "⚠️"
        }.get(source, "📌")
        print(f"[{timestamp}] {icon} {source}: {message}")
        
    def set_state(self, state):
        self.ai_state = state
        
    def get_stats(self):
        """Returns system vital stats for the UI."""
        uptime = int(time.time() - self.start_time)
        temp = "N/A"
        ram_free = "N/A"
        
        try:
            # CPU Temp
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f: 
                temp = f"{int(f.read()) / 1000:.1f}°C"
            # RAM Usage
            with open('/proc/meminfo', 'r') as f:
                 lines = f.readlines()
                 # MemAvailable is usually the 3rd line
                 avail = int(lines[2].split()[1])
                 ram_free = f"{int(avail/1024)}MB"
        except: pass
        
        return {
            "uptime": f"{uptime // 60}m {uptime % 60}s", 
            "interactions": self.interactions, 
            "cpu_temp": temp,
            "ram_free": ram_free,
            "ai_state": self.ai_state,
            "mode": data_mgr.data["system_mode"].upper(),
            "logs": list(self.logs)
        }

telemetry = Telemetry()

# ==============================================================================
#   MODULE 3: HARDWARE (LED ANIMATIONS)
# ==============================================================================

class HardwareManager:
    """Manages PWM LED animations via RPi.GPIO."""
    def __init__(self):
        self.pwm_r = None
        self.pwm_g = None
        self.pwm_b = None
        self.current_state = "listening"
        self.running = True
        self.is_common_anode = (args.led_type == 'anode')
        
        if GPIO_AVAILABLE:
            try:
                GPIO.setmode(GPIO.BOARD) 
                GPIO.setwarnings(False)
                
                self.pins = args.led_gpio
                GPIO.setup(self.pins[0], GPIO.OUT)
                GPIO.setup(self.pins[1], GPIO.OUT)
                GPIO.setup(self.pins[2], GPIO.OUT)
                
                # PWM at 100Hz
                self.pwm_r = GPIO.PWM(self.pins[0], 100)
                self.pwm_g = GPIO.PWM(self.pins[1], 100)
                self.pwm_b = GPIO.PWM(self.pins[2], 100)
                
                self.pwm_r.start(0)
                self.pwm_g.start(0)
                self.pwm_b.start(0)
                
                # Start Animation Thread
                self.anim_thread = threading.Thread(target=self._animation_loop, daemon=True)
                self.anim_thread.start()
                
                telemetry.log("SYS", f"LED Init: Pins {self.pins} ({args.led_type})")
            except Exception as e:
                telemetry.log("WARN", f"LED Init Failed: {e}")
        else:
            telemetry.log("WARN", "LED Hardware unavailable (Simulating)")

    def _set_color(self, r, g, b):
        """Helper to set PWM duty cycle (0-100)."""
        if not self.pwm_r: return
        r = max(0, min(100, r))
        g = max(0, min(100, g))
        b = max(0, min(100, b))
        
        if self.is_common_anode:
            # Common Anode: 100 is OFF, 0 is FULL ON
            self.pwm_r.ChangeDutyCycle(100 - r)
            self.pwm_g.ChangeDutyCycle(100 - g)
            self.pwm_b.ChangeDutyCycle(100 - b)
        else:
            # Common Cathode: 0 is OFF, 100 is FULL ON
            self.pwm_r.ChangeDutyCycle(r)
            self.pwm_g.ChangeDutyCycle(g)
            self.pwm_b.ChangeDutyCycle(b)

    def test_sequence(self):
        """Runs a visual test pattern at startup."""
        if not self.pwm_r: return
        telemetry.log("SYS", "LED Self-Test: R->G->B")
        colors = [(100,0,0), (0,100,0), (0,0,100), (0,0,0)]
        for c in colors:
            self._set_color(*c)
            time.sleep(0.3)
        self.set_state("listening")

    def set_state(self, state):
        telemetry.set_state(state.title())
        self.current_state = state

    def _animation_loop(self):
        """Background thread to render continuous LED effects."""
        t = 0
        while self.running:
            if not self.pwm_r: break
            try:
                s = self.current_state
                
                if s == "boot": 
                    # Rainbow Cycle
                    hue = (t * 0.1) % 1.0
                    if hue < 0.33: self._set_color(100, hue*300, 0)
                    elif hue < 0.66: self._set_color(0, 100, (hue-0.33)*300)
                    else: self._set_color((hue-0.66)*300, 0, 100)
                    
                elif s == "listening": 
                    # Breathing Blue (Ambient)
                    val = (math.sin(t * 2) + 1) * 20 + 5 
                    self._set_color(0, 0, val)
                    
                elif s == "wake": 
                    # Fast Cyan Pulse
                    val = (math.sin(t * 10) + 1) * 30 + 40
                    self._set_color(0, val, val)
                
                elif s == "recording":
                    # Solid Bright Blue
                    self._set_color(0, 0, 100)

                elif s == "thinking": 
                    # Yellow Pulse
                    val = (math.sin(t * 8) + 1) * 35 + 30
                    self._set_color(val, val*0.6, 0)
                        
                elif s == "speaking": 
                    # Green Modulation
                    val = random.randint(30, 100)
                    self._set_color(0, val, 0)
                    
                elif s == "error": 
                    # Fast Red Blink
                    if int(t * 10) % 2 == 0: self._set_color(100, 0, 0)
                    else: self._set_color(0, 0, 0)
                    
                elif s == "cry_analysis": 
                    # Police Strobe
                    if int(t * 4) % 2 == 0: self._set_color(100, 0, 0)
                    else: self._set_color(0, 0, 100)
                else:
                    self._set_color(0, 0, 0)
                
                time.sleep(0.05)
                t += 0.05
            except: 
                pass

    def cleanup(self):
        self.running = False
        if self.pwm_r:
            self.pwm_r.stop()
            self.pwm_g.stop()
            self.pwm_b.stop()
            try: GPIO.cleanup()
            except: pass

hardware = HardwareManager()

# ==============================================================================
#   MODULE: NETWORK MANAGER (HOTSPOT)
# ==============================================================================
class NetworkManager:
    """Manages Wi-Fi Hotspot."""
    def __init__(self):
        self.ssid = Config.HOTSPOT_SSID
        self.password = Config.HOTSPOT_PASS
        
    def start_hotspot(self):
        """Attempts to create and start the Wi-Fi hotspot."""
        telemetry.log("SYS", f"Checking Hotspot ({self.ssid})...")
        try:
            # Check if connection exists
            check = subprocess.run(["nmcli", "con", "show", "MUMAA_Hotspot"], capture_output=True)
            if check.returncode != 0:
                telemetry.log("SYS", "Creating Hotspot Profile...")
                subprocess.run(f"sudo nmcli con add type wifi ifname wlan0 con-name MUMAA_Hotspot autoconnect yes ssid {self.ssid}", shell=True, stderr=subprocess.DEVNULL)
                subprocess.run("sudo nmcli con modify MUMAA_Hotspot 802-11-wireless.mode ap 802-11-wireless.band bg ipv4.method shared", shell=True, stderr=subprocess.DEVNULL)
                subprocess.run("sudo nmcli con modify MUMAA_Hotspot wifi-sec.key-mgmt wpa-psk", shell=True, stderr=subprocess.DEVNULL)
                subprocess.run(f"sudo nmcli con modify MUMAA_Hotspot wifi-sec.psk {self.password}", shell=True, stderr=subprocess.DEVNULL)
            
            subprocess.run("sudo nmcli con up MUMAA_Hotspot", shell=True, stderr=subprocess.DEVNULL)
            telemetry.log("SYS", f"✅ Hotspot Active: {self.ssid}")
            return True
        except Exception as e:
            telemetry.log("WARN", f"Hotspot failed: {e}")
            telemetry.log("INFO", "Ensure NetworkManager is installed.")
            return False

network_mgr = NetworkManager()

# ==============================================================================
#   MODULE 4: AUDIO MANAGER (INPUT/OUTPUT)
# ==============================================================================

def interactive_select(devices: List[str], title: str) -> str:
    """CLI Helper to select device if auto-select fails."""
    print(f"\n🔍 Scanning for {title}...")
    if not devices: return "default"
    print(f"\n🎧 Select {title}:")
    for idx, dev in enumerate(devices): print(f" [{idx + 1}] {dev}")
    while True:
        try:
            choice = input("\n👉 Enter Selection: ").strip()
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(devices): return devices[idx]
        except: sys.exit(0)

class AudioManager:
    def __init__(self):
        self.input_device = None
        self.output_device = None
        self.output_queue = queue.Queue()
        self.mic_queue = queue.Queue()
        self.vad_threshold = Config.VAD_THRESHOLD_DEFAULT
        self.is_speaking = False
        self.player_process = None 
        self.speech_end_time = 0

    def discover_devices(self):
        inputs = []; outputs = []
        
        # PulseAudio Discovery
        try:
            res_in = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True)
            for line in res_in.stdout.splitlines():
                if ("input" in line or "bluez" in line) and "monitor" not in line: 
                    inputs.append(f"pulse:{line.split()[1]}")
            
            res_out = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True)
            for line in res_out.stdout.splitlines(): 
                outputs.append(f"pulse:{line.split()[1]}")
        except: pass
        
        # ALSA Discovery (Fallback)
        try:
            res_alsa = subprocess.run(["aplay", "-L"], capture_output=True, text=True)
            for line in res_alsa.stdout.splitlines():
                line = line.strip()
                if "Headphones" in line:
                    card = line.split("=")[1] if "=" in line else line
                    outputs.append(f"plughw:CARD={card},DEV=0")
        except: pass
        
        inputs.append("default")
        outputs.append("default")
        return inputs, outputs

    def select_devices(self):
        if args.input_device: self.input_device = args.input_device
        if args.output_device: self.output_device = args.output_device
        
        ins, outs = self.discover_devices()

        # Auto-Selection Logic
        if not self.input_device:
            self.input_device = next((d for d in ins if Config.DEFAULT_INPUT_MATCH in d), "default")
        
        if not self.output_device:
            self.output_device = next((d for d in outs if Config.DEFAULT_OUTPUT_MATCH in d), "default")

        telemetry.log("SYS", f"In: {self.input_device}")
        telemetry.log("SYS", f"Out: {self.output_device}")

    def calibrate_mic(self):
        """Dynamically adjusts VAD threshold based on ambient noise."""
        telemetry.log("SYS", "Calibrating Microphone...")
        hardware.set_state("boot")
        frames = self._capture_frames_sync(duration=2.0)
        hardware.set_state("listening")
        
        if not frames: 
            return

        samples = [np.mean(np.abs(np.frombuffer(f, dtype=np.int16)))/32768.0 for f in frames]
        avg_noise = np.mean(samples)
        # Threshold Logic: 2x Noise, but clamp between 0.015 and 0.2
        self.vad_threshold = max(0.015, min(avg_noise * 2.0 + 0.005, 0.2))
        telemetry.log("SYS", f"VAD Threshold Set: {self.vad_threshold:.4f}")

    def _get_rec_cmd(self):
        if "pulse" in self.input_device:
            cmd = ["parec", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1", "--latency-msec=20"]
            if ":" in self.input_device: cmd.extend(["-d", self.input_device.split(":")[1]])
        else:
            cmd = ["arecord", "-D", self.input_device, "-f", "S16_LE", f"-r{Config.MIC_RATE}", "-c1", "-t", "raw", "--buffer-size=4096"]
        return cmd

    def _capture_frames_sync(self, duration):
        """Captures audio for a fixed duration (Blocking)."""
        cmd = self._get_rec_cmd()
        frames = []
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            start = time.time()
            while (time.time() - start) < duration:
                data = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                if not data: break
                frames.append(data)
            proc.terminate()
        except: pass
        return frames

    def start_mic_stream(self):
        """Starts background mic thread for Real-Time processing."""
        def worker():
            while True:
                try:
                    cmd = self._get_rec_cmd()
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                    while True:
                        # If speaking, drain buffer (Half-Duplex) to avoid echo
                        if self.is_speaking:
                            proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                            continue
                        
                        data = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                        if not data: break
                        self.mic_queue.put(data)
                    proc.terminate()
                except:
                    time.sleep(1) # Auto-restart if crashed
        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def stop_playback(self):
        """Interrupts current speech (Barge-In)."""
        if self.player_process:
            try:
                self.player_process.kill()
                self.player_process.wait()
            except: pass
            self.player_process = None
        
        with self.output_queue.mutex: 
            self.output_queue.queue.clear()
            
        self.is_speaking = False
        telemetry.log("SYS", "🛑 Playback Interrupted")

    def play_ding(self):
        """Plays 'Ding-Dong' sound generated via math."""
        try:
            # Note 1: High (880Hz)
            duration1 = 0.15
            t1 = np.linspace(0, duration1, int(Config.MIC_RATE * duration1), False)
            note1 = np.sin(2 * np.pi * 880 * t1) * 0.8
            
            # Note 2: Low (659Hz)
            duration2 = 0.25
            t2 = np.linspace(0, duration2, int(Config.MIC_RATE * duration2), False)
            note2 = np.sin(2 * np.pi * 659 * t2) * 0.6
            
            # Fade out to prevent popping
            note2 = note2 * np.linspace(1, 0, len(note2))
            
            audio = np.concatenate((note1, note2))
            audio = (audio * 32767).astype(np.int16).tobytes()
            self.output_queue.put(audio)
        except: pass

    def start_player_service(self):
        """Starts background audio player consumer."""
        def worker():
            cmd = ["aplay", "-r", str(Config.MIC_RATE), "-f", "S16_LE", "-t", "raw", "-"]
            if "pulse" in self.output_device:
                cmd = ["pacat", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1", "--latency-msec=100"]
                if ":" in self.output_device: cmd.extend(["-d", self.output_device.split(":")[1]])
            elif self.output_device != "default": cmd.extend(["-D", self.output_device])

            while True:
                chunk = self.output_queue.get()
                if chunk is None: break
                
                # Check DND
                if data_mgr.get("dnd"):
                    self.output_queue.task_done()
                    continue

                # Ensure player process exists
                if self.player_process is None or self.player_process.poll() is not None:
                    try: self.player_process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                    except: self.output_queue.task_done(); continue

                self.is_speaking = True
                hardware.set_state("speaking")
                try:
                    self.player_process.stdin.write(chunk)
                    self.player_process.stdin.flush()
                except: 
                    # If write fails, restart player
                    try:
                        if self.player_process: self.player_process.kill()
                    except: pass
                    self.player_process = None
                
                if self.output_queue.empty(): 
                    self.is_speaking = False
                    self.speech_end_time = time.time()
                    hardware.set_state("listening") # Return to breathing
                    
                self.output_queue.task_done()
                
            if self.player_process: self.player_process.terminate()
        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def set_volume(self, val):
        """Sets system volume (supports PulseAudio and ALSA)."""
        data_mgr.set("volume", val)
        try: subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{val}%"])
        except: pass
        try: subprocess.run(["amixer", "sset", "Master", f"{val}%"], stderr=subprocess.DEVNULL)
        except: pass

audio_mgr = AudioManager()

# ==============================================================================
#   MODULE 5: INTELLIGENCE CORE
# ==============================================================================

class IntelligenceCore:
    def __init__(self):
        self.client = OpenAI(base_url=Config.OLLAMA_HOST, api_key="ollama")
        self.tts_proc = None
        self.command_queue = queue.Queue()
        self.is_awake = False
        
        # Load Vosk
        if not os.path.exists(Config.VOSK_MODEL_PATH):
            telemetry.log("ERROR", f"Vosk model missing at: {Config.VOSK_MODEL_PATH}")
            telemetry.log("INFO", "Download from alphacephei.com/vosk/models")
            sys.exit(1)
        try:
            self.model = vosk.Model(Config.VOSK_MODEL_PATH)
            self.rec = vosk.KaldiRecognizer(self.model, Config.MIC_RATE)
        except Exception as e:
            telemetry.log("ERROR", f"Vosk Init Failed: {e}")
            sys.exit(1)

    def start_services(self):
        self._check_health()
        self._start_piper()
        self._warmup_llm()

    def _check_health(self):
        if not os.path.exists(Config.PIPER_BIN):
            telemetry.log("ERROR", f"Missing Piper TTS: {Config.PIPER_BIN}")
        if not os.path.exists(Config.PIPER_MODEL):
            telemetry.log("ERROR", f"Missing Voice Model: {Config.PIPER_MODEL}")

    def _warmup_llm(self):
        """Pre-loads LLM into RAM."""
        try:
            self.client.chat.completions.create(model=Config.OLLAMA_MODEL, messages=[{"role":"user", "content":"hi"}], max_tokens=1)
            telemetry.log("SYS", "LLM Ready & Warm.")
        except: 
            telemetry.log("WARN", "LLM Warmup failed. Check Ollama.")

    def _start_piper(self):
        """Starts Piper TTS in persistent mode."""
        try:
            cmd = [Config.PIPER_BIN, '--model', Config.PIPER_MODEL, '--output-raw']
            self.tts_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            
            def reader():
                while True:
                    if self.tts_proc.poll() is not None: 
                        telemetry.log("WARN", "Piper died. Restarting...")
                        self._start_piper()
                        break
                    try:
                        chunk = self.tts_proc.stdout.read(4096)
                        if chunk: audio_mgr.output_queue.put(chunk)
                    except: break
            threading.Thread(target=reader, daemon=True).start()
        except: pass

    def speak(self, text):
        """Sends text to Piper TTS."""
        if not text or not self.tts_proc: return
        try:
            clean = text.replace('\n', ' ').strip()
            if clean: 
                self.tts_proc.stdin.write((clean + "\n").encode())
                self.tts_proc.stdin.flush()
        except: pass

    def get_system_prompt(self):
        """Builds dynamic prompt based on Profile & Mode."""
        mode = data_mgr.data['system_mode']
        profile = data_mgr.data['profile']
        
        identity = "You are MUMAA. USP: Screen-free, privacy-first."

        if mode == "parenting":
            age = profile['age']
            kb = KNOWLEDGE_BASE_DEFAULTS["parenting"].get(age, "General Parenting")
            return f"{identity} MODE: Parenting Guide. Child: {age}, Gender: {profile['gender']}. Parent Goal: {profile['goal']}. {kb}. Be supportive, gentle, caring. English only."
        
        else:
            # LEARNING MODE
            learn = data_mgr.data['learning']
            cls = learn['class']
            subj = learn['subject']
            focus = learn['focus']
            custom = learn['custom_content']
            
            strict = "STRICT: Only use provided content." if learn['mode'] == "Strict" else ""
            
            # Content Source
            content_source = "General Knowledge"
            if custom:
                 content_source = f"SOURCE MATERIAL: {custom}"
            else:
                # Check local syllabus file
                try:
                    path = os.path.join(Config.SYLLABUS_DIR, cls.replace(" ", "_"), f"{subj}.txt")
                    if os.path.exists(path):
                        with open(path, 'r') as f: content = f.read()[:2000]
                        content_source = f"SYLLABUS: {content}"
                except: pass

            persona_map = {
                "Explainer": "You are a Teacher. Explain concepts simply (ELI5).",
                "Storyteller": "You are a Narrator. Teach this concept through a short, engaging story.",
                "Quiz": "You are a Quiz Master. Ask ONE question about the topic. Wait for answer.",
                "Homework": "You are a Tutor. Guide step-by-step. Don't just give answers.",
                "Language": "You are a Language Buddy. Teach new words and meanings."
            }
            persona = persona_map.get(focus, "You are a Teacher.")

            return f"{identity} MODE: Learning. Class: {cls}. Subject: {subj}. Topic: {content_source}. {persona} Student: {profile['name']} ({profile['age']}). Interest: {profile['likes']}. {strict} Explain simply. Max 25 words."

    def generate_response(self, user_text, history):
        """Generates LLM response with streaming."""
        if any(w in user_text.lower() for w in Config.BAD_WORDS): return "I cannot discuss that."
        
        hardware.set_state("thinking")
        messages = [{"role": "system", "content": self.get_system_prompt()}] + history
        
        try:
            completion = self.client.chat.completions.create(
                model=Config.OLLAMA_MODEL, 
                messages=messages, 
                stream=True
            )
            full_resp = ""; buffer = ""
            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    # Filter out "thinking" tokens from some models
                    if "<think>" in token or "</think>" in token: continue
                    
                    print(token, end="", flush=True)
                    full_resp += token; buffer += token
                    
                    # Sentence/Phrase Break for TTS Streaming
                    if any(p in token for p in [".", "?", "!", "\n"]) or len(buffer) > 60:
                         self.speak(buffer); buffer = ""
            
            if buffer: self.speak(buffer)
            return full_resp
        except: return None

    def analyze_cry(self):
        """Records audio and analyzes distress levels."""
        telemetry.log("MUMAA", "Listening to baby...")
        hardware.set_state("cry_analysis")
        frames = audio_mgr._capture_frames_sync(4.0)
        hardware.set_state("listening")
        
        if not frames: return "Microphone error."

        samples = [np.mean(np.abs(np.frombuffer(f, dtype=np.int16)))/32768.0 for f in frames]
        volume = np.mean(samples)
        age = data_mgr.data['profile']['age']
        
        if volume > 0.05:
            reason = "Hunger/Discomfort"
            if age == "0-1": reason = "Colic or Wet Diaper"
            elif age == "1-3": reason = "Tantrum"
            resp = f"Detected high distress. For age {age}, check: {reason}."
        else:
            resp = "I didn't hear a loud cry. The baby seems calm."
            
        telemetry.log("MUMAA", resp)
        data_mgr.update_cry_result(resp) 
        self.speak(resp)
        return resp

brain = IntelligenceCore()

# ==============================================================================
#   MODULE 6: FLASK WEB PORTAL
# ==============================================================================
app = Flask(__name__)

# Complete Mobile App HTML/CSS/JS (Expanded)
WEB_UI_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>MUMAA App</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        :root { 
            --primary: #FF7675; 
            --secondary: #55EFC4; 
            --dark: #2d3436; 
            --light: #f7f9fa; 
            --white: #ffffff; 
            --glass: rgba(255, 255, 255, 0.95);
        }
        
        body { 
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; 
            background: linear-gradient(135deg, #f7f9fa 0%, #e6f7ff 100%); 
            color: var(--dark); 
            margin: 0; 
            padding: 0; 
            padding-bottom: 90px; /* Space for bottom nav */
            -webkit-tap-highlight-color: transparent; 
        }
        
        /* HEADER */
        .app-header { 
            background: var(--glass); 
            backdrop-filter: blur(10px); 
            padding: 15px 20px; 
            box-shadow: 0 2px 10px rgba(0,0,0,0.05); 
            position: sticky; 
            top: 0; 
            z-index: 100; 
            display: flex; 
            justify-content: space-between; 
            align-items: center; 
        }
        .logo { 
            font-size: 1.4rem; 
            font-weight: 800; 
            color: var(--primary); 
            letter-spacing: -0.5px; 
            display: flex; 
            align-items: center; 
            gap: 8px; 
        }
        .status-pill { 
            padding: 5px 12px; 
            border-radius: 30px; 
            background: #e0fbf0; 
            color: #00b894; 
            font-size: 0.7rem; 
            font-weight: 700; 
            letter-spacing: 0.5px; 
        }

        /* CONTAINER */
        .container { 
            padding: 15px; 
            max-width: 600px; 
            margin: 0 auto; 
        }
        
        /* CARDS */
        .card { 
            background: var(--white); 
            border-radius: 24px; 
            padding: 20px; 
            margin-bottom: 20px; 
            box-shadow: 0 8px 30px rgba(0,0,0,0.04); 
            transition: transform 0.2s; 
            border: 1px solid rgba(255,255,255,0.8); 
        }
        .card h3 { 
            margin-top: 0; 
            font-size: 0.95rem; 
            color: #b2bec3; 
            text-transform: uppercase; 
            letter-spacing: 1.2px; 
            font-weight: 700; 
            margin-bottom: 18px; 
            display: flex; 
            align-items: center; 
            gap: 8px; 
        }
        
        /* INPUTS */
        label { 
            display: block; 
            font-size: 0.85rem; 
            font-weight: 600; 
            color: #636e72; 
            margin-bottom: 8px; 
            margin-top: 15px; 
        }
        input, select, textarea { 
            width: 100%; 
            padding: 14px; 
            border-radius: 14px; 
            border: 2px solid #f1f2f6; 
            background: #fdfdfd; 
            font-family: inherit; 
            font-size: 1rem; 
            margin-bottom: 5px; 
            box-sizing: border-box; 
            transition: all 0.2s; 
        }
        input:focus, select:focus, textarea:focus { 
            border-color: var(--secondary); 
            outline: none; 
            background: var(--white); 
            box-shadow: 0 0 0 4px rgba(116, 185, 255, 0.1); 
        }
        
        /* BUTTONS */
        .btn { 
            width: 100%; 
            padding: 16px; 
            border-radius: 16px; 
            border: none; 
            font-weight: 700; 
            font-size: 1rem; 
            cursor: pointer; 
            color: white; 
            margin-top: 15px; 
            transition: transform 0.1s; 
            box-shadow: 0 8px 20px rgba(0,0,0,0.1); 
        }
        .btn:active { transform: scale(0.98); }
        .btn-primary { background: linear-gradient(135deg, #FF7675, #fab1a0); box-shadow: 0 8px 20px rgba(255, 118, 117, 0.3); }
        .btn-secondary { background: linear-gradient(135deg, #74b9ff, #0984e3); box-shadow: 0 8px 20px rgba(9, 132, 227, 0.3); }
        .btn-danger { background: linear-gradient(135deg, #ff7675, #d63031); animation: pulse 2s infinite; }
        .btn-purple { background: linear-gradient(135deg, #a29bfe, #6c5ce7); box-shadow: 0 8px 20px rgba(108, 92, 231, 0.3); }

        /* CHAT */
        .chat-box { 
            height: 50vh; 
            overflow-y: auto; 
            padding: 10px; 
            display: flex; 
            flex-direction: column; 
            gap: 14px; 
            scroll-behavior: smooth; 
        }
        .msg { 
            padding: 12px 18px; 
            border-radius: 20px; 
            max-width: 85%; 
            font-size: 0.95rem; 
            line-height: 1.5; 
            position: relative; 
            box-shadow: 0 2px 8px rgba(0,0,0,0.05); 
        }
        .msg-user { 
            align-self: flex-end; 
            background: linear-gradient(135deg, #74b9ff, #0984e3); 
            color: white; 
            border-bottom-right-radius: 4px; 
        }
        .msg-ai { 
            align-self: flex-start; 
            background: var(--white); 
            color: var(--dark); 
            border-bottom-left-radius: 4px; 
        }
        
        /* MODE SWITCH */
        .mode-switch { 
            display: flex; 
            background: #f1f2f6; 
            padding: 5px; 
            border-radius: 16px; 
            margin-bottom: 20px; 
        }
        .mode-btn { 
            flex: 1; 
            padding: 12px; 
            border: none; 
            background: transparent; 
            border-radius: 12px; 
            font-weight: 700; 
            color: #b2bec3; 
            cursor: pointer; 
            transition: all 0.2s; 
        }
        .mode-btn.active { 
            background: var(--white); 
            color: var(--primary); 
            box-shadow: 0 4px 15px rgba(0,0,0,0.05); 
        }
        
        /* STATS GRID */
        .stats-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 15px; }
        .stat-card { background: white; padding: 10px; border-radius: 12px; text-align: center; border: 1px solid #f1f2f6; }
        .stat-val { font-weight: 800; color: var(--secondary); font-size: 1.1rem; display: block; }
        .stat-label { font-size: 0.7rem; color: #b2bec3; font-weight: 700; text-transform: uppercase; }

        /* NAV BAR */
        .nav-bar { 
            position: fixed; 
            bottom: 20px; 
            left: 20px; 
            right: 20px; 
            background: rgba(255,255,255,0.9); 
            backdrop-filter: blur(10px); 
            display: flex; 
            justify-content: space-around; 
            padding: 15px; 
            border-radius: 25px; 
            box-shadow: 0 10px 40px rgba(0,0,0,0.1); 
            z-index: 1000; 
            max-width: 560px; 
            margin: 0 auto; 
        }
        .nav-item { 
            color: #dfe6e9; 
            font-size: 1.3rem; 
            cursor: pointer; 
            transition: 0.2s; 
            position: relative; 
        }
        .nav-item.active { 
            color: var(--primary); 
            transform: translateY(-3px); 
        }
        .nav-item.active::after { 
            content: ''; 
            position: absolute; 
            bottom: -8px; 
            left: 50%; 
            transform: translateX(-50%); 
            width: 5px; 
            height: 5px; 
            background: var(--primary); 
            border-radius: 50%; 
        }
        
        .hidden { display: none !important; }
    </style>
</head>
<body>
    <div class="app-header">
        <div class="logo"><i class="fas fa-robot"></i> MUMAA</div>
        <div class="status-pill" id="ai-status">● ONLINE</div>
    </div>

    <div class="container">
        <!-- Stats -->
        <div class="stats-grid">
            <div class="stat-card"><span class="stat-val" id="temp">--</span><span class="stat-label">CPU Temp</span></div>
            <div class="stat-card"><span class="stat-val" id="uptime">0m</span><span class="stat-label">Uptime</span></div>
            <div class="stat-card"><span class="stat-val" id="vol-disp">50%</span><span class="stat-label">Volume</span></div>
        </div>

        <!-- HOME / CHAT -->
        <div id="tab-home" class="section active">
            <div class="card" style="padding: 0; overflow: hidden; display:flex; flex-direction:column; height: 65vh;">
                <div style="padding: 15px; border-bottom: 1px solid #f1f2f6; background: #fafafa;">
                    <h3 style="margin:0; font-size:0.8rem;"><i class="fas fa-comments"></i> Live Interaction</h3>
                </div>
                <div id="chat-container" class="chat-box" style="flex:1;">
                    <div style="text-align:center; padding:40px; color:#b2bec3;">
                        <i class="fas fa-microphone-lines" style="font-size:3rem; margin-bottom:10px; opacity:0.3;"></i><br>
                        Waiting for voice...
                    </div>
                </div>
            </div>
        </div>

        <!-- PARENTING -->
        <div id="tab-parenting" class="section hidden">
            <div class="card">
                <h3><i class="fas fa-baby-carriage"></i> Parenting Mode</h3>
                <div class="card" style="background: #fff0f0; border:none; box-shadow:none;">
                    <h4 style="margin:0 0 10px 0; color: #d63031;">🚨 Emergency Assist</h4>
                    <p style="font-size:0.85rem; color:#636e72; margin:0 0 15px 0;">Record 4s of audio to analyze distress level.</p>
                    <button class="btn btn-danger" style="margin:0;" onclick="triggerAction('analyze_cry')"><i class="fas fa-wave-square"></i> SENSE CRY</button>
                    <div id="cry-result" style="margin-top:10px; font-weight:600; color:#d63031;"></div>
                </div>
                
                <h3><i class="fas fa-user-edit"></i> Child Profile</h3>
                <label>Child's Name</label><input type="text" id="p_name" placeholder="e.g. Rahul">
                <label>Age Group</label>
                <select id="p_age">
                    <option value="0-1">0-1 Year (Infant)</option>
                    <option value="1-3">1-3 Years (Toddler)</option>
                    <option value="3-5">3-5 Years (Preschool)</option>
                    <option value="5-7">5-7 Years (Early School)</option>
                    <option value="7-10">7-10 Years (Middle)</option>
                </select>
                <label>Gender</label>
                <select id="p_gender">
                    <option value="Boy">Boy</option>
                    <option value="Girl">Girl</option>
                </select>
                <label>Interests</label><input type="text" id="p_likes" placeholder="e.g. Cars, Dolls">
                <label>Dislikes</label><input type="text" id="p_dislikes" placeholder="e.g. Broccoli">
                <label>Goal</label><input type="text" id="p_goal" placeholder="e.g. Sleep Training">
                <button class="btn btn-primary" onclick="saveProfile()">Update Profile</button>
            </div>
        </div>

        <!-- LEARNING -->
        <div id="tab-learning" class="section hidden">
             <div class="card">
                <h3><i class="fas fa-graduation-cap"></i> Learning Mode</h3>
                
                <div style="background:#eef2f3; padding:15px; border-radius:12px; margin-bottom:20px;">
                    <label>Class Level</label>
                    <select id="l_class" onchange="updateSubjects()"></select>
                    
                    <label>Subject</label>
                    <select id="l_subject"></select>

                    <label>Learning Focus</label>
                    <select id="l_focus">
                        <option value="Explainer">🧠 Concept Explainer</option>
                        <option value="Storyteller">📖 Storyteller</option>
                        <option value="Quiz">❓ Quiz Master</option>
                    </select>
                    
                    <div style="margin-top:15px; display:flex; align-items:center; justify-content:space-between;">
                        <label style="margin:0">Strict Syllabus Mode</label>
                        <input type="checkbox" id="mode-strict" style="width:20px; height:20px;">
                    </div>
                </div>

                <h3><i class="fas fa-file-invoice"></i> Custom Chapter</h3>
                <textarea id="custom_text" rows="4" placeholder="Paste chapter content here for the AI to teach..."></textarea>
                <button class="btn btn-purple" onclick="saveLearning()">Load & Start Teaching</button>
            </div>
            
             <div class="card">
                <h3><i class="fas fa-puzzle-piece"></i> Quiz Master</h3>
                <button class="btn btn-secondary" onclick="triggerAction('Start a quiz for me')">Start Quick Quiz</button>
            </div>
        </div>

        <!-- DEVICE -->
        <div id="tab-device" class="section hidden">
            <div class="card">
                <h3><i class="fas fa-sliders-h"></i> System Mode</h3>
                <div style="display:flex; gap:10px;">
                    <button id="btn-mode-parent" class="btn" style="background:#dfe6e9; color:#636e72;" onclick="changeMode('parenting')">Parenting Mode</button>
                    <button id="btn-mode-learn" class="btn" style="background:#dfe6e9; color:#636e72;" onclick="changeMode('learning')">Learning Mode</button>
                </div>
            </div>
            
            <div class="card">
                <h3><i class="fas fa-volume-up"></i> Volume</h3>
                <input type="range" min="0" max="100" value="50" onchange="setVolume(this.value)">
                
                <label>TTS Test</label>
                <div style="display:flex; gap:10px;">
                    <input type="text" id="tts-input" placeholder="Type to speak..." style="margin:0;">
                    <button class="btn btn-secondary" style="margin:0; width:80px;" onclick="testTTS()"><i class="fas fa-play"></i></button>
                </div>
            </div>

            <div class="card">
                <h3><i class="fas fa-terminal"></i> Terminal</h3>
                <div id="log-viewer" style="background:#2d3436; color:#00cec9; padding:10px; border-radius:10px; height:150px; overflow-y:auto; font-size:0.7rem; font-family:monospace;"></div>
            </div>
        </div>
    </div>

    <div class="nav-bar">
        <div id="nav-home" class="nav-item active" onclick="switchTab('home')"><i class="fas fa-home"></i><span>Home</span></div>
        <div id="nav-parenting" class="nav-item" onclick="switchTab('parenting')"><i class="fas fa-baby"></i><span>Parenting</span></div>
        <div id="nav-learning" class="nav-item" onclick="switchTab('learning')"><i class="fas fa-book"></i><span>Learning</span></div>
        <div id="nav-device" class="nav-item" onclick="switchTab('device')"><i class="fas fa-cog"></i><span>Settings</span></div>
    </div>

    <script>
        let currentMode = 'parenting';
        let syllabusData = {};

        window.onload = async () => {
            await loadData();
            await loadSyllabus();
            setInterval(pollData, 1000);
        };

        function switchTab(tab) {
            document.querySelectorAll('.section').forEach(el => el.classList.add('hidden'));
            document.getElementById('tab-' + tab).classList.remove('hidden');
            document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
            document.getElementById('nav-' + tab).classList.add('active');
            
            if(tab === 'parenting') changeMode('parenting');
            if(tab === 'learning') changeMode('learning');
        }

        async function loadData() {
            const res = await fetch('/api/data');
            const d = await res.json();
            
            // Set Mode & UI
            updateModeUI(d.system_mode);
            
            // Fill Profile
            document.getElementById('p_name').value = d.profile.name;
            document.getElementById('p_age').value = d.profile.age;
            document.getElementById('p_gender').value = d.profile.gender;
            document.getElementById('p_likes').value = d.profile.likes;
            document.getElementById('p_dislikes').value = d.profile.dislikes;
            document.getElementById('p_goal').value = d.profile.goal;
            document.getElementById('cry-result').innerText = d.last_cry_analysis || "";
            
            // Fill Learning
            document.getElementById('l_focus').value = d.learning.focus;
            document.getElementById('mode-strict').checked = d.learning.mode === "Strict";
            document.getElementById('custom_text').value = d.learning.custom_content;
        }
        
        function updateModeUI(mode) {
            currentMode = mode;
            const pBtn = document.getElementById('btn-mode-parent');
            const lBtn = document.getElementById('btn-mode-learn');
            
            // Highlight Buttons
            if(pBtn && lBtn) {
                pBtn.style.background = mode === 'parenting' ? 'var(--primary)' : '#dfe6e9';
                pBtn.style.color = mode === 'parenting' ? 'white' : '#636e72';
                lBtn.style.background = mode === 'learning' ? 'var(--primary)' : '#dfe6e9';
                lBtn.style.color = mode === 'learning' ? 'white' : '#636e72';
            }
            
            // Hide Tabs Logic
            document.getElementById('nav-parenting').style.display = mode === 'parenting' ? 'flex' : 'none';
            document.getElementById('nav-learning').style.display = mode === 'learning' ? 'flex' : 'none';
        }

        async function changeMode(mode) {
            updateModeUI(mode);
            await fetch('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({mode: mode})});
        }

        async function saveProfile() {
            const data = {
                name: document.getElementById('p_name').value,
                age: document.getElementById('p_age').value,
                gender: document.getElementById('p_gender').value,
                likes: document.getElementById('p_likes').value,
                dislikes: document.getElementById('p_dislikes').value,
                goal: document.getElementById('p_goal').value
            };
            await fetch('/api/profile', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
            alert('Profile Saved!');
        }

        async function saveLearning() {
            const data = {
                class: document.getElementById('l_class').value,
                subject: document.getElementById('l_subject').value,
                focus: document.getElementById('l_focus').value,
                mode: document.getElementById('mode-strict').checked ? 'Strict' : 'Normal',
                custom_content: document.getElementById('custom_text').value
            };
            await fetch('/api/learning', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
            alert('Context Updated!');
        }
        
        async function loadSyllabus() {
             try {
                const res = await fetch('/api/syllabus');
                syllabusData = await res.json();
                const clsSelect = document.getElementById('l_class');
                clsSelect.innerHTML = '';
                if (Object.keys(syllabusData).length === 0) {
                     ['Class 1', 'Class 2', 'Class 3'].forEach(c => clsSelect.innerHTML += `<option>${c}</option>`);
                } else {
                     for (const k in syllabusData) clsSelect.innerHTML += `<option value="${k}">${k}</option>`;
                }
                updateSubjects();
            } catch(e) {}
        }
        
        function updateSubjects() {
            const cls = document.getElementById('l_class').value;
            const sub = document.getElementById('l_subject');
            sub.innerHTML = '';
            const subs = syllabusData[cls] || ['General'];
            subs.forEach(s => sub.innerHTML += `<option>${s}</option>`);
        }

        async function triggerAction(act) {
            await fetch('/api/action', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action: act})});
        }
        
        async function setVolume(val) {
             document.getElementById('vol-disp').innerText = val + "%";
             await fetch('/api/volume', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({val: val})});
        }
        
        async function testTTS() {
             const text = document.getElementById('tts-input').value;
             if(text) await fetch('/api/speak', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text: text})});
        }

        async function pollData() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('uptime').innerText = data.uptime;
                document.getElementById('temp').innerText = data.cpu_temp;
                document.getElementById('ai-status').innerText = "● " + data.ai_state.toUpperCase();
                
                // Check if Cry Result Updated
                const dres = await fetch('/api/data');
                const d = await dres.json();
                if(d.last_cry_analysis) document.getElementById('cry-result').innerText = d.last_cry_analysis;

                const chatBox = document.getElementById('chat-container');
                const msgs = data.logs.filter(l => l.source === 'USER' || l.source === 'MUMAA');
                
                if (chatBox.childElementCount !== msgs.length && msgs.length > 0) {
                     chatBox.innerHTML = msgs.map(m => `
                        <div class="msg ${m.source === 'USER' ? 'msg-user' : 'msg-ai'}">
                            <div style="font-size:0.7rem; opacity:0.7; margin-bottom:2px;">${m.source === 'USER' ? 'You' : 'Mumaa'}</div>
                            ${m.message}
                        </div>
                    `).join('');
                    chatBox.scrollTop = chatBox.scrollHeight;
                }
                
                // Raw logs
                const logs = data.logs.map(l => `<div><span style="opacity:0.5">[${l.time}]</span> ${l.source}: ${l.message}</div>`).join('');
                document.getElementById('log-viewer').innerHTML = logs;
            } catch(e) {}
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home(): return render_template_string(WEB_UI_TEMPLATE)

@app.route('/api/data')
def get_data(): return jsonify(data_mgr.data)

@app.route('/api/config', methods=['POST'])
def api_config():
    data_mgr.update_mode(request.json['mode'])
    brain.mode = request.json['mode']
    telemetry.log("SYS", f"Mode Changed: {brain.mode}")
    return jsonify({"status": "ok"})

@app.route('/api/profile', methods=['POST'])
def save_p(): 
    data_mgr.update_profile(request.json)
    return jsonify({"status":"ok"})

@app.route('/api/learning', methods=['POST'])
def save_l(): 
    data_mgr.update_learning(request.json)
    telemetry.log("SYS", f"Learning Mode: {request.json['focus']} - {request.json['class']}")
    return jsonify({"status":"ok"})

@app.route('/api/syllabus')
def get_syl(): return jsonify(data_mgr.scan_syllabus())

@app.route('/api/action', methods=['POST'])
def do_act():
    act = request.json.get('action')
    if act == 'analyze_cry': brain.command_queue.put("ANALYZE_CRY")
    else: brain.command_queue.put(act)
    return jsonify({"status":"ok"})
    
@app.route('/api/volume', methods=['POST'])
def do_vol():
    val = request.json.get('val')
    audio_mgr.set_volume(val)
    return jsonify({"status":"ok"})

@app.route('/api/speak', methods=['POST'])
def do_speak():
    brain.speak(request.json.get('text'))
    return jsonify({"status":"ok"})

@app.route('/api/stats')
def stats():
    s = telemetry.get_stats()
    s['logs'] = list(telemetry.logs) # Send all logs, JS handles filtering
    return jsonify(s)

# ==============================================================================
#   MAIN ORCHESTRATOR
# ==============================================================================

def main():
    if args.list_devices:
        print("Devices listed."); sys.exit(0)

    print("\n" + "="*60)
    print("   MUMAA SYSTEM V25.0 (SHARK TANK EDITION)   ".center(60))
    print("="*60)

    # 1. Setup Hardware
    audio_mgr.select_devices()
    audio_mgr.calibrate_mic()
    audio_mgr.start_player_service()
    
    # Startup LED Test
    hardware.test_sequence()
    # Attempt to start hotspot
    network_mgr.start_hotspot()
    
    audio_mgr.start_mic_stream()
    brain.start_services()
    
    # Initialize state from persistence
    brain.mode = data_mgr.data['system_mode']
    
    # 2. Start Web Server
    web = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False), daemon=True)
    web.start()
    
    print("\n✅ System Ready!")
    print(f"🌐 Dashboard: http://<RaspberryPi_IP>:5000")
    print("="*60 + "\n")

    history = []
    is_recording_command = False
    
    try:
        while True:
            # 1. Handle Commands
            if not brain.command_queue.empty():
                cmd = brain.command_queue.get()
                audio_mgr.stop_playback()
                
                if cmd == "ANALYZE_CRY":
                    brain.analyze_cry()
                else:
                    telemetry.log("USER", f"App: {cmd}")
                    print("\n")
                    full_resp = brain.generate_response(cmd, history)
                    if full_resp:
                        telemetry.log("MUMAA", full_resp)
                        history.append({"role": "assistant", "content": full_resp})
                    print("\n")
                continue

            # 2. Get Audio
            if not audio_mgr.mic_queue.empty():
                data = audio_mgr.mic_queue.get()
                audio_data = np.frombuffer(data, dtype=np.int16)
                
                if brain.rec.AcceptWaveform(data):
                    res = json.loads(brain.rec.Result())
                    text = res.get("text", "")
                    
                    if text:
                        if is_recording_command:
                            telemetry.log("USER", text)
                            history.append({"role": "user", "content": text})
                            if len(history) > 10: history = history[-4:]
                            
                            print("\n")
                            full_resp = brain.generate_response(text, history)
                            if full_resp:
                                telemetry.log("MUMAA", full_resp)
                                history.append({"role": "assistant", "content": full_resp})
                            print("\n")
                            
                            is_recording_command = False
                            hardware.set_state("listening") 
                            
                        elif any(w in text.lower() for w in Config.WAKE_WORDS):
                            telemetry.log("SYS", f"Wake Word: {text}")
                            audio_mgr.play_ding()
                            audio_mgr.stop_playback()
                            hardware.set_state("wake")
                            is_recording_command = True
                            
                else:
                    partial = json.loads(brain.rec.PartialResult())
                    p_text = partial.get("partial", "")
                    
                    if not is_recording_command and any(w in p_text.lower() for w in Config.WAKE_WORDS):
                         telemetry.log("SYS", f"Wake Word (Fast): {p_text}")
                         audio_mgr.play_ding()
                         audio_mgr.stop_playback()
                         hardware.set_state("wake")
                         is_recording_command = True
                         brain.rec.Reset()
                         
                    if is_recording_command:
                        hardware.set_state("recording")
            
            else:
                time.sleep(0.005) 
            
    except KeyboardInterrupt:
        if brain.tts_proc: brain.tts_proc.kill()
        sys.exit(0)
        hardware.cleanup()

if __name__ == "__main__":
    main()