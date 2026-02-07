#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
====================================================================================================
   M U M A A  -  S M A R T   P A R E N T I N G   &   L E A R N I N G   A S S I S T A N T
====================================================================================================
   VERSION: 21.5 (SHARK TANK EDITION)
   TARGET: Raspberry Pi 4 (4GB/8GB)
   OS: Raspberry Pi OS (64-bit) / Debian Bullseye or Bookworm
   
   FEATURES:
   1. REAL-TIME WAKE WORD: Detects "Mama", "Mumaa" instantly via Vosk Streaming.
   2. STREAM-TO-SPEECH: Low-latency response generation using Ollama + Piper.
   3. PROFESSIONAL UI: Mobile-first Web App with Chat, Settings, and Real-time Logs.
   4. DYNAMIC SYLLABUS: Reads local folder structure for teaching materials.
   5. CRY ANALYSIS: Heuristic-based distress detection.
   6. LED FEEDBACK: PWM-driven breathing, pulsing, and voice modulation animations.
   7. INTERRUPTION: Half-duplex audio pipeline allows barge-in commands.

   DEPENDENCIES:
   - System: piper-tts, whisper.cpp (server), pulseaudio-utils, python3-pip
   - Python: flask, numpy, openai, vosk, RPi.GPIO

   AUTHOR: MUMAA Team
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

# Set OpenMP and MKL threads to avoid CPU contention on Pi
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

# ==============================================================================
#   DEPENDENCY CHECK & IMPORTS
# ==============================================================================

def check_dependency(name, import_name=None):
    """Safe import utility to prevent instant crashes."""
    if import_name is None: import_name = name
    try:
        __import__(import_name)
    except ImportError:
        print(f"❌ CRITICAL ERROR: Library '{name}' is missing.")
        print(f"   Please run: pip install {name}")
        sys.exit(1)

# Critical Python Libraries
check_dependency("numpy")
check_dependency("flask")
check_dependency("openai")
check_dependency("vosk")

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
#   GLOBAL ARGUMENTS & CONFIGURATION
# ==============================================================================

# Parse Command Line Arguments
parser = argparse.ArgumentParser(description="MUMAA Smart Speaker System")
parser.add_argument('--input_device', default=None, help='ALSA/Pulse Input Device Name')
parser.add_argument('--output_device', default=None, help='ALSA/Pulse Output Device Name')
parser.add_argument('--led_type', default='anode', choices=['cathode', 'anode'], 
                    help='LED Type: cathode (GND common) or anode (VCC common). Default: anode')
parser.add_argument('--led_pins', type=int, nargs=3, default=[11, 13, 15], 
                    help='RGB LED Pins (BOARD numbering). Default: 11(R) 13(G) 15(B)')
parser.add_argument('--list_devices', action='store_true', help='List audio devices and exit')
args = parser.parse_args()

class Config:
    """Global System Configuration"""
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
    SILENCE_LIMIT = 0.8           # Fast turn-taking
    PRE_ROLL_DURATION = 0.5       # Capture start of words
    ECHO_CANCELLATION_DELAY = 1.5 # Mute mic after speaking to kill echo
    MAX_SPEECH_DURATION = 15.0
    MIN_SPEECH_DURATION = 0.2
    
    # Device Selection Logic
    DEFAULT_INPUT_MATCH = "USB_PnP_Sound_Device"
    DEFAULT_OUTPUT_MATCH = "stereo-fallback"

    # AI Model Configuration
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "qwen2.5:0.5b"         # Primary Speed Model
    OLLAMA_FALLBACK = "gemma:2b"          # Fallback Persona Model
    
    VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
    
    PIPER_BIN = "./piper/piper"
    PIPER_MODEL = "./piper/en_US-amy-low.onnx"
    
    # Wake Word Configuration
    WAKE_WORDS = ["mama", "muma", "momma", "mom", "hey mama", "mumaa", "mumma"]
    
    # Safety Filters
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly", "shut up"]

# Ensure Directory Structure
for d in [Config.TEMP_DIR, Config.HISTORY_DIR, Config.SYLLABUS_DIR]:
    os.makedirs(d, exist_ok=True)

# ==============================================================================
#   MODULE 1: DATA MANAGEMENT & PERSISTENCE
# ==============================================================================

class DataManager:
    """Manages persistent state (Profile, Settings, Modes)."""
    def __init__(self):
        # Default Application State
        self.data = {
            "system_mode": "parenting", # Options: 'parenting', 'learning'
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

    # Specific updaters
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

    def scan_syllabus(self):
        """Scans the 'syllabus' directory and returns structure."""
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
        self.logs.append({"time": timestamp, "source": source, "message": message})
        # Keep buffer clean
        if len(self.logs) > 50: 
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
            "mode": data_mgr.data["system_mode"].upper()
        }

telemetry = Telemetry()

# ==============================================================================
#   MODULE 3: HARDWARE (LED ANIMATIONS)
# ==============================================================================

class HardwareManager:
    """Controls RGB LED with PWM animations via RPi.GPIO."""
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
                
                self.pins = args.led_pins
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
                    # Green Voice Modulation Simulation
                    val = random.randint(30, 100)
                    self._set_color(0, val, 0)
                    
                elif s == "error": 
                    # Fast Red Blink
                    if int(t * 10) % 2 == 0: self._set_color(100, 0, 0)
                    else: self._set_color(0, 0, 0)
                    
                elif s == "cry_analysis": 
                    # Red/Blue Police Strobe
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
        inputs = []
        outputs = []
        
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
        try: subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{val}%"])
        except: pass
        try: subprocess.run(["amixer", "sset", "Master", f"{val}%"])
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
        self._start_piper()
        self._warmup_llm()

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
# HTML Template embedded for single-file portability
WEB_UI_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>MUMAA App</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        :root { --primary: #FF7675; --secondary: #55EFC4; --dark: #2d3436; --light: #f7f9fa; --white: #ffffff; }
        body { font-family: 'Poppins', sans-serif; background: linear-gradient(135deg, #f7f9fa 0%, #e6f7ff 100%); color: var(--dark); margin: 0; padding: 0; padding-bottom: 90px; -webkit-tap-highlight-color: transparent; }
        
        .app-header { background: var(--white); padding: 15px 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); position: sticky; top: 0; z-index: 100; display: flex; justify-content: space-between; align-items: center; }
        .logo { font-size: 1.4rem; font-weight: 800; color: var(--primary); }
        .status-pill { padding: 4px 10px; border-radius: 20px; background: #e0fbf0; color: #00b894; font-size: 0.7rem; font-weight: 700; }
        .container { padding: 15px; max-width: 600px; margin: 0 auto; }
        .card { background: var(--white); border-radius: 20px; padding: 20px; margin-bottom: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.03); }
        .card h3 { margin-top: 0; font-size: 0.95rem; color: #b2bec3; text-transform: uppercase; letter-spacing: 1px; font-weight: 700; margin-bottom: 15px; }
        
        .mode-switch { display: flex; background: #dfe6e9; padding: 4px; border-radius: 12px; margin-bottom: 15px; }
        .mode-btn { flex: 1; padding: 10px; border: none; background: transparent; border-radius: 10px; font-weight: 700; color: #636e72; transition: 0.2s; cursor: pointer; }
        .mode-btn.active { background: var(--white); color: var(--primary); box-shadow: 0 4px 10px rgba(0,0,0,0.05); }
        
        input, select, textarea { width: 100%; padding: 12px; border-radius: 10px; border: 2px solid #f1f2f6; background: #fdfdfd; font-size: 0.95rem; margin-bottom: 10px; box-sizing: border-box; font-family: inherit; }
        .btn { width: 100%; padding: 14px; border-radius: 12px; border: none; font-weight: 700; font-size: 1rem; cursor: pointer; color: white; margin-top: 10px; }
        .btn-primary { background: var(--primary); }
        .btn-secondary { background: #74b9ff; }
        .btn-danger { background: #ff4757; }
        
        .chat-box { height: 50vh; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 10px; }
        .msg { padding: 10px 15px; border-radius: 18px; max-width: 80%; font-size: 0.9rem; line-height: 1.4; }
        .msg-user { align-self: flex-end; background: var(--primary); color: white; border-bottom-right-radius: 4px; }
        .msg-ai { align-self: flex-start; background: #f1f2f6; color: var(--dark); border-bottom-left-radius: 4px; }
        
        .hidden { display: none !important; }
        
        .nav-bar { position: fixed; bottom: 0; width: 100%; background: var(--white); display: flex; justify-content: space-around; padding: 15px 0; box-shadow: 0 -4px 20px rgba(0,0,0,0.05); z-index: 100; }
        .nav-item { color: #b2bec3; font-size: 1.3rem; cursor: pointer; }
        .nav-item.active { color: var(--primary); }
    </style>
</head>
<body>
    <div class="app-header">
        <div class="logo"><i class="fas fa-robot"></i> MUMAA</div>
        <div class="status-pill" id="ai-status">● ONLINE</div>
    </div>

    <div class="container">
        <!-- GLOBAL MODE SWITCH -->
        <div class="card" style="position:sticky; top:70px; z-index:90;">
            <div class="mode-switch">
                <button id="btn-parent" class="mode-btn active" onclick="changeMode('parenting')">Parenting</button>
                <button id="btn-learn" class="mode-btn" onclick="changeMode('learning')">Learning</button>
            </div>
        </div>

        <!-- PARENTING MODE UI -->
        <div id="ui-parenting">
            <div class="card">
                <h3><i class="fas fa-baby"></i> Child Profile</h3>
                <label>Child's Name</label><input type="text" id="p_name">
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
            
            <div class="card">
                <h3><i class="fas fa-heartbeat"></i> Cry Analysis</h3>
                <p style="font-size:0.8rem; color:#636e72;">Detect distress level.</p>
                <button class="btn btn-danger" onclick="triggerAction('analyze_cry')">Sense Cry</button>
                <div id="cry-result" style="margin-top:10px; font-weight:600; color:#d63031;"></div>
            </div>
        </div>

        <!-- LEARNING MODE UI -->
        <div id="ui-learning" class="hidden">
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
                <textarea id="custom_text" rows="3" placeholder="Paste chapter content here..."></textarea>
                <button class="btn btn-primary" style="background:#a29bfe;" onclick="saveLearning()">Load & Start Teaching</button>
            </div>
        </div>

        <!-- DEVICE SETTINGS -->
        <div id="tab-device" class="section hidden">
            <div class="card">
                <h3><i class="fas fa-sliders-h"></i> Controls</h3>
                <label>System Volume</label>
                <input type="range" min="0" max="100" value="50" onchange="setVolume(this.value)">
                
                <label>TTS Test</label>
                <input type="text" id="tts-input" placeholder="Type to speak...">
                <button class="btn btn-secondary" onclick="testTTS()">Speak</button>
            </div>
            
             <div class="card">
                <h3><i class="fas fa-terminal"></i> Terminal</h3>
                <div id="log-viewer" style="background:#2d3436; color:#00cec9; padding:10px; border-radius:10px; height:150px; overflow-y:auto; font-size:0.7rem; font-family:monospace;"></div>
            </div>
        </div>
        
        <!-- LIVE CHAT -->
        <div class="card" style="padding:0; overflow:hidden; margin-top:20px;">
            <h3 style="padding:15px 20px 0;">Live Chat</h3>
            <div id="chat-container" class="chat-box"></div>
        </div>
    </div>

    <div class="nav-bar">
        <div class="nav-item active" onclick="switchTab('home')"><i class="fas fa-home"></i></div>
        <div class="nav-item" onclick="switchTab('parenting')"><i class="fas fa-baby"></i></div>
        <div class="nav-item" onclick="switchTab('learning')"><i class="fas fa-book"></i></div>
        <div class="nav-item" onclick="switchTab('device')"><i class="fas fa-cog"></i></div>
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
            if(tab === 'home') {
                 document.getElementById('ui-parenting').classList.toggle('hidden', currentMode !== 'parenting');
                 document.getElementById('ui-learning').classList.toggle('hidden', currentMode !== 'learning');
                 document.getElementById('tab-device').classList.add('hidden');
            } else if (tab === 'device') {
                 document.getElementById('ui-parenting').classList.add('hidden');
                 document.getElementById('ui-learning').classList.add('hidden');
                 document.getElementById('tab-device').classList.remove('hidden');
            } else if (tab === 'parenting') {
                changeMode('parenting');
                document.getElementById('tab-device').classList.add('hidden');
            } else if (tab === 'learning') {
                changeMode('learning');
                document.getElementById('tab-device').classList.add('hidden');
            }
            
            document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
            event.currentTarget.classList.add('active');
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
            const pBtn = document.getElementById('btn-parent');
            const lBtn = document.getElementById('btn-learn');
            
            if(mode === 'parenting') {
                pBtn.className = 'mode-btn active'; lBtn.className = 'mode-btn';
                document.getElementById('ui-parenting').classList.remove('hidden');
                document.getElementById('ui-learning').classList.add('hidden');
            } else {
                lBtn.className = 'mode-btn active'; pBtn.className = 'mode-btn';
                document.getElementById('ui-parenting').classList.add('hidden');
                document.getElementById('ui-learning').classList.remove('hidden');
            }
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
                document.getElementById('ai-status').innerText = "● " + data.ai_state.toUpperCase();
                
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
    telemetry.log("SYS", f"Learning Mode: {request.json['focus']} - {request.json['topic']}")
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
#   MAIN
# ==============================================================================
def main():
    if args.list_devices:
        print("Devices listed."); sys.exit(0)

    print("\n" + "="*60)
    print("   MUMAA SYSTEM V21.5 (SHARK TANK EDITION)   ".center(60))
    print("="*60)

    audio_mgr.select_devices()
    audio_mgr.calibrate_mic()
    audio_mgr.start_player_service()
    
    # Startup LED Test
    hardware.test_sequence()
    
    audio_mgr.start_mic_stream()
    brain.start_services()
    
    # Initialize state from persistence
    brain.mode = data_mgr.data['system_mode']
    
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
                            hardware.set_state("listening") # Return to breathing blue
                            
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