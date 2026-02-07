#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v20.2)
================================================================================
   OPTIMIZED FOR RASPBERRY PI 4 (4GB) - FINAL INTEGRATED EDITION
   - FIXED: AttributeError in Web API (Data Structure Sync).
   - WAKE SOUND: Plays 'Ding-Dong' immediately upon hearing wake word.
   - DYNAMIC SYLLABUS: Class/Subject selection from folders.
   - HYBRID LEARNING: Combine Syllabus with Teaching Styles.
   - FULL APP INTEGRATION: Real-time sync between App and AI.
   - PERFORMANCE: Vosk STT + Qwen 2.5 (0.5B) + Piper TTS.
================================================================================
"""

import os
# Set threading priority for AI operations
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import time
import json
import queue
import wave
import threading
import subprocess
import datetime
import random
import argparse
import collections
import urllib.request
import urllib.parse
from typing import Optional, Dict, List

# --- Third Party Imports ---
try:
    import numpy as np
except ImportError:
    sys.exit("CRITICAL: 'numpy' is missing. Please run: pip install numpy")

try:
    from flask import Flask, request, jsonify, render_template_string
except ImportError:
    sys.exit("CRITICAL: 'flask' is missing. Please run: pip install flask")

try:
    from openai import OpenAI
except ImportError:
    sys.exit("CRITICAL: 'openai' library missing. Please run: pip install openai")

try:
    import vosk
except ImportError:
    print("CRITICAL: 'vosk' is missing. Please run: pip install vosk")
    sys.exit(1)

GPIO_AVAILABLE = False
try:
    from gpiozero import RGBLED
    GPIO_AVAILABLE = True
except ImportError:
    print("WARNING: 'gpiozero' not found. LED features will be simulated.")

# ==============================================================================
#   GLOBAL ARGUMENTS
# ==============================================================================
parser = argparse.ArgumentParser(description="MUMAA Prototype")
parser.add_argument('--input_device', default=None, help='Specific Input Device')
parser.add_argument('--output_device', default=None, help='Specific Output Device')
parser.add_argument('--list_devices', action='store_true', help='List all audio devices and exit')
args = parser.parse_args()

# ==============================================================================
#   CONFIGURATION & CONSTANTS
# ==============================================================================

class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    TEMP_DIR = "/dev/shm" if os.path.exists("/dev/shm") else os.path.join(BASE_DIR, "temp")
    SYLLABUS_DIR = os.path.join(BASE_DIR, "syllabus")
    HISTORY_DIR = os.path.join(BASE_DIR, "logs")
    # Single source of truth for persistence
    DATA_FILE = os.path.join(BASE_DIR, "mumaa_data.json")
    
    # Audio Settings
    MIC_RATE = 16000
    CHUNK_SIZE = 4000
    CHANNELS = 1
    SAMPLE_WIDTH = 2
    
    # VAD & Timing 
    VAD_THRESHOLD_DEFAULT = 0.015
    SILENCE_LIMIT = 0.8        
    PRE_ROLL_DURATION = 0.5    
    ECHO_CANCELLATION_DELAY = 1.5 
    
    # AI Models
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "qwen2.5:0.5b" 
    
    VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
    
    PIPER_BIN = "./piper/piper"
    PIPER_MODEL = "./piper/en_US-amy-low.onnx"
    
    # Wake Words 
    WAKE_WORDS = ["mama", "muma", "momma", "mom", "hey mama", "mumaa"]
    
    # GPIO
    LED_PINS = (17, 27, 22) 
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly"]

os.makedirs(Config.TEMP_DIR, exist_ok=True)
os.makedirs(Config.HISTORY_DIR, exist_ok=True)
os.makedirs(Config.SYLLABUS_DIR, exist_ok=True)

# ==============================================================================
#   DATA MANAGEMENT (PERSISTENCE)
# ==============================================================================

class DataManager:
    def __init__(self):
        # Default State with ALL fields
        self.data = {
            "system_mode": "parenting", # 'parenting' or 'learning'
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
                "focus": "Explainer",
                "mode": "Normal",
                "custom_content": ""
            },
            "last_cry_analysis": "No analysis yet."
        }
        self.load_data()

    def load_data(self):
        if os.path.exists(Config.DATA_FILE):
            try:
                with open(Config.DATA_FILE, 'r') as f:
                    loaded = json.load(f)
                    self._deep_update(self.data, loaded)
            except: pass

    def _deep_update(self, base, update):
        for k, v in update.items():
            if isinstance(v, dict) and k in base:
                self._deep_update(base[k], v)
            else:
                base[k] = v

    def save_data(self):
        try:
            with open(Config.DATA_FILE, 'w') as f:
                json.dump(self.data, f, indent=2)
        except: pass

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
        """Dynamic Syllabus Scanner"""
        structure = {}
        if not os.path.exists(Config.SYLLABUS_DIR): return structure
        
        for item in os.listdir(Config.SYLLABUS_DIR):
            path = os.path.join(Config.SYLLABUS_DIR, item)
            if os.path.isdir(path):
                class_name = item.replace("_", " ")
                subjects = ["General"]
                for f in os.listdir(path):
                    if f.endswith(".txt"): subjects.append(f.replace(".txt", "").replace("_", " ").title())
                structure[class_name] = sorted(list(set(subjects)))
        
        # Sort classes nicely
        sorted_structure = dict(sorted(structure.items()))
        return sorted_structure

data_mgr = DataManager()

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
#   TELEMETRY
# ==============================================================================
class Telemetry:
    def __init__(self):
        self.logs = []; self.start_time = time.time(); self.interactions = 0
        self.ai_state = "Idle"
        
    def log(self, source, message):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.logs.append({"time": timestamp, "source": source, "message": message})
        if len(self.logs) > 50: self.logs.pop(0)
        icon = {"USER": "👤", "MUMAA": "🤖", "SYS": "⚙️", "ERROR": "❌"}.get(source, "📌")
        print(f"[{timestamp}] {icon} {source}: {message}")
        
    def set_state(self, state):
        self.ai_state = state
        
    def get_stats(self):
        uptime = int(time.time() - self.start_time)
        temp = "N/A"
        ram_free = "N/A"
        try:
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f: temp = f"{int(f.read()) / 1000:.1f}°C"
            # Simple RAM check
            with open('/proc/meminfo', 'r') as f:
                 lines = f.readlines()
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
#   HARDWARE (LED)
# ==============================================================================
class HardwareManager:
    def __init__(self):
        self.led = None
        if GPIO_AVAILABLE:
            try:
                self.led = RGBLED(red=Config.LED_PINS[0], green=Config.LED_PINS[1], blue=Config.LED_PINS[2], active_high=True)
            except: pass
    def set_state(self, state):
        telemetry.set_state(state.title())
        if not self.led: return
        try:
            self.led.off()
            if state == "boot": self.led.color = (1, 0, 1) 
            elif state == "listening": self.led.color = (0, 0, 1) 
            elif state == "wake": self.led.color = (0, 1, 1) 
            elif state == "speaking": self.led.blink(0.2, 0.1, on_color=(0, 1, 0), off_color=(0, 0, 0))
            elif state == "error": self.led.blink(0.1, 0.1, on_color=(1, 0, 0), off_color=(0, 0, 0))
            elif state == "cry_analysis": self.led.blink(0.5, 0.5, on_color=(1, 0, 0), off_color=(1, 1, 1))
        except: pass

hardware = HardwareManager()

# ==============================================================================
#   AUDIO MANAGER
# ==============================================================================
def interactive_select(devices: List[str], title: str) -> str:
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
        try:
            res_in = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True)
            for line in res_in.stdout.splitlines():
                if ("input" in line or "bluez" in line) and "monitor" not in line: inputs.append(f"pulse:{line.split()[1]}")
            res_out = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True)
            for line in res_out.stdout.splitlines(): outputs.append(f"pulse:{line.split()[1]}")
        except: pass
        try:
            res_alsa = subprocess.run(["aplay", "-L"], capture_output=True, text=True)
            for line in res_alsa.stdout.splitlines():
                if "Headphones" in line:
                    card = line.split("=")[1] if "=" in line else line
                    outputs.append(f"plughw:CARD={card},DEV=0")
        except: pass
        inputs.append("default"); outputs.append("default")
        return inputs, outputs

    def select_devices(self):
        if args.input_device: self.input_device = args.input_device
        if args.output_device: self.output_device = args.output_device
        ins, outs = self.discover_devices()
        if not self.input_device:
            self.input_device = next((d for d in ins if "USB_PnP" in d), "default")
        if not self.output_device:
            self.output_device = next((d for d in outs if "stereo-fallback" in d), "default")
        telemetry.log("SYS", f"In: {self.input_device} | Out: {self.output_device}")

    def calibrate_mic(self):
        telemetry.log("SYS", "Calibrating...")
        hardware.set_state("boot")
        frames = self._capture_frames_sync(duration=2.0)
        hardware.set_state("off")
        if not frames: return
        samples = [np.mean(np.abs(np.frombuffer(f, dtype=np.int16)))/32768.0 for f in frames]
        avg_noise = np.mean(samples)
        self.vad_threshold = max(0.015, min(avg_noise * 2.0 + 0.005, 0.2))
        telemetry.log("SYS", f"Threshold: {self.vad_threshold:.4f}")

    def _get_rec_cmd(self):
        if "pulse" in self.input_device:
            cmd = ["parec", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1", "--latency-msec=20"]
            if ":" in self.input_device: cmd.extend(["-d", self.input_device.split(":")[1]])
        else:
            cmd = ["arecord", "-D", self.input_device, "-f", "S16_LE", f"-r{Config.MIC_RATE}", "-c1", "-t", "raw", "--buffer-size=4096"]
        return cmd

    def _capture_frames_sync(self, duration):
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
        def worker():
            while True:
                try:
                    cmd = self._get_rec_cmd()
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                    while True:
                        if self.is_speaking:
                            proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                            continue
                        data = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                        if not data: break
                        self.mic_queue.put(data)
                    proc.terminate()
                except:
                    time.sleep(1) # Retry if crashed
        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def stop_playback(self):
        if self.player_process:
            try:
                self.player_process.kill()
                self.player_process.wait()
            except: pass
            self.player_process = None
        with self.output_queue.mutex: self.output_queue.queue.clear()
        self.is_speaking = False
        telemetry.log("SYS", "🛑 Interrupted")

    def play_ding(self):
        try:
            duration = 0.15; t = np.linspace(0, duration, int(Config.MIC_RATE * duration), False)
            note = (np.sin(2 * np.pi * 880 * t) * 0.8 * 32767).astype(np.int16).tobytes()
            self.output_queue.put(note)
        except: pass

    def start_player_service(self):
        def worker():
            cmd = ["aplay", "-r", str(Config.MIC_RATE), "-f", "S16_LE", "-t", "raw", "-"]
            if "pulse" in self.output_device:
                cmd = ["pacat", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1", "--latency-msec=100"]
                if ":" in self.output_device: cmd.extend(["-d", self.output_device.split(":")[1]])
            elif self.output_device != "default": cmd.extend(["-D", self.output_device])

            while True:
                chunk = self.output_queue.get()
                if chunk is None: break
                if self.player_process is None or self.player_process.poll() is not None:
                    try: self.player_process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                    except: self.output_queue.task_done(); continue

                self.is_speaking = True
                hardware.set_state("speaking")
                try:
                    self.player_process.stdin.write(chunk)
                    self.player_process.stdin.flush()
                except: 
                    try:
                        self.player_process.kill()
                    except: pass
                    self.player_process = None
                
                if self.output_queue.empty(): self.is_speaking = False; hardware.set_state("off")
                self.output_queue.task_done()
            if self.player_process: self.player_process.terminate()
        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def set_volume(self, val):
        try: subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{val}%"])
        except: pass
        try: subprocess.run(["amixer", "sset", "Master", f"{val}%"])
        except: pass

audio_mgr = AudioManager()

# ==============================================================================
#   MODULE: INTELLIGENCE
# ==============================================================================

class IntelligenceCore:
    def __init__(self):
        self.client = OpenAI(base_url=Config.OLLAMA_HOST, api_key="ollama")
        self.tts_proc = None
        self.command_queue = queue.Queue()
        self.is_awake = False
        
        if not os.path.exists(Config.VOSK_MODEL_PATH):
            telemetry.log("ERROR", f"Vosk missing: {Config.VOSK_MODEL_PATH}")
            sys.exit(1)
        try:
            self.model = vosk.Model(Config.VOSK_MODEL_PATH)
            self.rec = vosk.KaldiRecognizer(self.model, Config.MIC_RATE)
        except: sys.exit(1)

    def start_services(self):
        self._start_piper()
        self._warmup_llm()

    def _warmup_llm(self):
        try:
            self.client.chat.completions.create(model=Config.OLLAMA_MODEL, messages=[{"role":"user", "content":"hi"}], max_tokens=1)
            telemetry.log("SYS", "LLM Ready.")
        except: telemetry.log("WARN", "LLM Warmup failed.")

    def _start_piper(self):
        try:
            cmd = [Config.PIPER_BIN, '--model', Config.PIPER_MODEL, '--output-raw']
            self.tts_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            def reader():
                while True:
                    if self.tts_proc.poll() is not None: self._start_piper(); break
                    try:
                        chunk = self.tts_proc.stdout.read(4096)
                        if chunk: audio_mgr.output_queue.put(chunk)
                    except: break
            threading.Thread(target=reader, daemon=True).start()
        except: pass

    def speak(self, text):
        if not text or not self.tts_proc: return
        try:
            clean = text.replace('\n', ' ').strip()
            if clean: self.tts_proc.stdin.write((clean + "\n").encode()); self.tts_proc.stdin.flush()
        except: pass

    def get_system_prompt(self):
        mode = data_mgr.data['system_mode']
        profile = data_mgr.data['profile']
        
        identity = "You are MUMAA. USP: Screen-free, privacy-first."

        if mode == "parenting":
            age = profile['age']
            kb = KNOWLEDGE_BASE_DEFAULTS["parenting"].get(age, "General Parenting")
            return f"{identity} MODE: Parenting Guide. Child: {age}, Gender: {profile['gender']}. Parent Goal: {profile['goal']}. {kb}. Be supportive, gentle, caring. English only."
            
        elif mode == "learning":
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
                    # Look for file: syllabus/Class 1/Math.txt
                    path = os.path.join(Config.SYLLABUS_DIR, cls.replace(" ", "_"), f"{subj}.txt")
                    if os.path.exists(path):
                        with open(path, 'r') as f: content = f.read()[:2000]
                        content_source = f"SYLLABUS: {content}"
                        telemetry.log("SYS", f"Loaded: {path}")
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
        if any(w in user_text.lower() for w in Config.BAD_WORDS): return "I cannot discuss that."
        messages = [{"role": "system", "content": self.get_system_prompt()}] + history
        try:
            completion = self.client.chat.completions.create(model=Config.OLLAMA_MODEL, messages=messages, stream=True)
            full_resp = ""; buffer = ""
            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    if "<think>" in token or "</think>" in token: continue
                    print(token, end="", flush=True)
                    full_resp += token; buffer += token
                    if any(p in token for p in [".", "?", "!", "\n"]) or len(buffer) > 50:
                         self.speak(buffer); buffer = ""
            if buffer: self.speak(buffer)
            return full_resp
        except: return None

    def analyze_cry(self):
        telemetry.log("MUMAA", "Listening to baby...")
        hardware.set_state("cry_analysis")
        frames = audio_mgr._capture_frames_sync(4.0)
        hardware.set_state("off")
        samples = [np.mean(np.abs(np.frombuffer(f, dtype=np.int16)))/32768.0 for f in frames]
        volume = np.mean(samples)
        age = data_mgr.data['profile']['age']
        
        if volume > 0.05:
            reason = "Hunger/Discomfort"
            if age == "0-1": reason = "Colic or Wet Diaper"
            elif age == "1-3": reason = "Tantrum"
            resp = f"Detected distress. For {age}, check: {reason}."
        else:
            resp = "I didn't hear a loud cry."
            
        telemetry.log("MUMAA", resp)
        data_mgr.update_cry_result(resp) # Save for UI
        self.speak(resp)
        return resp

brain = IntelligenceCore()

# ==============================================================================
#   WEB PORTAL (PROFESSIONAL APP UI)
# ==============================================================================
app = Flask(__name__)
# Professional Mobile App UI with Dynamic Features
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
        .hidden { display: none !important; }
        .chat-box { height: 50vh; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 10px; }
        .msg { padding: 10px 15px; border-radius: 18px; max-width: 80%; font-size: 0.9rem; line-height: 1.4; }
        .msg-user { align-self: flex-end; background: var(--primary); color: white; border-bottom-right-radius: 4px; }
        .msg-ai { align-self: flex-start; background: #f1f2f6; color: var(--dark); border-bottom-left-radius: 4px; }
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
                <button class="btn btn-purple" onclick="saveLearning()">Load & Start Teaching</button>
            </div>
            
             <div class="card">
                <h3><i class="fas fa-puzzle-piece"></i> Quiz Master</h3>
                <button class="btn btn-secondary" onclick="triggerAction('Start a quiz for me')">Start Quick Quiz</button>
            </div>
        </div>

        <!-- DEVICE -->
        <div id="tab-device" class="section">
            <div class="card">
                <h3><i class="fas fa-sliders-h"></i> Controls</h3>
                <label>System Volume</label>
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
            }
        }

        async function loadData() {
            const res = await fetch('/api/data');
            const d = await res.json();
            
            // Set Mode & UI
            updateModeUI(d.system_mode);
            
            // Fill Profile
            const p = d.profile;
            document.getElementById('p_name').value = p.name || '';
            document.getElementById('p_age').value = p.age || '0-1';
            document.getElementById('p_gender').value = p.gender || 'Boy';
            document.getElementById('p_likes').value = p.likes || '';
            document.getElementById('p_dislikes').value = p.dislikes || '';
            document.getElementById('p_goal').value = p.goal || '';
            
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
def get_data(): return jsonify(data_mgr.data) # Correctly returns full data object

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
#   MAIN
# ==============================================================================
def main():
    if args.list_devices:
        print("Devices listed."); sys.exit(0)

    print("\n" + "="*60)
    print("   MUMAA SYSTEM V20.2 (SHARK TANK EDITION)   ".center(60))
    print("="*60)

    audio_mgr.select_devices()
    audio_mgr.calibrate_mic()
    audio_mgr.start_player_service()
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
                            hardware.set_state("off")
                            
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
                        hardware.set_state("listening")
            
            else:
                time.sleep(0.005) 
            
    except KeyboardInterrupt:
        if brain.tts_proc: brain.tts_proc.kill()
        sys.exit(0)

if __name__ == "__main__":
    main()