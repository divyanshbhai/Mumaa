#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v13.0)
================================================================================
   OPTIMIZED FOR RASPBERRY PI 4 (4GB) - REAL-TIME EDITION
   - VOICE: Configured for 'Amy' (Female).
   - AUTO-CONNECT: Configured for USB Mic & AV Jack.
   - INTERACTIVE MODE: AI asks questions back to keep kids engaged.
   - HYPER-CONCISE: Responses capped at ~15 words for speed.
================================================================================
"""

import os
# Set threading before importing heavy libraries
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import time
import json
import queue
import wave
import threading
import subprocess
import signal
import datetime
import re
import random
import shutil
import logging
import argparse
import collections
import urllib.request
import urllib.parse
from typing import Optional, Dict, List, Tuple

# --- Third Party Imports ---
try:
    import numpy as np
except ImportError:
    sys.exit("CRITICAL: 'numpy' is missing. Please run: pip install numpy")

try:
    from flask import Flask, request, jsonify, render_template_string, Response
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
    from gpiozero import RGBLED, Button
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
    PROFILE_FILE = os.path.join(BASE_DIR, "child_profile.json")
    
    # Audio
    MIC_RATE = 16000
    CHUNK_SIZE = 4000 # Tuned for Vosk
    CHANNELS = 1
    SAMPLE_WIDTH = 2
    
    # VAD & Timing 
    VAD_THRESHOLD_DEFAULT = 0.01 # Increased sensitivity for kids (was 0.02)
    SILENCE_LIMIT = 1.0        # Fast silence detection for commands
    
    # Device Auto-Selection Keywords (Priority)
    # The system will auto-select devices containing these strings if arguments aren't provided
    DEFAULT_INPUT_MATCH = "USB_PnP_Sound_Device"  # Specific USB Mic
    DEFAULT_OUTPUT_MATCH = "stereo-fallback" # Specific AV/Jack Output

    # AI Models
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "qwen2.5:0.5b" 
    
    # VOSK Model Path (Must act as local folder named 'model')
    VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
    
    PIPER_BIN = "./piper/piper"
    # FEMALE VOICE MODEL (Amy - Low for Speed, Medium for Quality)
    PIPER_MODEL = "./piper/en_US-amy-low.onnx"
    
    # Wake Words (Vosk uses lowercase)
    WAKE_WORDS = ["mama", "muma", "momma", "mom", "hey mama", "mumaa"]
    
    # GPIO
    LED_PINS = (17, 27, 22) 
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly"]

os.makedirs(Config.TEMP_DIR, exist_ok=True)
os.makedirs(Config.HISTORY_DIR, exist_ok=True)
os.makedirs(Config.SYLLABUS_DIR, exist_ok=True)

# ==============================================================================
#   DATA MANAGEMENT
# ==============================================================================

class DataManager:
    def __init__(self):
        self.profile = {"name": "Kid", "age": "5", "gender": "Boy", "likes": "Stories", "dislikes": "Homework", "goal": "Learning"}
        self.load_profile()
    def load_profile(self):
        if os.path.exists(Config.PROFILE_FILE):
            try:
                with open(Config.PROFILE_FILE, 'r') as f: self.profile = json.load(f)
            except: pass
    def save_profile(self, data):
        self.profile.update(data)
        with open(Config.PROFILE_FILE, 'w') as f: json.dump(self.profile, f)
    def scan_syllabus(self):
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
        return structure

data_mgr = DataManager()
KNOWLEDGE_BASE_FALLBACK = {
    "parenting": {"0-1": "Focus: Colic. Persona: Gentle.", "1-3": "Focus: Tantrums. Persona: Coach.", "3-5": "Focus: Social. Persona: Expert.", "5-7": "Focus: School. Persona: Mentor.", "7-10": "Focus: Peers. Persona: Advisor."},
    "learning": {"class_1": "Class 1 NCERT.", "class_2": "Class 2 NCERT.", "class_3": "Class 3 NCERT."}
}

# ==============================================================================
#   TELEMETRY
# ==============================================================================
class Telemetry:
    def __init__(self):
        self.logs = []; self.start_time = time.time(); self.interactions = 0
    def log(self, source, message):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.logs.append({"time": timestamp, "source": source, "message": message})
        if len(self.logs) > 50: self.logs.pop(0)
        icon = {"USER": "👤", "MUMAA": "🤖", "SYS": "⚙️", "ERROR": "❌"}.get(source, "📌")
        print(f"[{timestamp}] {icon} {source}: {message}")
    def get_stats(self):
        uptime = int(time.time() - self.start_time)
        temp = "N/A"
        try:
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f: temp = f"{int(f.read()) / 1000}°C"
        except: pass
        return {"uptime": f"{uptime // 60}m {uptime % 60}s", "interactions": self.interactions, "cpu_temp": temp}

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
                telemetry.log("SYS", "Hardware initialized.")
            except: pass
    def set_state(self, state):
        if not self.led: return
        try:
            self.led.off()
            if state == "boot": self.led.color = (1, 0, 1) # Purple
            elif state == "listening": self.led.color = (0, 0, 1) # Blue
            elif state == "wake": self.led.color = (0, 1, 1) # Cyan (Wake Word Heard)
            elif state == "speaking": self.led.blink(0.2, 0.1, on_color=(0, 1, 0), off_color=(0, 0, 0))
            elif state == "error": self.led.blink(0.1, 0.1, on_color=(1, 0, 0), off_color=(0, 0, 0))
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
        # 1. Use command line args if provided
        if args.input_device: self.input_device = args.input_device
        if args.output_device: self.output_device = args.output_device
        
        ins, outs = self.discover_devices()

        # 2. Auto-select defaults based on Config preference (No prompts)
        if not self.input_device:
            # Try to find user's preferred USB Mic first
            self.input_device = next((d for d in ins if Config.DEFAULT_INPUT_MATCH in d), None)
            # Fallback to default
            if not self.input_device: self.input_device = "default"
        
        if not self.output_device:
            # Try to find user's preferred AV Jack / ALSA Output
            self.output_device = next((d for d in outs if Config.DEFAULT_OUTPUT_MATCH in d), None)
            # Fallback to default
            if not self.output_device: self.output_device = "default"

        telemetry.log("SYS", f"Auto-Selected Input: {self.input_device}")
        telemetry.log("SYS", f"Auto-Selected Output: {self.output_device}")

    def calibrate_mic(self):
        telemetry.log("SYS", "Calibrating (Silence)...")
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
        """Starts a persistent background thread to read mic data and push to queue."""
        def worker():
            cmd = self._get_rec_cmd()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            while True:
                # If AI is speaking, drain and ignore (Echo Rejection)
                if self.is_speaking:
                    proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                    continue
                
                data = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                if not data: break
                self.mic_queue.put(data)
                
            proc.terminate()
        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def stop_playback(self):
        if self.player_process:
            try:
                self.player_process.kill()
                self.player_process.wait()
            except:
                pass
            self.player_process = None
        with self.output_queue.mutex:
            self.output_queue.queue.clear()
        self.is_speaking = False
        telemetry.log("SYS", "🛑 Playback Interrupted")

    def play_ding(self):
        """Plays a pleasant Ding-Dong sound (High -> Low)"""
        try:
            # Note 1: High (880Hz - A5)
            duration1 = 0.15
            t1 = np.linspace(0, duration1, int(Config.MIC_RATE * duration1), False)
            note1 = np.sin(2 * np.pi * 880 * t1) * 0.8
            
            # Note 2: Low (659Hz - E5)
            duration2 = 0.25
            t2 = np.linspace(0, duration2, int(Config.MIC_RATE * duration2), False)
            note2 = np.sin(2 * np.pi * 659 * t2) * 0.6
            
            # Fade out
            note2 = note2 * np.linspace(1, 0, len(note2))
            
            audio = np.concatenate((note1, note2))
            audio = (audio * 32767).astype(np.int16).tobytes()
            self.output_queue.put(audio)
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
                        if self.player_process: self.player_process.kill()
                    except: pass
                    self.player_process = None
                
                if self.output_queue.empty():
                    self.is_speaking = False; hardware.set_state("off")
                self.output_queue.task_done()
            if self.player_process: self.player_process.terminate()

        t = threading.Thread(target=worker, daemon=True)
        t.start()

audio_mgr = AudioManager()

# ==============================================================================
#   MODULE: INTELLIGENCE (VOSK INTEGRATION)
# ==============================================================================

class IntelligenceCore:
    def __init__(self):
        self.client = OpenAI(base_url=Config.OLLAMA_HOST, api_key="ollama")
        self.mode = "parenting"
        self.sub_mode = "0-1"
        self.subject = "General"
        self.tts_proc = None
        self.command_queue = queue.Queue()
        self.is_awake = False
        
        # Vosk Setup
        if not os.path.exists(Config.VOSK_MODEL_PATH):
            telemetry.log("ERROR", f"Vosk model not found at '{Config.VOSK_MODEL_PATH}'.")
            telemetry.log("ERROR", "Please download model from alphacephei.com/vosk/models and extract here.")
            sys.exit(1)
            
        try:
            telemetry.log("SYS", "Loading Vosk Model...")
            self.model = vosk.Model(Config.VOSK_MODEL_PATH)
            self.rec = vosk.KaldiRecognizer(self.model, Config.MIC_RATE)
            telemetry.log("SYS", "Vosk Loaded.")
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
            telemetry.log("ERROR", f"Missing Voice Model (Amy): {Config.PIPER_MODEL}")
            telemetry.log("INFO", "Download 'en_US-amy-low.onnx' for fast female voice.")

    def _warmup_llm(self):
        telemetry.log("SYS", "Warming up LLM...")
        try:
            self.client.chat.completions.create(model=Config.OLLAMA_MODEL, messages=[{"role":"user", "content":"hi"}], max_tokens=1)
            telemetry.log("SYS", "LLM Warmup Complete.")
        except Exception as e:
            telemetry.log("WARN", f"LLM Warmup failed: {e}")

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
            if clean:
                self.tts_proc.stdin.write((clean + "\n").encode())
                self.tts_proc.stdin.flush()
        except: pass

    def get_system_prompt(self):
        identity = (
            "You are MUMAA, a loving, screen-free companion for kids and parents. "
            "USP: Privacy-first. Mission: Reduce screen time."
        )
        profile_str = f"Child: {data_mgr.profile['name']} ({data_mgr.profile['age']}yo). Likes: {data_mgr.profile['likes']}."
        
        context_data = ""
        # STRICT LANGUAGE CONSTRAINT
        lang_constraint = "Strictly answer in English or Hinglish. Never use Chinese characters."
        
        if self.mode == "parenting":
            kb = KNOWLEDGE_BASE_FALLBACK["parenting"].get(self.sub_mode, "General Parenting")
            try:
                path = os.path.join(Config.SYLLABUS_DIR, f"parenting_{self.sub_mode}.txt")
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8') as f: context_data = f.read()[:2000]
                else: context_data = kb
            except: context_data = kb
            prompt = f"{identity} {profile_str} MODE: Parenting. CONTEXT: {context_data}. Be gentle, supportive, and caring. {lang_constraint}"
        else:
            kb = f"General {self.subject}"
            try:
                cls_folder = next((d for d in os.listdir(Config.SYLLABUS_DIR) if self.sub_mode.replace(" ", "").lower() in d.replace(" ", "").lower()), None)
                if cls_folder:
                    subj_file = next((f for f in os.listdir(os.path.join(Config.SYLLABUS_DIR, cls_folder)) if self.subject.lower() in f.lower()), None)
                    if subj_file:
                        path = os.path.join(Config.SYLLABUS_DIR, cls_folder, subj_file)
                        with open(path, 'r', encoding='utf-8') as f: context_data = f.read()[:2500]
                        telemetry.log("SYS", f"Teaching from: {subj_file}")
                    else: context_data = kb
                else: context_data = kb
            except: context_data = kb
            prompt = f"{identity} {profile_str} MODE: Teacher. Subject: {self.subject}. SYLLABUS: {context_data}. Explain simply. Use their likes ({data_mgr.profile['likes']}). Ask a fun question back! Max 15 words. {lang_constraint}"
        return prompt

    def generate_response(self, user_text, history):
        if any(word in user_text.lower() for word in Config.BAD_WORDS):
            return "I cannot discuss that, sweetheart."

        messages = [{"role": "system", "content": self.get_system_prompt()}] + history
        try:
            completion = self.client.chat.completions.create(
                model=Config.OLLAMA_MODEL, 
                messages=messages, 
                stream=True,
                extra_body={"keep_alive": "5m"} 
            )
            full_resp = ""; buffer = ""
            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    if "<think>" in token or "</think>" in token: continue
                    print(token, end="", flush=True)
                    full_resp += token; buffer += token
                    if any(p in token for p in [".", "?", "!", "\n"]) or (len(buffer) > 50 and any(p in token for p in [",", ";"])):
                         self.speak(buffer); buffer = ""
            if buffer: self.speak(buffer)
            return full_resp
        except:
            self.speak("Sorry darling, I had a little trouble thinking.")
            return None

brain = IntelligenceCore()

# ==============================================================================
#   WEB PORTAL
# ==============================================================================
app = Flask(__name__)
# [Same HTML Template as before, omitted for brevity but assumed present]
WEB_UI_TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>MUMAA Dashboard</title><style>body{font-family:sans-serif;background:#eee;padding:20px;text-align:center}.card{background:white;padding:20px;margin:10px auto;max-width:500px;border-radius:10px;box-shadow:0 2px 5px rgba(0,0,0,0.1)}select,button{width:100%;padding:10px;margin-top:10px}</style></head><body><h1>MUMAA Dashboard</h1><div class="card"><h3>Settings</h3><select id="mode"><option value="parenting">Parenting</option><option value="learning">Learning</option></select><select id="sub_mode"><option value="0-1">0-1 Years</option><option value="1-3">1-3 Years</option><option value="3-5">3-5 Years</option><option value="class_1">Class 1</option><option value="class_2">Class 2</option></select><button onclick="save()">Update</button></div><script>async function save(){await fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:document.getElementById('mode').value,sub_mode:document.getElementById('sub_mode').value})});alert('Saved!')}</script></body></html>"""

@app.route('/')
def home(): return render_template_string(WEB_UI_TEMPLATE)

@app.route('/api/config', methods=['POST'])
def api_config():
    data = request.json
    brain.mode = data.get("mode", "parenting")
    brain.sub_mode = data.get("sub_mode", "0-1")
    brain.subject = data.get("subject", "General")
    telemetry.log("SYS", f"Config Updated: {brain.mode}")
    return jsonify({"status": "ok"})

@app.route('/api/profile', methods=['GET', 'POST'])
def api_profile():
    if request.method == 'POST':
        data_mgr.save_profile(request.json)
        return jsonify({"status": "ok"})
    return jsonify(data_mgr.profile)

@app.route('/api/syllabus')
def api_syllabus():
    return jsonify(data_mgr.scan_syllabus())

@app.route('/api/action', methods=['POST'])
def api_action():
    text = request.json.get("text")
    if text:
        brain.command_queue.put(text)
        return jsonify({"status": "ok"})
    return jsonify({"status": "error"}), 400

@app.route('/api/stats')
def api_stats():
    stats = telemetry.get_stats()
    stats["logs"] = list(reversed(telemetry.logs))[:20]
    return jsonify(stats)

# ==============================================================================
#   MAIN
# ==============================================================================
def main():
    if args.list_devices:
        print("\n--- Audio Devices ---")
        try: subprocess.run(["aplay", "-L"])
        except: pass
        sys.exit(0)

    print("\n" + "="*60)
    print("   MUMAA SYSTEM V13.0 (SHARK TANK EDITION)   ".center(60))
    print("="*60)

    audio_mgr.select_devices()
    audio_mgr.calibrate_mic()
    audio_mgr.start_player_service()
    
    # Start Continuous Mic Stream
    audio_mgr.start_mic_stream()
    
    brain.start_services()
    
    web = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False), daemon=True)
    web.start()
    
    print("\n✅ System Ready!")
    print(f"🌐 Dashboard: http://<RaspberryPi_IP>:5000")
    print("="*60 + "\n")

    history = []
    
    # VOSK REAL-TIME LOOP
    is_recording_command = False
    
    try:
        while True:
            # 1. Handle App Commands
            if not brain.command_queue.empty():
                cmd = brain.command_queue.get()
                telemetry.log("USER", f"App: {cmd}")
                audio_mgr.stop_playback()
                
                print("\n")
                full_resp = brain.generate_response(cmd, history)
                if full_resp:
                    telemetry.log("MUMAA", full_resp)
                    history.append({"role": "assistant", "content": full_resp})
                print("\n")
                continue

            # 2. Get Audio from Queue
            if not audio_mgr.mic_queue.empty():
                data = audio_mgr.mic_queue.get()
                
                # Check VAD level for LED feedback
                audio_data = np.frombuffer(data, dtype=np.int16)
                level = np.mean(np.abs(audio_data)) / 32768.0
                
                if brain.rec.AcceptWaveform(data):
                    # Full sentence received
                    res = json.loads(brain.rec.Result())
                    text = res.get("text", "")
                    
                    if text:
                        if is_recording_command:
                            # Finalize Command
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
                            
                        # Check Wake Word in final result (if not already recording)
                        elif any(w in text.lower() for w in Config.WAKE_WORDS):
                            telemetry.log("SYS", f"Wake Word Detected: {text}")
                            audio_mgr.play_ding()
                            audio_mgr.stop_playback() # Barge-in
                            hardware.set_state("wake")
                            is_recording_command = True
                            
                else:
                    # Partial Result (Streaming)
                    partial = json.loads(brain.rec.PartialResult())
                    p_text = partial.get("partial", "")
                    
                    # Real-time Wake Word Detection
                    if not is_recording_command and any(w in p_text.lower() for w in Config.WAKE_WORDS):
                         telemetry.log("SYS", f"Wake Word Detected (Fast): {p_text}")
                         audio_mgr.play_ding()
                         audio_mgr.stop_playback()
                         hardware.set_state("wake")
                         is_recording_command = True
                         brain.rec.Reset() # Clear buffer to start clean command recording

                    if is_recording_command and level > audio_mgr.vad_threshold:
                         hardware.set_state("listening")
                    elif is_recording_command:
                         hardware.set_state("wake") # Waiting for command
            
            else:
                time.sleep(0.005) # Prevent CPU hogging
            
    except KeyboardInterrupt:
        if brain.tts_proc: brain.tts_proc.kill()
        sys.exit(0)

if __name__ == "__main__":
    main()