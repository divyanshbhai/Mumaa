#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v3.0)
================================================================================
   OPTIMIZED FOR RASPBERRY PI 4 (4GB) - ULTRA LOW LATENCY EDITION
   - Native HTTP requests (No curl overhead)
   - Aggressive VAD tuning (Alexa-like responsiveness)
   - Qwen 2.5 (1.5B) integration for superior math/reasoning on edge
================================================================================
"""

import os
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
    # RAM Disk is critical for speed on Pi
    TEMP_DIR = "/dev/shm" if os.path.exists("/dev/shm") else os.path.join(BASE_DIR, "temp")
    RECORDING_FILE = os.path.join(TEMP_DIR, "mumaa_input.wav")
    HISTORY_DIR = os.path.join(BASE_DIR, "logs")
    
    # Audio
    MIC_RATE = 16000
    CHUNK_SIZE = 4096 
    CHANNELS = 1
    SAMPLE_WIDTH = 2
    
    # VAD & Timing (Alexa-like Snappiness)
    VAD_THRESHOLD_DEFAULT = 0.03
    SILENCE_LIMIT = 1.0        # Tightened to 1.0s for fast turn-taking
    MAX_SPEECH_DURATION = 15.0
    MIN_SPEECH_DURATION = 0.4
    PRE_ROLL_DURATION = 0.5    # Shorter pre-roll to save processing
    
    # AI Models
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    # Switch to Qwen 2.5 (1.5B) for superior reasoning on Pi 4
    # User must run: ollama pull qwen2.5:1.5b
    OLLAMA_MODEL = "qwen2.5:1.5b"
    
    WHISPER_BIN_CLI = "./whisper.cpp/main"
    WHISPER_BIN_SRV = "./whisper.cpp/server"
    WHISPER_MODEL = "./whisper.cpp/models/ggml-tiny.bin" # Use 'base.en' if available, tiny.en for speed
    
    PIPER_BIN = "./piper/piper"
    PIPER_MODEL = "./piper/en_US-amy-medium.onnx"
    
    # GPIO
    LED_PINS = (17, 27, 22) 
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly"]

os.makedirs(Config.TEMP_DIR, exist_ok=True)
os.makedirs(Config.HISTORY_DIR, exist_ok=True)

# ==============================================================================
#   KNOWLEDGE BASE
# ==============================================================================

KNOWLEDGE_BASE = {
    "parenting": {
        "0-1": {
            "focus": "Infant Care, Cry Analysis",
            "common_issues": "Colic, Reflux, Sleep regression",
            "persona": "You are a gentle pediatrician assistant. Help the parent understand why the baby might be crying."
        },
        "1-3": {
            "focus": "Toddler Behavior, Speech",
            "common_issues": "Tantrums, Biting, Picky eating",
            "persona": "You are a patient parenting coach. Suggest distraction techniques."
        },
        "3-5": {
            "focus": "Social Skills, Preschool",
            "common_issues": "Nightmares, Sharing, Bed-wetting",
            "persona": "You are a child psychologist assistant. Validate feelings."
        },
        "5-10": {
            "focus": "School, Confidence",
            "common_issues": "Homework, Bullying, Screen time",
            "persona": "You are a mentor. Encourage open communication."
        }
    },
    "learning": {
        "class_1": {
            "math": "Addition 1-20, shapes, patterns.",
            "english": "Phonics, sight words.",
            "science": "Animals, plants, seasons.",
            "persona": "You are a cheerful Class 1 teacher. Keep calculations accurate and simple."
        },
        "class_2": {
            "math": "2-digit math, money, time.",
            "english": "Reading comprehension, nouns/verbs.",
            "science": "Water cycle, food groups.",
            "persona": "You are an encouraging Class 2 teacher."
        },
        "class_3": {
            "math": "Multiplication tables, division.",
            "english": "Grammar, paragraphs.",
            "science": "Solar system, matter.",
            "persona": "You are an engaging Class 3 teacher."
        }
    }
}

# ==============================================================================
#   MODULE: TELEMETRY
# ==============================================================================

class Telemetry:
    def __init__(self):
        self.logs = []
        self.start_time = time.time()
        self.interactions = 0
    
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
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
                temp = f"{int(f.read()) / 1000}°C"
        except: pass
        return {"uptime": f"{uptime // 60}m {uptime % 60}s", "interactions": self.interactions, "cpu_temp": temp}

telemetry = Telemetry()

# ==============================================================================
#   MODULE: HARDWARE (LED)
# ==============================================================================

class HardwareManager:
    def __init__(self):
        self.led = None
        if GPIO_AVAILABLE:
            try:
                # Common Cathode (Long leg GND) = active_high=True
                self.led = RGBLED(red=Config.LED_PINS[0], green=Config.LED_PINS[1], blue=Config.LED_PINS[2], active_high=True)
                telemetry.log("SYS", "Hardware initialized.")
            except: pass

    def set_state(self, state):
        if not self.led: return
        try:
            self.led.off()
            if state == "boot": self.led.color = (1, 0, 1)
            elif state == "listening": self.led.color = (0, 0, 1)
            elif state == "thinking": self.led.blink(0.3, 0.3, on_color=(1, 0.5, 0), off_color=(0, 0, 0))
            elif state == "speaking": self.led.blink(0.2, 0.1, on_color=(0, 1, 0), off_color=(0, 0, 0))
            elif state == "error": self.led.blink(0.1, 0.1, on_color=(1, 0, 0), off_color=(0, 0, 0))
        except: pass

hardware = HardwareManager()

# ==============================================================================
#   MODULE: AUDIO MANAGER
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
        self.vad_threshold = Config.VAD_THRESHOLD_DEFAULT
        self.is_speaking = False
        # Circular buffer for pre-roll (captures audio BEFORE trigger)
        self.preroll_buffer = collections.deque(maxlen=int(Config.MIC_RATE / Config.CHUNK_SIZE * Config.PRE_ROLL_DURATION))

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
        if not self.input_device: self.input_device = interactive_select(ins, "Input (Mic)")
        if not self.output_device: self.output_device = interactive_select(outs, "Output (Speaker)")
        
        telemetry.log("SYS", f"In: {self.input_device} | Out: {self.output_device}")

    def calibrate_mic(self):
        telemetry.log("SYS", "Calibrating (Silence)...")
        hardware.set_state("boot")
        frames = self.capture_chunk(duration=2.0)
        hardware.set_state("off")
        if not frames: return
        rms_values = [np.sqrt(np.mean((np.frombuffer(f, dtype=np.int16)/32768.0)**2)) for f in frames]
        avg_noise = np.mean(rms_values)
        self.vad_threshold = max(0.02, min(avg_noise * 2.5, 0.15)) # Lower multiplier for kids
        telemetry.log("SYS", f"Threshold: {self.vad_threshold:.4f}")

    def capture_chunk(self, duration=None):
        cmd = self._get_rec_cmd()
        frames = []
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            start = time.time()
            while True:
                data = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                if not data: break
                frames.append(data)
                if duration and (time.time() - start) > duration: break
            proc.terminate()
        except: return None
        return frames

    def _get_rec_cmd(self):
        if "pulse" in self.input_device:
            cmd = ["parec", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1"]
            if ":" in self.input_device: cmd.extend(["-d", self.input_device.split(":")[1]])
        else:
            cmd = ["arecord", "-D", self.input_device, "-f", "S16_LE", f"-r{Config.MIC_RATE}", "-c1", "-t", "raw"]
        return cmd

    def listen_loop(self):
        cmd = self._get_rec_cmd()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        
        frames = []
        recording = False
        silence_start = None
        speech_start = 0
        
        telemetry.log("SYS", "Listening...")
        hardware.set_state("off")

        while True:
            if self.is_speaking:
                time.sleep(0.1)
                proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH) # Flush
                continue

            raw = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
            if not raw: break
            
            try:
                audio_data = np.frombuffer(raw, dtype=np.int16)
                # Fast RMS
                rms = np.sqrt(np.mean(np.square(audio_data, dtype=np.float32) / (32768.0**2)))
            except: continue

            if not recording:
                # Always add to pre-roll buffer when NOT recording
                self.preroll_buffer.append(raw)
                
                if rms > self.vad_threshold:
                    telemetry.log("SYS", "Speech detected")
                    hardware.set_state("listening")
                    recording = True
                    # Dump pre-roll into frames (Recover the start of the sentence)
                    frames = list(self.preroll_buffer) 
                    frames.append(raw)
                    speech_start = time.time()
            else:
                frames.append(raw)
                if rms < self.vad_threshold:
                    if silence_start is None: silence_start = time.time()
                    elif time.time() - silence_start > Config.SILENCE_LIMIT:
                        hardware.set_state("processing")
                        proc.terminate()
                        return b''.join(frames)
                else:
                    silence_start = None
                
                if (time.time() - speech_start) > Config.MAX_SPEECH_DURATION:
                    proc.terminate()
                    return b''.join(frames)
        
        if proc.poll() is None: proc.terminate()
        return None

    def start_player_service(self):
        def worker():
            cmd = ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"]
            if "pulse" in self.output_device:
                cmd = ["pacat", "--format=s16le", "--rate=22050", "--channels=1", "--latency-msec=50"]
                if ":" in self.output_device: cmd.extend(["-d", self.output_device.split(":")[1]])
            elif self.output_device != "default": cmd.extend(["-D", self.output_device])

            player_proc = None
            while True:
                chunk = self.output_queue.get()
                if chunk is None: break
                
                if player_proc is None or player_proc.poll() is not None:
                    try: player_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                    except: self.output_queue.task_done(); continue

                self.is_speaking = True
                hardware.set_state("speaking")
                try:
                    player_proc.stdin.write(chunk)
                    player_proc.stdin.flush()
                except: 
                    # Fix for SyntaxError: split try-except
                    try:
                        if player_proc:
                            player_proc.kill()
                    except:
                        pass
                    player_proc = None
                
                if self.output_queue.empty():
                    self.is_speaking = False
                    hardware.set_state("off")
                self.output_queue.task_done()
            if player_proc: player_proc.terminate()

        t = threading.Thread(target=worker, daemon=True)
        t.start()

audio_mgr = AudioManager()

# ==============================================================================
#   MODULE: INTELLIGENCE
# ==============================================================================

class IntelligenceCore:
    def __init__(self):
        self.client = OpenAI(base_url=Config.OLLAMA_HOST, api_key="ollama")
        self.mode = "parenting"
        self.sub_mode = "0-1"
        self.subject = "General"
        self.tts_proc = None
        self.stt_server_active = False

    def start_services(self):
        self._start_piper()
        self._start_whisper_server()

    def _start_piper(self):
        try:
            cmd = [Config.PIPER_BIN, '--model', Config.PIPER_MODEL, '--output-raw']
            self.tts_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            
            def reader():
                while True:
                    if self.tts_proc.poll() is not None: 
                        self._start_piper(); break
                    try:
                        chunk = self.tts_proc.stdout.read(4096)
                        if chunk: audio_mgr.output_queue.put(chunk)
                    except: break
            threading.Thread(target=reader, daemon=True).start()
        except: pass

    def _start_whisper_server(self):
        if not os.path.exists(Config.WHISPER_BIN_SRV):
            telemetry.log("WARN", "Whisper Server missing. STT will be slow (~10s).")
            telemetry.log("WARN", "RUN 'make server' in whisper.cpp folder to enable 2s speed!")
            return

        # FORCE MODEL TO RAM for speed check
        ram_model_path = os.path.join(Config.TEMP_DIR, "stt_model.bin")
        if not os.path.exists(ram_model_path) and os.path.exists(Config.WHISPER_MODEL):
            telemetry.log("SYS", "Caching AI Model to RAM (Please wait)...")
            shutil.copy(Config.WHISPER_MODEL, ram_model_path)
            Config.WHISPER_MODEL = ram_model_path

        cmd = [Config.WHISPER_BIN_SRV, "-m", Config.WHISPER_MODEL, "--port", "8088", "-l", "en"]
        try:
            # Enforce 4 threads for speed
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "4"
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            time.sleep(3)
            if proc.poll() is None:
                self.stt_server_active = True
                telemetry.log("SYS", "Whisper Server Active (Fast Mode Enabled)")
            else:
                telemetry.log("ERROR", "Whisper Server failed.")
        except: pass

    def transcribe(self, wav_path):
        # Native Python HTTP Request (Zero subprocess overhead)
        if self.stt_server_active:
            try:
                # Boundary for multipart/form-data
                boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
                data = []
                data.append(f'--{boundary}'.encode())
                data.append(f'Content-Disposition: form-data; name="file"; filename="audio.wav"'.encode())
                data.append('Content-Type: audio/wav'.encode())
                data.append(''.encode())
                with open(wav_path, 'rb') as f:
                    data.append(f.read())
                data.append(f'--{boundary}--'.encode())
                data.append(''.encode())
                
                body = b'\r\n'.join(data)
                req = urllib.request.Request(
                    "http://127.0.0.1:8088/inference", 
                    data=body,
                    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}
                )
                
                with urllib.request.urlopen(req) as response:
                    res_json = json.loads(response.read().decode('utf-8'))
                    return res_json.get("text", "").strip()
            except Exception as e:
                telemetry.log("WARN", f"STT Server request failed: {e}")
        
        # CLI Fallback (Slow)
        cmd = [Config.WHISPER_BIN_CLI, "-m", Config.WHISPER_MODEL, "-f", wav_path, "-t", "4", "-p", "4", "-l", "en", "-nt", "-bs", "1"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
            return res.stdout.strip()
        except: return ""

    def speak(self, text):
        if not text or not self.tts_proc: return
        try:
            clean = text.replace('\n', ' ').strip()
            if clean:
                self.tts_proc.stdin.write((clean + "\n").encode())
                self.tts_proc.stdin.flush()
        except: pass

    def get_system_prompt(self):
        constraint = "Keep answers concise and conversational (1-2 sentences). Be accurate."
        if self.mode == "parenting":
            kb = KNOWLEDGE_BASE["parenting"].get(self.sub_mode, {})
            return f"You are MUMAA. Child Age: {self.sub_mode}. {kb.get('persona')} {constraint} No emojis."
        else:
            kb = KNOWLEDGE_BASE["learning"].get(f"class_{self.sub_mode}", {})
            return f"You are MUMAA. Class {self.sub_mode}. Subject: {self.subject}. {kb.get('persona')} {constraint} No emojis."

    def generate_response(self, user_text, history):
        if any(word in user_text.lower() for word in Config.BAD_WORDS):
            return "I cannot discuss that."

        messages = [{"role": "system", "content": self.get_system_prompt()}] + history
        try:
            completion = self.client.chat.completions.create(model=Config.OLLAMA_MODEL, messages=messages, stream=True)
            full_resp = ""; buffer = ""
            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    print(token, end="", flush=True)
                    full_resp += token; buffer += token
                    if any(p in token for p in [".", "?", "!", "\n"]):
                        self.speak(buffer); buffer = ""
            if buffer: self.speak(buffer)
            return full_resp
        except:
            self.speak("Sorry, I had trouble thinking.")
            return None

brain = IntelligenceCore()

# ==============================================================================
#   WEB PORTAL
# ==============================================================================
app = Flask(__name__)
# (HTML Template identical to previous for brevity - injected here)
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
    print("   MUMAA SYSTEM V3.0 (SHARK TANK EDITION)   ".center(60))
    print("="*60)

    audio_mgr.select_devices()
    audio_mgr.calibrate_mic()
    audio_mgr.start_player_service()
    
    brain.start_services()
    
    web = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False), daemon=True)
    web.start()
    
    print("\n✅ System Ready!")
    print(f"🌐 Dashboard: http://<RaspberryPi_IP>:5000")
    print("="*60 + "\n")

    history = []
    
    try:
        while True:
            # 1. Listen
            wav_bytes = audio_mgr.listen_loop()
            if not wav_bytes: continue 
            
            hardware.set_state("thinking")
            
            # 2. Save to RAM Disk
            with wave.open(Config.RECORDING_FILE, 'wb') as wf:
                wf.setnchannels(Config.CHANNELS)
                wf.setsampwidth(Config.SAMPLE_WIDTH)
                wf.setframerate(Config.MIC_RATE)
                wf.writeframes(wav_bytes)
            
            # 3. Transcribe
            user_text = brain.transcribe(Config.RECORDING_FILE)
            if not user_text:
                hardware.set_state("error"); time.sleep(0.2); continue
                
            telemetry.log("USER", user_text)
            history.append({"role": "user", "content": user_text})
            if len(history) > 10: history = history[-4:]

            # 4. Generate & Speak
            print("\n")
            full_resp = brain.generate_response(user_text, history)
            if full_resp:
                telemetry.log("MUMAA", full_resp)
                history.append({"role": "assistant", "content": full_resp})
            print("\n")
            
    except KeyboardInterrupt:
        if brain.tts_proc: brain.tts_proc.kill()
        sys.exit(0)

if __name__ == "__main__":
    main()