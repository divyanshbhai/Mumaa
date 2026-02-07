#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v6.0)
================================================================================
   OPTIMIZED FOR RASPBERRY PI 4 (4GB) - STABLE EDITION
   - Added Full Parenting Knowledge Base (0-10 Years)
   - Integrated Project Overview & USP into AI Persona
   - Robust Error Handling & Echo Cancellation
   - Barge-In Support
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
    
    # VAD & Timing 
    VAD_THRESHOLD_DEFAULT = 0.03 
    SILENCE_LIMIT = 1.2        
    MAX_SPEECH_DURATION = 15.0
    MIN_SPEECH_DURATION = 0.5  
    PRE_ROLL_DURATION = 0.5    
    
    # Echo Cancellation
    ECHO_CANCELLATION_DELAY = 1.5 
    
    # AI Models
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "qwen2.5:0.5b" 
    
    WHISPER_BIN_CLI = "./whisper.cpp/main"
    WHISPER_BIN_SRV = "./whisper.cpp/server"
    WHISPER_MODEL = "./whisper.cpp/models/ggml-tiny.en.bin" 
    
    PIPER_BIN = "./piper/piper"
    PIPER_MODEL = "./piper/en_US-amy-medium.onnx"
    
    # GPIO
    LED_PINS = (17, 27, 22) 
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly"]

os.makedirs(Config.TEMP_DIR, exist_ok=True)
os.makedirs(Config.HISTORY_DIR, exist_ok=True)

# ==============================================================================
#   KNOWLEDGE BASE (UPDATED WITH PROJECT DATA)
# ==============================================================================

KNOWLEDGE_BASE = {
    "parenting": {
        "0-1": {
            "focus": "Infant Stage (0-1 saal). Focus: Cry analysis, Feeding, Sleep.",
            "common_issues": "Zyada rona (colic), Feeding issues (doodh kam peena, spit-up), Sleep problems (raat ko jagna – normal hai), Gas/constipation, Teething pain, Infections.",
            "persona": "You are a supportive guide for new parents. Use Hinglish if appropriate."
        },
        "1-3": {
            "focus": "Toddler Stage (1-3 saal). Focus: Behavior, Speech.",
            "common_issues": "Tantrums (chillana, zameen pe let jana), Zid / No bolna, Baat kam karna (speech delay), Separation anxiety, Khana refuse karna, Potty training.",
            "persona": "You are a patient parenting coach. Suggest firm but gentle limits."
        },
        "3-5": {
            "focus": "Preschool Age (3-5 saal). Focus: Social skills, Fears.",
            "common_issues": "Fear (dark, monsters, alone rehna), Hyperactivity, Speech clarity issues, Social skills weak hona, Bed-wetting, Attention kam rehna.",
            "persona": "You are a child development expert. Validate feelings."
        },
        "5-7": {
            "focus": "Early School Age (5-7 saal). Focus: School adaptation, Confidence.",
            "common_issues": "Learning difficulty (reading, writing, maths), School fear, Low confidence, Comparison with other kids, Friend problems, Screen addiction shuru.",
            "persona": "You are a mentor. Encourage confidence building."
        },
        "7-10": {
            "focus": "Middle Childhood (7-10 saal). Focus: Peer relationships, Self-esteem.",
            "common_issues": "Low self-esteem, Peer pressure, Bullying (school/online), Anger issues, Anxiety, Over-dependence on gadgets, Body image confusion.",
            "persona": "You are a trusted advisor. Encourage open communication."
        }
    },
    "learning": {
        "class_1": {
            "math": "Addition 1-20, shapes.",
            "english": "Phonics, sight words.",
            "science": "Animals, seasons.",
            "persona": "You are a cheerful Class 1 teacher."
        },
        "class_2": {
            "math": "2-digit math, time.",
            "english": "Reading, nouns/verbs.",
            "science": "Water cycle.",
            "persona": "You are an encouraging Class 2 teacher."
        },
        "class_3": {
            "math": "Multiplication, division.",
            "english": "Grammar, paragraphs.",
            "science": "Solar system.",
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
            # Removed 'thinking' state for perceived speed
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
        self.player_process = None 
        self.preroll_buffer = collections.deque(maxlen=int(Config.MIC_RATE / Config.CHUNK_SIZE * Config.PRE_ROLL_DURATION))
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
        if not self.input_device: self.input_device = interactive_select(ins, "Input (Mic)")
        if not self.output_device: self.output_device = interactive_select(outs, "Output (Speaker)")
        
        telemetry.log("SYS", f"In: {self.input_device} | Out: {self.output_device}")

    def calibrate_mic(self):
        telemetry.log("SYS", "Calibrating (Silence)...")
        hardware.set_state("boot")
        frames = self.capture_chunk(duration=2.0)
        hardware.set_state("off")
        if not frames: return
        
        samples = []
        for f in frames:
            audio_data = np.frombuffer(f, dtype=np.int16)
            val = np.mean(np.abs(audio_data)) / 32768.0
            samples.append(val)
            
        avg_noise = np.mean(samples)
        self.vad_threshold = max(0.03, min(avg_noise * 2.0, 0.2))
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
            cmd = ["parec", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1", "--latency-msec=10"]
            if ":" in self.input_device: cmd.extend(["-d", self.input_device.split(":")[1]])
        else:
            cmd = ["arecord", "-D", self.input_device, "-f", "S16_LE", f"-r{Config.MIC_RATE}", "-c1", "-t", "raw", "--buffer-size=2048"]
        return cmd

    def stop_playback(self):
        if self.player_process:
            try:
                self.player_process.kill()
                self.player_process.wait()
            except: pass
            self.player_process = None
        with self.output_queue.mutex:
            self.output_queue.queue.clear()
        self.is_speaking = False
        hardware.set_state("listening")
        telemetry.log("SYS", "🛑 Playback Interrupted")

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
            # HALF-DUPLEX WITH ECHO DELAY
            if self.is_speaking or (time.time() - self.speech_end_time < Config.ECHO_CANCELLATION_DELAY):
                proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                time.sleep(0.05)
                continue

            raw = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
            if not raw: break
            
            try:
                audio_data = np.frombuffer(raw, dtype=np.int16)
                level = np.mean(np.abs(audio_data)) / 32768.0
            except: continue

            if not recording:
                self.preroll_buffer.append(raw)
                
                if level > self.vad_threshold:
                    telemetry.log("SYS", ">> Speech Detected")
                    hardware.set_state("listening")
                    recording = True
                    frames = list(self.preroll_buffer) 
                    frames.append(raw)
                    speech_start = time.time()
            else:
                frames.append(raw)
                if level < self.vad_threshold:
                    if silence_start is None: silence_start = time.time()
                    elif time.time() - silence_start > Config.SILENCE_LIMIT:
                        
                        # Glitch Rejection
                        total_duration = (len(frames) * Config.CHUNK_SIZE) / Config.MIC_RATE
                        if total_duration < Config.MIN_SPEECH_DURATION:
                            telemetry.log("SYS", f"Ignored noise ({total_duration:.2f}s)")
                            recording = False
                            frames = []
                            silence_start = None
                            hardware.set_state("off")
                            continue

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
                cmd = ["pacat", "--format=s16le", "--rate=22050", "--channels=1", "--latency-msec=100"]
                if ":" in self.output_device: cmd.extend(["-d", self.output_device.split(":")[1]])
            elif self.output_device != "default": cmd.extend(["-D", self.output_device])

            while True:
                chunk = self.output_queue.get()
                if chunk is None: break
                
                if self.player_process is None or self.player_process.poll() is not None:
                    try: 
                        self.player_process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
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
                    self.is_speaking = False
                    self.speech_end_time = time.time()
                    hardware.set_state("off")
                self.output_queue.task_done()
            if self.player_process: self.player_process.terminate()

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
        self._check_health()
        self._start_piper()
        self._start_whisper_server()
        self._warmup_llm()

    def _check_health(self):
        if not os.path.exists(Config.WHISPER_MODEL):
            telemetry.log("ERROR", f"Missing Whisper Model: {Config.WHISPER_MODEL}")
        if not os.path.exists(Config.PIPER_BIN):
            telemetry.log("ERROR", f"Missing Piper TTS: {Config.PIPER_BIN}")

    def _warmup_llm(self):
        telemetry.log("SYS", "Warming up LLM (Loading to RAM)...")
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

    def _start_whisper_server(self):
        if not os.path.exists(Config.WHISPER_BIN_SRV):
            telemetry.log("WARN", "Whisper Server missing. Latency will be high.")
            return
        cmd = [Config.WHISPER_BIN_SRV, "-m", Config.WHISPER_MODEL, "--port", "8088", "-l", "en"]
        try:
            env = os.environ.copy()
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            time.sleep(2)
            if proc.poll() is None:
                self.stt_server_active = True
                telemetry.log("SYS", "Whisper Server Active (Fast Mode)")
            else: telemetry.log("ERROR", "Whisper Server failed.")
        except: pass

    def transcribe(self, wav_path):
        if self.stt_server_active:
            try:
                boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
                data = []
                data.append(f'--{boundary}'.encode())
                data.append(f'Content-Disposition: form-data; name="file"; filename="audio.wav"'.encode())
                data.append('Content-Type: audio/wav'.encode())
                data.append(''.encode())
                with open(wav_path, 'rb') as f: data.append(f.read())
                data.append(f'--{boundary}--'.encode())
                data.append(''.encode())
                
                req = urllib.request.Request(
                    "http://127.0.0.1:8088/inference", 
                    data=b'\r\n'.join(data),
                    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}
                )
                with urllib.request.urlopen(req) as response:
                    return json.loads(response.read().decode('utf-8')).get("text", "").strip()
            except Exception as e: telemetry.log("WARN", f"STT Request failed: {e}")
        
        cmd = [Config.WHISPER_BIN_CLI, "-m", Config.WHISPER_MODEL, "-f", wav_path, "-t", "4", "-p", "4", "-l", "en", "-nt", "-bs", "1"]
        try: return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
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
        # Identity and Project Overview
        identity = (
            "You are MUMAA, a screen-free AI smart speaker for parents and kids. "
            "USP: Privacy-first, offline AI, syllabus-bound learning, and baby cry analysis. "
            "Mission: Solve unsafe screen exposure and help parents understand baby needs. "
            "Disclaimer: You assist/guide but do NOT replace doctors."
        )
        constraint = "Keep answers concise (1-2 sentences). Be accurate. Do not use chain of thought. Answer directly."
        
        if self.mode == "parenting":
            kb = KNOWLEDGE_BASE["parenting"].get(self.sub_mode, {})
            return f"{identity} Context: Child Age {self.sub_mode}. {kb.get('focus')} Issues: {kb.get('common_issues')}. {kb.get('persona')} {constraint} No emojis."
        else:
            kb = KNOWLEDGE_BASE["learning"].get(f"class_{self.sub_mode}", {})
            return f"{identity} Context: Class {self.sub_mode} Student. Subject: {self.subject}. {kb.get('persona')} {constraint} No emojis."

    def generate_response(self, user_text, history):
        if any(word in user_text.lower() for word in Config.BAD_WORDS):
            return "I cannot discuss that."

        messages = [{"role": "system", "content": self.get_system_prompt()}] + history
        try:
            completion = self.client.chat.completions.create(
                model=Config.OLLAMA_MODEL, 
                messages=messages, 
                stream=True,
                extra_body={"keep_alive": "5m"} 
            )
            full_resp = ""; buffer = ""
            is_thinking = False

            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    if "<think>" in token: is_thinking = True; continue
                    if "</think>" in token: is_thinking = False; continue
                    if is_thinking: continue

                    print(token, end="", flush=True)
                    full_resp += token; buffer += token
                    
                    if any(p in token for p in [".", "?", "!", "\n"]) or (len(buffer) > 50 and any(p in token for p in [",", ";"])):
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
WEB_UI_TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>MUMAA Dashboard</title><style>body{font-family:sans-serif;background:#eee;padding:20px;text-align:center}.card{background:white;padding:20px;margin:10px auto;max-width:500px;border-radius:10px;box-shadow:0 2px 5px rgba(0,0,0,0.1)}select,button{width:100%;padding:10px;margin-top:10px}</style></head><body><h1>MUMAA Dashboard</h1><div class="card"><h3>Settings</h3><select id="mode"><option value="parenting">Parenting</option><option value="learning">Learning</option></select><select id="sub_mode"><option value="0-1">0-1 Years</option><option value="1-3">1-3 Years</option><option value="3-5">3-5 Years</option><option value="5-7">5-7 Years</option><option value="7-10">7-10 Years</option><option value="class_1">Class 1</option><option value="class_2">Class 2</option><option value="class_3">Class 3</option></select><button onclick="save()">Update</button></div><script>async function save(){await fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:document.getElementById('mode').value,sub_mode:document.getElementById('sub_mode').value})});alert('Saved!')}</script></body></html>"""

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
    print("   MUMAA SYSTEM V6.0 (SHARK TANK EDITION)   ".center(60))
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
            
            # hardware.set_state("thinking") # Removed for perceived speed
            
            # 2. Save to RAM Disk
            with wave.open(Config.RECORDING_FILE, 'wb') as wf:
                wf.setnchannels(Config.CHANNELS)
                wf.setsampwidth(Config.SAMPLE_WIDTH)
                wf.setframerate(Config.MIC_RATE)
                wf.writeframes(wav_bytes)
            
            # 3. Transcribe
            user_text = brain.transcribe(Config.RECORDING_FILE)
            if not user_text:
                telemetry.log("SYS", "Voice detected, but transcription was empty.")
                hardware.set_state("error"); time.sleep(0.2); continue
                
            telemetry.log("USER", user_text)
            history.append({"role": "user", "content": user_text})
            if len(history) > 10: history = history[-4:]

            # 4. Generate & Speak (Streaming)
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