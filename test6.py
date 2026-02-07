#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v7.0)
================================================================================
   OPTIMIZED FOR RASPBERRY PI 4 (4GB) - STABLE EDITION
   - "Stream-to-Speech" Architecture (Instant Response)
   - Syllabus RAG System (Reads local text files for NCERT content)
   - Professional Mobile-App Dashboard (HTML/CSS)
   - Dual Mode: Parenting (Guide) vs Learning (Kid-Friendly Teacher)
================================================================================
"""

import os
# Set threading before importing heavy libraries for speed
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
    SYLLABUS_DIR = os.path.join(BASE_DIR, "syllabus") # Folder for local text files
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
os.makedirs(Config.SYLLABUS_DIR, exist_ok=True)

# ==============================================================================
#   KNOWLEDGE BASE (FALLBACK)
# ==============================================================================

# This is used if no local syllabus file is found
KNOWLEDGE_BASE_FALLBACK = {
    "parenting": {
        "0-1": "Infant Stage (0-1). Focus: Colic, Feeding, Sleep. Persona: Gentle Pediatrician.",
        "1-3": "Toddler Stage (1-3). Focus: Tantrums, Speech. Persona: Patient Coach.",
        "3-5": "Preschool (3-5). Focus: Social skills, Fears. Persona: Child Psychologist.",
        "5-7": "Early School (5-7). Focus: Confidence, School fear. Persona: Mentor.",
        "7-10": "Middle Childhood (7-10). Focus: Peer pressure, Gadgets. Persona: Advisor."
    },
    "learning": {
        "class_1": "Class 1 NCERT. Focus: Basic Math (1-20), Phonics, Seasons. Explain very simply.",
        "class_2": "Class 2 NCERT. Focus: 2-digit math, Reading sentences, Water cycle. Be encouraging.",
        "class_3": "Class 3 NCERT. Focus: Multiplication, Grammar, Solar system. Use examples.",
        "class_4": "Class 4 NCERT. Focus: Factors, Photosynthesis, History basics. Explain clearly.",
        "class_5": "Class 5 NCERT. Focus: Decimals, Human body, Map reading. Encourage curiosity.",
        "class_6": "Class 6 NCERT. Focus: Algebra basics, Ancient history, Fiber to fabric. Connect dots."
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
        # Dynamic Threshold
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
        """Immediately stops the audio player and clears queues (Barge-in)."""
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
            # HALF-DUPLEX MUTE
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
                # 100ms latency buffer for smooth playback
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
        # 1. Identity & USP
        identity = (
            "You are MUMAA, a screen-free smart speaker for parents and kids. "
            "USP: Privacy-first, syllabus-bound learning, baby cry analysis. "
            "Mission: Reduce screen time. Disclaimer: Not a doctor."
        )
        
        # 2. Context Loading (Local Syllabus or Fallback)
        context_data = ""
        
        if self.mode == "parenting":
            kb = KNOWLEDGE_BASE_FALLBACK["parenting"].get(self.sub_mode, "General Parenting")
            # Try to load local file if exists
            try:
                path = os.path.join(Config.SYLLABUS_DIR, f"parenting_{self.sub_mode}.txt")
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8') as f: context_data = f.read()[:2000]
                else: context_data = kb
            except: context_data = kb
            
            prompt = f"{identity} MODE: Parenting Guide. Child Age: {self.sub_mode}. CONTEXT: {context_data}. Be supportive. Keep it short (1-2 sentences)."

        else: # Learning Mode
            kb = KNOWLEDGE_BASE_FALLBACK["learning"].get(f"class_{self.sub_mode}", "General Learning")
            # Syllabus RAG
            try:
                # e.g., syllabus/class_1/math.txt
                path = os.path.join(Config.SYLLABUS_DIR, f"class_{self.sub_mode}", f"{self.subject.lower()}.txt")
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8') as f: context_data = f.read()[:2500] # Limit size for RAM
                    telemetry.log("SYS", f"Loaded syllabus from {path}")
                else: 
                    context_data = kb
                    telemetry.log("SYS", "Using built-in fallback knowledge.")
            except: context_data = kb
            
            prompt = f"{identity} MODE: Teacher. Class: {self.sub_mode}. Subject: {self.subject}. SYLLABUS: {context_data}. Explain simply for a child. Keep it short."

        return prompt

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
            
            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    if "<think>" in token or "</think>" in token: continue
                    print(token, end="", flush=True)
                    full_resp += token; buffer += token
                    
                    # Smart buffering to prevent voice break
                    if any(p in token for p in [".", "?", "!", "\n"]) or (len(buffer) > 50 and any(p in token for p in [",", ";"])):
                         self.speak(buffer); buffer = ""

            if buffer: self.speak(buffer)
            return full_resp
        except:
            self.speak("Sorry, I had trouble thinking.")
            return None

brain = IntelligenceCore()

# ==============================================================================
#   WEB PORTAL (PROFESSIONAL APP UI)
# ==============================================================================
app = Flask(__name__)

# Complete UI Template with CSS Framework
WEB_UI_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>MUMAA App</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        :root { --primary: #FF6B6B; --secondary: #4ECDC4; --dark: #2d3436; --light: #f7f9fa; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: var(--light); color: var(--dark); margin: 0; padding: 0; padding-bottom: 80px; }
        
        /* Header */
        .app-header { background: white; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); position: sticky; top: 0; z-index: 100; text-align: center; }
        .app-header h1 { margin: 0; font-size: 1.5rem; color: var(--primary); letter-spacing: -0.5px; }
        .status-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; background: #e0fbf0; color: #27ae60; font-size: 0.8rem; font-weight: 600; margin-top: 5px; }
        
        /* Container */
        .container { padding: 20px; max-width: 600px; margin: 0 auto; }
        
        /* Cards */
        .card { background: white; border-radius: 20px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.03); }
        .card h3 { margin-top: 0; font-size: 1.1rem; color: #636e72; text-transform: uppercase; letter-spacing: 1px; font-weight: 700; margin-bottom: 15px; }
        
        /* Mode Switcher */
        .mode-switch { display: flex; background: #f1f2f6; padding: 5px; border-radius: 15px; margin-bottom: 20px; }
        .mode-btn { flex: 1; padding: 12px; border: none; background: transparent; border-radius: 12px; font-weight: 600; color: #636e72; transition: all 0.2s; cursor: pointer; }
        .mode-btn.active { background: white; color: var(--primary); box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        
        /* Form Elements */
        label { display: block; font-size: 0.9rem; margin-bottom: 8px; color: #636e72; font-weight: 600; }
        select { width: 100%; padding: 15px; border-radius: 12px; border: 2px solid #f1f2f6; background: white; font-size: 1rem; color: var(--dark); appearance: none; -webkit-appearance: none; background-image: url("data:image/svg+xml;charset=US-ASCII,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20width%3D%22292.4%22%20height%3D%22292.4%22%3E%3Cpath%20fill%3D%22%23007CB2%22%20d%3D%22M287%2069.4a17.6%2017.6%200%200%200-13-5.4H18.4c-5%200-9.3%201.8-12.9%205.4A17.6%2017.6%200%200%200%200%2082.2c0%205%201.8%209.3%205.4%2012.9l128%20127.9c3.6%203.6%207.8%205.4%2012.8%205.4s9.2-1.8%2012.8-5.4L287%2095c3.5-3.5%205.4-7.8%205.4-12.8%200-5-1.9-9.2-5.5-12.8z%22%2F%3E%3C%2Fsvg%3E"); background-repeat: no-repeat; background-position: right 15px top 50%; background-size: 12px auto; margin-bottom: 15px; }
        
        .save-btn { width: 100%; padding: 16px; background: var(--primary); color: white; border: none; border-radius: 15px; font-size: 1.1rem; font-weight: 700; cursor: pointer; box-shadow: 0 4px 15px rgba(255, 107, 107, 0.3); transition: transform 0.1s; }
        .save-btn:active { transform: scale(0.98); }

        /* Stats Grid */
        .stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
        .stat-item { background: #f8f9fa; padding: 15px; border-radius: 15px; text-align: center; }
        .stat-value { display: block; font-size: 1.4rem; font-weight: 800; color: var(--secondary); }
        .stat-label { font-size: 0.8rem; color: #b2bec3; font-weight: 600; text-transform: uppercase; }

        /* Chat Log */
        .chat-container { max-height: 300px; overflow-y: auto; padding-right: 5px; }
        .chat-bubble { padding: 10px 15px; border-radius: 15px; margin-bottom: 10px; font-size: 0.95rem; line-height: 1.4; max-width: 85%; }
        .chat-user { background: #e0f7fa; color: #006064; margin-left: auto; border-bottom-right-radius: 2px; }
        .chat-ai { background: #f3e5f5; color: #4a148c; margin-right: auto; border-bottom-left-radius: 2px; }
        .chat-sys { font-size: 0.75rem; text-align: center; color: #b2bec3; margin: 5px 0; font-style: italic; }

        .hidden { display: none; }
    </style>
</head>
<body>
    <div class="app-header">
        <h1>MUMAA</h1>
        <div class="status-badge" id="status-badge">● Online</div>
    </div>

    <div class="container">
        <!-- Live Stats -->
        <div class="card">
            <h3>System Health</h3>
            <div class="stats-grid">
                <div class="stat-item">
                    <span class="stat-value" id="uptime">0m</span>
                    <span class="stat-label">Uptime</span>
                </div>
                <div class="stat-item">
                    <span class="stat-value" id="temp">--</span>
                    <span class="stat-label">CPU Temp</span>
                </div>
            </div>
        </div>

        <!-- Settings -->
        <div class="card">
            <h3>Configuration</h3>
            <div class="mode-switch">
                <button id="btn-p" class="mode-btn active" onclick="setMode('parenting')"><i class="fas fa-baby"></i> Parenting</button>
                <button id="btn-l" class="mode-btn" onclick="setMode('learning')"><i class="fas fa-graduation-cap"></i> Learning</button>
            </div>

            <div id="parenting-opts">
                <label>Child Age</label>
                <select id="child_age">
                    <option value="0-1">Infant (0-1 yr)</option>
                    <option value="1-3">Toddler (1-3 yrs)</option>
                    <option value="3-5">Preschool (3-5 yrs)</option>
                    <option value="5-7">Early School (5-7 yrs)</option>
                    <option value="7-10">Middle (7-10 yrs)</option>
                </select>
            </div>

            <div id="learning-opts" class="hidden">
                <label>Class Level</label>
                <select id="class_level">
                    <option value="1">Class 1</option>
                    <option value="2">Class 2</option>
                    <option value="3">Class 3</option>
                    <option value="4">Class 4</option>
                    <option value="5">Class 5</option>
                    <option value="6">Class 6</option>
                </select>
                <label>Subject (NCERT Syllabus)</label>
                <select id="subject">
                    <option value="General">General Knowledge</option>
                    <option value="Math">Mathematics</option>
                    <option value="English">English / Stories</option>
                    <option value="Science">Science / EVS</option>
                    <option value="Social">Social Studies</option>
                </select>
            </div>

            <button class="save-btn" onclick="save()">Update Device</button>
        </div>

        <!-- Live Chat Log -->
        <div class="card">
            <h3>Live Interaction</h3>
            <div id="chat-box" class="chat-container">
                <div class="chat-sys">Waiting for activity...</div>
            </div>
        </div>
    </div>

    <script>
        let mode = 'parenting';

        function setMode(m) {
            mode = m;
            document.getElementById('btn-p').className = m === 'parenting' ? 'mode-btn active' : 'mode-btn';
            document.getElementById('btn-l').className = m === 'learning' ? 'mode-btn active' : 'mode-btn';
            document.getElementById('parenting-opts').className = m === 'parenting' ? '' : 'hidden';
            document.getElementById('learning-opts').className = m === 'learning' ? '' : 'hidden';
        }

        async function save() {
            const btn = document.querySelector('.save-btn');
            btn.innerText = "Updating...";
            
            const payload = {
                mode: mode,
                sub_mode: mode === 'parenting' ? document.getElementById('child_age').value : document.getElementById('class_level').value,
                subject: document.getElementById('subject').value
            };

            try {
                await fetch('/api/config', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
                btn.innerText = "Updated Successfully!";
                setTimeout(() => btn.innerText = "Update Device", 2000);
            } catch(e) {
                btn.innerText = "Error Updating";
            }
        }

        async function poll() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('uptime').innerText = data.uptime;
                document.getElementById('temp').innerText = data.cpu_temp;
                
                const chatBox = document.getElementById('chat-box');
                chatBox.innerHTML = data.logs.map(l => {
                    if (l.source === 'USER') return `<div class="chat-bubble chat-user">${l.message}</div>`;
                    if (l.source === 'MUMAA') return `<div class="chat-bubble chat-ai">${l.message}</div>`;
                    return `<div class="chat-sys">${l.message}</div>`;
                }).join('');
                chatBox.scrollTop = chatBox.scrollHeight;
            } catch(e) {}
        }
        setInterval(poll, 2000);
    </script>
</body>
</html>
"""

@app.route('/')
def home(): return render_template_string(WEB_UI_TEMPLATE)

@app.route('/api/config', methods=['POST'])
def api_config():
    data = request.json
    brain.mode = data.get("mode", "parenting")
    brain.sub_mode = data.get("sub_mode", "0-1")
    brain.subject = data.get("subject", "General")
    telemetry.log("SYS", f"Config Updated: {brain.mode} | {brain.sub_mode}")
    return jsonify({"status": "ok"})

@app.route('/api/stats')
def api_stats():
    stats = telemetry.get_stats()
    # Filter logs for UI clarity
    ui_logs = []
    for l in reversed(telemetry.logs):
        if l['source'] in ['USER', 'MUMAA', 'SYS'] and 'Listening' not in l['message']:
            ui_logs.append(l)
    stats["logs"] = ui_logs[:15]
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
    print("   MUMAA SYSTEM V7.0 (SHARK TANK EDITION)   ".center(60))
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
            wav_bytes = audio_mgr.listen_loop()
            if not wav_bytes: continue 
            
            with wave.open(Config.RECORDING_FILE, 'wb') as wf:
                wf.setnchannels(Config.CHANNELS)
                wf.setsampwidth(Config.SAMPLE_WIDTH)
                wf.setframerate(Config.MIC_RATE)
                wf.writeframes(wav_bytes)
            
            user_text = brain.transcribe(Config.RECORDING_FILE)
            if not user_text:
                time.sleep(0.2); continue
                
            telemetry.log("USER", user_text)
            history.append({"role": "user", "content": user_text})
            if len(history) > 10: history = history[-4:]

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