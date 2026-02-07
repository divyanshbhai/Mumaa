#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v11.0)
================================================================================
   OPTIMIZED FOR RASPBERRY PI 4 (4GB) - STABLE EDITION
   - FEMALE VOICE ENABLED: Configured for 'Amy' (Requires .onnx model)
   - WAKE WORD FIXED: High sensitivity VAD for "Mama" detection
   - "Stream-to-Speech" Architecture
   - Dynamic Syllabus & Profile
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
    TEMP_DIR = "/dev/shm" if os.path.exists("/dev/shm") else os.path.join(BASE_DIR, "temp")
    SYLLABUS_DIR = os.path.join(BASE_DIR, "syllabus")
    RECORDING_FILE = os.path.join(TEMP_DIR, "mumaa_input.wav")
    HISTORY_DIR = os.path.join(BASE_DIR, "logs")
    PROFILE_FILE = os.path.join(BASE_DIR, "child_profile.json")
    
    # Audio
    MIC_RATE = 16000
    CHUNK_SIZE = 4096 
    CHANNELS = 1
    SAMPLE_WIDTH = 2
    
    # VAD & Timing 
    VAD_THRESHOLD_DEFAULT = 0.015 # High sensitivity for wake word
    SILENCE_LIMIT = 1.0        # Snappy silence detection
    MAX_SPEECH_DURATION = 15.0
    MIN_SPEECH_DURATION = 0.1  # Ultra-low to catch quick "Mama"
    PRE_ROLL_DURATION = 1.0    # 1.0s buffer to capture start of speech
    ECHO_CANCELLATION_DELAY = 1.5 
    
    # Wake Word
    WAKE_WORDS = ["mama", "muma", "momma", "mum", "hey mama", "mumaa", "mom", "mother", "mummy"]
    WAKE_TIMEOUT = 10.0 # How long to stay awake after "Mama" is heard
    
    # AI Models
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "qwen2.5:0.5b" 
    
    WHISPER_BIN_CLI = "./whisper.cpp/main"
    WHISPER_BIN_SRV = "./whisper.cpp/server"
    WHISPER_MODEL = "./whisper.cpp/models/ggml-tiny.en.bin" 
    
    PIPER_BIN = "./piper/piper"
    # FEMALE VOICE MODEL (Amy)
    PIPER_MODEL = "./piper/en_US-amy-medium.onnx"
    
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
        samples = [np.mean(np.abs(np.frombuffer(f, dtype=np.int16)))/32768.0 for f in frames]
        avg_noise = np.mean(samples)
        # Low floor 0.01 for sensitivity
        self.vad_threshold = max(0.01, min(avg_noise * 2.0 + 0.005, 0.2))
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
            except:
                pass
            self.player_process = None
        with self.output_queue.mutex:
            self.output_queue.queue.clear()
        self.is_speaking = False
        telemetry.log("SYS", "🛑 Playback Interrupted")

    def play_ding(self):
        """Plays a short beep to indicate Wake Word was heard."""
        # Generating a simple sine wave in memory to avoid external file deps
        # This is a raw PCM 16kHz sine wave
        try:
            duration = 0.2
            freq = 880
            n_samples = int(Config.MIC_RATE * duration)
            audio = (np.sin(2 * np.pi * np.arange(n_samples) * freq / Config.MIC_RATE)).astype(np.float32)
            audio = (audio * 32767).astype(np.int16).tobytes()
            self.output_queue.put(audio)
        except: pass

    def listen_loop(self):
        cmd = self._get_rec_cmd()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        frames = []; recording = False; silence_start = None; speech_start = 0
        hardware.set_state("off")

        while True:
            # HALF-DUPLEX MUTE
            if self.is_speaking or (time.time() - self.speech_end_time < Config.ECHO_CANCELLATION_DELAY):
                proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                time.sleep(0.05)
                continue
            
            # APP COMMAND INTERRUPT
            if not brain.command_queue.empty():
                proc.terminate(); return "COMMAND_INJECTED"

            raw = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
            if not raw: break
            
            try:
                audio_data = np.frombuffer(raw, dtype=np.int16)
                level = np.mean(np.abs(audio_data)) / 32768.0
            except: continue

            if not recording:
                self.preroll_buffer.append(raw)
                if level > self.vad_threshold:
                    # telemetry.log("SYS", ">> Sound Detected")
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
                            # telemetry.log("SYS", f"Ignored short noise ({total_duration:.2f}s)")
                            recording = False; frames = []; silence_start = None; hardware.set_state("off")
                            continue

                        proc.terminate()
                        return b''.join(frames)
                else: silence_start = None
                
                if (time.time() - speech_start) > Config.MAX_SPEECH_DURATION:
                    proc.terminate(); return b''.join(frames)
        
        if proc.poll() is None: proc.terminate()
        return None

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
                    self.is_speaking = False; self.speech_end_time = time.time(); hardware.set_state("off")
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
        self.command_queue = queue.Queue()
        self.is_awake = False # Wake word state
        self.last_wake_time = 0

    def start_services(self):
        self._check_health()
        self._start_piper()
        self._start_whisper_server()
        self._warmup_llm()

    def _check_health(self):
        if not os.path.exists(Config.WHISPER_MODEL):
            telemetry.log("ERROR", f"Missing Whisper Model: {Config.WHISPER_MODEL}")
        
        # Check for FEMALE voice model
        if not os.path.exists(Config.PIPER_MODEL):
            telemetry.log("ERROR", f"Missing Female Voice Model: {Config.PIPER_MODEL}")
            telemetry.log("ERROR", "Please download 'en_US-amy-medium.onnx' into ./piper/ directory.")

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
        identity = (
            "You are MUMAA, a screen-free smart speaker. "
            "USP: Privacy-first, syllabus-bound learning. "
            "Mission: Reduce screen time. Disclaimer: Not a doctor."
        )
        profile_str = f"Child: {data_mgr.profile['name']} ({data_mgr.profile['age']}yo). Likes: {data_mgr.profile['likes']}. Goal: {data_mgr.profile['goal']}."
        
        context_data = ""
        if self.mode == "parenting":
            kb = KNOWLEDGE_BASE_FALLBACK["parenting"].get(self.sub_mode, "General Parenting")
            try:
                path = os.path.join(Config.SYLLABUS_DIR, f"parenting_{self.sub_mode}.txt")
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8') as f: context_data = f.read()[:2000]
                else: context_data = kb
            except: context_data = kb
            prompt = f"{identity} {profile_str} MODE: Parenting Guide. Child Age: {self.sub_mode}. CONTEXT: {context_data}. Be supportive. Keep it short."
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
            prompt = f"{identity} {profile_str} MODE: Teacher. Class: {self.sub_mode}. Subject: {self.subject}. SYLLABUS: {context_data}. Explain simply using their likes ({data_mgr.profile['likes']}). Keep it short."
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
        .app-header { background: white; padding: 15px 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); position: sticky; top: 0; z-index: 100; display: flex; justify-content: space-between; align-items: center; }
        .app-header h1 { margin: 0; font-size: 1.4rem; color: var(--primary); letter-spacing: -0.5px; }
        .status-badge { padding: 4px 12px; border-radius: 20px; background: #e0fbf0; color: #27ae60; font-size: 0.75rem; font-weight: 600; }
        .container { padding: 15px; max-width: 600px; margin: 0 auto; }
        .card { background: white; border-radius: 16px; padding: 20px; margin-bottom: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.03); }
        .card h3 { margin-top: 0; font-size: 1rem; color: #b2bec3; text-transform: uppercase; letter-spacing: 1px; font-weight: 700; margin-bottom: 15px; }
        .mode-switch { display: flex; background: #f1f2f6; padding: 4px; border-radius: 12px; margin-bottom: 20px; }
        .mode-btn { flex: 1; padding: 10px; border: none; background: transparent; border-radius: 10px; font-weight: 600; color: #636e72; transition: all 0.2s; cursor: pointer; font-size: 0.95rem; }
        .mode-btn.active { background: white; color: var(--primary); box-shadow: 0 2px 8px rgba(0,0,0,0.05); }
        label { display: block; font-size: 0.85rem; margin-bottom: 6px; color: #636e72; font-weight: 600; margin-top: 10px;}
        input, select { width: 100%; padding: 12px; border-radius: 10px; border: 2px solid #f1f2f6; background: white; font-size: 0.95rem; color: var(--dark); box-sizing: border-box; }
        input:focus, select:focus { border-color: var(--secondary); outline: none; }
        .save-btn { width: 100%; padding: 14px; background: var(--primary); color: white; border: none; border-radius: 12px; font-size: 1rem; font-weight: 700; cursor: pointer; box-shadow: 0 4px 15px rgba(255, 107, 107, 0.3); margin-top: 20px; }
        .quick-actions { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
        .action-card { background: #f8f9fa; padding: 15px; border-radius: 12px; text-align: center; cursor: pointer; transition: 0.2s; border: 1px solid transparent; }
        .action-card:active { background: #e3f2fd; border-color: var(--secondary); }
        .action-icon { font-size: 1.5rem; color: var(--secondary); margin-bottom: 5px; display: block; }
        .action-label { font-size: 0.85rem; font-weight: 600; }
        .stats-bar { display: flex; justify-content: space-between; font-size: 0.8rem; color: #b2bec3; margin-bottom: 10px; padding: 0 10px; }
        .chat-container { height: 350px; overflow-y: auto; padding: 10px; background: #fdfdfd; border-radius: 10px; border: 1px solid #f1f2f6; display: flex; flex-direction: column; }
        .chat-bubble { padding: 10px 14px; border-radius: 18px; margin-bottom: 8px; font-size: 0.9rem; line-height: 1.4; max-width: 80%; width: fit-content; }
        .chat-user { background: var(--primary); color: white; align-self: flex-end; border-bottom-right-radius: 4px; }
        .chat-ai { background: #ecf0f1; color: var(--dark); align-self: flex-start; border-bottom-left-radius: 4px; }
        .chat-sys { font-size: 0.75rem; text-align: center; color: #b2bec3; margin: 8px 0; font-style: italic; width: 100%; }
        .hidden { display: none; }
    </style>
</head>
<body>
    <div class="app-header">
        <h1>MUMAA</h1>
        <div class="status-badge" id="status-badge">● Online</div>
    </div>
    <div class="container">
        <div class="stats-bar">
            <span><i class="fas fa-microchip"></i> <span id="temp">--</span></span>
            <span><i class="fas fa-clock"></i> <span id="uptime">0m</span></span>
        </div>
        <div class="card">
            <h3>Control Center</h3>
            <div class="mode-switch">
                <button id="btn-p" class="mode-btn active" onclick="setMode('parenting')">Parenting</button>
                <button id="btn-l" class="mode-btn" onclick="setMode('learning')">Learning</button>
            </div>
            <div id="parenting-opts">
                <label>Child Age Group</label>
                <select id="child_age">
                    <option value="0-1">Infant (0-1 yr)</option>
                    <option value="1-3">Toddler (1-3 yrs)</option>
                    <option value="3-5">Preschool (3-5 yrs)</option>
                    <option value="5-7">Early School (5-7 yrs)</option>
                    <option value="7-10">Middle (7-10 yrs)</option>
                </select>
            </div>
            <div id="learning-opts" class="hidden">
                <label>Class</label>
                <select id="class_level" onchange="updateSubjects()"><option value="Class 1">Class 1</option></select>
                <label>Subject</label>
                <select id="subject"><option value="General">General</option></select>
            </div>
            <button class="save-btn" onclick="saveConfig()">Update Mode</button>
        </div>
        <div class="card">
            <h3>Child Profile</h3>
            <label>Name</label><input type="text" id="p_name" placeholder="Child's Name">
            <label>Likes</label><input type="text" id="p_likes" placeholder="Dinosaurs, Space">
            <label>Dislikes</label><input type="text" id="p_dislikes" placeholder="Broccoli">
            <label>Goal</label><input type="text" id="p_goal" placeholder="Improve Math">
            <button class="save-btn" style="background-color: var(--secondary); margin-top: 10px;" onclick="saveProfile()">Save Profile</button>
        </div>
        <div class="card">
            <h3>Quick Actions</h3>
            <div class="quick-actions">
                <div class="action-card" onclick="triggerAction('Tell me a bedtime story')">
                    <i class="fas fa-moon action-icon"></i>
                    <div class="action-label">Bedtime Story</div>
                </div>
                <div class="action-card" onclick="triggerAction('Ask me a fun quiz')">
                    <i class="fas fa-question-circle action-icon"></i>
                    <div class="action-label">Quick Quiz</div>
                </div>
            </div>
        </div>
        <div class="card" style="padding: 0; overflow: hidden;">
            <h3 style="padding: 15px 20px 0;">Live Interaction</h3>
            <div id="chat-box" class="chat-container"><div class="chat-sys">Waiting for activity...</div></div>
        </div>
    </div>
    <script>
        let mode = 'parenting', syllabusData = {};
        window.onload = async () => { await loadProfile(); await loadSyllabus(); setInterval(pollStats, 2000); };
        function setMode(m) {
            mode = m;
            document.getElementById('btn-p').className = m === 'parenting' ? 'mode-btn active' : 'mode-btn';
            document.getElementById('btn-l').className = m === 'learning' ? 'mode-btn active' : 'mode-btn';
            document.getElementById('parenting-opts').className = m === 'parenting' ? '' : 'hidden';
            document.getElementById('learning-opts').className = m === 'learning' ? '' : 'hidden';
        }
        async function loadProfile() {
            try {
                const res = await fetch('/api/profile');
                const data = await res.json();
                document.getElementById('p_name').value = data.name || '';
                document.getElementById('p_likes').value = data.likes || '';
                document.getElementById('p_dislikes').value = data.dislikes || '';
                document.getElementById('p_goal').value = data.goal || '';
            } catch(e) {}
        }
        async function loadSyllabus() {
            try {
                const res = await fetch('/api/syllabus');
                syllabusData = await res.json();
                const clsSelect = document.getElementById('class_level');
                clsSelect.innerHTML = '';
                if (Object.keys(syllabusData).length === 0) {
                    ['Class 1', 'Class 2', 'Class 3'].forEach(c => clsSelect.innerHTML += `<option value="${c}">${c}</option>`);
                } else {
                    for (const cls in syllabusData) clsSelect.innerHTML += `<option value="${cls}">${cls}</option>`;
                }
                updateSubjects();
            } catch(e) {}
        }
        function updateSubjects() {
            const cls = document.getElementById('class_level').value;
            const subSelect = document.getElementById('subject');
            subSelect.innerHTML = '';
            const subjects = syllabusData[cls] || ['General'];
            subjects.forEach(s => subSelect.innerHTML += `<option value="${s}">${s}</option>`);
        }
        async function saveConfig() {
            await postData('/api/config', {
                mode: mode,
                sub_mode: mode === 'parenting' ? document.getElementById('child_age').value : document.getElementById('class_level').value,
                subject: document.getElementById('subject').value
            });
        }
        async function saveProfile() {
            await postData('/api/profile', {
                name: document.getElementById('p_name').value,
                likes: document.getElementById('p_likes').value,
                dislikes: document.getElementById('p_dislikes').value,
                goal: document.getElementById('p_goal').value
            });
        }
        async function triggerAction(text) {
            await postData('/api/action', { text: text });
            // Immediate visual feedback
            const chatBox = document.getElementById('chat-box');
            chatBox.innerHTML += `<div class="chat-bubble chat-user">${text}</div>`;
            chatBox.scrollTop = chatBox.scrollHeight;
        }
        async function postData(url, data) {
            try { await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data) }); alert('Done!'); } catch(e) { alert('Error'); }
        }
        async function pollStats() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('uptime').innerText = data.uptime;
                document.getElementById('temp').innerText = data.cpu_temp;
                const chatBox = document.getElementById('chat-box');
                const newHtml = data.logs.map(l => {
                    if (l.source === 'USER') return `<div class="chat-bubble chat-user">${l.message}</div>`;
                    if (l.source === 'MUMAA') return `<div class="chat-bubble chat-ai">${l.message}</div>`;
                    return `<div class="chat-sys">${l.message}</div>`;
                }).join('');
                if (chatBox.innerHTML !== newHtml) { chatBox.innerHTML = newHtml; chatBox.scrollTop = chatBox.scrollHeight; }
            } catch(e) {}
        }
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
    # Filter logs for UI - Keep only relevant chat
    ui_logs = []
    # Reverse to get chronological order for chat view (Oldest -> Newest)
    # We take the last 20 from telemetry.logs (which is appending new at end)
    # Actually, telemetry.logs appends to end. So [-20:] is oldest->newest of the last 20.
    recent_logs = telemetry.logs[-20:] 
    for l in recent_logs:
        if l['source'] in ['USER', 'MUMAA']:
            ui_logs.append(l)
    stats["logs"] = ui_logs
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
    print("   MUMAA SYSTEM V11.0 (SHARK TANK EDITION)   ".center(60))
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
            # 1. Check for App Commands (Interruption / Trigger)
            app_text = None
            if not brain.command_queue.empty():
                app_text = brain.command_queue.get()
                audio_mgr.stop_playback() # Ensure silence before speaking new answer
            
            user_text = ""
            
            if app_text:
                # Direct Command via App Button
                user_text = app_text
                telemetry.log("USER", user_text)
                
            else:
                # 2. Wake Word Loop
                if not brain.is_awake:
                    # Listen for SHORT burst (e.g., "Mama")
                    res = audio_mgr.listen_loop()
                    if res == "COMMAND_INJECTED": continue
                    
                    if not res: continue # Glitch ignored
                    
                    # Transcribe short audio
                    with wave.open(Config.RECORDING_FILE, 'wb') as wf:
                        wf.setnchannels(Config.CHANNELS)
                        wf.setsampwidth(Config.SAMPLE_WIDTH)
                        wf.setframerate(Config.MIC_RATE)
                        wf.writeframes(res)
                        
                    text = brain.transcribe(Config.RECORDING_FILE)
                    if not text: continue
                    
                    # Debug print for wake word tuning
                    print(f"DEBUG HEARD: {text}") 
                    
                    text_lower = text.lower().strip()
                    
                    # Wake Word Detection Logic
                    detected = False
                    # Check exact or fuzzy match
                    for ww in Config.WAKE_WORDS:
                        if ww in text_lower:
                            detected = True
                            # Remove wake word from text (e.g. "Mama tell me" -> "tell me")
                            user_text = text_lower.replace(ww, "").strip()
                            break
                            
                    if detected:
                        telemetry.log("SYS", f"Wake Word Detected: {text}")
                        brain.is_awake = True
                        brain.last_wake_time = time.time()
                        hardware.set_state("wake")
                        audio_mgr.play_ding()
                        
                        # One-Shot Command Handling
                        if len(user_text) > 4: # If user said more than just "Mama"
                            telemetry.log("USER", user_text)
                            # Proceed to generate response directly
                        else:
                            # Just "Mama", wait for next loop
                            continue 
                    else:
                        continue # Ignore background noise without wake word

                else:
                    # 3. Active Listening Loop (Already Awake)
                    # Check timeout
                    if (time.time() - brain.last_wake_time) > Config.WAKE_TIMEOUT:
                        brain.is_awake = False
                        hardware.set_state("off")
                        telemetry.log("SYS", "Going to sleep (Timeout)")
                        continue
                        
                    res = audio_mgr.listen_loop()
                    if res == "COMMAND_INJECTED": continue
                    
                    if not res: continue 
                    
                    with wave.open(Config.RECORDING_FILE, 'wb') as wf:
                        wf.setnchannels(Config.CHANNELS)
                        wf.setsampwidth(Config.SAMPLE_WIDTH)
                        wf.setframerate(Config.MIC_RATE)
                        wf.writeframes(res)
                    
                    user_text = brain.transcribe(Config.RECORDING_FILE)
                    if not user_text: continue
                    
                    telemetry.log("USER", user_text)
                    brain.last_wake_time = time.time() # Reset timeout

            # 4. Generate Response (if we have user text)
            if user_text:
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