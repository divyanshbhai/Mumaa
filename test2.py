#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
   MUMAA - Smart Parenting & Learning Assistant (Shark Tank Prototype v1.0)
================================================================================
   Author: MUMAA Team
   Platform: Raspberry Pi 4/5 (64-bit OS recommended)
   
   Hardware Requirements:
     - USB Microphone / Bluetooth Headset
     - Speaker (3.5mm or Bluetooth)
     - RGB LED (Common Cathode) -> GPIO 17 (R), 27 (G), 22 (B), GND
   
   Software Dependencies:
     - python3, numpy, flask, openai, sounddevice/pyaudio (via wrappers)
     - whisper.cpp (compiled with 'make server')
     - piper-tts (binary installed)
     - gpiozero (for LED)
     - ffmpeg (optional, for audio conversion)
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
from typing import Optional, Dict, List, Tuple

# --- Third Party Imports (Safe Loading) ---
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
parser.add_argument('--input_device', default=None, help='Specific Input Device (e.g., pulse:bluez_input...)')
parser.add_argument('--output_device', default=None, help='Specific Output Device (e.g., plughw:CARD=Headphones,DEV=0)')
parser.add_argument('--list_devices', action='store_true', help='List all audio devices and exit')
args = parser.parse_args()

# ==============================================================================
#   CONFIGURATION & CONSTANTS
# ==============================================================================

class Config:
    # --- Paths ---
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # Use RAM Disk for temporary audio to reduce SD card wear and latency
    TEMP_DIR = "/dev/shm" if os.path.exists("/dev/shm") else os.path.join(BASE_DIR, "temp")
    RECORDING_FILE = os.path.join(TEMP_DIR, "mumaa_input.wav")
    HISTORY_DIR = os.path.join(BASE_DIR, "logs")
    
    # --- Audio Settings ---
    MIC_RATE = 16000
    CHUNK_SIZE = 4096 # Increased chunk size for lower CPU interrupt frequency on Pi
    CHANNELS = 1
    SAMPLE_WIDTH = 2  # 16-bit
    
    # --- VAD Settings ---
    VAD_THRESHOLD_DEFAULT = 0.03
    SILENCE_LIMIT = 2.0
    MAX_SPEECH_DURATION = 20.0
    MIN_SPEECH_DURATION = 0.6
    
    # --- AI Models ---
    OLLAMA_HOST = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL = "gemma3:1b"
    
    WHISPER_BIN_CLI = "./whisper.cpp/main"
    WHISPER_BIN_SRV = "./whisper.cpp/server"
    WHISPER_MODEL = "./whisper.cpp/models/ggml-tiny.bin"
    
    PIPER_BIN = "./piper/piper"
    PIPER_MODEL = "./piper/en_US-amy-medium.onnx"
    
    # --- GPIO ---
    LED_PINS = (17, 27, 22) # Red, Green, Blue

    # --- Safety ---
    BAD_WORDS = ["stupid", "idiot", "kill", "die", "hate", "ugly"]

# Ensure directories exist
os.makedirs(Config.TEMP_DIR, exist_ok=True)
os.makedirs(Config.HISTORY_DIR, exist_ok=True)

# ==============================================================================
#   KNOWLEDGE BASE (RAG SIMULATION)
# ==============================================================================

KNOWLEDGE_BASE = {
    "parenting": {
        "0-1": {
            "focus": "Infant Care, Cry Analysis, Sleep Training",
            "common_issues": "Colic, Reflux, Sleep regression, Teething",
            "persona": "You are a gentle, reassuring pediatrician assistant. Focus on soothing techniques and observing physical signs."
        },
        "1-3": {
            "focus": "Toddler Behavior, Speech Development, Potty Training",
            "common_issues": "Tantrums, Biting, Picky eating, Separation anxiety",
            "persona": "You are a patient parenting coach. Suggest distraction techniques and positive reinforcement."
        },
        "3-5": {
            "focus": "Emotional Regulation, Social Skills, Preschool Prep",
            "common_issues": "Nightmares, Sharing, Whining, Bed-wetting",
            "persona": "You are a child psychologist assistant. Focus on validating feelings and setting boundaries."
        },
        "5-10": {
            "focus": "School Life, Confidence, Friendships",
            "common_issues": "Homework stress, Bullying, Screen time addiction",
            "persona": "You are a mentor. Encourage open communication and self-esteem building."
        }
    },
    "learning": {
        "class_1": {
            "math": "Basic addition (1-20), subtraction, shapes, recognizing patterns.",
            "english": "Phonics, simple sentences, sight words, rhyming.",
            "science": "Body parts, animals, plants, seasons.",
            "persona": "You are a cheerful Class 1 teacher. Use simple words and lots of enthusiasm."
        },
        "class_2": {
            "math": "2-digit addition/subtraction, money, telling time, basic multiplication concepts.",
            "english": "Reading comprehension, nouns/verbs, storytelling.",
            "science": "Water cycle, types of houses, food groups.",
            "persona": "You are an encouraging Class 2 teacher. Ask questions to check understanding."
        },
        "class_3": {
            "math": "Multiplication tables, division basics, fractions, measurement.",
            "english": "Grammar (adjectives, adverbs), paragraph writing.",
            "science": "Solar system, matter (solid/liquid/gas), living vs non-living.",
            "persona": "You are an engaging Class 3 teacher. Use real-world examples."
        }
    }
}

# ==============================================================================
#   MODULE: LOGGING & TELEMETRY
# ==============================================================================

class Telemetry:
    def __init__(self):
        self.logs = []
        self.start_time = time.time()
        self.interactions = 0
        self.last_sentiment = "Neutral"
    
    def log(self, source, message):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        entry = {"time": timestamp, "source": source, "message": message}
        self.logs.append(entry)
        # Keep memory footprint low
        if len(self.logs) > 50:
            self.logs.pop(0)
        
        # Console output
        icon = "📌"
        if source == "USER": icon = "👤"
        elif source == "MUMAA": icon = "🤖"
        elif source == "SYS": icon = "⚙️"
        elif source == "ERROR": icon = "❌"
        
        print(f"[{timestamp}] {icon} {source}: {message}")
        
        # File logging
        try:
            with open(os.path.join(Config.HISTORY_DIR, "session.log"), "a", encoding="utf-8") as f:
                f.write(f"[{timestamp}] {source}: {message}\n")
        except: pass

    def get_stats(self):
        uptime = int(time.time() - self.start_time)
        temp = "N/A"
        try:
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
                temp = f"{int(f.read()) / 1000}°C"
        except: pass
        
        return {
            "uptime": f"{uptime // 60}m {uptime % 60}s",
            "interactions": self.interactions,
            "cpu_temp": temp,
            "sentiment": self.last_sentiment
        }

telemetry = Telemetry()

# ==============================================================================
#   MODULE: HARDWARE MANAGER (LED & GPIO)
# ==============================================================================

class HardwareManager:
    def __init__(self):
        self.led = None
        if GPIO_AVAILABLE:
            try:
                # Common Cathode (Active High)
                self.led = RGBLED(
                    red=Config.LED_PINS[0], 
                    green=Config.LED_PINS[1], 
                    blue=Config.LED_PINS[2], 
                    active_high=True
                )
                telemetry.log("SYS", "Hardware initialized.")
            except Exception as e:
                telemetry.log("ERROR", f"GPIO Init Failed: {e}")

    def set_state(self, state):
        if not self.led: return
        
        try:
            # Reset any blinking
            self.led.off()
            
            if state == "boot":
                self.led.color = (1, 0, 1) # Purple
            elif state == "listening":
                self.led.color = (0, 0, 1) # Blue
            elif state == "thinking":
                self.led.blink(on_time=0.3, off_time=0.3, on_color=(1, 0.5, 0), off_color=(0, 0, 0)) # Orange Blink
            elif state == "speaking":
                self.led.blink(on_time=0.2, off_time=0.1, on_color=(0, 1, 0), off_color=(0, 0, 0)) # Green Blink
            elif state == "error":
                self.led.blink(on_time=0.1, off_time=0.1, on_color=(1, 0, 0), off_color=(0, 0, 0)) # Red Fast
            elif state == "cry_alert":
                self.led.blink(on_time=0.5, off_time=0.5, on_color=(1, 0, 1), off_color=(1, 1, 1)) # Purple/White Flash
            else:
                self.led.off()
        except Exception:
            pass

hardware = HardwareManager()

# ==============================================================================
#   MODULE: AUDIO MANAGER (INPUT/OUTPUT)
# ==============================================================================

def interactive_select(devices: List[str], title: str) -> str:
    print(f"\n🔍 Scanning for {title}...")
    if not devices:
        print(f"No {title} found. Defaulting to 'default'.")
        return "default"

    print(f"\n🎧 Select {title}:")
    print("=" * 60)
    
    for idx, dev in enumerate(devices):
        print(f" [{idx + 1}] {dev}")
    
    print("=" * 60)
    print(" (Enter number, or 0 to type manually)")
    
    while True:
        try:
            choice = input("\n👉 Enter Selection: ").strip()
            
            if choice == "0":
                manual = input("Enter device string: ").strip()
                if manual: return manual
            
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(devices):
                    selected = devices[idx]
                    print(f"✅ Selected: {selected}")
                    return selected
                else: print("❌ Invalid number.")
            else: print("❌ Please enter a number.")
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)

class AudioManager:
    def __init__(self):
        self.input_device = None
        self.output_device = None
        self.output_queue = queue.Queue()
        self.player_thread = None
        self.vad_threshold = Config.VAD_THRESHOLD_DEFAULT
        self.is_speaking = False

    def discover_devices(self):
        inputs = []
        outputs = []
        
        # PulseAudio Discovery
        try:
            res_in = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True)
            for line in res_in.stdout.splitlines():
                # Filter out monitor sources to avoid feedback loops
                if ("input" in line or "bluez" in line) and "monitor" not in line:
                    inputs.append(f"pulse:{line.split()[1]}")
            
            res_out = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True)
            for line in res_out.stdout.splitlines():
                outputs.append(f"pulse:{line.split()[1]}")
        except: pass
        
        # ALSA Discovery (Crucial for AV Jack / Headphones)
        try:
            res_out_alsa = subprocess.run(["aplay", "-L"], capture_output=True, text=True)
            for line in res_out_alsa.stdout.splitlines():
                line = line.strip()
                if line and not line.startswith(" ") and "Headphones" in line:
                    # Construct plughw string for AV jack
                    if "=" in line:
                        card_name = line.split("=")[1]
                        outputs.append(f"plughw:CARD={card_name},DEV=0")
                    else:
                        outputs.append(f"plughw:CARD={line},DEV=0")
        except: pass

        inputs.append("default")
        outputs.append("default")
        return inputs, outputs

    def select_best_devices(self):
        # 1. Check for manual overrides from CLI arguments
        if args.input_device:
            self.input_device = args.input_device
        if args.output_device:
            self.output_device = args.output_device

        # 2. Interactive selection if not set via CLI
        ins, outs = self.discover_devices()
        
        if not self.input_device:
            self.input_device = interactive_select(ins, "Input Device (Microphone)")
        
        if not self.output_device:
            self.output_device = interactive_select(outs, "Output Device (Speaker)")

        telemetry.log("SYS", f"Selected Input: {self.input_device}")
        telemetry.log("SYS", f"Selected Output: {self.output_device}")

    def calibrate_mic(self):
        telemetry.log("SYS", "Calibrating Microphone... (Silence required)")
        hardware.set_state("boot")
        frames = self.capture_chunk(duration=2.0)
        hardware.set_state("off")
        
        if not frames:
            telemetry.log("ERROR", "Calibration failed (no audio).")
            return

        rms_values = [np.sqrt(np.mean((np.frombuffer(f, dtype=np.int16)/32768.0)**2)) for f in frames]
        avg_noise = np.mean(rms_values)
        self.vad_threshold = max(0.02, min(avg_noise * 3.0, 0.15))
        telemetry.log("SYS", f"VAD Threshold set to: {self.vad_threshold:.4f}")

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
        except Exception: 
            return None
        return frames

    def _get_rec_cmd(self):
        dev = self.input_device
        if "pulse" in dev:
            cmd = ["parec", "--format=s16le", f"--rate={Config.MIC_RATE}", "--channels=1"]
            if ":" in dev: cmd.extend(["-d", dev.split(":")[1]])
        else:
            cmd = ["arecord", "-D", dev, "-f", "S16_LE", f"-r{Config.MIC_RATE}", "-c1", "-t", "raw"]
        return cmd

    def listen_loop(self):
        cmd = self._get_rec_cmd()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        
        frames = []
        recording = False
        silence_start = None
        speech_start = 0
        
        telemetry.log("SYS", "Listening loop started.")
        hardware.set_state("off")

        while True:
            # If system is speaking, pause listening to avoid self-loop
            if self.is_speaking:
                time.sleep(0.1)
                # Flush buffer to prevent stale audio
                proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
                continue

            raw = proc.stdout.read(Config.CHUNK_SIZE * Config.SAMPLE_WIDTH)
            if not raw: break
            
            # VAD Logic - Optimized for speed
            try:
                audio_data = np.frombuffer(raw, dtype=np.int16)
                # Quick RMS calculation using numpy
                rms = np.sqrt(np.mean(np.square(audio_data, dtype=np.float32) / (32768.0**2)))
            except: continue

            # Cry Detection (Simple Heuristic: Loud + High Energy)
            if rms > 0.4:
                telemetry.log("SYS", "High Volume Detected (Potential Cry/Shout)")
                # hardware.set_state("cry_alert") # Optional trigger

            if not recording:
                if rms > self.vad_threshold:
                    telemetry.log("SYS", "Voice detected...")
                    hardware.set_state("listening")
                    recording = True
                    frames = [raw]
                    speech_start = time.time()
            else:
                frames.append(raw)
                if rms < self.vad_threshold:
                    if silence_start is None: silence_start = time.time()
                    elif time.time() - silence_start > Config.SILENCE_LIMIT:
                        # End of speech
                        hardware.set_state("processing")
                        proc.terminate()
                        return b''.join(frames)
                else:
                    silence_start = None
                
                if (time.time() - speech_start) > Config.MAX_SPEECH_DURATION:
                    proc.terminate()
                    return b''.join(frames)
        
        # Cleanup if broken out of loop
        if proc.poll() is None:
            proc.terminate()
        return None

    def start_player_service(self):
        """
        Starts a persistent audio player process to stream audio chunks.
        This prevents 'breaking voice' issues caused by restarting processes.
        """
        def worker():
            cmd = ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"]
            if "pulse" in self.output_device:
                cmd = ["pacat", "--format=s16le", "--rate=22050", "--channels=1", "--latency-msec=50"]
                if ":" in self.output_device:
                    cmd.extend(["-d", self.output_device.split(":")[1]])
            elif self.output_device != "default":
                cmd.extend(["-D", self.output_device])

            # Persistent Player Process
            player_proc = None

            while True:
                # 1. Get Chunk
                chunk = self.output_queue.get()
                if chunk is None: break # Sentinel for exit
                
                # 2. Ensure Player is Alive
                if player_proc is None or player_proc.poll() is not None:
                    try:
                        player_proc = subprocess.Popen(
                            cmd, 
                            stdin=subprocess.PIPE, 
                            stderr=subprocess.DEVNULL,
                            bufsize=0 # Unbuffered for lower latency
                        )
                    except Exception as e:
                        telemetry.log("ERROR", f"Failed to start player: {e}")
                        self.output_queue.task_done()
                        continue

                self.is_speaking = True
                hardware.set_state("speaking")
                
                # 3. Stream Chunk
                try:
                    player_proc.stdin.write(chunk)
                    player_proc.stdin.flush()
                except (BrokenPipeError, IOError):
                    # If pipe breaks, force restart loop for next chunk
                    try: player_proc.kill() 
                    except: pass
                    player_proc = None 
                
                # Check if queue is empty to turn off LED/Speaking flag
                if self.output_queue.empty():
                    self.is_speaking = False
                    hardware.set_state("off")
                
                self.output_queue.task_done()

            # Cleanup
            if player_proc:
                try: player_proc.terminate() 
                except: pass

        t = threading.Thread(target=worker, daemon=True)
        t.start()

audio_mgr = AudioManager()

# ==============================================================================
#   MODULE: INTELLIGENCE & PROCESSORS (STT/TTS/LLM)
# ==============================================================================

class IntelligenceCore:
    def __init__(self):
        self.client = OpenAI(base_url=Config.OLLAMA_HOST, api_key="ollama")
        self.mode = "parenting"
        self.sub_mode = "0-1" # Age or Class
        self.subject = "General" # For learning mode
        self.tts_proc = None
        self.stt_server_active = False

    def start_services(self):
        # 1. Start Piper (TTS) Persistent
        self._start_piper()
        
        # 2. Try Start Whisper Server (STT)
        self._start_whisper_server()

    def _start_piper(self):
        try:
            cmd = [Config.PIPER_BIN, '--model', Config.PIPER_MODEL, '--output-raw']
            # Use buffering to prevent pipe stalling
            self.tts_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            
            # TTS Reader Thread
            def reader():
                while True:
                    if self.tts_proc.poll() is not None: 
                        telemetry.log("ERROR", "Piper died. Restarting...")
                        self._start_piper()
                        break
                    try:
                        # Read chunks (4KB)
                        chunk = self.tts_proc.stdout.read(4096)
                        if chunk: audio_mgr.output_queue.put(chunk)
                    except: break
            threading.Thread(target=reader, daemon=True).start()
            telemetry.log("SYS", "Piper TTS Service Started.")
        except Exception as e:
            telemetry.log("ERROR", f"Piper Start Failed: {e}")

    def _start_whisper_server(self):
        if not os.path.exists(Config.WHISPER_BIN_SRV):
            telemetry.log("WARN", "Whisper Server not found. Using CLI mode (Slower).")
            return

        cmd = [Config.WHISPER_BIN_SRV, "-m", Config.WHISPER_MODEL, "--port", "8088", "-l", "en"]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(2)
            if proc.poll() is None:
                self.stt_server_active = True
                telemetry.log("SYS", "Whisper STT Server Active (Fast Mode).")
            else:
                telemetry.log("ERROR", "Whisper Server failed to launch.")
        except: pass

    def transcribe(self, wav_path):
        if self.stt_server_active:
            try:
                cmd = ["curl", "-f", "-s", "-X", "POST", "-H", "Content-Type: multipart/form-data", 
                       "-F", f"file=@{wav_path}", "http://127.0.0.1:8088/inference"]
                res = subprocess.run(cmd, capture_output=True, text=True)
                return json.loads(res.stdout).get("text", "").strip()
            except:
                telemetry.log("WARN", "STT Server request failed. Fallback to CLI.")
        
        # CLI Fallback - Optimized for Pi
        cmd = [Config.WHISPER_BIN_CLI, "-m", Config.WHISPER_MODEL, "-f", wav_path, "-t", "4", "-l", "en", "-nt", "-bs", "1"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
            return res.stdout.strip()
        except: return ""

    def speak(self, text):
        if not text or not self.tts_proc: return
        try:
            clean = text.replace('\n', ' ').replace('*', '').strip()
            if clean:
                self.tts_proc.stdin.write((clean + "\n").encode())
                self.tts_proc.stdin.flush()
        except: pass

    def get_system_prompt(self):
        # Build prompt based on current state
        if self.mode == "parenting":
            kb = KNOWLEDGE_BASE["parenting"].get(self.sub_mode, {})
            base = f"You are MUMAA, a trusted parenting assistant. Child Age: {self.sub_mode}. "
            info = f"Focus on: {kb.get('focus')}. Issues: {kb.get('common_issues')}. Persona: {kb.get('persona')}."
        else:
            kb = KNOWLEDGE_BASE["learning"].get(f"class_{self.sub_mode}", {})
            base = f"You are MUMAA, a smart teacher for Class {self.sub_mode}. Subject: {self.subject}. "
            info = f"Curriculum: {kb.get(self.subject.lower(), 'General knowledge')}. Persona: {kb.get('persona')}."
        
        safety = "SAFETY: Keep answers short (under 40 words). No emojis. If asked about harm, decline politely."
        return base + info + safety

    def generate_response(self, user_text, history):
        # 1. Safety Filter
        if any(word in user_text.lower() for word in Config.BAD_WORDS):
            return "I cannot talk about that. Let's learn something positive!"

        messages = [{"role": "system", "content": self.get_system_prompt()}] + history
        
        try:
            completion = self.client.chat.completions.create(model=Config.OLLAMA_MODEL, messages=messages, stream=True)
            full_resp = ""
            buffer = ""
            
            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    print(token, end="", flush=True)
                    full_resp += token
                    buffer += token
                    if any(p in token for p in [".", "?", "!", "\n"]):
                        self.speak(buffer)
                        buffer = ""
            
            if buffer: self.speak(buffer)
            return full_resp
        except Exception as e:
            telemetry.log("ERROR", f"LLM Error: {e}")
            self.speak("I am having trouble thinking right now.")
            return None

brain = IntelligenceCore()

# ==============================================================================
#   MODULE: FLASK WEB PORTAL (DASHBOARD)
# ==============================================================================

# Initialize Flask App
app = Flask(__name__)

# Embedded CSS/JS for a standalone polished UI
WEB_UI_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MUMAA Dashboard</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        :root { --primary: #6c5ce7; --bg: #dfe6e9; --card: #ffffff; --text: #2d3436; }
        body { font-family: 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 20px; }
        .container { max-width: 800px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 20px; }
        .header h1 { margin: 0; color: var(--primary); font-size: 2.5em; }
        .card { background: var(--card); padding: 20px; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
        .stat-box { background: #f1f2f6; padding: 15px; border-radius: 10px; text-align: center; }
        .stat-val { font-size: 1.5em; font-weight: bold; color: var(--primary); }
        
        .mode-selector { display: flex; background: #eee; padding: 5px; border-radius: 50px; margin-bottom: 20px; }
        .mode-btn { flex: 1; border: none; background: transparent; padding: 12px; border-radius: 40px; cursor: pointer; font-weight: bold; transition: 0.3s; }
        .mode-btn.active { background: var(--primary); color: white; shadow: 0 2px 10px rgba(108, 92, 231, 0.4); }
        
        select, button.action-btn { width: 100%; padding: 12px; border: 2px solid #eee; border-radius: 10px; font-size: 16px; margin-top: 10px; background: white; }
        button.action-btn { background: var(--primary); color: white; border: none; cursor: pointer; font-weight: bold; margin-top: 20px; }
        
        .log-window { height: 200px; overflow-y: auto; background: #2d3436; color: #00cec9; padding: 15px; border-radius: 10px; font-family: monospace; font-size: 12px; }
        .hidden { display: none; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1><i class="fas fa-robot"></i> MUMAA</h1>
            <p>Smart Parenting & Learning Assistant</p>
        </div>

        <!-- Live Stats -->
        <div class="grid">
            <div class="card stat-box">
                <i class="fas fa-heartbeat"></i>
                <div id="uptime" class="stat-val">0m</div>
                <div>Uptime</div>
            </div>
            <div class="card stat-box">
                <i class="fas fa-thermometer-half"></i>
                <div id="temp" class="stat-val">--</div>
                <div>CPU Temp</div>
            </div>
        </div>

        <!-- Controls -->
        <div class="card">
            <h3><i class="fas fa-cogs"></i> Configuration</h3>
            
            <div class="mode-selector">
                <button id="btn-parenting" class="mode-btn active" onclick="setMode('parenting')">Parenting</button>
                <button id="btn-learning" class="mode-btn" onclick="setMode('learning')">Learning</button>
            </div>

            <!-- Parenting Controls -->
            <div id="ctrl-parenting">
                <label>Child Age Group</label>
                <select id="child_age">
                    <option value="0-1">Infant (0-1 yr)</option>
                    <option value="1-3">Toddler (1-3 yrs)</option>
                    <option value="3-5">Preschool (3-5 yrs)</option>
                    <option value="5-7">Early School (5-7 yrs)</option>
                    <option value="7-10">Middle (7-10 yrs)</option>
                </select>
                <div style="margin-top: 10px; padding: 10px; background: #fff3cd; border-radius: 5px; font-size: 0.9em;">
                    <i class="fas fa-info-circle"></i> Enable <b>Cry Analysis Alert</b> in System Settings if needed.
                </div>
            </div>

            <!-- Learning Controls -->
            <div id="ctrl-learning" class="hidden">
                <label>Class Level</label>
                <select id="class_level">
                    <option value="1">Class 1</option>
                    <option value="2">Class 2</option>
                    <option value="3">Class 3</option>
                </select>
                <label>Subject</label>
                <select id="subject">
                    <option value="General">General Knowledge</option>
                    <option value="Math">Mathematics</option>
                    <option value="English">English / Stories</option>
                    <option value="Science">Science / EVS</option>
                </select>
            </div>

            <button class="action-btn" onclick="updateConfig()">Apply Settings</button>
        </div>

        <!-- Live Logs -->
        <div class="card">
            <h3><i class="fas fa-terminal"></i> Live Activity</h3>
            <div id="logs" class="log-window"></div>
        </div>
    </div>

    <script>
        let currentMode = 'parenting';

        function setMode(mode) {
            currentMode = mode;
            document.getElementById('btn-parenting').className = mode === 'parenting' ? 'mode-btn active' : 'mode-btn';
            document.getElementById('btn-learning').className = mode === 'learning' ? 'mode-btn active' : 'mode-btn';
            
            document.getElementById('ctrl-parenting').classList.toggle('hidden', mode !== 'parenting');
            document.getElementById('ctrl-learning').classList.toggle('hidden', mode !== 'learning');
        }

        async function updateConfig() {
            const data = {
                mode: currentMode,
                sub_mode: currentMode === 'parenting' ? document.getElementById('child_age').value : document.getElementById('class_level').value,
                subject: document.getElementById('subject').value
            };
            await fetch('/api/config', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data) });
            alert("Settings Applied Successfully!");
        }

        async function fetchStats() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('uptime').innerText = data.uptime;
                document.getElementById('temp').innerText = data.cpu_temp;
                
                const logDiv = document.getElementById('logs');
                logDiv.innerHTML = data.logs.map(l => `<div>[${l.time}] ${l.source}: ${l.message}</div>`).join('');
                logDiv.scrollTop = logDiv.scrollHeight;
            } catch(e) {}
        }

        setInterval(fetchStats, 2000);
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(WEB_UI_TEMPLATE)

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
    stats["logs"] = list(reversed(telemetry.logs))[:20]
    return jsonify(stats)

# ==============================================================================
#   MAIN SYSTEM ORCHESTRATOR
# ==============================================================================

def main():
    if args.list_devices:
        print("\n--- Audio Sources (Input) ---")
        try: subprocess.run(["pactl", "list", "short", "sources"])
        except: pass
        print("\n--- Audio Sinks (Output) ---")
        try: subprocess.run(["pactl", "list", "short", "sinks"])
        except: pass
        sys.exit(0)

    print("\n" + "="*60)
    print("   MUMAA SYSTEM V1.0 (SHARK TANK EDITION)   ".center(60))
    print("="*60)

    # 1. Setup Hardware
    audio_mgr.select_best_devices()
    audio_mgr.calibrate_mic()
    audio_mgr.start_player_service()
    
    # 2. Start Intelligence
    brain.start_services()
    
    # 3. Start Web Server
    def run_web():
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    
    web_thread = threading.Thread(target=run_web, daemon=True)
    web_thread.start()
    
    print("\n✅ System Ready!")
    print(f"🌐 Dashboard: http://<RaspberryPi_IP>:5000")
    print("="*60 + "\n")

    history = []
    
    try:
        while True:
            # 1. Listen
            wav_bytes = audio_mgr.listen_loop()
            
            if not wav_bytes:
                continue # VAD false trigger or silence
            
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
                telemetry.log("SYS", "Could not transcribe audio.")
                hardware.set_state("error")
                time.sleep(0.5)
                continue
                
            telemetry.log("USER", user_text)
            telemetry.interactions += 1
            history.append({"role": "user", "content": user_text})
            if len(history) > 10: history = history[-4:] # Keep context tight for speed

            # 4. Generate Response (LLM -> TTS Stream)
            print("\n")
            full_response = brain.generate_response(user_text, history)
            
            if full_response:
                telemetry.log("MUMAA", full_response)
                history.append({"role": "assistant", "content": full_response})
            
            print("\n")
            
    except KeyboardInterrupt:
        print("\n🛑 Shutting down MUMAA...")
        if brain.tts_proc: brain.tts_proc.kill()
        sys.exit(0)

if __name__ == "__main__":
    main()