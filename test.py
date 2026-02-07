import os
import sys
import time
import datetime
import argparse
import numpy as np
import wave
import threading
import queue
import re
import subprocess
import json
import shutil
from openai import OpenAI

# Try importing gpiozero for LED control
try:
    from gpiozero import RGBLED
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("⚠️  gpiozero not found. LED features disabled. (pip install gpiozero)")

# --- Configuration & Constants ---
# Audio Capture Constants
MIC_RATE = 16000  # Sample rate for microphone input (handled by arecord/parec)
CHUNK = 2048      # Balanced buffer size for latency vs stability
CHANNELS = 1      # Mono audio
SAMPLE_WIDTH = 2  # 16-bit audio = 2 bytes

# VAD Constants (Root Mean Square)
# THRESHOLD will be set dynamically by calibrate_microphone()
CURRENT_THRESHOLD = 0.03  # Lowered default slightly for better sensitivity
SILENCE_LIMIT = 2.0       # Keep 2.0s to allow kids to pause while speaking
MAX_SPEECH_DURATION = 20.0 
MIN_SPEECH_DURATION = 0.5  

# Determine fastest storage path (RAM disk if available)
if os.path.exists("/dev/shm"):
    TEMP_DIR = "/dev/shm"
else:
    TEMP_DIR = "./recording"

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--llm_host', default='http://127.0.0.1:11434/v1', help='Ollama/LLM Host URL.')
parser.add_argument('--llm_model', default='gemma3:1b', help='LLM Model name.')
parser.add_argument('--tts', default='./piper/piper', help='Path to Piper executable.', type=str)
parser.add_argument('--tts_model', default='./piper/en_US-amy-medium.onnx', help='Path to Piper model.', type=str)
parser.add_argument('--asr', default='./whisper.cpp/main', help='Path to whisper.cpp main executable.', type=str)
parser.add_argument('--asr_model_path', default='./whisper.cpp/models/ggml-tiny.bin', help='Path to ASR model file. Use base.en for better accuracy with kids.', type=str)
parser.add_argument('--recording_file', default=f'{TEMP_DIR}/input.wav', help='Path to save temp recording (RAM disk recommended).', type=str)
parser.add_argument('--input_device', default=None, help='ALSA/Pulse input device. Leave empty to select interactively.', type=str)
parser.add_argument('--output_device', default=None, help='ALSA/Pulse output device. Leave empty to select interactively.', type=str)
parser.add_argument('--list_devices', action='store_true', help='List all available audio devices and exit.')
# LED Arguments
parser.add_argument('--led_gpio', type=int, nargs=3, default=[17, 27, 22], help='GPIO pins for RGB LED (Red, Green, Blue). Default: 17 27 22')

args = parser.parse_args()

# Global Audio Queue for the background player
audio_queue = queue.Queue()
# Global Processes
tts_process = None
stt_server_process = None
USE_STT_SERVER = False
# Global LED Object
status_led = None

# --- LED Helper Functions ---
def setup_led():
    global status_led
    if not GPIO_AVAILABLE: return

    try:
        # Initialize RGB LED (Red=17, Green=27, Blue=22 by default)
        # active_high=True for Common Cathode (Longest leg is GND) - Set back to True as requested
        status_led = RGBLED(red=args.led_gpio[0], green=args.led_gpio[1], blue=args.led_gpio[2], active_high=True)
        set_led_color("off")
        print(f"💡 LED initialized on pins R:{args.led_gpio[0]} G:{args.led_gpio[1]} B:{args.led_gpio[2]} (Common Cathode)")
    except Exception as e:
        print(f"⚠️  Failed to init LED: {e}")

def set_led_color(color_name):
    """
    Sets the LED behavior (Solid or Blinking) based on status.
    """
    if status_led is None: return

    # Define Solid Colors
    colors = {
        "off": (0, 0, 0),
        "listening": (0, 0, 1),    # Blue (Solid)
        "calibration": (1, 0, 1)   # Purple (Solid)
    }
    
    try:
        if color_name == "processing":
            # Blink Yellow/Orange for "Thinking"
            # on_time=0.4s, off_time=0.4s
            status_led.blink(on_time=0.4, off_time=0.4, on_color=(1, 0.5, 0), off_color=(0, 0, 0))
        
        elif color_name == "speaking":
            # Blink Green for "Talking"
            # Faster blink: on_time=0.2s, off_time=0.2s
            status_led.blink(on_time=0.2, off_time=0.2, on_color=(0, 1, 0), off_color=(0, 0, 0))
            
        elif color_name == "error":
            # Fast Blink Red for "Error"
            status_led.blink(on_time=0.1, off_time=0.1, on_color=(1, 0, 0), off_color=(0, 0, 0))
            
        elif color_name in colors:
            # For solid colors, we explicitly turn off blinking first (optional but safe)
            status_led.off() 
            status_led.color = colors[color_name]
    except Exception as e:
        pass

# --- Logging Helper ---
def log_conversation(role, text):
    """Saves conversation to a file with timestamps."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        # Save to local folder, not RAM disk
        with open("chat_history.log", "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {role}: {text}\n")
    except Exception as e:
        print(f"Logging error: {e}")

# --- Device Discovery Functions ---
def get_input_devices():
    """
    Parses 'arecord -L' (ALSA) and 'pactl list short sources' (PulseAudio).
    """
    devices = []
    
    # 1. PulseAudio Sources
    try:
        result = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True)
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                parts = line.split()
                if len(parts) > 1:
                    name = parts[1]
                    if ("input" in name or "bluez" in name) and "monitor" not in name:
                        devices.append({"name": f"pulse:{name}", "desc": f"PulseAudio Source: {name}"})
    except FileNotFoundError: pass 

    # 2. Generic PulseAudio Default
    devices.append({"name": "pulse", "desc": "PulseAudio Default (System Default Input)"})

    # 3. Standard ALSA Devices
    try:
        result = subprocess.run(["arecord", "-L"], capture_output=True, text=True, check=True)
        lines = result.stdout.splitlines()
        current_device = None
        for line in lines:
            if not line: continue
            if not line[0].isspace():
                name = line.strip()
                if name != "null":
                    current_device = {"name": name, "desc": ""}
                    devices.append(current_device)
                else:
                    current_device = None
            elif current_device:
                desc_part = line.strip()
                if current_device["desc"]: current_device["desc"] += f", {desc_part}"
                else: current_device["desc"] = desc_part
    except FileNotFoundError: pass
    except Exception as e: print(f"Error parsing input devices: {e}")

    return devices

def get_output_devices():
    """
    Parses 'aplay -L' (ALSA) and 'pactl list short sinks' (PulseAudio).
    """
    devices = []
    
    # 1. PulseAudio Sinks
    try:
        result = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True)
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                parts = line.split()
                if len(parts) > 1:
                    name = parts[1]
                    devices.append({"name": f"pulse:{name}", "desc": f"PulseAudio Sink: {name}"})
    except FileNotFoundError: pass 

    # 2. Generic PulseAudio Default
    devices.append({"name": "pulse", "desc": "PulseAudio Default (System Default Output)"})

    # 3. Standard ALSA Devices
    try:
        result = subprocess.run(["aplay", "-L"], capture_output=True, text=True, check=True)
        lines = result.stdout.splitlines()
        current_device = None
        for line in lines:
            if not line: continue
            if not line[0].isspace():
                name = line.strip()
                if name != "null":
                    current_device = {"name": name, "desc": ""}
                    devices.append(current_device)
                else:
                    current_device = None
            elif current_device:
                desc_part = line.strip()
                if current_device["desc"]: current_device["desc"] += f", {desc_part}"
                else: current_device["desc"] = desc_part
    except FileNotFoundError: pass
    except Exception as e: print(f"Error parsing output devices: {e}")

    return devices

def interactive_select(devices, title):
    print(f"\nScanning for {title}...")
    if not devices:
        print(f"No {title} found. Defaulting to 'default'.")
        return "default"

    print(f"\nSelect {title}:")
    print("=" * 60)
    
    for idx, dev in enumerate(devices):
        print(f" [{idx + 1}] {dev['name']}")
        if dev['desc']:
            print(f"       ({dev['desc']})")
    
    print("=" * 60)
    print(" (Enter number, or 0 to type manually)")
    
    while True:
        try:
            choice = input("\nEnter Selection: ").strip()
            
            if choice == "0":
                manual = input("Enter device string: ").strip()
                if manual: return manual
            
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(devices):
                    selected = devices[idx]
                    print(f"Selected: {selected['name']}")
                    return selected['name']
                else: print("Invalid number.")
            else: print("Please enter a number.")
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)

def list_audio_devices():
    print("\n--- INPUT DEVICES (arecord -L) ---")
    try: subprocess.run(["arecord", "-L"])
    except: print("arecord not found")
    
    print("\n--- OUTPUT DEVICES (aplay -L) ---")
    try: subprocess.run(["aplay", "-L"])
    except: print("aplay not found")

# --- Background Audio Player ---
def player_worker(output_device="default"):
    """
    Background thread that consumes audio chunks from audio_queue and pipes them to aplay/pacat.
    """
    print(f"Audio Player Thread Started (Output: {output_device})")
    
    # Determine Command based on Device Type
    if output_device == "pulse":
        # Native PulseAudio Playback
        cmd = ["pacat", "--format=s16le", "--rate=22050", "--channels=1", "--latency-msec=50"]
        executable = "pacat"
    elif output_device.startswith("pulse:"):
        # Specific PulseAudio Sink
        sink_name = output_device.split(":", 1)[1]
        cmd = ["pacat", "-d", sink_name, "--format=s16le", "--rate=22050", "--channels=1", "--latency-msec=50"]
        executable = "pacat"
    else:
        # ALSA Playback
        cmd = ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"]
        if output_device and output_device != "default":
            cmd.extend(["-D", output_device])
        executable = "aplay"

    player_process = None

    def start_player():
        try:
            return subprocess.Popen(
                cmd, 
                stdin=subprocess.PIPE, 
                stderr=subprocess.DEVNULL,
                bufsize=0
            )
        except FileNotFoundError:
            print(f"Error: '{executable}' not found. Please install pulseaudio-utils or alsa-utils.")
            return None

    player_process = start_player()

    while True:
        try:
            audio_data = audio_queue.get()
            if audio_data is None:
                break
            
            # Robust play logic
            success = False
            for attempt in range(3):
                try:
                    if player_process is None or player_process.poll() is not None:
                        player_process = start_player()
                        if player_process is None: break

                    player_process.stdin.write(audio_data)
                    player_process.stdin.flush()
                    success = True
                    break 
                except (BrokenPipeError, IOError):
                    # Quiet retry
                    try:
                        if player_process: player_process.kill()
                    except: pass
                    player_process = None
            
            if not success:
                 print("Failed to play audio chunk.")
            
            audio_queue.task_done()
        except Exception as e:
            print(f"Error in player: {e}")

    if player_process:
        try: player_process.terminate()
        except: pass

# --- Persistent TTS Engine ---
def start_tts_engine():
    """
    Starts the Piper TTS engine as a persistent background process.
    Reads raw audio from Piper's stdout and pushes to audio_queue.
    """
    global tts_process
    print("Starting Piper TTS Engine...")
    
    cmd = [args.tts, '--model', args.tts_model, '--output-raw']
    
    try:
        tts_process = subprocess.Popen(
            cmd, 
            stdin=subprocess.PIPE, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.DEVNULL
        )
        
        def tts_reader():
            while True:
                if tts_process.poll() is not None:
                    print("Piper process ended unexpectedly.")
                    break
                try:
                    # Read chunks (e.g., 2KB) to keep latency low
                    chunk = tts_process.stdout.read(2048)
                    if chunk:
                        audio_queue.put(chunk)
                except Exception as e:
                    print(f"Error reading TTS stream: {e}")
                    break
        
        threading.Thread(target=tts_reader, daemon=True).start()
        print("Piper TTS Engine Running (Low Latency Mode)")
        
    except FileNotFoundError:
        print(f"Error: Piper executable not found at {args.tts}")
    except Exception as e:
        print(f"Failed to start Piper: {e}")

def generate_audio_stream(text):
    if not text or not tts_process:
        return

    try:
        clean_text = text.replace('\n', ' ').strip()
        if clean_text:
            tts_process.stdin.write((clean_text + "\n").encode())
            tts_process.stdin.flush()
    except Exception as e:
        print(f"TTS Send Error: {e}")

# --- Persistent STT Engine (Whisper Server) ---
def start_stt_server():
    """
    Attempts to start the whisper.cpp server for persistent STT.
    This drastically reduces latency by avoiding model reload.
    """
    global stt_server_process, USE_STT_SERVER
    
    # Check if 'server' binary exists (it's usually built with 'make server')
    server_path = args.asr.replace("main", "server")
    
    if not os.path.exists(server_path):
        print(f"⚠️  Whisper 'server' not found at {server_path}.")
        print("    Running 'make server' in whisper.cpp folder will speed up STT by 5-10x.")
        print("    Falling back to slow CLI mode...")
        USE_STT_SERVER = False
        
        # Micro-optimization for CLI mode: Copy model to RAM if possible
        if "/dev/shm" in TEMP_DIR and os.path.exists(args.asr_model_path):
            try:
                ram_model = "/dev/shm/stt_model.bin"
                if not os.path.exists(ram_model):
                    print("    Copying STT model to RAM for slightly faster loading...")
                    shutil.copy(args.asr_model_path, ram_model)
                args.asr_model_path = ram_model
            except Exception: pass
        return

    print("⏳ Starting Whisper STT Server (Persistent Mode)...")
    # -l en: Force English
    # --port 8088
    cmd = [server_path, "-m", args.asr_model_path, "--port", "8088", "-l", "en"]
    
    try:
        stt_server_process = subprocess.Popen(
            cmd, 
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL
        )
        # Give it a moment to load the model
        time.sleep(3) 
        if stt_server_process.poll() is None:
            print("✅ Whisper Server Ready (Fast STT Enabled)")
            USE_STT_SERVER = True
        else:
            print("❌ Whisper Server failed to start.")
            USE_STT_SERVER = False
    except Exception as e:
        print(f"❌ Failed to start STT server: {e}")
        USE_STT_SERVER = False

def transcribe_audio_server(filename):
    """
    Sends audio to local whisper server via curl.
    """
    # curl command to post file to whisper server
    cmd = [
        "curl", "-f", "-s", 
        "-X", "POST", 
        "-H", "Content-Type: multipart/form-data", 
        "-F", f"file=@{filename}", 
        "http://127.0.0.1:8088/inference"
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # Parse JSON response: {"text": "..."}
        data = json.loads(result.stdout)
        return data.get("text", "").strip()
    except Exception:
        # If server fails mid-run, return None so loop handles it
        return None

# --- VAD & Audio Capture ---

def calibrate_microphone(input_device):
    """
    Measures ambient noise level for 2 seconds to set VAD threshold dynamically.
    Ensures a minimum floor to prevent hypersensitivity.
    """
    global CURRENT_THRESHOLD
    set_led_color("calibration") # Purple
    
    print("\n--- 🎙️ MICROPHONE CALIBRATION ---")
    print("Please remain SILENT for 2 seconds while I measure background noise...")
    time.sleep(1)
    
    samples = []
    
    # Helper to capture a few chunks
    frames = get_voice_input_chunk(input_device, duration_limit=2.0)
    
    if not frames:
        print("Calibration failed (no audio). Using default threshold.")
        set_led_color("off")
        return

    # Calculate average RMS of background noise
    for data in frames:
        audio_data = np.frombuffer(data, dtype=np.int16)
        rms = np.sqrt(np.mean((audio_data / 32768.0)**2))
        samples.append(rms)
    
    if not samples:
        print("No samples collected. Using default.")
        set_led_color("off")
        return

    avg_noise = np.mean(samples)
    print(f"Average Background Noise: {avg_noise:.5f}")
    
    # Set threshold: 2.0x background noise
    # Clamp MINIMUM to 0.03 to be sensitive enough for kids but ignore fans
    new_threshold = max(0.03, avg_noise * 2.0)
    new_threshold = min(new_threshold, 0.15) # Max ceiling
    
    CURRENT_THRESHOLD = new_threshold
    print(f"✅ VAD Threshold Set to: {CURRENT_THRESHOLD:.5f}")
    print("-----------------------------------")
    set_led_color("off")


def get_voice_input_chunk(input_device, duration_limit=None):
    """
    Helper to grab raw audio chunks. 
    """
    if input_device == "pulse":
        cmd = ["parec", "--format=s16le", "--rate=" + str(MIC_RATE), "--channels=1"]
    elif input_device.startswith("pulse:"):
        device_name = input_device.split(":", 1)[1]
        cmd = ["parec", "-d", device_name, "--format=s16le", "--rate=" + str(MIC_RATE), "--channels=1"]
    else:
        cmd = ["arecord", "-D", input_device, "-f", "S16_LE", "-r", str(MIC_RATE), "-c", "1", "-t", "raw"]
    
    frames = []
    start_time = time.time()
    
    try:
        rec_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    except FileNotFoundError:
        return None

    try:
        while True:
            # Read chunk
            data = rec_process.stdout.read(CHUNK * SAMPLE_WIDTH)
            if not data: break
            
            frames.append(data)
            
            # For calibration, stop after duration_limit
            if duration_limit and (time.time() - start_time) > duration_limit:
                break
                
    except KeyboardInterrupt:
        pass
    finally:
        if rec_process.poll() is None:
            rec_process.terminate()
            rec_process.wait()
            
    return frames

def get_voice_input_loop(input_device):
    """
    Main listening loop with Dynamic VAD.
    """
    frames = []
    started = False
    silence_start_time = None
    start_time = time.time()

    set_led_color("off") # Idle

    print(f"\nListening... (Threshold: {CURRENT_THRESHOLD:.4f})")

    # Start Recording Process
    if input_device == "pulse":
        cmd = ["parec", "--format=s16le", "--rate=" + str(MIC_RATE), "--channels=1"]
        executable_name = "parec"
    elif input_device.startswith("pulse:"):
        device_name = input_device.split(":", 1)[1]
        cmd = ["parec", "-d", device_name, "--format=s16le", "--rate=" + str(MIC_RATE), "--channels=1"]
        executable_name = "parec"
    else:
        cmd = ["arecord", "-D", input_device, "-f", "S16_LE", "-r", str(MIC_RATE), "-c", "1", "-t", "raw"]
        executable_name = "arecord"
    
    rec_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

    try:
        while True:
            data = rec_process.stdout.read(CHUNK * SAMPLE_WIDTH)
            if not data: break
            
            audio_data = np.frombuffer(data, dtype=np.int16)
            if len(audio_data) == 0: continue

            rms = np.sqrt(np.mean((audio_data / 32768.0)**2))

            if not started:
                if rms > CURRENT_THRESHOLD:
                    print("🗣️  Speech detected...")
                    set_led_color("listening") # BLUE
                    with audio_queue.mutex: audio_queue.queue.clear()
                    started = True
                    frames.append(data)
            else:
                frames.append(data)
                if rms < CURRENT_THRESHOLD:
                    if silence_start_time is None: silence_start_time = time.time()
                    elif time.time() - silence_start_time > SILENCE_LIMIT:
                        print("Processing...")
                        break 
                else:
                    silence_start_time = None

                if (time.time() - start_time) > MAX_SPEECH_DURATION: break
    except KeyboardInterrupt: return None
    finally:
        if rec_process.poll() is None:
            rec_process.terminate()
            rec_process.wait()
    
    # Filter out very short glitches (saves processing time)
    total_duration = (len(frames) * CHUNK) / MIC_RATE
    if len(frames) > 0 and total_duration < MIN_SPEECH_DURATION:
        print(f"Ignored noise ({total_duration:.2f}s)")
        set_led_color("off")
        return None

    return frames if frames else None

def save_wav(frames, filename):
    # Ensure directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    wf = wave.open(filename, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(SAMPLE_WIDTH)
    wf.setframerate(MIC_RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    # Optional: Save history
    try:
        ts_name = f"./recording/history/rec_{int(time.time())}.wav"
        os.makedirs(os.path.dirname(ts_name), exist_ok=True)
        with open(filename, 'rb') as fsrc:
            with open(ts_name, 'wb') as fdst:
                fdst.write(fsrc.read())
    except Exception: pass

def transcribe_audio_whisper_local(filename):
    if not os.path.exists(filename): return ""
    
    # Fallback CLI Mode
    cmd = [args.asr, "-m", args.asr_model_path, "-f", filename, "-t", "4", "-l", "en", "-nt", "-bs", "1"]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e: 
        print(f"Whisper Error: {e}")
    except FileNotFoundError: 
        print(f"Error: Could not find whisper executable at {args.asr}")
    return ""

# --- Main Logic ---
def main():
    if args.list_devices:
        list_audio_devices()
        sys.exit(0)

    setup_led() # Initialize LED

    # 1. Select Input
    current_input_device = args.input_device
    if current_input_device is None:
        current_input_device = interactive_select(get_input_devices(), "Input Device")

    # 2. Select Output
    current_output_device = args.output_device
    if current_output_device is None:
        current_output_device = interactive_select(get_output_devices(), "Output Device (Speaker)")
    
    print(f"\nStarting ManoMitra")
    print(f"Input:  {current_input_device}")
    print(f"Output: {current_output_device}")
    print(f"Temp Storage: {TEMP_DIR} (RAM Disk: {'Yes' if '/dev/shm' in TEMP_DIR else 'No'})")

    # 3. Calibrate Microphone
    calibrate_microphone(current_input_device)

    # Start Services
    threading.Thread(target=player_worker, args=(current_output_device,), daemon=True).start()
    start_tts_engine()
    start_stt_server() # Try to start persistent server

    client = OpenAI(base_url=args.llm_host, api_key="ollama")

    history = []
    # Strict prompt to prevent emojis and keeping it short
    system_msg = {
        "role": "system", 
        "content": (
            "You are ManoMitra, a friendly, Hinglish-speaking companion. "
            "You run on a Raspberry Pi. Reply in short, concise Hinglish sentences. "
            "Keep answers under 50 words. Do NOT use emojis."
        )
    }

    print("\nManoMitra AI Initialized (Powered by gemma3:1b)")
    print(f"VAD Threshold: {CURRENT_THRESHOLD:.4f}")
    
    if USE_STT_SERVER:
        print("STT: Whisper Server (Fast)")
    else:
        print("STT: whisper.cpp CLI (Slow - run 'make server' to fix)")
    print("TTS: Piper (Persistent)")

    error_count = 0
    while True:
        # Loop for Voice Input
        frames = get_voice_input_loop(current_input_device)
        
        if not frames:
            time.sleep(0.01) 
            continue
        
        # Audio Captured -> Thinking Mode
        set_led_color("processing") # YELLOW
        save_wav(frames, args.recording_file)
        
        # TRANSCRIPTION (Server vs CLI)
        if USE_STT_SERVER:
            user_text = transcribe_audio_server(args.recording_file)
            if user_text is None: # Server failed?
                 user_text = transcribe_audio_whisper_local(args.recording_file)
        else:
            user_text = transcribe_audio_whisper_local(args.recording_file)

        if not user_text: 
            print("Could not understand audio.")
            set_led_color("error") # Red flash
            time.sleep(0.5)
            set_led_color("off")
            continue

        print(f"User: {user_text}")
        log_conversation("User", user_text)

        history.append({"role": "user", "content": user_text})
        if len(history) > 6: history = history[-6:]

        messages = [system_msg] + history
        
        try:
            # LLM Generation
            completion = client.chat.completions.create(
                model=args.llm_model, messages=messages, stream=True
            )

            full_response = ""
            sentence_buffer = ""
            
            print("\nAssistant: ", end="")

            # Set to speaking once generation starts
            set_led_color("speaking") # GREEN

            for chunk in completion:
                token = chunk.choices[0].delta.content
                if token:
                    print(token, end="", flush=True)
                    sentence_buffer += token
                    full_response += token

                    if any(punct in token for punct in [".", "?", "!", "\n"]):
                        clean_sentence = sentence_buffer.strip()
                        if len(clean_sentence) > 1: 
                            generate_audio_stream(clean_sentence)
                        sentence_buffer = "" 
            
            if sentence_buffer.strip():
                 generate_audio_stream(sentence_buffer.strip())

            print("\n") 
            log_conversation("Assistant", full_response)
            history.append({"role": "assistant", "content": full_response})

        except Exception as e:
            print(f"\nLLM Error: {e}")
            set_led_color("error") # RED
            time.sleep(1)
            generate_audio_stream("Sorry, I had trouble thinking.")

        # Finished speaking loop iteration, LED will reset at start of get_voice_input_loop

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Cleanup processes
        if stt_server_process: 
            stt_server_process.kill()
        if tts_process:
            tts_process.kill()
        if status_led:
            status_led.close()
        print("\nExiting...")