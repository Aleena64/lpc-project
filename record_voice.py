import sounddevice as sd
import numpy as np
from scipy.io import wavfile
import time

print("=" * 50)
print("   VOICE RECORDER FOR LPC ANALYSIS")
print("=" * 50)

# Recording parameters
duration = 3  # Duration in seconds (you can change this)
sample_rate = 16000  # Sample rate in Hz (good for speech)

print(f"\nRecording Settings:")
print(f"  - Duration: {duration} seconds")
print(f"  - Sample Rate: {sample_rate} Hz")
print(f"  - Channels: Mono (1 channel)")

# List available audio devices (optional - helps troubleshoot)
print("\n" + "=" * 50)
print("Available Audio Devices:")
print(sd.query_devices())
print("=" * 50)

# Countdown before recording
print("\n Get ready to speak!")
print(" Tip: Speak clearly - say a sentence like 'Hello, this is a test recording'")
print("\nRecording will start in:")
for i in range(3, 0, -1):
    print(f"   {i}...")
    time.sleep(1)

# Start recording
print("\n RECORDING NOW! Speak into your microphone...")
audio_data = sd.rec(int(duration * sample_rate), 
                    samplerate=sample_rate, 
                    channels=1,  # Mono recording
                    dtype='float32')

# Wait for recording to complete
sd.wait()
print(" Recording complete!")

# Convert to the right format
audio_data = np.squeeze(audio_data)  # Remove extra dimension

# Normalize the audio to prevent clipping
max_val = np.max(np.abs(audio_data))
if max_val > 0:
    audio_data = audio_data / max_val

# Convert to 16-bit integer format for WAV file
audio_data_int = np.int16(audio_data * 32767)

# Save as WAV file
output_filename = 'audio.wav'
wavfile.write(output_filename, sample_rate, audio_data_int)

print(f"\n Audio saved as '{output_filename}'")
print(f" File location: Same folder as this script")
print(f" File size: {len(audio_data_int)} samples")

# Play back the recording (optional)
print("\n" + "=" * 50)
play_choice = input("Would you like to hear the recording? (y/n): ").lower()

if play_choice == 'y':
    print(" Playing back your recording...")
    sd.play(audio_data, sample_rate)
    sd.wait()
    print(" Playback complete!")

print("\n" + "=" * 50)
print(" SUCCESS! Your audio file is ready!")
print(f" Next step: Run the LPC analysis script")
print(f"    It will automatically use '{output_filename}'")
print("=" * 50)