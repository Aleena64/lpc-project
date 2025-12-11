import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

# ============= STEP 1: LOAD AUDIO FILE =============
audio_file = 'audio.wav'  # Put your WAV file name here

# Load audio file
sample_rate, audio_data = wavfile.read(audio_file)

# Convert to mono if stereo
if len(audio_data.shape) > 1:
    audio_data = np.mean(audio_data, axis=1)

# Normalize audio to range [-1, 1]
audio_data = audio_data.astype(float)
audio_data = audio_data / np.max(np.abs(audio_data))

print(f"Sample Rate: {sample_rate} Hz")
print(f"Audio Duration: {len(audio_data)/sample_rate:.2f} seconds")

# ============= STEP 2: LPC PARAMETERS =============
frame_length = int(0.025 * sample_rate)  # 25ms frames
frame_shift = int(0.010 * sample_rate)   # 10ms shift
lpc_order = 12  # Number of LPC coefficients (typical for speech)

# ============= STEP 3: LPC ANALYSIS FUNCTION =============
def lpc_analysis(signal_frame, order):
    # Apply Hamming window
    windowed = signal_frame * np.hamming(len(signal_frame))
    
    # Compute autocorrelation
    r = np.correlate(windowed, windowed, mode='full')
    r = r[len(r)//2:]  # Take only positive lags
    
    # Levinson-Durbin algorithm
    # Build autocorrelation matrix
    R = np.zeros((order, order))
    for i in range(order):
        for j in range(order):
            R[i, j] = r[abs(i - j)]
    
    # Solve for LPC coefficients
    r_vec = r[1:order+1]
    try:
        a = np.linalg.solve(R, r_vec)
    except:
        a = np.zeros(order)
    
    # Calculate gain
    gain = np.sqrt(r[0] - np.dot(a, r_vec))
    
    return a, gain

# ============= STEP 4: FRAME-BY-FRAME ANALYSIS =============
num_frames = (len(audio_data) - frame_length) // frame_shift + 1
lpc_coeffs = []
gains = []

print(f"\nAnalyzing {num_frames} frames...")

for i in range(num_frames):
    start = i * frame_shift
    end = start + frame_length
    frame = audio_data[start:end]
    
    # Performing LPC analysis
    a, g = lpc_analysis(frame, lpc_order)
    lpc_coeffs.append(a)
    gains.append(g)

lpc_coeffs = np.array(lpc_coeffs)
gains = np.array(gains)

# ============= STEP 5: LPC SYNTHESIS =============
def lpc_synthesis(lpc_coeffs, gains, frame_length, frame_shift, num_samples):
   
    synthesized = np.zeros(num_samples)
    
    for i, (a, g) in enumerate(zip(lpc_coeffs, gains)):
        start = i * frame_shift
        end = start + frame_length
        
        if end > num_samples:
            break
        
        # Generate excitation signal (impulse train for voiced, noise for unvoiced)
        # Using impulses at pitch period
        excitation = np.zeros(frame_length)
        pitch_period = 80  # Approximate pitch period in samples
        excitation[::pitch_period] = 1.0
        excitation *= g
        
        # Applying LPC filter (all-pole filter)
        # H(z) = G / (1 - sum(a_k * z^-k))
        denominator = np.concatenate(([1], -a))
        frame_synth = signal.lfilter([g], denominator, excitation)
        
        # Overlap-add
        synthesized[start:end] += frame_synth * np.hamming(frame_length)
    
    return synthesized

# Synthesize speech
synthesized_audio = lpc_synthesis(lpc_coeffs, gains, frame_length, frame_shift, len(audio_data))

# Normalize synthesized audio
synthesized_audio = synthesized_audio / np.max(np.abs(synthesized_audio))

# ============= STEP 6: SAVE SYNTHESIZED AUDIO =============
# Convert to 16-bit PCM
synthesized_audio_int = np.int16(synthesized_audio * 32767)
wavfile.write('synthesized_speech.wav', sample_rate, synthesized_audio_int)
print("\nSynthesized audio saved as 'synthesized_speech.wav'")

# ============= STEP 7: VISUALIZATION =============
plt.figure(figsize=(14, 10))

# Plot 1: Original Signal
plt.subplot(4, 1, 1)
time_original = np.arange(len(audio_data)) / sample_rate
plt.plot(time_original, audio_data)
plt.title('Original Speech Signal')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.grid(True)

# Plot 2: LPC Coefficients over time
plt.subplot(4, 1, 2)
plt.imshow(lpc_coeffs.T, aspect='auto', origin='lower', cmap='viridis')
plt.title('LPC Coefficients Over Time')
plt.xlabel('Frame Number')
plt.ylabel('LPC Coefficient Index')
plt.colorbar(label='Coefficient Value')

# Plot 3: Gain over time
plt.subplot(4, 1, 3)
frame_times = np.arange(len(gains)) * frame_shift / sample_rate
plt.plot(frame_times, gains)
plt.title('LPC Gain Over Time')
plt.xlabel('Time (s)')
plt.ylabel('Gain')
plt.grid(True)

# Plot 4: Synthesized Signal
plt.subplot(4, 1, 4)
time_synth = np.arange(len(synthesized_audio)) / sample_rate
plt.plot(time_synth, synthesized_audio)
plt.title('Synthesized Speech Signal')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.grid(True)

plt.tight_layout()
plt.savefig('lpc_analysis_results.png', dpi=150)
plt.show()

print("\nVisualization saved as 'lpc_analysis_results.png'")

# ============= STEP 8: SPECTRAL ANALYSIS =============
# Compare spectra of original and synthesized
plt.figure(figsize=(14, 6))

# Original spectrum
plt.subplot(1, 2, 1)
f_orig, t_orig, Sxx_orig = signal.spectrogram(audio_data, sample_rate, nperseg=256)
plt.pcolormesh(t_orig, f_orig, 10 * np.log10(Sxx_orig + 1e-10), shading='gouraud')
plt.title('Original Speech Spectrogram')
plt.ylabel('Frequency (Hz)')
plt.xlabel('Time (s)')
plt.colorbar(label='Power (dB)')
plt.ylim(0, 4000)

# Synthesized spectrum
plt.subplot(1, 2, 2)
f_synth, t_synth, Sxx_synth = signal.spectrogram(synthesized_audio, sample_rate, nperseg=256)
plt.pcolormesh(t_synth, f_synth, 10 * np.log10(Sxx_synth + 1e-10), shading='gouraud')
plt.title('Synthesized Speech Spectrogram')
plt.ylabel('Frequency (Hz)')
plt.xlabel('Time (s)')
plt.colorbar(label='Power (dB)')
plt.ylim(0, 4000)

plt.tight_layout()
plt.savefig('spectrograms_comparison.png', dpi=150)
plt.show()

print("\nSpectrograms saved as 'spectrograms_comparison.png'")
print("\n=== LPC Analysis and Synthesis Complete ===")