# --- Install required libraries ---
!pip install pillow opencv-python scikit-image librosa pydub soundfile moviepy imageio

# --- File handling (for Google Colab) ---
from google.colab import files
uploaded = files.upload()

# --- Imports ---
from PIL import Image, ImageFilter, ImageEnhance
import cv2
from matplotlib import pyplot as plt
import numpy as np
import librosa
import librosa.display
from pydub import AudioSegment
import IPython.display as ipd

# -------------------- IMAGE PROCESSING --------------------
# Using PIL
img = Image.open("sample.jpg.png")

# 1. Apply contour filter
img_contour = img.filter(ImageFilter.CONTOUR)

# 2. Rotate the image
img_rotated = img.rotate(45)

# 3. Enhance brightness
enhancer = ImageEnhance.Brightness(img)
img_bright = enhancer.enhance(1.8)  # Increase brightness

# 4. Convert to grayscale
img_gray = img.convert("L")

# Display all PIL operations
img_contour.show(title="Contour Filter")
img_rotated.show(title="Rotated")
img_bright.show(title="Brightened")
img_gray.show(title="Grayscale")

# --- Using OpenCV ---
img_cv = cv2.imread("sample.jpg.png")

# 1. Resize image
img_resized = cv2.resize(img_cv, (300, 300))

# 2. Convert to grayscale
gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

# 3. Apply Gaussian Blur
blurred = cv2.GaussianBlur(img_cv, (15, 15), 0)

# 4. Edge Detection using Canny
edges = cv2.Canny(img_cv, 100, 200)

# Plot OpenCV operations using matplotlib
titles = ['Original (Resized)', 'Grayscale', 'Blurred', 'Edges']
images = [img_resized, gray, blurred, edges]

plt.figure(figsize=(12, 6))
for i in range(4):
    plt.subplot(1, 4, i + 1)
    if len(images[i].shape) == 2:
        plt.imshow(images[i], cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()

# -------------------- AUDIO PROCESSING --------------------
# Load audio with librosa
y, sr = librosa.load('sample.mp3.wav')

# 1. Plot waveform
plt.figure(figsize=(10, 3))
librosa.display.waveshow(y, sr=sr)
plt.title('Waveform')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.show()

# 2. Display spectrogram
D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
plt.figure(figsize=(10, 4))
librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrogram')
plt.show()

# 3. Plot pitch (fundamental frequency estimate)
f0, voiced_flag, voiced_probs = librosa.pyin(
    y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
plt.figure(figsize=(10, 3))
plt.plot(f0, label='F0 Estimate')
plt.title("Estimated Pitch (F0)")
plt.xlabel('Frame')
plt.ylabel('Hz')
plt.legend()
plt.show()

# 4. Audio playback in Colab
print("Playing Audio:")
ipd.Audio(y, rate=sr)

# --- Using Pydub ---
audio = AudioSegment.from_file("sample.mp3.wav")

# 1. Get duration
print(f"Duration (seconds): {len(audio) / 1000}")

# 2. Increase volume by 6dB
louder = audio + 6
louder.export("louder.wav", format="wav")

# 3. Fade in and out
faded = audio.fade_in(2000).fade_out(2000)
faded.export("faded.wav", format="wav")

# Playback louder audio
print("Playing Louder Version:")
ipd.Audio("louder.wav")

# -------------------- VIDEO PROCESSING --------------------
cap = cv2.VideoCapture('sample.mp4.mp4')
frame_num = 0

while frame_num < 3:  # Show first 3 processed frames
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Apply edge detection
    edges = cv2.Canny(gray, 100, 200)

    # Stack original and edges side by side
    combined = np.hstack((gray, edges))

    # Display
    plt.figure(figsize=(10, 4))
    plt.imshow(combined, cmap='gray')
    plt.title(f"Frame {frame_num + 1} Grayscale + Canny Edges")
    plt.axis('off')
    plt.show()

    frame_num += 1

cap.release()
