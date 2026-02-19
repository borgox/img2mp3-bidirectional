"""
Image ↔ MP3 Converter (Encryption Mode)

Converts images to audio using spectrogram encoding, with the original
image data embedded directly into the MP3 file for perfect reconstruction.

Features:
- Image -> MP3: Encode RGB image into audio frequencies (sounds musical)
- MP3 -> Image: Decode audio back to the original color image (embedded in MP3)
- Any MP3 -> Image: Visualize audio as a colorful spectrogram
- Image -> MP3: Convert spectrogram image back to audio
"""

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from scipy.io import wavfile
from scipy import signal
from pydub import AudioSegment
from mutagen.mp3 import MP3
from mutagen.id3 import ID3, APIC, ID3NoHeaderError
import matplotlib.cm as cm
import io
import zlib
import base64


class ImageAudioConverter:
    """Bidirectional converter between images and audio with embedded data."""
    
    def __init__(self, sample_rate=44100, duration_per_column=0.02):
        """
        Initialize the converter.
        
        Args:
            sample_rate: Audio sample rate in Hz
            duration_per_column: Duration in seconds for each image column
        """
        self.sample_rate = sample_rate
        self.duration_per_column = duration_per_column
        self.min_freq = 200  # Minimum frequency Hz
        self.max_freq = 8000  # Maximum frequency Hz
        
    def image_to_audio(self, image_path, output_path):
        """
        Convert an image to an MP3 file by encoding it into audio frequencies.
        
        The original RGB image is compressed and embedded directly into the MP3
        file's metadata for perfect reconstruction. No external files needed.
        
        Args:
            image_path: Path to input image
            output_path: Path for output MP3 file
        """
        # Load image (keep colors)
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img, dtype=np.float32)
        
        # Create grayscale version for audio generation
        gray = np.mean(img_array, axis=2) / 255.0
        
        height, width = gray.shape
        
        # Generate audio from grayscale image
        samples_per_column = int(self.sample_rate * self.duration_per_column)
        total_samples = samples_per_column * width
        audio = np.zeros(total_samples, dtype=np.float32)
        
        # Create frequency bins for each row of the image
        frequencies = np.linspace(self.min_freq, self.max_freq, height)
        
        # Time array for one column
        t = np.linspace(0, self.duration_per_column, samples_per_column, endpoint=False)
        
        # Pre-compute sine waves for all frequencies (much faster)
        sine_waves = np.array([np.sin(2 * np.pi * freq * t) for freq in frequencies])
        
        # Generate audio by summing sine waves weighted by pixel intensity
        for col_idx in range(width):
            column = gray[:, col_idx]
            start_sample = col_idx * samples_per_column
            
            # Threshold and weight
            mask = column > 0.05
            if np.any(mask):
                weighted_sines = sine_waves[mask] * column[mask, np.newaxis]
                column_audio = np.sum(weighted_sines, axis=0)
            else:
                column_audio = np.zeros(samples_per_column)
            
            # Apply envelope to reduce clicks
            envelope = np.ones(samples_per_column)
            fade_samples = min(100, samples_per_column // 10)
            envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
            envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
            
            audio[start_sample:start_sample + samples_per_column] = column_audio * envelope
        
        # Normalize
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.9
        
        # Convert to 16-bit PCM
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # Save as WAV first
        wav_buffer = io.BytesIO()
        wavfile.write(wav_buffer, self.sample_rate, audio_int16)
        wav_buffer.seek(0)
        
        # Convert to MP3
        audio_segment = AudioSegment.from_wav(wav_buffer)
        audio_segment.export(output_path, format='mp3', bitrate='192k')
        
        # Embed the original RGB image directly into the MP3 file
        self._embed_image_in_mp3(output_path, img)
        
        return {
            'duration': len(audio) / self.sample_rate,
            'image_size': (width, height),
            'embedded': True
        }
    
    def audio_to_image(self, audio_path, output_path):
        """
        Convert an MP3 file back to an image.
        
        Extracts the embedded RGB image data from the MP3 for perfect reconstruction.
        If no embedded data exists, falls back to colorful spectrogram visualization.
        
        Args:
            audio_path: Path to input MP3 file
            output_path: Path for output image
        """
        # Try to extract embedded image
        extracted = self._extract_image_from_mp3(audio_path)
        
        if extracted is not None:
            extracted.save(output_path)
            return {
                'size': extracted.size,
                'reconstructed_from': 'embedded_data',
                'mode': extracted.mode
            }
        
        # Otherwise, create colorful spectrogram visualization
        return self.audio_to_spectrogram(audio_path, output_path)
    
    def audio_to_spectrogram(self, audio_path, output_path, width=None, height=256, colormap='magma'):
        """
        Convert any audio file to a colorful spectrogram image.
        
        The original audio is embedded in the PNG for perfect reconstruction.
        
        Args:
            audio_path: Path to input audio file
            output_path: Path for output image
            width: Output width (None = auto-calculate)
            height: Output height (frequency bins)
            colormap: Matplotlib colormap ('magma', 'viridis', 'plasma', 'inferno', 'jet')
        """
        # Load audio
        audio_segment = AudioSegment.from_file(audio_path)
        
        # Keep original for embedding
        original_audio = audio_segment
        
        # Convert to mono for spectrogram visualization
        audio_mono = audio_segment.set_channels(1)
        
        samples = np.array(audio_mono.get_array_of_samples(), dtype=np.float32)
        sample_rate = audio_mono.frame_rate
        
        # Normalize
        samples = samples / (np.max(np.abs(samples)) + 1e-10)
        
        # Compute spectrogram
        nperseg = 2048
        noverlap = nperseg - 256
        
        f, t, Sxx = signal.spectrogram(
            samples, 
            fs=sample_rate, 
            nperseg=nperseg, 
            noverlap=noverlap,
            scaling='spectrum'
        )
        
        # Convert to dB and normalize
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        Sxx_normalized = (Sxx_db - Sxx_db.min()) / (Sxx_db.max() - Sxx_db.min() + 1e-10)
        
        # Apply colormap for nice colors
        cmap = cm.get_cmap(colormap)
        colored = cmap(Sxx_normalized)
        
        # Convert to RGB (drop alpha channel)
        rgb_array = (colored[:, :, :3] * 255).astype(np.uint8)
        
        # Flip so low frequencies at bottom
        rgb_array = np.flipud(rgb_array)
        
        # Create image
        img = Image.fromarray(rgb_array, mode='RGB')
        
        # Resize to target dimensions
        if width:
            img = img.resize((width, height), Image.Resampling.LANCZOS)
        else:
            img = img.resize((img.width, height), Image.Resampling.LANCZOS)
        
        # Embed original audio in PNG metadata
        pnginfo = self._embed_audio_in_png(original_audio)
        img.save(output_path, pnginfo=pnginfo)
        
        return {
            'size': img.size,
            'duration': len(samples) / sample_rate,
            'colormap': colormap,
            'embedded': True
        }
    
    def spectrogram_to_audio(self, image_path, output_path, duration=10.0):
        """
        Convert a spectrogram image to audio.
        
        If the image has embedded audio (from our conversion), extracts it
        for perfect reconstruction. Otherwise uses Griffin-Lim algorithm.
        
        Args:
            image_path: Path to spectrogram image
            output_path: Path for output MP3
            duration: Target audio duration in seconds
        """
        # Try to extract embedded audio first
        img = Image.open(image_path)
        extracted_audio = self._extract_audio_from_png(img)
        
        if extracted_audio is not None:
            # Perfect reconstruction from embedded audio
            extracted_audio.export(output_path, format='mp3', bitrate='192k')
            return {
                'duration': len(extracted_audio) / 1000.0,
                'reconstructed_from': 'embedded_data'
            }
        
        # Fallback: Griffin-Lim reconstruction
        img = img.convert('L')
        img = img.transpose(Image.FLIP_TOP_BOTTOM)  # Flip back
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        height, width = img_array.shape
        
        # Parameters for STFT
        n_fft = (height - 1) * 2
        hop_length = max(1, int(duration * self.sample_rate / width))
        
        # Create magnitude spectrogram
        magnitude = img_array ** 2
        
        # Griffin-Lim algorithm for phase reconstruction
        n_iter = 32
        
        # Initialize with random phase
        angles = np.exp(2j * np.pi * np.random.rand(*magnitude.shape))
        
        for _ in range(n_iter):
            # Inverse STFT
            full_spec = magnitude * angles
            
            # Reconstruct signal
            audio = self._istft(full_spec, hop_length)
            
            # Forward STFT
            _, _, stft_result = signal.stft(
                audio, 
                fs=self.sample_rate, 
                nperseg=n_fft, 
                noverlap=n_fft - hop_length
            )
            
            # Update angles
            angles = np.exp(1j * np.angle(stft_result[:height, :width]))
        
        # Final reconstruction
        full_spec = magnitude * angles
        audio = self._istft(full_spec, hop_length)
        
        # Normalize
        audio = audio / (np.max(np.abs(audio)) + 1e-10) * 0.9
        
        # Convert to 16-bit PCM
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # Save as WAV then convert to MP3
        wav_buffer = io.BytesIO()
        wavfile.write(wav_buffer, self.sample_rate, audio_int16)
        wav_buffer.seek(0)
        
        audio_segment = AudioSegment.from_wav(wav_buffer)
        audio_segment.export(output_path, format='mp3', bitrate='192k')
        
        return {
            'duration': len(audio) / self.sample_rate,
            'reconstructed_from': 'griffin_lim'
        }
    
    def _istft(self, stft_matrix, hop_length):
        """Inverse Short-Time Fourier Transform."""
        n_fft = (stft_matrix.shape[0] - 1) * 2
        expected_length = hop_length * (stft_matrix.shape[1] - 1) + n_fft
        
        # Create full spectrum (conjugate symmetric)
        full_stft = np.vstack([stft_matrix, np.conj(stft_matrix[-2:0:-1, :])])
        
        # Inverse FFT for each frame
        frames = np.fft.ifft(full_stft, axis=0).real
        
        # Overlap-add
        audio = np.zeros(expected_length)
        window = signal.windows.hann(n_fft)
        
        for i in range(stft_matrix.shape[1]):
            start = i * hop_length
            audio[start:start + n_fft] += frames[:, i] * window
        
        return audio
    
    def _embed_image_in_mp3(self, mp3_path, img):
        """
        Embed image data directly into MP3 file using ID3 tags.
        
        Stores the full RGB image as a PNG in the APIC (album art) tag.
        The image is embedded IN the MP3 file itself - no external files.
        """
        # Save image to bytes (PNG for lossless compression)
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='PNG', optimize=True)
        img_data = img_buffer.getvalue()
        
        # Open or create ID3 tags
        try:
            audio = MP3(mp3_path, ID3=ID3)
        except ID3NoHeaderError:
            audio = MP3(mp3_path)
            audio.add_tags()
        
        # Remove existing APIC tags
        audio.tags.delall('APIC')
        
        # Add the image as album art (embedded in the file)
        audio.tags.add(
            APIC(
                encoding=3,  # UTF-8
                mime='image/png',
                type=3,  # Cover (front)
                desc='encoded_image',
                data=img_data
            )
        )
        
        audio.save()
    
    def _extract_image_from_mp3(self, mp3_path):
        """
        Extract embedded image data from MP3 file.
        
        Returns:
            PIL Image if found, None otherwise
        """
        try:
            audio = MP3(mp3_path, ID3=ID3)
            
            # Look for APIC tags with our description
            for tag in audio.tags.values():
                if isinstance(tag, APIC):
                    if tag.desc == 'encoded_image':
                        img_data = io.BytesIO(tag.data)
                        return Image.open(img_data)
            
            return None
        except Exception:
            return None
    
    def _embed_audio_in_png(self, audio_segment):
        """
        Create PNG metadata with embedded audio data.
        
        Compresses the audio and stores it in PNG tEXt chunks.
        
        Args:
            audio_segment: pydub AudioSegment
            
        Returns:
            PngInfo object with embedded audio
        """
        # Export audio to MP3 bytes (good compression)
        audio_buffer = io.BytesIO()
        audio_segment.export(audio_buffer, format='mp3', bitrate='128k')
        audio_bytes = audio_buffer.getvalue()
        
        # Compress further with zlib
        compressed = zlib.compress(audio_bytes, level=9)
        
        # Encode as base64 for safe storage in text metadata
        encoded = base64.b64encode(compressed).decode('ascii')
        
        # Split into chunks (PNG tEXt has size limits)
        chunk_size = 50000  # ~50KB per chunk
        chunks = [encoded[i:i+chunk_size] for i in range(0, len(encoded), chunk_size)]
        
        # Create PNG metadata
        pnginfo = PngInfo()
        pnginfo.add_text('embedded_audio_chunks', str(len(chunks)))
        for i, chunk in enumerate(chunks):
            pnginfo.add_text(f'embedded_audio_{i}', chunk)
        
        return pnginfo
    
    def _extract_audio_from_png(self, img):
        """
        Extract embedded audio data from PNG image.
        
        Args:
            img: PIL Image object
            
        Returns:
            pydub AudioSegment if found, None otherwise
        """
        try:
            # Check for embedded audio metadata
            if 'embedded_audio_chunks' not in img.info:
                return None
            
            num_chunks = int(img.info['embedded_audio_chunks'])
            
            # Reconstruct the encoded data
            encoded = ''
            for i in range(num_chunks):
                encoded += img.info[f'embedded_audio_{i}']
            
            # Decode and decompress
            compressed = base64.b64decode(encoded)
            audio_bytes = zlib.decompress(compressed)
            
            # Load as AudioSegment
            audio_buffer = io.BytesIO(audio_bytes)
            return AudioSegment.from_mp3(audio_buffer)
            
        except Exception:
            return None


def demo():
    """Run a demonstration of the converter."""
    converter = ImageAudioConverter()
    
    print("Image ↔ MP3 Converter (Encryption Mode)")
    print("=" * 45)
    print("\nRGB image data is embedded directly in the MP3!")
    print("No external files needed for perfect color reconstruction.")
    print("\nUsage examples:")
    print("  # Convert image to MP3 (RGB colors embedded)")
    print("  converter.image_to_audio('photo.jpg', 'output.mp3')")
    print("\n  # Convert MP3 back to original color image")  
    print("  converter.audio_to_image('output.mp3', 'recovered.png')")
    print("\n  # Visualize any MP3 as colorful spectrogram")
    print("  converter.audio_to_spectrogram('song.mp3', 'spectrogram.png')")
    print("\n  # Convert spectrogram to audio")
    print("  converter.spectrogram_to_audio('spectrogram.png', 'from_spec.mp3')")


if __name__ == '__main__':
    demo()
