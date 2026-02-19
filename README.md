# image-to-mp3

Bidirectional image/audio converter with lossless roundtrip support. Converts images into audio (using spectral encoding) and audio into spectrogram images. The original data is embedded directly in the output file, so you can always recover the exact original.

## What this does

There are four conversions:

| Command | Description |
|---------|-------------|
| `img2mp3` | Encode an image into an MP3. The image becomes audible as frequencies. Original image is embedded for recovery. |
| `mp32img` | Recover the original image from an MP3, or generate a spectrogram if no embedded data exists. |
| `spec` | Convert any audio file to a spectrogram PNG. Original audio is embedded in the PNG. |
| `spec2mp3` | Recover the original audio from a spectrogram PNG, or use Griffin-Lim reconstruction if no embedded data. |

The key point: converting back and forth doesn't lose data. The original is always stored inside the converted file.

## Installation

Requires Python 3.8 or later and ffmpeg.

```bash
pip install -r requirements.txt
```

ffmpeg installation:
- Windows: `choco install ffmpeg` or download from https://ffmpeg.org/download.html
- macOS: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg` or equivalent

## Usage

### Command line

```bash
# image to mp3
python cli.py img2mp3 photo.jpg output.mp3

# mp3 back to image
python cli.py mp32img output.mp3 recovered.png

# audio to spectrogram
python cli.py spec song.mp3 spectrogram.png

# spectrogram back to audio
python cli.py spec2mp3 spectrogram.png recovered.mp3
```

### Python

```python
from converter import ImageAudioConverter

conv = ImageAudioConverter()

# image -> mp3
conv.image_to_audio('photo.jpg', 'output.mp3')

# mp3 -> image
conv.audio_to_image('output.mp3', 'recovered.png')

# audio -> spectrogram
conv.audio_to_spectrogram('song.mp3', 'spec.png', colormap='plasma')

# spectrogram -> audio
conv.spectrogram_to_audio('spec.png', 'recovered.mp3')
```

## How it works

### Image to audio

The image is converted to grayscale and mapped to audio frequencies:

- Image height determines frequency range (200 Hz to 8000 Hz)
- Each column of pixels becomes a short time slice
- Pixel brightness controls the amplitude of each frequency
- Brighter pixels = louder frequencies at that position

The result sounds like ambient/drone music. Detailed images with lots of contrast produce more complex sounds.

The original RGB image is compressed as PNG and stored in the MP3's ID3 metadata (as album art). This allows exact recovery later.

### Audio to spectrogram

Standard STFT spectrogram computation. The magnitude spectrum is normalized and mapped to a colormap. Available colormaps:

- `magma` (default)
- `viridis`
- `plasma`
- `inferno`
- `jet`
- `hot`
- `cool`

The original audio is compressed (MP3 -> zlib -> base64) and stored in PNG text metadata chunks. When converting back, this embedded audio is extracted and decoded.

### Fallback reconstruction

If you convert a spectrogram image that wasn't created by this tool (no embedded audio), the converter uses Griffin-Lim phase reconstruction. This is an iterative algorithm that estimates phase from magnitude. It produces audio that roughly matches the spectrogram but won't be identical to any original.

## CLI options

```
img2mp3:
  --duration-per-col FLOAT   Seconds per image column (default: 0.02)
                             Higher = longer audio, more detail

mp32img:
  (no extra options)

spec:
  --width INT               Output width in pixels
  --height INT              Output height in pixels (default: 256)
  --colormap NAME           Color scheme (default: magma)

spec2mp3:
  --duration FLOAT          Target duration in seconds (default: 10)
                            Only used for Griffin-Lim fallback
```

Global option:
```
  --sample-rate INT         Audio sample rate (default: 44100)
```

## Embedding details

### MP3 embedding

The image is stored as a PNG in the APIC frame (album artwork) of the ID3v2 tag. Any MP3 player will show it as cover art. The description field is set to `encoded_image` so the converter knows it's recoverable data.

### PNG embedding

Audio is stored in PNG tEXt chunks:
- `embedded_audio_chunks`: number of chunks
- `embedded_audio_0`, `embedded_audio_1`, ...: base64-encoded zlib-compressed MP3 data

PNG metadata is preserved by most image editors, though some may strip it.

## Dependencies

```
numpy>=1.21.0
Pillow>=9.0.0
scipy>=1.7.0
pydub>=0.25.0
mutagen>=1.45.0
matplotlib>=3.5.0
audioop-lts>=0.2.0  # for Python 3.13+
```

Plus ffmpeg as a system dependency.

## Limitations

- Large images produce long audio files (width * duration_per_col seconds)
- Large audio files produce large PNG files (the audio is embedded)
- Griffin-Lim reconstruction is approximate; embedded reconstruction is exact
- Some image editors may strip PNG metadata, breaking audio recovery
- MP3 compression is lossy, but the embedded image uses lossless PNG

## License

MIT
