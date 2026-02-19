#!/usr/bin/env python3
"""
Command-line interface for Image ↔ MP3 Converter.

Usage:
    python cli.py img2mp3 input.jpg output.mp3    # Image to MP3
    python cli.py mp32img input.mp3 output.png    # MP3 to Image  
    python cli.py spec input.mp3 output.png       # MP3 to Spectrogram
    python cli.py spec2mp3 input.png output.mp3   # Spectrogram to MP3
"""

import argparse
import sys
import os
from converter import ImageAudioConverter


def img2mp3(args):
    """Convert image to MP3."""
    converter = ImageAudioConverter(
        sample_rate=args.sample_rate,
        duration_per_column=args.duration_per_col
    )
    
    print(f"Converting image to MP3...")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")
    
    result = converter.image_to_audio(
        args.input, 
        args.output
    )
    
    print(f"\nDone!")
    print(f"  Duration: {result['duration']:.2f}s")
    print(f"  Image size: {result['image_size'][0]}x{result['image_size'][1]}")
    print(f"  Color image embedded in MP3 for perfect reconstruction")


def mp32img(args):
    """Convert MP3 to image."""
    converter = ImageAudioConverter(sample_rate=args.sample_rate)
    
    print(f"Converting MP3 to image...")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")
    
    result = converter.audio_to_image(
        args.input,
        args.output
    )
    
    print(f"\nDone!")
    if 'reconstructed_from' in result:
        print(f"  Reconstructed from: {result['reconstructed_from']}")
    if 'mode' in result:
        print(f"  Mode: {result['mode']} (color)")
    print(f"  Size: {result['size'][0]}x{result['size'][1]}")


def spectrogram(args):
    """Convert MP3 to spectrogram image."""
    converter = ImageAudioConverter(sample_rate=args.sample_rate)
    
    print(f"Converting MP3 to colorful spectrogram...")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")
    print(f"  Colormap: {args.colormap}")
    
    result = converter.audio_to_spectrogram(
        args.input,
        args.output,
        width=args.width,
        height=args.height,
        colormap=args.colormap
    )
    
    print(f"\nDone!")
    print(f"  Size: {result['size'][0]}x{result['size'][1]}")
    print(f"  Audio duration: {result['duration']:.2f}s")
    print(f"  Original audio embedded in image for perfect reconstruction")


def spec2mp3(args):
    """Convert spectrogram image to MP3."""
    converter = ImageAudioConverter(sample_rate=args.sample_rate)
    
    print(f"Converting spectrogram to MP3...")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")
    
    result = converter.spectrogram_to_audio(
        args.input,
        args.output,
        duration=args.duration
    )
    
    print(f"\nDone!")
    print(f"  Duration: {result['duration']:.2f}s")
    if 'reconstructed_from' in result:
        if result['reconstructed_from'] == 'embedded_data':
            print(f"  Reconstructed from: embedded audio (perfect quality)")
        else:
            print(f"  Reconstructed from: Griffin-Lim (approximation)")


def main():
    parser = argparse.ArgumentParser(
        description='Image ↔ MP3 Converter - Bidirectional conversion between images and audio',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python cli.py img2mp3 photo.jpg output.mp3
  python cli.py mp32img output.mp3 recovered.png
  python cli.py spec song.mp3 spectrogram.png
  python cli.py spec2mp3 spectrogram.png from_image.mp3
        '''
    )
    
    parser.add_argument('--sample-rate', type=int, default=44100,
                       help='Audio sample rate (default: 44100)')
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # img2mp3 command
    p_img2mp3 = subparsers.add_parser('img2mp3', help='Convert image to MP3 (color embedded)')
    p_img2mp3.add_argument('input', help='Input image file')
    p_img2mp3.add_argument('output', help='Output MP3 file')
    p_img2mp3.add_argument('--duration-per-col', type=float, default=0.02,
                          help='Duration per image column in seconds (default: 0.02)')
    p_img2mp3.set_defaults(func=img2mp3)
    
    # mp32img command
    p_mp32img = subparsers.add_parser('mp32img', help='Convert MP3 to image (extracts embedded)')
    p_mp32img.add_argument('input', help='Input MP3 file')
    p_mp32img.add_argument('output', help='Output image file')
    p_mp32img.set_defaults(func=mp32img)
    
    # spec command
    p_spec = subparsers.add_parser('spec', help='Convert MP3 to colorful spectrogram')
    p_spec.add_argument('input', help='Input audio file')
    p_spec.add_argument('output', help='Output image file')
    p_spec.add_argument('--width', type=int, default=None,
                       help='Output width (default: auto)')
    p_spec.add_argument('--height', type=int, default=256,
                       help='Output height (default: 256)')
    p_spec.add_argument('--colormap', type=str, default='magma',
                       choices=['magma', 'viridis', 'plasma', 'inferno', 'jet', 'hot', 'cool'],
                       help='Color scheme (default: magma)')
    p_spec.set_defaults(func=spectrogram)
    
    # spec2mp3 command
    p_spec2mp3 = subparsers.add_parser('spec2mp3', help='Convert spectrogram to MP3')
    p_spec2mp3.add_argument('input', help='Input spectrogram image')
    p_spec2mp3.add_argument('output', help='Output MP3 file')
    p_spec2mp3.add_argument('--duration', type=float, default=10.0,
                           help='Target audio duration in seconds (default: 10)')
    p_spec2mp3.set_defaults(func=spec2mp3)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Validate input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Run the command
    try:
        args.func(args)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
