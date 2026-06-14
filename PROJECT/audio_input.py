import yt_dlp
from pydub import AudioSegment
import os


def download_audio(url, output_name="input_audio"):
    """
    Download audio from URL (YouTube/news/etc.)
    """
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': f'{output_name}.%(ext)s',
        'quiet': False
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_file = ydl.prepare_filename(info)

    print(f"✅ Downloaded file: {downloaded_file}")
    return downloaded_file

def convert_to_wav(input_file, output_file="audio.wav"):
    """
    Convert audio → WAV using FFmpeg
    """
    audio = AudioSegment.from_file(input_file)
    audio.export(output_file, format="wav")

    print(f"✅ Converted to WAV: {output_file}")
    return output_file

def play_audio(file_path):
    """
    Play audio using system default player (Windows safe)
    """
    print("▶ Playing audio...")

    try:
        os.startfile(file_path)  # Opens default media player
    except Exception as e:
        print("❌ Error playing audio:", e)

    print("✅ Audio opened in default player")

def process_url_to_wav(url):
    """
    FULL PIPELINE:
    URL → Download → Convert → WAV
    """
    downloaded_file = download_audio(url)
    wav_file = convert_to_wav(downloaded_file)
    return wav_file

# 🔥 MAIN EXECUTION
if __name__ == "__main__":
    url = input("🎯 Enter video/audio URL: ").strip()

    final_audio = process_url_to_wav(url)

    print("\n🎧 Final WAV file ready:", final_audio)

    # 🔊 Play audio
    play_audio(final_audio)