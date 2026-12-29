"""Generate high-quality zero-shot English dry vocals using the base GPT-SoVITS v2 model.

Usage:
    python generate_en_dataset.py --out-dir dataset_en_raw --speaker my_voice

Requires the local GPT-SoVITS API server running at http://127.0.0.1:9880.
Automatically switches to the v2 base weights for synthesis and restores the
fine-tuned weights when finished.
"""

import argparse
import os
import time
import httpx

API_URL = os.environ.get("TTS_API_URL", "http://127.0.0.1:9880")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_GPT = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
BASE_SOVITS = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
FT_GPT = "GPT_weights_v2/my_voice-e5.ckpt"
FT_SOVITS = "SoVITS_weights_v2/my_voice_e4_s92.pth"

DEFAULT_REF_AUDIO = os.path.join(BASE_DIR, "ref_audio", "ref_sample.wav")
DEFAULT_REF_TEXT_FILE = os.path.join(BASE_DIR, "ref_audio", "ref_text.txt")

DEFAULT_SENTENCES = [
    "Hello master! Welcome back. Today the weather is really nice, and our local streaming voice system is running smoothly.",
    "Good morning! I have already prepared your coffee and organized today's schedule.",
    "Please wait a moment, I am checking the server logs and GPU memory usage for you.",
    "The API endpoint is responding normally, and the JSON payload has been validated.",
    "Let's test a longer sentence with natural pauses, clear articulation, and steady rhythm.",
    "Do you want me to switch to the base model or keep using the fine-tuned voice?",
    "Everything is ready! Just click the button in the WebUI to start streaming playback.",
    "Sometimes we need to spell out acronyms like A P I, H T T P, and G P T very clearly.",
    "Other times we pronounce words like jayson and kuda naturally as whole words.",
    "Thank you for taking such good care of me, master! I will always do my best to help you.",
    "Audio synthesis quality depends heavily on clean reference audio and balanced training data.",
    "I can read numbers like one, two, three, and dates like December twenty-first cleanly.",
    "If you notice any background noise or clipping, we can adjust the temperature and top k parameters.",
    "Have a wonderful evening, and don't forget to take a short break after working so hard!",
    "Our local voice cloning pipeline works completely offline with zero cloud latency.",
]


def set_weights(client: httpx.Client, gpt_path: str, sovits_path: str) -> None:
    r1 = client.get(f"{API_URL}/set_gpt_weights", params={"weights_path": gpt_path})
    r1.raise_for_status()
    r2 = client.get(f"{API_URL}/set_sovits_weights", params={"weights_path": sovits_path})
    r2.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate English dry vocals via base GPT-SoVITS model.")
    parser.add_argument("--out-dir", default=os.path.join(BASE_DIR, "dataset_en_raw"), help="Output directory")
    parser.add_argument("--speaker", default="my_voice", help="Speaker name in .list file")
    parser.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO, help="Reference wav path")
    parser.add_argument("--ref-text", default="", help="Reference text (reads ref_text.txt if empty)")
    parser.add_argument("--sentences-file", default="", help="Optional txt file with one English sentence per line")
    args = parser.parse_args()

    ref_text = args.ref_text.strip()
    if not ref_text and os.path.exists(DEFAULT_REF_TEXT_FILE):
        with open(DEFAULT_REF_TEXT_FILE, "r", encoding="utf-8") as f:
            ref_text = f.read().strip()

    sentences = list(DEFAULT_SENTENCES)
    if args.sentences_file and os.path.exists(args.sentences_file):
        with open(args.sentences_file, "r", encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]

    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    list_path = os.path.join(args.out_dir, "en_train.list")

    records = []
    with httpx.Client(timeout=180.0) as client:
        print(f"Switching to base weights: {BASE_GPT} + {BASE_SOVITS}")
        set_weights(client, BASE_GPT, BASE_SOVITS)
        try:
            for idx, text in enumerate(sentences, start=1):
                payload = {
                    "text": text,
                    "text_lang": "en",
                    "ref_audio_path": args.ref_audio,
                    "prompt_text": ref_text,
                    "prompt_lang": "zh",
                    "top_k": 15,
                    "top_p": 1.0,
                    "temperature": 0.8,
                    "text_split_method": "cut5",
                    "batch_size": 1,
                    "speed_factor": 1.0,
                    "media_type": "wav",
                    "streaming_mode": 0,
                }
                t0 = time.perf_counter()
                resp = client.post(f"{API_URL}/tts", json=payload)
                resp.raise_for_status()
                wav_name = f"en_{idx:04d}.wav"
                wav_path = os.path.join(wav_dir, wav_name)
                with open(wav_path, "wb") as f:
                    f.write(resp.content)
                elapsed = time.perf_counter() - t0
                print(f"[{idx}/{len(sentences)}] {elapsed:.2f}s -> {wav_name} ({len(resp.content)} bytes)")
                records.append(f"{wav_path}|{args.speaker}|EN|{text}")
        finally:
            print(f"Restoring fine-tuned weights: {FT_GPT} + {FT_SOVITS}")
            set_weights(client, FT_GPT, FT_SOVITS)

    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(records) + "\n")
    print(f"Done! Generated {len(records)} wav files and list: {list_path}")


if __name__ == "__main__":
    main()
