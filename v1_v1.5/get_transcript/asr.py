import os
import json
import argparse
import tempfile
from glob import glob

import soundfile as sf
import nemo.collections.asr as nemo_asr
from tqdm import tqdm

MODEL_NAME = ""


def _transcribe_one(asr_model, audio_path, sr=None, waveform=None, offset=0.0, out_name=None, is_stereo=False):
    """Transcribe one wav and write JSON next to it. Returns path to written JSON."""
    if waveform is None:
        waveform, sr = sf.read(audio_path)

    if waveform.ndim > 1 and is_stereo:
        waveform = waveform[:, 1]
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, waveform, sr)
        asr_outputs = asr_model.transcribe([tmp.name], timestamps=True)
    os.unlink(tmp.name)

    result = asr_outputs[0]
    word_timestamps = result.timestamp["word"]

    chunks = []
    text = ""
    for w in word_timestamps:
        start_time = w["start"] + offset
        end_time = w["end"] + offset
        word = w["word"]
        text += word + " "
        chunks.append({"text": word, "timestamp": [start_time, end_time]})

    output_dict = {"text": text.strip(), "chunks": chunks}

    if out_name:
        result_path = os.path.join(os.path.dirname(audio_path), out_name)
    else:
        result_path = os.path.splitext(audio_path)[0] + ".json"
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(output_dict, f, indent=4)
    print(f"Transcription saved to {result_path}")
    return result_path


def get_time_aligned_transcription(data_path, task, is_stereo=False):
    if task == "inputs_only":
        input_wavs = sorted(glob(f"{data_path}/*/input.wav")) + sorted(glob(f"{data_path}/*/clean_input.wav"))
        if not input_wavs:
            print("No input.wav or clean_input.wav found under root_dir.")
            return
        asr_model = nemo_asr.models.ASRModel.from_pretrained(
            model_name="nvidia/parakeet-tdt-0.6b-v2"
        ).cuda()
        for audio_path in tqdm(input_wavs):
            name = os.path.basename(audio_path)
            out_name = "input.json" if name == "input.wav" else "clean_input.json"
            _transcribe_one(asr_model, audio_path, offset=0.0, out_name=out_name)
        return

    audio_paths = sorted(glob(f"{data_path}/**/output.wav", recursive=True))

    asr_model = nemo_asr.models.ASRModel.from_pretrained(
        model_name="nvidia/parakeet-tdt-0.6b-v2"
    ).cuda()

    for audio_path in tqdm(audio_paths):
        print(audio_path)
        waveform, sr = sf.read(audio_path)

        offset = 0.0

        if task == "user_interruption":
            meta_path = audio_path.replace(f"{MODEL_NAME}output.wav", "interrupt.json")
            with open(meta_path, "r") as f:
                interrupt_meta = json.load(f)
            _, end_interrupt = interrupt_meta[0]["timestamp"]
            offset = end_interrupt
            start_idx = int(end_interrupt * sr)
            waveform = waveform[start_idx:]

        _transcribe_one(asr_model, audio_path, sr=sr, waveform=waveform, offset=offset, is_stereo=is_stereo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transcribe full audio or only after a user interruption"
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root folder containing subfolders with output.wav (and interrupt.json)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="default",
        choices=["default", "user_interruption", "inputs_only"],
        help="'default' = entire transcript; 'user_interruption' = crop before ASR; 'inputs_only' = transcribe input.wav/clean_input.wav for behavior eval",
    )
    parser.add_argument(
        "--stereo",
        action="store_true",
        help="If set, use channel 2 (index 1) for stereo audio files.",
    )
    args = parser.parse_args()

    get_time_aligned_transcription(args.root_dir, args.task, args.stereo)
