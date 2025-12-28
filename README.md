# FunASR Real-time Speech Recognition & Translation

A real-time Chinese speech recognition and translation application using FunASR (Paraformer) and OpenAI Whisper models.

## Features

- **Real-time Chinese Speech Recognition**: Using FunASR Paraformer model for accurate Chinese speech-to-text
- **Real-time Translation**: Chinese to English translation using Helsinki-NLP/opus-mt-zh-en
- **English Speech Recognition**: Using OpenAI Whisper model for English audio transcription
- **LibriSpeech Dataset Demo**: Browse and transcribe samples from LibriSpeech dataset with WER accuracy calculation
- **Non-blocking Processing**: Async audio processing ensures continuous recording without interruption

## Requirements

- Python 3.11+
- macOS / Linux / Windows
- Microphone for real-time recognition

## Installation

1. Create and activate virtual environment:
```bash
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirement.txt
```

## Usage

1. Start the application:
```bash
python funasr_test.py
```

2. Open browser and navigate to: `http://127.0.0.1:7861`

3. Choose a tab:
   - **Dataset Samples**: Browse LibriSpeech dataset and test Whisper transcription accuracy
   - **FunASR Chinese Recognition**: Real-time Chinese speech recognition with English translation

## FunASR Real-time Recognition

### How to Use
1. Click the microphone button to start recording
2. Speak in Chinese
3. Recognition results appear in real-time
4. English translation is displayed below
5. Click "Clear Results" to reset

### Processing Logic
- Audio is continuously collected during recording
- Recognition triggers when:
  - 1.5 seconds of silence detected (speech pause)
  - OR 0.8 seconds since last processing (continuous update)
- Background thread processing ensures no audio loss

## Models Used

| Model | Purpose |
|-------|---------|
| `paraformer-zh` | Chinese speech recognition (FunASR) |
| `fsmn-vad` | Voice Activity Detection |
| `ct-punc` | Punctuation restoration |
| `openai/whisper-small` | English speech recognition |
| `Helsinki-NLP/opus-mt-en-zh` | English to Chinese translation |
| `Helsinki-NLP/opus-mt-zh-en` | Chinese to English translation |

## Project Structure

```
funasr/
├── funasr_test.py      # Main application
├── requirement.txt     # Python dependencies
├── README.md          # This file
└── .venv/             # Virtual environment
```

## Dependencies

- `torch` - PyTorch deep learning framework
- `torchaudio` - Audio processing
- `funasr` - Alibaba FunASR toolkit
- `transformers` - Hugging Face transformers
- `gradio` - Web UI framework
- `datasets` - Hugging Face datasets
- `evaluate` - Model evaluation metrics

## Troubleshooting

### Port already in use
```bash
lsof -ti:7861 | xargs kill -9
```

### Model download issues
Models are automatically downloaded from ModelScope on first run. Ensure stable internet connection.

### Audio not detected
- Check microphone permissions in system settings
- Ensure browser has microphone access

## License

MIT License

