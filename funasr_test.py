import numpy as np
from datasets import load_dataset
from transformers import pipeline, MarianMTModel, MarianTokenizer
import torch
import gradio as gr
import evaluate
import warnings
from funasr import AutoModel
import threading
import time

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*return_token_timestamps.*")
warnings.filterwarnings("ignore", message=".*Trying to convert audio.*")

# Load LibriSpeech dataset - streaming mode (no full download, loads on-demand)
print("Loading LibriSpeech dataset in streaming mode...")
ds_stream = load_dataset("librispeech_asr", "clean", split="validation", streaming=True)
# Convert first 100 samples to a list for the demo
ds = [sample for i, sample in enumerate(ds_stream) if i < 100]
print(f"Dataset loaded: {len(ds)} samples (streaming mode)")

# Setup Whisper pipeline
if torch.cuda.is_available():
    device = "cuda:0"
    torch_dtype = torch.float16
else:
    device = "cpu"
    torch_dtype = torch.float32

pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    torch_dtype=torch_dtype,
    device=device,
)

# Load translation model for English to Chinese
print("Loading English to Chinese translation model...")
translation_model_name = "Helsinki-NLP/opus-mt-en-zh"
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
translation_model = MarianMTModel.from_pretrained(translation_model_name).to(device)
print("Translation model loaded!")

# Load FunASR model for Chinese speech recognition
print("Loading FunASR Paraformer model for Chinese speech recognition...")
funasr_model = AutoModel(
    model="paraformer-zh",
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 60000},  # Allow up to 60 seconds per segment
    punc_model="ct-punc",
    device="cuda" if torch.cuda.is_available() else "cpu",
    disable_update=True,
)
print("FunASR model loaded!")

# Load Chinese to English translation model
print("Loading Chinese to English translation model...")
zh_en_model_name = "Helsinki-NLP/opus-mt-zh-en"
zh_en_tokenizer = MarianTokenizer.from_pretrained(zh_en_model_name)
zh_en_model = MarianMTModel.from_pretrained(zh_en_model_name).to(device)
print("Chinese to English translation model loaded!")

# Load WER metric for accuracy calculation
wer_metric = evaluate.load("wer")

def transcribe_english(audio_input):
    """Transcribe English audio to English text"""
    if audio_input is None:
        return "Please provide audio input."
    
    try:
        # Handle tuple format (sampling_rate, audio_array) from dataset
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            audio_input = {"array": audio_array, "sampling_rate": sampling_rate}
        
        output = pipe(
            audio_input,
            max_new_tokens=256,
            generate_kwargs={
                "task": "transcribe",
                "language": "english",
            },
        )
        return output["text"]
    except Exception as e:
        return f"Error during transcription: {str(e)}"

def translate_english_to_chinese(audio_input):
    """Translate English audio to Chinese text"""
    if audio_input is None:
        return "Please provide audio input."
    
    try:
        # Handle tuple format (sampling_rate, audio_array) from dataset
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            audio_input = {"array": audio_array, "sampling_rate": sampling_rate}
        
        # First transcribe to English
        english_output = pipe(
            audio_input,
            max_new_tokens=256,
            generate_kwargs={
                "task": "transcribe",
                "language": "english",
            },
        )
        
        english_text = english_output["text"].strip()
        
        # Translate English to Chinese
        inputs = translation_tokenizer(english_text, return_tensors="pt", padding=True).to(device)
        translated = translation_model.generate(**inputs)
        chinese_text = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
        
        return f"English: {english_text}\n\nChinese (中文): {chinese_text}"
    except Exception as e:
        return f"Error during translation: {str(e)}"

def get_dataset_sample(sample_index):
    """Get a sample from the LibriSpeech dataset"""
    try:
        sample_index = int(sample_index)
        if sample_index < 0 or sample_index >= len(ds):
            return None, f"Invalid index. Please choose between 0 and {len(ds)-1}"
        
        sample = ds[sample_index]
        audio_array = sample["audio"]["array"]
        sampling_rate = sample["audio"]["sampling_rate"]
        text = sample["text"]
        
        # Validate audio
        audio_duration = len(audio_array) / sampling_rate
        
        info = f"Original text: {text}\n\n"
        info += f"Audio info: {audio_duration:.2f}s, {sampling_rate}Hz, {len(audio_array)} samples"
        
        return (sampling_rate, audio_array), info
    except Exception as e:
        return None, f"Error loading sample: {str(e)}"

def transcribe_and_calculate_accuracy(audio_input, original_text):
    """Transcribe audio and calculate WER accuracy"""
    if audio_input is None:
        return "Please load a sample first.", ""
    
    try:
        
        # Handle tuple format from Gradio
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            # Ensure audio is numpy array and properly formatted
            if not isinstance(audio_array, np.ndarray):
                audio_array = np.array(audio_array)
            
            # Normalize audio to float32 if needed
            if audio_array.dtype == np.int16:
                audio_array = audio_array.astype(np.float32) / 32768.0
            elif audio_array.dtype == np.int32:
                audio_array = audio_array.astype(np.float32) / 2147483648.0
            
            audio_duration = len(audio_array) / sampling_rate
            
            # Check if audio is actually silent or too quiet
            audio_rms = np.sqrt(np.mean(audio_array**2))
            
            if audio_rms < 0.001:
                return "⚠️ Error: Audio appears to be silent or too quiet. Try another sample.", ""
            
            audio_input = {"array": audio_array, "sampling_rate": sampling_rate}
        else:
            audio_duration = "unknown"
        
        # Transcribe with return_timestamps to avoid hallucination
        output = pipe(
            audio_input,
            max_new_tokens=256,
            generate_kwargs={
                "task": "transcribe",
                "language": "english",
            },
            return_timestamps=False,
        )
        predicted_text = output["text"].strip()
        
        # Extract original text from the display format
        if "Original text: " in original_text:
            lines = original_text.split("\n")
            reference_text = lines[0].replace("Original text: ", "").strip()
        else:
            reference_text = original_text.strip()
        
        # Calculate WER (Word Error Rate)
        wer_score = wer_metric.compute(predictions=[predicted_text], references=[reference_text])
        accuracy = (1 - wer_score) * 100  # Convert to accuracy percentage
        
        result = f"🎤 Audio Duration: {audio_duration:.2f} seconds\n\n" if isinstance(audio_duration, float) else ""
        result += f"Whisper Transcription:\n{predicted_text}\n\n"
        result += f"Original Text:\n{reference_text}\n\n"
        result += f"📊 Accuracy: {accuracy:.2f}%\n"
        result += f"📉 WER (Word Error Rate): {wer_score:.4f}\n\n"
        
        # Add warning if accuracy is very low
        if accuracy < 50:
            result += "⚠️ Warning: Low accuracy detected. This might indicate:\n"
            result += "  • Audio didn't load properly\n"
            result += "  • Audio is too short or silent\n"
            result += "  • Try loading a different sample"
        
        return result, predicted_text
    except Exception as e:
        return f"Error: {str(e)}", ""

def translate_dataset_sample(predicted_text):
    """Translate the transcribed text to Chinese"""
    if not predicted_text or predicted_text == "":
        return "Please transcribe first before translating."
    
    try:
        # Translate English to Chinese
        inputs = translation_tokenizer(predicted_text, return_tensors="pt", padding=True).to(device)
        translated = translation_model.generate(**inputs)
        chinese_text = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
        
        return f"English: {predicted_text}\n\nChinese (中文): {chinese_text}"
    except Exception as e:
        return f"Error during translation: {str(e)}"


def funasr_transcribe(audio_input):
    """Transcribe Chinese audio using FunASR model"""
    if audio_input is None:
        return "Please provide audio input."
    
    try:
        # Handle tuple format (sampling_rate, audio_array) from Gradio
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            if not isinstance(audio_array, np.ndarray):
                audio_array = np.array(audio_array)
            
            # Normalize audio to float32 if needed
            if audio_array.dtype == np.int16:
                audio_array = audio_array.astype(np.float32) / 32768.0
            elif audio_array.dtype == np.int32:
                audio_array = audio_array.astype(np.float32) / 2147483648.0
            
            # FunASR expects audio at 16kHz
            if sampling_rate != 16000:
                # Resample to 16kHz using simple interpolation
                import scipy.signal as signal
                num_samples = int(len(audio_array) * 16000 / sampling_rate)
                audio_array = signal.resample(audio_array, num_samples)
                sampling_rate = 16000
        else:
            # If it's a file path
            audio_array = audio_input
        
        # Use FunASR for transcription
        result = funasr_model.generate(input=audio_array)
        
        if result and len(result) > 0:
            transcribed_text = result[0].get("text", "")
            return transcribed_text
        else:
            return "No transcription result."
            
    except Exception as e:
        return f"Error during FunASR transcription: {str(e)}"


def funasr_transcribe_and_translate(audio_input):
    """Transcribe Chinese audio using FunASR and translate to English"""
    if audio_input is None:
        return "", ""
    
    try:
        # First transcribe using FunASR
        chinese_text = funasr_transcribe(audio_input)
        
        if chinese_text.startswith("Error") or chinese_text == "No transcription result.":
            return chinese_text, ""
        
        # Translate Chinese to English using pre-loaded model
        inputs = zh_en_tokenizer(chinese_text, return_tensors="pt", padding=True).to(device)
        translated = zh_en_model.generate(**inputs)
        english_text = zh_en_tokenizer.decode(translated[0], skip_special_tokens=True)
        
        return chinese_text, english_text
        
    except Exception as e:
        return f"Error: {str(e)}", ""


def funasr_realtime_process(audio_input):
    """Process real-time audio input with FunASR"""
    if audio_input is None:
        return "Waiting for audio input...", ""
    
    chinese_text, english_text = funasr_transcribe_and_translate(audio_input)
    
    result = f"Chinese (中文): {chinese_text}"
    if english_text:
        result += f"\n\nEnglish: {english_text}"
    
    return result, chinese_text




audio_buffer = []
audio_buffer_sr = 16000
last_process_time = 0  # Track when we last processed
accumulated_chinese_text = ""  # Accumulated Chinese text
accumulated_english_text = ""  # Accumulated English text
silence_counter = 0  # Count consecutive silent chunks
last_rms = 0  # Track audio energy level
is_processing = False  # Flag to prevent concurrent processing
process_lock = threading.Lock()  # Lock for thread safety

def detect_silence(audio_array, threshold=0.01):
    """Detect if audio chunk is silent based on RMS energy"""
    rms = np.sqrt(np.mean(audio_array**2))
    return rms < threshold, rms

def process_audio_async(audio_to_process, sr):
    """Process audio in background thread"""
    global accumulated_chinese_text, accumulated_english_text, last_process_time, is_processing
    
    try:
        # FunASR expects audio at 16kHz - resample if needed
        if sr != 16000:
            import scipy.signal as signal
            num_samples = int(len(audio_to_process) * 16000 / sr)
            resampled_audio = signal.resample(audio_to_process, num_samples)
        else:
            resampled_audio = audio_to_process
        
        audio_duration = len(audio_to_process) / sr
        print(f"[DEBUG] Background processing {audio_duration:.2f}s of audio...")
        
        # Use FunASR for transcription
        result = funasr_model.generate(input=resampled_audio)
        
        # Update last process time
        last_process_time = time.time()
        
        if result and len(result) > 0:
            # Combine all segments
            all_texts = []
            for seg in result:
                text = seg.get("text", "")
                if text:
                    all_texts.append(text)
            chinese_text = "".join(all_texts)
            
            if chinese_text:
                accumulated_chinese_text = chinese_text
                print(f"[DEBUG] Recognized ({len(result)} segments): {chinese_text}")
                
                # Translate to English
                inputs = zh_en_tokenizer(chinese_text, return_tensors="pt", padding=True).to(device)
                translated = zh_en_model.generate(**inputs)
                accumulated_english_text = zh_en_tokenizer.decode(translated[0], skip_special_tokens=True)
    except Exception as e:
        print(f"[ERROR] Background processing: {str(e)}")
    finally:
        is_processing = False

def funasr_stream_recognize(audio_input):
    """Real-time streaming recognition with FunASR - non-blocking"""
    global audio_buffer, audio_buffer_sr, last_process_time
    global accumulated_chinese_text, accumulated_english_text
    global silence_counter, last_rms, is_processing
    
    if audio_input is None:
        # Recording stopped - do final processing synchronously
        if len(audio_buffer) > 0:
            with process_lock:
                if not is_processing:
                    is_processing = True
                    try:
                        full_audio = np.concatenate(audio_buffer)
                        audio_duration = len(full_audio) / audio_buffer_sr
                        
                        if audio_duration >= 0.5:
                            if audio_buffer_sr != 16000:
                                import scipy.signal as signal
                                num_samples = int(len(full_audio) * 16000 / audio_buffer_sr)
                                resampled_audio = signal.resample(full_audio, num_samples)
                            else:
                                resampled_audio = full_audio
                            
                            result = funasr_model.generate(input=resampled_audio)
                            if result and len(result) > 0:
                                all_texts = []
                                for seg in result:
                                    text = seg.get("text", "")
                                    if text:
                                        all_texts.append(text)
                                chinese_text = "".join(all_texts)
                                
                                if chinese_text:
                                    accumulated_chinese_text = chinese_text
                                    inputs = zh_en_tokenizer(chinese_text, return_tensors="pt", padding=True).to(device)
                                    translated = zh_en_model.generate(**inputs)
                                    accumulated_english_text = zh_en_tokenizer.decode(translated[0], skip_special_tokens=True)
                    finally:
                        is_processing = False
        
        final_chinese = accumulated_chinese_text if accumulated_chinese_text else "Click microphone to start recording..."
        final_english = accumulated_english_text
        return final_chinese, final_english
    
    try:
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            audio_buffer_sr = sampling_rate
            
            if audio_array is None or len(audio_array) == 0:
                return accumulated_chinese_text or "Waiting for audio...", accumulated_english_text
            
            if not isinstance(audio_array, np.ndarray):
                audio_array = np.array(audio_array)
            
            # Normalize audio to float32
            if audio_array.dtype == np.int16:
                audio_array = audio_array.astype(np.float32) / 32768.0
            elif audio_array.dtype == np.int32:
                audio_array = audio_array.astype(np.float32) / 2147483648.0
            elif audio_array.dtype != np.float32:
                audio_array = audio_array.astype(np.float32)
            
            # Check if current chunk is silent
            is_silent, current_rms = detect_silence(audio_array)
            last_rms = current_rms
            
            # Always accumulate audio - this is the key!
            audio_buffer.append(audio_array)
            
            # Get full audio for duration calculation
            full_audio = np.concatenate(audio_buffer)
            audio_duration = len(full_audio) / sampling_rate
            
            # Need at least 1 second before processing
            if audio_duration < 1.0:
                return f"Recording... ({audio_duration:.1f}s)", ""
            
            # Track silence
            if is_silent:
                silence_counter += 1
            else:
                silence_counter = 0
            
            # Calculate time since last processing
            current_time = time.time()
            time_since_last_process = current_time - last_process_time if last_process_time > 0 else float('inf')
            
            # Check if we should start background processing
            should_process = (
                not is_processing and 
                (
                    (silence_counter >= 15 and time_since_last_process >= 2.0) or 
                    (time_since_last_process >= 0.8)
                )
            )
            
            if should_process:
                with process_lock:
                    if not is_processing:  # Double check
                        is_processing = True
                        # Make a copy of current audio for processing
                        audio_copy = full_audio.copy()
                        # Start background thread for processing
                        thread = threading.Thread(
                            target=process_audio_async, 
                            args=(audio_copy, sampling_rate)
                        )
                        thread.daemon = True
                        thread.start()
            
            # Always return immediately with current state
            if accumulated_chinese_text:
                status = f"[{audio_duration:.1f}s] {accumulated_chinese_text}"
                if is_processing:
                    status = f"[Processing...] {accumulated_chinese_text}"
                return status, accumulated_english_text
            else:
                if is_processing:
                    return f"Processing... ({audio_duration:.1f}s)", ""
                return f"Listening... ({audio_duration:.1f}s)", ""
        else:
            return "Invalid audio format", ""
            
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}", accumulated_english_text


def clear_audio_buffer():
    """Clear the audio buffer and accumulated text"""
    global audio_buffer, last_process_time, accumulated_chinese_text, accumulated_english_text
    global silence_counter, last_rms, is_processing
    with process_lock:
        audio_buffer = []
        last_process_time = 0
        accumulated_chinese_text = ""
        accumulated_english_text = ""
        silence_counter = 0
        last_rms = 0
        is_processing = False
    return "", ""



# Create Gradio interface
with gr.Blocks(title="LibriSpeech ASR with Whisper") as demo:
    gr.Markdown("# LibriSpeech ASR Demo with Whisper")
    gr.Markdown("Transcribe English audio using OpenAI Whisper model")
    
    with gr.Tab("Dataset Samples"):
        gr.Markdown("### Browse LibriSpeech Dataset Samples")
        
        with gr.Row():
            sample_idx = gr.Number(
                label="Sample Index", 
                value=0, 
                precision=0,
                info=f"Choose a sample from 0 to {len(ds)-1}"
            )
            direct_transcribe_btn = gr.Button("Direct Transcribe & Calculate", variant="primary")
        
        with gr.Row():
            translate_direct_btn = gr.Button("Translate to Chinese", variant="secondary")
        
        transcription_output = gr.Textbox(label="Transcription & Accuracy", lines=10)
        predicted_text_state = gr.State("")
        translation_output = gr.Textbox(label="Chinese Translation", lines=5)
        
        gr.Markdown("---")
        gr.Markdown("### Manual Mode")
        
        with gr.Row():
            load_btn = gr.Button("Load Sample to Audio Player", variant="secondary")
        
        dataset_audio = gr.Audio(label="Dataset Audio")
        dataset_text = gr.Textbox(label="Original Transcription", lines=2)
        
        with gr.Row():
            transcribe_dataset_btn = gr.Button("Transcribe from Audio Player", variant="secondary")
        
        # Direct transcription (bypasses Gradio audio widget)
        def direct_transcribe(sample_idx):
            try:
                import numpy as np
                sample_idx = int(sample_idx)
                if sample_idx < 0 or sample_idx >= len(ds):
                    return f"Invalid index. Choose 0-{len(ds)-1}", ""
                
                sample = ds[sample_idx]
                audio_array = np.array(sample["audio"]["array"], dtype=np.float32)
                sampling_rate = sample["audio"]["sampling_rate"]
                reference_text = sample["text"]
                
                # Transcribe directly
                output = pipe(
                    {"array": audio_array, "sampling_rate": sampling_rate},
                    max_new_tokens=256,
                    generate_kwargs={"task": "transcribe", "language": "english"},
                    return_timestamps=False,
                )
                predicted_text = output["text"].strip()
                
                # Calculate accuracy
                wer_score = wer_metric.compute(predictions=[predicted_text], references=[reference_text])
                accuracy = (1 - wer_score) * 100
                
                audio_duration = len(audio_array) / sampling_rate
                
                result = f"Audio Duration: {audio_duration:.2f} seconds\n\n"
                result += f"Whisper Transcription:\n{predicted_text}\n\n"
                result += f"Original Text:\n{reference_text}\n\n"
                result += f"Accuracy: {accuracy:.2f}%\n"
                result += f"WER (Word Error Rate): {wer_score:.4f}"
                
                return result, predicted_text
            except Exception as e:
                return f"Error: {str(e)}", ""
        
        # Button actions
        direct_transcribe_btn.click(
            fn=direct_transcribe,
            inputs=[sample_idx],
            outputs=[transcription_output, predicted_text_state]
        )
        
        translate_direct_btn.click(
            fn=translate_dataset_sample,
            inputs=[predicted_text_state],
            outputs=[translation_output]
        )
        
        load_btn.click(
            fn=get_dataset_sample,
            inputs=[sample_idx],
            outputs=[dataset_audio, dataset_text]
        )
        
        transcribe_dataset_btn.click(
            fn=transcribe_and_calculate_accuracy,
            inputs=[dataset_audio, dataset_text],
            outputs=[transcription_output, predicted_text_state]
        )
    
    with gr.Tab("FunASR Chinese Recognition"):
        gr.Markdown("### Real-time Chinese Speech Recognition with FunASR")
        gr.Markdown("Click the microphone to start recording, speak in Chinese, and see real-time transcription")
        
        with gr.Row():
            with gr.Column(scale=1):
                funasr_audio_input = gr.Audio(
                    label="Click Microphone to Record",
                    sources=["microphone"],
                    type="numpy",
                    streaming=True
                )
                funasr_clear_btn = gr.Button("Clear Results", variant="secondary")
            
            with gr.Column(scale=1):
                funasr_chinese_output = gr.Textbox(
                    label="Real-time Recognition (Chinese)",
                    lines=10,
                    placeholder="Start speaking to see real-time transcription...",
                    interactive=False
                )
                funasr_english_output = gr.Textbox(
                    label="Translation (English)",
                    lines=5,
                    placeholder="English translation will appear here...",
                    interactive=False
                )
        
        # Streaming recognition - called continuously while recording
        funasr_audio_input.stream(
            fn=funasr_stream_recognize,
            inputs=[funasr_audio_input],
            outputs=[funasr_chinese_output, funasr_english_output],
            stream_every=0.1,  # Check every 0.1 second for silence detection
            time_limit=300  # 5 minutes max
        )
        
        funasr_clear_btn.click(
            fn=clear_audio_buffer,
            inputs=[],
            outputs=[funasr_chinese_output, funasr_english_output]
        )

demo.launch(debug=True, server_name="127.0.0.1", server_port=7861)