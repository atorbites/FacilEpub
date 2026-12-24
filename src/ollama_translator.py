"""
Ollama-based translator for local, private translations.
Supports running locally with models like llama2, neural-chat, etc.
"""

import requests
import json
import subprocess
from typing import Optional, Callable, List

# Default Ollama API endpoint - can be changed if running on different host/port
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 120  # seconds

# Estimaciones de VRAM para los modelos solicitados
OLLAMA_VRAM_ESTIMATES = {
    "qwen2.5:14b": "Approx. 16-20 GB",
    "qwen2.5:7b": "Approx. 8-10 GB",
    "neural-chat": "Approx. 6-8 GB",
    "mistral": "Approx. 6-8 GB",
    "llama2": "Approx. 6-8 GB",
    "orca-mini": "Approx. 3-4 GB"
}


def check_ollama_available(url: str = OLLAMA_API_URL, timeout: int = 5) -> bool:
    """
    Check if Ollama is running and accessible.
    
    Args:
        url: Base URL of Ollama API
        timeout: Connection timeout in seconds
        
    Returns:
        True if Ollama is available, False otherwise
    """
    try:
        response = requests.get(
            url.replace("/api/generate", "/api/tags"),
            timeout=timeout
        )
        return response.status_code == 200
    except Exception:
        return False


def get_available_models(url: str = OLLAMA_API_URL, timeout: int = 5) -> List[str]:
    """
    Get list of available models in Ollama.
    """
    try:
        response = requests.get(
            url.replace("/api/generate", "/api/tags"),
            timeout=timeout
        )
        if response.status_code == 200:
            data = response.json()
            return [m['name'] for m in data.get('models', [])]
    except Exception:
        pass
    return []

def is_ollama_model_installed(model_name: str, url: str = OLLAMA_API_URL) -> bool:
    """Checks if a specific Ollama model is installed."""
    return model_name in get_available_models(url)

def get_ollama_model_vram_estimate(model_name: str) -> str:
    """Returns an approximate VRAM estimate for a given Ollama model."""
    return OLLAMA_VRAM_ESTIMATES.get(model_name, "Unknown VRAM")


def translate_with_ollama(
    text: str,
    source_lang: str = "English",
    target_lang: str = "Spanish",
    model_name: str = "neural-chat",
    url: str = OLLAMA_API_URL,
    logger: Optional[Callable[[str], None]] = None,
    timeout: int = OLLAMA_TIMEOUT
) -> str:
    """
    Translate text using Ollama running locally.
    
    Args:
        text: Text to translate
        source_lang: Source language name (e.g., "English", "Japanese")
        target_lang: Target language name (default "Spanish")
        model: Ollama model to use (e.g., "neural-chat", "mistral")
        url: Ollama API endpoint URL
        logger: Optional logging function
        timeout: Request timeout in seconds
        
    Returns:
        Translated text, or original text if translation fails
    """
    if not text or not text.strip():
        return text
    
    if logger is None:
        logger = lambda msg: print(msg)
    
    sep = "\n<<<|||>>>\n" # Unique separator for batch processing

    # Craft a detailed prompt for translation
    prompt = f"""You are a highly accurate and literal translator.
Translate the following text segments from {source_lang} to {target_lang}.
The segments are separated by the unique string: {sep}
Your output MUST contain ONLY the translated segments, separated by the EXACT SAME string: {sep}
Do NOT add any introductory or concluding remarks, explanations, or extra text.
Maintain the order and number of segments.

{source_lang} text segments:
{text}

{target_lang} translation segments:"""
    
    try:
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "temperature": 0.3,  # Lower temperature for more accurate translations
        }
        
        response = requests.post(
            url,
            json=payload,
            timeout=timeout
        )
        
        if response.status_code == 200:
            result = response.json()
            translated = result.get('response', '').strip()
            if translated:
                return translated
            else:
                logger(f"Ollama returned empty response")
                return text
        else:
            logger(f"Ollama API error: {response.status_code}")
            return text
            
    except requests.exceptions.Timeout:
        logger(f"Ollama request timeout ({timeout}s)")
        return text
    except requests.exceptions.ConnectionError:
        logger(f"Cannot connect to Ollama at {url}. Is it running?")
        return text
    except json.JSONDecodeError:
        logger(f"Invalid JSON response from Ollama")
        return text
    except Exception as e:
        logger(f"Ollama translation error: {e}")
        return text


def pull_ollama_model(model_name: str, logger: Optional[Callable[[str], None]] = None) -> bool:
    """
    Executes 'ollama pull' to download a model.
    """
    if logger is None:
        logger = lambda msg: print(msg)

    try:
        logger(f"Iniciando descarga del modelo {model_name}...")
        process = subprocess.Popen(['ollama', 'pull', model_name],
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,
                                   text=True,
                                   encoding='utf-8')
        
        for line in process.stdout:
            if line.strip():
                logger(f"Ollama: {line.strip()}")
        
        process.wait()
        if process.returncode == 0:
            logger(f"Modelo {model_name} descargado correctamente.")
            return True
        else:
            logger(f"Error al descargar {model_name}. Código: {process.returncode}")
            return False
    except Exception as e:
        logger(f"Error ejecutando descarga: {e}")
        return False

def get_recommended_model_for_language(source_lang: str) -> str:
    """
    Get recommended Ollama model for a given language.
    
    Args:
        source_lang: Language code (e.g., "en", "ja")
        
    Returns:
        Recommended model name
    """
    # These models are good for translation
    model_recommendations = {
        'en': 'neural-chat',      # Good for English
        'ja': 'neural-chat',      # Handles Japanese well
        'zh': 'neural-chat',      # Good for Chinese
        'es': 'neural-chat',      # Good for Spanish
        'fr': 'neural-chat',      # Good for French
    }
    return model_recommendations.get(source_lang, 'neural-chat')
