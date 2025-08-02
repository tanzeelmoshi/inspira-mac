import streamlit as st
import json
import os
from typing import Dict, Any
import requests
from datetime import datetime
import base64
import urllib.parse
from io import BytesIO
import re
import time
from streamlit.runtime.caching import cache_data
from config import IMAGE_CATEGORIES, BUSINESS_INDUSTRIES, ENHANCER_PRESETS, ENHANCER_TOOLTIPS

# Set page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="🎨 Inspira   by Moshi Moshi - AI Image Prompt Generator v4.0",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://moshimoshi.ai/support',
        'Report a bug': 'https://moshimoshi.ai/support',
        'About': 'Inspiraby Moshi Moshi - Professional AI Image Prompt Generation'
    }
)

# Token optimization constants
TOKEN_LIMITS = {
    "requirements_extraction": 800,
    "design_ia": 1200,
    "reference_analysis": 600,
    "creative_brief": 400,
    "prompt_generation": 2500,  # Increased for high-quality prompts
    "api_status_check": 50
}

# --- Manual token estimation function ---
def estimate_tokens(text: str) -> int:
    """Estimate token count from text (1 token ≈ 4 characters)."""
    return max(1, len(text) // 4)

# --- Accurate token estimation using tiktoken if available ---
def estimate_tokens_tiktoken(text: str, model_name: str = "llama-3-70b-chat") -> int:
    if tiktoken:
        try:
            encoding = tiktoken.encoding_for_model(model_name)
            return len(encoding.encode(text))
        except Exception:
            pass
    # Fallback: 1 token ≈ 4 characters
    return max(1, len(text) // 4)

# Smart truncation function to limit input tokens
def smart_truncate(text: str, max_tokens: int = 1000) -> str:
    """Truncate text intelligently to stay within token limits."""
    if not text:
        return ""
    
    # Rough estimation: 1 token ≈ 4 characters
    char_limit = max_tokens * 4
    
    if len(text) <= char_limit:
        return text
    
    # Try to truncate at sentence boundaries
    sentences = text.split('. ')
    truncated = ""
    for sentence in sentences:
        if len(truncated + sentence + '. ') <= char_limit:
            truncated += sentence + '. '
        else:
            break
    
    if not truncated:
        # Fallback to word-based truncation
        words = text.split()
        truncated = ' '.join(words[:max_tokens * 3])  # ~3 words per token
    
    return truncated.strip()

# Token usage tracking
class TokenTracker:
    def __init__(self):
        self.total_tokens_used = 0
        self.api_calls = 0
    
    def add_usage(self, tokens: int):
        self.total_tokens_used += tokens
        self.api_calls += 1
    
    def get_usage_stats(self) -> Dict[str, Any]:
        return {
            "total_tokens": self.total_tokens_used,
            "api_calls": self.api_calls,
            "avg_tokens_per_call": self.total_tokens_used / max(self.api_calls, 1)
        }

# Global token tracker
token_tracker = TokenTracker()

# --- Utility Functions ---
def safe_open_image(path: str) -> str:
    """Safely open and encode an image as base64 for embedding in HTML."""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""

# Import AI API clients
try:
    import groq
    from groq import Groq
except ImportError:
    groq = None

try:
    import anthropic
    from anthropic import Anthropic
except ImportError:
    anthropic = None

try:
    import cohere
    from cohere import Client as CohereClient
except ImportError:
    cohere = None

try:
    import openai
    from openai import OpenAI
except ImportError:
    openai = None

# Import PDF processing libraries
try:
    from pypdf import PdfReader
except ImportError:
    try:
        import PyPDF2
        PdfReader = PyPDF2.PdfFileReader
    except ImportError:
        PdfReader = None

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

# Import web scraping and image analysis libraries
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    from PIL import Image
    import numpy as np
    from sklearn.cluster import KMeans
except ImportError:
    Image = None
    np = None
    KMeans = None

# Try to import tiktoken for accurate token estimation
try:
    import tiktoken
except ImportError:
    tiktoken = None

def check_api_status(provider: str, api_key: str = None) -> Dict[str, Any]:
    """Check API responsiveness for supported providers with minimal token usage."""
    status = {
        "provider": provider,
        "responsive": False,
        "response_time": None,
        "error": None,
        "status_code": None
    }
    
    try:
        start_time = time.time()
        
        if provider == "Groq":
            # Test Groq API with a simple request
            if groq and api_key:
                try:
                    # Initialize Groq client with minimal parameters to avoid proxy issues
                    import os
                    # Clear any proxy environment variables that might interfere
                    env_backup = {}
                    for key in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']:
                        if key in os.environ:
                            env_backup[key] = os.environ[key]
                            del os.environ[key]
                    
                    try:
                        client = Groq(api_key=api_key)
                        response = client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=[{"role": "user", "content": "Hi"}],
                            max_tokens=5
                        )
                        status["responsive"] = True
                        status["response_time"] = round((time.time() - start_time) * 1000, 2)
                        status["status_code"] = 200
                        # Track minimal token usage
                        if hasattr(response, 'usage') and response.usage and hasattr(response.usage, 'total_tokens') and response.usage.total_tokens is not None:
                            token_tracker.add_usage(response.usage.total_tokens)
                    finally:
                        # Restore environment variables
                        for key, value in env_backup.items():
                            os.environ[key] = value
                except Exception as e:
                    status["error"] = f"Groq API error: {str(e)}"
            else:
                status["error"] = "Groq library not available or no API key provided"
                
        elif provider == "OpenAI":
            # Test OpenAI API with a simple request
            if openai and api_key:
                try:
                    client = OpenAI(api_key=api_key)
                    response = client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hi"}],
                        max_tokens=5
                    )
                    status["responsive"] = True
                    status["response_time"] = round((time.time() - start_time) * 1000, 2)
                    status["status_code"] = 200
                    # Track minimal token usage
                    if hasattr(response, 'usage') and response.usage and hasattr(response.usage, 'total_tokens') and response.usage.total_tokens is not None:
                        token_tracker.add_usage(response.usage.total_tokens)
                except Exception as e:
                    status["error"] = f"OpenAI API error: {str(e)}"
            else:
                status["error"] = "OpenAI library not available or no API key provided"
                
        elif provider == "Anthropic Claude":
            # Test Anthropic API with a simple request
            if anthropic and api_key:
                try:
                    client = Anthropic(api_key=api_key)
                    response = client.messages.create(
                        model="claude-3-haiku-20240307",
                        max_tokens=5,
                        messages=[{"role": "user", "content": "Hi"}]
                    )
                    status["responsive"] = True
                    status["response_time"] = round((time.time() - start_time) * 1000, 2)
                    status["status_code"] = 200
                    # Track minimal token usage
                    if hasattr(response, 'usage') and response.usage:
                        input_tokens = getattr(response.usage, 'input_tokens', 0) or 0
                        output_tokens = getattr(response.usage, 'output_tokens', 0) or 0
                        token_tracker.add_usage(input_tokens + output_tokens)
                except Exception as e:
                    status["error"] = f"Anthropic API error: {str(e)}"
            else:
                status["error"] = "Anthropic library not available or no API key provided"
                
        elif provider == "Cohere":
            # Test Cohere API with a simple request
            if cohere and api_key:
                try:
                    client = CohereClient(api_key=api_key)
                    response = client.chat(
                        model="command",
                        message="Hi",
                        max_tokens=5
                    )
                    status["responsive"] = True
                    status["response_time"] = round((time.time() - start_time) * 1000, 2)
                    status["status_code"] = 200
                    # Track minimal token usage (estimate)
                    token_tracker.add_usage(10)  # Minimal estimate
                except Exception as e:
                    status["error"] = f"Cohere API error: {str(e)}"
            else:
                status["error"] = "Cohere library not available or no API key provided"
                
    except Exception as e:
        status["error"] = f"General error: {str(e)}"
        status["response_time"] = round((time.time() - start_time) * 1000, 2) if "start_time" in locals() else None
    
    return status



# --- Force Dark Theme and Remove Toggle ---
current_theme = "theme-dark"
st.markdown(f"""
<style>
:root {{
  --color-bg-light: #fafaff;
  --color-bg-gradient-light: linear-gradient(135deg, #fafaff 0%, #f4f1ff 60%, #ecebff 100%);
  --color-bg-dark: #fff7ed;
  --color-bg-gradient-dark: linear-gradient(135deg, #fff7ed 0%, #ffe0b2 60%, #ffd8b0 100%);
  --color-card-light: #fff;
  --color-card-dark: #1a1a2e;
  --color-sidebar-light: #f1f5f9;
  --color-sidebar-dark: #16213e;
  --color-text-light: #232336;
  --color-text-dark: #232336;
  --color-accent: #6366f1;
  --color-accent-hover: #4f46e5;
  --color-border-dark: #334155;
  --color-success: #10b981;
  --color-warning: #f59e0b;
  --color-error: #ef4444;
  --color-info: #3b82f6;
  --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
  --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
  --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
  --shadow-xl: 0 20px 25px -5px rgb(0 0 0 / 0.1), 0 8px 10px -6px rgb(0 0 0 / 0.1);
  --border-radius: 12px;
  --border-radius-lg: 16px;
  --border-radius-xl: 20px;
}}
.theme-dark html, .theme-dark body, .theme-dark [data-testid="stAppViewContainer"], .theme-dark .main, .theme-dark .block-container, .theme-dark .stApp, .theme-dark .stSidebar, .theme-dark .st-cq, .theme-dark .st-cx, .theme-dark .st-cy, .theme-dark .st-cz {{
    background: var(--color-bg-gradient-dark) !important;
    color: var(--color-text-dark) !important;
    background-attachment: fixed !important;
}}
.theme-dark *, .theme-dark h1, .theme-dark h2, .theme-dark h3, .theme-dark h4, .theme-dark h5, .theme-dark h6, .theme-dark p, .theme-dark span, .theme-dark label, .theme-dark div, .theme-dark a {{
    color: var(--color-text-dark) !important;
}}
.theme-dark .stSidebar, .theme-dark .sidebar-content, .theme-dark [data-testid="stSidebar"] {{
    background: var(--color-sidebar-dark) !important;
    color: var(--color-text-dark) !important;
}}
.theme-dark .main-header, .theme-dark .phase-container, .theme-dark .enhanced-prompt-card, .theme-dark .pdf-analysis-box, .theme-dark .requirements-box, .theme-dark .download-section, .theme-dark .footer, .theme-dark .status-success, .theme-dark .status-error, .theme-dark .status-info {{
    background: var(--color-card-dark) !important;
    color: var(--color-text-dark) !important;
    border-color: var(--color-border-dark) !important;
}}
.theme-dark .stMarkdown, .theme-dark .stText, .theme-dark .stCaption, .theme-dark .stSubheader, .theme-dark .stHeader, .theme-dark .stTitle, .theme-dark .stMetric, .theme-dark .stDataFrame, .theme-dark .stTable, .theme-dark .stDownloadButton, .theme-dark .stButton, .theme-dark .stSelectbox, .theme-dark .stRadio, .theme-dark .stCheckbox, .theme-dark .stTextInput, .theme-dark .stTextArea, .theme-dark .stFileUploader, .theme-dark .stSlider, .theme-dark .stNumberInput, .theme-dark .stDateInput, .theme-dark .stTimeInput, .theme-dark .stColorPicker, .theme-dark .stForm, .theme-dark .stExpander, .theme-dark .stAlert, .theme-dark .stInfo, .theme-dark .stWarning, .theme-dark .stError, .theme-dark .stSuccess {{
    background: transparent !important;
    color: var(--color-text-dark) !important;
}}
.theme-dark a, .theme-dark a:visited, .theme-dark a:active {{
    color: #a5b4fc !important;
}}
.theme-dark ::selection {{
    background: #7c3aed55 !important;
}}
.theme-dark input, .theme-dark textarea, .theme-dark select {{
    background: var(--color-card-dark) !important;
    color: var(--color-text-dark) !important;
    border-color: var(--color-border-dark) !important;
}}
.theme-dark [style*="background: #fff"], .theme-dark [style*="background-color: #fff"], .theme-dark [style*="background: rgb(255,255,255)"], .theme-dark [style*="background-color: rgb(255,255,255)"] {{
    background: var(--color-card-dark) !important;
    background-color: var(--color-card-dark) !important;
    color: var(--color-text-dark) !important;
}}

/* Set theme class on main app container */
[data-testid="stAppViewContainer"] {{
    min-height: 100vh;
}}
</style>
<script>
(function() {{
    var theme = '{current_theme}';
    var app = window.parent.document.querySelector('[data-testid="stAppViewContainer"]');
    if (app) {{
        app.classList.remove('theme-light', 'theme-dark');
        app.classList.add(theme);
    }}
    document.body.classList.remove('theme-light', 'theme-dark');
    document.body.classList.add(theme);
}})();
</script>
""", unsafe_allow_html=True)

# --- Production-Optimized CSS with Mobile Responsiveness ---
st.markdown('''
<style>
:root {
  --color-bg-light: #f8fafc;
  --color-bg-dark: #0f0f23;
  --color-card-light: #ffffff;
  --color-card-dark: #1a1a2e;
  --color-sidebar-light: #f1f5f9;
  --color-sidebar-dark: #16213e;
  --color-text-light: #1e293b;
  --color-text-dark: #e2e8f0;
  --color-accent: #6366f1;
  --color-accent-hover: #4f46e5;
  --color-border-dark: #334155;
  --color-success: #10b981;
  --color-warning: #f59e0b;
  --color-error: #ef4444;
  --color-info: #3b82f6;
  --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
  --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
  --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
  --shadow-xl: 0 20px 25px -5px rgb(0 0 0 / 0.1), 0 8px 10px -6px rgb(0 0 0 / 0.1);
  --border-radius: 12px;
  --border-radius-lg: 16px;
  --border-radius-xl: 20px;
}

/* Global Styles */
* {
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

/* Mobile-First Responsive Design */
@media (max-width: 768px) {
  .main-header {
    padding: 20px !important;
    margin-bottom: 20px !important;
  }
  
  .main-header h2 {
    font-size: 1.8rem !important;
  }
  
  .phase-container {
    padding: 20px !important;
    margin: 15px 0 !important;
  }
  
  .enhanced-prompt-card {
    padding: 20px !important;
    margin: 15px 0 !important;
  }
  
  .sidebar-header {
    padding: 15px !important;
    margin-bottom: 15px !important;
  }
  
  .footer {
    padding: 20px !important;
    margin-top: 30px !important;
  }
  
  /* Stack columns on mobile */
  .mobile-stack {
    flex-direction: column !important;
  }
  
  .mobile-stack > * {
    width: 100% !important;
    margin-bottom: 15px !important;
  }
  
  /* Adjust button sizes for mobile */
  .platform-button {
    padding: 12px 16px !important;
    font-size: 0.9rem !important;
    margin: 4px !important;
}
  
  /* Optimize text areas for mobile */
  textarea {
    font-size: 16px !important; /* Prevents zoom on iOS */
  }
  
  /* Improve touch targets */
  button, .stButton > button {
    min-height: 44px !important;
    padding: 12px 20px !important;
  }
  
  /* Better mobile navigation */
  .stSidebar {
    max-width: 100% !important;
  }
}

/* Tablet Responsive */
@media (min-width: 769px) and (max-width: 1024px) {
  .main-header h2 {
    font-size: 2rem !important;
  }
  
  .phase-container {
    padding: 25px !important;
  }
  
  .enhanced-prompt-card {
    padding: 25px !important;
  }
}

/* Dark Mode Optimization */
@media (prefers-color-scheme: dark) {
  html, body, [data-testid="stAppViewContainer"], .main, .block-container, .stApp, .stSidebar, .st-cq, .st-cx, .st-cy, .st-cz {
    background: var(--color-bg-dark) !important;
    color: var(--color-text-dark) !important;
    border-color: var(--color-border-dark) !important;
  }
  
  .stSidebar, .sidebar-content, [data-testid="stSidebar"] {
    background: var(--color-sidebar-dark) !important;
    color: var(--color-text-dark) !important;
  }
  
  .main-header, .phase-container, .enhanced-prompt-card, .pdf-analysis-box, .requirements-box, .download-section, .footer, .status-success, .status-error, .status-info {
    background: var(--color-card-dark) !important;
    color: var(--color-text-dark) !important;
    border-color: var(--color-border-dark) !important;
  }
  
  .stMarkdown, .stText, .stCaption, .stSubheader, .stHeader, .stTitle, .stMetric, .stDataFrame, .stTable, .stDownloadButton, .stButton, .stSelectbox, .stRadio, .stCheckbox, .stTextInput, .stTextArea, .stFileUploader, .stSlider, .stNumberInput, .stDateInput, .stTimeInput, .stColorPicker, .stForm, .stExpander, .stAlert, .stInfo, .stWarning, .stError, .stSuccess {
    background: transparent !important;
    color: var(--color-text-dark) !important;
  }
  
  a, a:visited, a:active {
    color: #a5b4fc !important;
  }
  
  ::selection {
    background: #7c3aed55 !important;
  }
  
  /* Enhanced dark mode inputs */
  input, textarea, select {
    background: var(--color-card-dark) !important;
    color: var(--color-text-dark) !important;
    border-color: var(--color-border-dark) !important;
  }
  
  /* Remove white backgrounds in dark mode */
  [style*="background: #fff"], [style*="background-color: #fff"], [style*="background: rgb(255,255,255)"], [style*="background-color: rgb(255,255,255)"] {
    background: var(--color-card-dark) !important;
    background-color: var(--color-card-dark) !important;
    color: var(--color-text-dark) !important;
  }
}

/* Enhanced Accessibility */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}

/* Focus indicators for accessibility */
button:focus, input:focus, textarea:focus, select:focus {
  outline: 2px solid var(--color-accent) !important;
  outline-offset: 2px !important;
}

/* High contrast mode support */
@media (prefers-contrast: high) {
  :root {
    --color-accent: #000000;
    --color-text-dark: #000000;
    --color-text-light: #000000;
  }
}

/* Print styles */
@media print {
  .stSidebar, .footer, .download-section {
    display: none !important;
  }
  
  .main-header, .phase-container, .enhanced-prompt-card {
    box-shadow: none !important;
    border: 1px solid #000 !important;
  }
}
</style>
''', unsafe_allow_html=True)

# Force all text in light mode, including markdown, lists, and widget content, to be dark
st.markdown(f"""
<style>
.theme-light li, .theme-light ul, .theme-light ol, .theme-light .stMarkdown, .theme-light .stText, .theme-light .st-bb, .theme-light .st-c3, .theme-light .st-c4, .theme-light .st-c5, .theme-light .st-c6, .theme-light .st-c7, .theme-light .st-c8, .theme-light .st-c9, .theme-light .st-ca, .theme-light .st-cb, .theme-light .st-cc, .theme-light .st-cd, .theme-light .st-ce, .theme-light .st-cf, .theme-light .st-cg, .theme-light .st-ch, .theme-light .st-ci, .theme-light .st-cj, .theme-light .st-ck, .theme-light .st-cl, .theme-light .st-cm, .theme-light .st-cn, .theme-light .st-co, .theme-light .st-cp, .theme-light .st-cq, .theme-light .st-cr, .theme-light .st-cs, .theme-light .st-ct, .theme-light .st-cu, .theme-light .st-cv, .theme-light .st-cw, .theme-light .st-cx, .theme-light .st-cy, .theme-light .st-cz {{
  color: #232336 !important;
}}
</style>
""", unsafe_allow_html=True)

# Welcome/Onboarding Section
st.markdown("""
<style>
@keyframes inspira-gradient-move {{{{
  0% {{{{ background-position: 0% 50%; }}}}
  50% {{{{ background-position: 100% 50%; }}}}
  100% {{{{ background-position: 0% 50%; }}}}
}}}}
@keyframes inspira-sparkle {{{{
  0% {{{{ opacity: 0.7; transform: scale(1) translateY(0); }}}}
  50% {{{{ opacity: 1; transform: scale(1.3) translateY(-6px); }}}}
  100% {{{{ opacity: 0.7; transform: scale(1) translateY(0); }}}}
}}}}
.inspira-welcome-animated {{{{
  background: linear-gradient(120deg, #7c3aed 0%, #6366f1 60%, #f0abfc 100%);
  background-size: 200% 200%;
  animation: inspira-gradient-move 7s ease-in-out infinite;
  border-radius: 90px 90px 60px 60px/120px 120px 80px 80px;
  box-shadow: 0 0 0 6px #a5b4fc55, 0 8px 36px 0 rgba(124,58,237,0.13), 0 1.5px 12px 0 rgba(124,58,237,0.10), 0 0 32px 6px #f0abfc44;
  padding: 18px 34px 14px 26px;
  margin-bottom: 38px;
  max-width: 470px;
  margin-left: auto;
  margin-right: auto;
  border: 2.5px solid #ede9fe;
  display: flex;
  align-items: center;
  position: relative;
  filter: drop-shadow(0 2px 16px #a5b4fc33);
  overflow: hidden;
  transition: box-shadow 0.3s;
}}}}
.inspira-welcome-animated::after {{{{
  content: '';
  position: absolute;
  inset: 0;
  border-radius: inherit;
  box-shadow: 0 0 32px 8px #a5b4fc55, 0 0 0 8px #f0abfc33;
  pointer-events: none;
  z-index: 0;
}}}}
.inspira-glass {{{{
  position: absolute;
  top: 0; left: 0; right: 0; bottom: 0;
  border-radius: inherit;
  background: rgba(255,255,255,0.18);
  box-shadow: 0 1.5px 12px 0 rgba(124,58,237,0.07);
  backdrop-filter: blur(16px) saturate(1.3);
  pointer-events: none;
  z-index: 1;
}}}}
.inspira-visor-shine {{{{
  position: absolute;
  top: 0; left: 0;
  width: 60%;
  height: 45%;
  border-top-left-radius: 90px 120px;
  border-top-right-radius: 90px 120px;
  background: linear-gradient(120deg, rgba(255,255,255,0.38) 0%, rgba(255,255,255,0.08) 100%);
  opacity: 0.8;
  z-index: 2;
  pointer-events: none;
  filter: blur(2.2px);
}}}}
.inspira-visor-reflection {{{{
  position: absolute;
  bottom: 0; right: 0;
  width: 48%;
  height: 38%;
  border-bottom-right-radius: 80px 70px;
  border-top-left-radius: 120px 80px;
  background: linear-gradient(120deg, rgba(255,255,255,0.22) 0%, rgba(255,255,255,0.01) 100%);
  opacity: 0.55;
  z-index: 2;
  pointer-events: none;
  filter: blur(3.2px);
}}}}
.inspira-helmet-hud {{{{
  position: absolute;
  top: 0; left: 0; right: 0; bottom: 0;
  z-index: 3;
  pointer-events: none;
  mix-blend-mode: lighten;
}}}}
.inspira-sparkle {{{{
  position: absolute;
  width: 10px; height: 10px;
  border-radius: 50%;
  background: radial-gradient(circle, #fff 60%, #f0abfc 100%);
  opacity: 0.7;
  filter: blur(0.5px);
  animation: inspira-sparkle 2.5s infinite;
  z-index: 4;
}}}}
.inspira-sparkle.s1 {{{{ left: 18%; top: 22%; animation-delay: 0s; }}}}
.inspira-sparkle.s2 {{{{ left: 65%; top: 18%; animation-delay: 0.7s; }}}}
.inspira-sparkle.s3 {{{{ left: 38%; top: 60%; animation-delay: 1.2s; }}}}
.inspira-sparkle.s4 {{{{ left: 80%; top: 55%; animation-delay: 1.7s; }}}}
.inspira-sparkle.s5 {{{{ left: 10%; top: 70%; animation-delay: 2.1s; }}}}
.inspira-welcome-content {{{{ position: relative; z-index: 10; width: 100%; }}}}
</style>
<div class='inspira-welcome-animated'>
    <div class='inspira-glass'></div>
    <div class='inspira-visor-shine'></div>
    <div class='inspira-visor-reflection'></div>
    <div class='inspira-helmet-hud'>
      <svg width="100%" height="100%" viewBox="0 0 470 120" fill="none" xmlns="http://www.w3.org/2000/svg" style="position:absolute;top:0;left:0;pointer-events:none;">
        <ellipse cx="120" cy="40" rx="18" ry="7" stroke="#fff" stroke-width="1.2" opacity="0.18"/>
        <ellipse cx="350" cy="30" rx="12" ry="5" stroke="#fff" stroke-width="1.1" opacity="0.13"/>
        <circle cx="230" cy="60" r="16" stroke="#f0abfc" stroke-width="1.2" opacity="0.11"/>
        <rect x="200" y="90" width="70" height="8" rx="4" fill="#fff" opacity="0.07"/>
        <rect x="320" y="60" width="30" height="5" rx="2.5" fill="#fff" opacity="0.09"/>
      </svg>
    </div>
    <div class='inspira-sparkle s1'></div>
    <div class='inspira-sparkle s2'></div>
    <div class='inspira-sparkle s3'></div>
    <div class='inspira-sparkle s4'></div>
    <div class='inspira-sparkle s5'></div>
    <div class='inspira-welcome-content' style='display: flex; align-items: center; width: 100%;'>
        <img src="data:image/png;base64,{}" style="height: 44px; margin-right: 18px; border-radius: 14px; box-shadow: 0 2px 12px #a5b4fc55, 0 1px 4px rgba(124,58,237,0.10); background: #fff; border: 2.5px solid #fff;" alt="Inspira    by Moshi Moshi Logo">
        <div style='flex:1;'>
            <div style='display: flex; align-items: center; margin-bottom: 2px;'>
                <span style='background: linear-gradient(90deg,#6366f1 0%,#a5b4fc 100%); color: #fff; font-size: 0.89rem; font-weight: 700; border-radius: 8px; padding: 3px 14px 3px 12px; margin-right: 8px; letter-spacing: 0.4px; box-shadow: 0 1px 4px rgba(124,58,237,0.10); text-shadow: 0 1px 2px rgba(0,0,0,0.07); display: flex; align-items: center; gap: 5px;'><span style="font-size:1.1em;">🎨</span> For Creative Pros</span>
            </div>
            <div style='font-size:1.13rem; color:#fff; font-weight:800; letter-spacing:-0.5px; line-height:1.2; text-shadow: 0 2px 8px rgba(124,58,237,0.13);'>Inspira    by Moshi Moshi <span style="color:#f0abfc;">✨</span></div>
            <div style='font-size:1.01rem; color:#f3e8ff; margin-top:2px; font-weight:500;'>Premium AI image prompt inspiration for designers & teams.</div>
            <div style='font-size:0.84rem; color:#ede9fe; margin-top:5px; background: rgba(255,255,255,0.15); border-radius: 8px; padding: 2.5px 10px; display: inline-block; box-shadow: 0 1px 4px #a5b4fc22;'>
                <b>How:</b> Enter project, pick type/audience, upload references, get prompts.
            </div>
        </div>
    </div>
</div>
""".format(base64.b64encode(open("logo.png", "rb").read()).decode()), unsafe_allow_html=True)

# Initialize session state variables
SESSION_STATE_DEFAULTS = {
    "project_brief": "",
    "design_ia": "",
    "designer_input": "",
    "reference_links": "",
    "uploaded_references": [],
    "reference_analysis": "",
    "design_prompts": [],
    "business_type": "",
    "business_industry": "",
    "target_audience": "",
    "design_system": "",
    "pdf_content": "",
    "extracted_requirements": "",
    "color_analysis": ""
}
for key, default in SESSION_STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default

class EnhancedWebsiteDesignInspiration:
    def __init__(self) -> None:
        """Initialize the EnhancedWebsiteDesignInspiration class with available API providers."""
        self.api_providers: Dict[str, Dict[str, Any]] = {
            "Groq": {
                "models": ["llama-3.3-70b-versatile", "llama3-8b-8192", "mixtral-8x7b-32768"],
                "client_class": Groq if groq else None,
                "available": groq is not None
            },
            "Anthropic Claude": {
                "models": ["claude-3-5-sonnet-20241022", "claude-3-haiku-20240307", "claude-3-opus-20240229"],
                "client_class": Anthropic if anthropic else None,
                "available": anthropic is not None
            },
            "Cohere": {
                "models": ["command-r-plus", "command-r", "command"],
                "client_class": CohereClient if cohere else None,
                "available": cohere is not None
            },
            "OpenAI": {
                "models": ["gpt-4o", "gpt-4-turbo-preview", "gpt-4", "gpt-3.5-turbo"],
                "client_class": OpenAI if openai else None,
                "available": openai is not None
            }
        }

    def get_api_key(self, provider: str, user_input_key: str = "") -> str:
        """Fetch API key from environment variable if available, else use user input."""
        env_var_map = {
            "Groq": "GROQ_API_KEY",
            "Anthropic Claude": "ANTHROPIC_API_KEY",
            "Cohere": "COHERE_API_KEY",
            "OpenAI": "OPENAI_API_KEY"
        }
        env_key = env_var_map.get(provider)
        if env_key and os.environ.get(env_key):
            return os.environ[env_key]
        return user_input_key

    def enhanced_pdf_extraction(self, uploaded_file) -> Dict[str, Any]:
        """
        Enhanced PDF extraction with intelligent content analysis.
        Args:
            uploaded_file: File-like object for the uploaded PDF.
        Returns:
            Dictionary with extracted PDF info and analysis.
        """
        try:
            pdf_info = {
                "filename": uploaded_file.name,
                "size_mb": round(uploaded_file.size / 1024 / 1024, 2),
                "extracted_text": "",
                "page_count": 0,
                "quality_score": 0,
                "content_analysis": {}
            }

            # Try multiple extraction methods
            extracted_text = ""
            
            if PdfReader:
                try:
                    reader = PdfReader(uploaded_file)
                    pdf_info["page_count"] = len(reader.pages)
                    
                    for page_num, page in enumerate(reader.pages):
                        page_text = page.extract_text()
                        if page_text.strip():
                            extracted_text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                    
                    pdf_info["extraction_method"] = "PyPDF"
                    
                except Exception as e:
                    st.warning(f"PyPDF extraction failed: {str(e)}")
            
            # Fallback to PyMuPDF if PyPDF fails or no text extracted
            if not extracted_text.strip() and fitz:
                try:
                    uploaded_file.seek(0)  # Reset file pointer
                    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
                    pdf_info["page_count"] = doc.page_count
                    
                    for page_num in range(doc.page_count):
                        page = doc[page_num]
                        page_text = page.get_text()
                        if page_text.strip():
                            extracted_text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                    
                    doc.close()
                    pdf_info["extraction_method"] = "PyMuPDF"
                    
                except Exception as e:
                    st.warning(f"PyMuPDF extraction failed: {str(e)}")

            # Clean and analyze extracted text
            if extracted_text.strip():
                # Clean the text
                cleaned_text = self.clean_extracted_text(extracted_text)
                pdf_info["extracted_text"] = cleaned_text
                
                # Analyze content quality
                pdf_info["quality_score"] = self.analyze_text_quality(cleaned_text)
                pdf_info["content_analysis"] = self.analyze_pdf_content(cleaned_text)
                
                return pdf_info
            else:
                pdf_info["error"] = "No text could be extracted from the PDF"
                return pdf_info
                
        except Exception as e:
            return {"error": f"Error processing PDF: {str(e)}"}

    def clean_extracted_text(self, text: str) -> str:
        """
        Clean and normalize extracted PDF text.
        Args:
            text: Raw extracted text.
        Returns:
            Cleaned text string.
        """
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        # Remove common PDF artifacts
        text = re.sub(r'Page \d+ of \d+', '', text)
        text = re.sub(r'--- Page \d+ ---', '\n\n', text)
        
        # Fix common OCR issues
        text = text.replace('ﬁ', 'fi').replace('ﬂ', 'fl')
        
        return text.strip()

    def analyze_text_quality(self, text: str) -> float:
        """
        Analyze the quality of extracted text.
        Args:
            text: Text to analyze.
        Returns:
            Quality score (0-1).
        """
        if not text:
            return 0.0
        
        # Basic quality metrics
        word_count = len(text.split())
        avg_word_length = sum(len(word) for word in text.split()) / word_count if word_count > 0 else 0
        
        # Check for garbled text (too many short "words" or numbers)
        short_words = [word for word in text.split() if len(word) <= 2]
        short_word_ratio = len(short_words) / word_count if word_count > 0 else 1
        
        # Calculate quality score (0-1)
        quality_score = min(1.0, max(0.0, 
            (avg_word_length / 5) * (1 - short_word_ratio) * min(1, word_count / 100)
        ))
        
        return round(quality_score, 2)

    def analyze_pdf_content(self, text: str) -> Dict[str, Any]:
        """
        Analyze PDF content for key information.
        Args:
            text: PDF text content.
        Returns:
            Dictionary with content analysis.
        """
        analysis = {
            "word_count": len(text.split()),
            "char_count": len(text),
            "has_requirements": False,
            "has_goals": False,
            "has_audience": False,
            "content_types": []
        }
        
        text_lower = text.lower()
        
        # Check for key content types
        if any(keyword in text_lower for keyword in ['requirement', 'must', 'should', 'need']):
            analysis["has_requirements"] = True
            analysis["content_types"].append("Requirements")
            
        if any(keyword in text_lower for keyword in ['goal', 'objective', 'aim', 'purpose']):
            analysis["has_goals"] = True
            analysis["content_types"].append("Goals")
            
        if any(keyword in text_lower for keyword in ['user', 'audience', 'customer', 'visitor']):
            analysis["has_audience"] = True
            analysis["content_types"].append("Audience Info")
            
        return analysis

    def call_ai_api(self, provider: str, api_key: str, model: str, messages: list, system_prompt: str = "", max_tokens: int = 1000) -> str:
        """
        Call the selected AI API provider with optimized token usage.
        Args:
            provider: AI provider name.
            api_key: API key for provider.
            model: Model name.
            messages: List of message dicts for the API.
            system_prompt: Optional system prompt string.
            max_tokens: Maximum tokens for response (default: 1000).
        Returns:
            API response as a string.
        """
        try:
            # Truncate inputs to save tokens
            if system_prompt:
                system_prompt = smart_truncate(system_prompt, 200)
            # Truncate user messages
            for msg in messages:
                if msg.get("content"):
                    msg["content"] = smart_truncate(msg["content"], 800)
            # --- Manual token tracking for input ---
            input_token_count = 0
            if system_prompt:
                input_token_count += estimate_tokens(system_prompt)
            for msg in messages:
                if msg.get("content"):
                    input_token_count += estimate_tokens(msg["content"])
            if provider == "Groq" and self.api_providers["Groq"]["available"]:
                try:
                    # Initialize Groq client with minimal parameters to avoid proxy issues
                    import os
                    # Clear any proxy environment variables that might interfere
                    env_backup = {}
                    for key in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']:
                        if key in os.environ:
                            env_backup[key] = os.environ[key]
                            del os.environ[key]
                    
                    try:
                        client = Groq(api_key=api_key)
                        groq_messages = []
                        if system_prompt:
                            groq_messages.append({"role": "system", "content": system_prompt})
                        groq_messages.extend(messages)
                        response = client.chat.completions.create(
                            model=model,
                            messages=groq_messages,
                            max_tokens=max_tokens,
                            temperature=0.7
                        )
                        # --- Debug print for Groq API response ---
                        print("Groq API response:", response)
                        if hasattr(response, 'usage') and response.usage is not None:
                            print("Groq API response.usage:", response.usage)
                            if hasattr(response.usage, 'total_tokens'):
                                print("Groq API response.usage.total_tokens:", response.usage.total_tokens)
                        # Track token usage from API if available
                        if hasattr(response, 'usage') and response.usage and hasattr(response.usage, 'total_tokens') and response.usage.total_tokens is not None:
                            token_tracker.add_usage(response.usage.total_tokens)
                        else:
                            # Use tiktoken-based estimate for both input and output
                            total_input = " ".join([m.get("content", "") for m in groq_messages])
                            input_tokens = estimate_tokens_tiktoken(total_input, model)
                            output_text = response.choices[0].message.content if response.choices and hasattr(response.choices[0].message, 'content') else ""
                            output_tokens = estimate_tokens_tiktoken(str(output_text or ""), model)
                            token_tracker.add_usage(input_tokens + output_tokens)
                        # --- Set status dot: green only if response is not None ---
                        if response is not None:
                            st.session_state['token_tracker_status'] = 'ok'
                        else:
                            st.session_state['token_tracker_status'] = 'fail'
                        return response.choices[0].message.content
                    finally:
                        # Restore environment variables
                        for key, value in env_backup.items():
                            os.environ[key] = value
                except Exception as e:
                    st.session_state['token_tracker_status'] = 'fail'
                    return f"Groq API Error: {str(e)}"

            elif provider == "Anthropic Claude" and self.api_providers["Anthropic Claude"]["available"]:
                try:
                    client = Anthropic(api_key=api_key)
                    user_message = messages[-1]["content"] if messages else ""
                    if system_prompt:
                        user_message = f"{system_prompt}\n\n{user_message}"
                    response = client.messages.create(
                        model=model,
                        max_tokens=max_tokens,
                        messages=[{"role": "user", "content": user_message}]
                    )
                    # Track token usage from API if available
                    if hasattr(response, 'usage') and response.usage:
                        input_tokens = getattr(response.usage, 'input_tokens', 0) or 0
                        output_tokens = getattr(response.usage, 'output_tokens', 0) or 0
                        token_tracker.add_usage(input_tokens + output_tokens)
                    else:
                        # Manual fallback
                        token_tracker.add_usage(input_token_count)
                    st.session_state['token_tracker_status'] = 'ok'
                    return response.content[0].text
                except Exception as e:
                    st.session_state['token_tracker_status'] = 'fail'
                    return f"Anthropic API Error: {str(e)}"

            elif provider == "Cohere" and self.api_providers["Cohere"]["available"]:
                try:
                    client = CohereClient(api_key=api_key)
                    user_message = messages[-1]["content"] if messages else ""
                    if system_prompt:
                        user_message = f"{system_prompt}\n\n{user_message}"
                    response = client.generate(
                        model=model,
                        prompt=user_message,
                        max_tokens=max_tokens,
                        temperature=0.7
                    )
                    # Track token usage (estimate)
                    estimated_tokens = len(user_message.split()) + max_tokens
                    token_tracker.add_usage(estimated_tokens)
                    st.session_state['token_tracker_status'] = 'ok'
                    return response.generations[0].text
                except Exception as e:
                    st.session_state['token_tracker_status'] = 'fail'
                    return f"Cohere API Error: {str(e)}"

            elif provider == "OpenAI" and self.api_providers["OpenAI"]["available"]:
                try:
                    client = OpenAI(api_key=api_key)
                    openai_messages = []
                    if system_prompt:
                        openai_messages.append({"role": "system", "content": system_prompt})
                    openai_messages.extend(messages)
                    response = client.chat.completions.create(
                        model=model,
                        messages=openai_messages,
                        max_tokens=max_tokens,
                        temperature=0.7
                    )
                    # Track token usage from API if available
                    if hasattr(response, 'usage') and response.usage and hasattr(response.usage, 'total_tokens') and response.usage.total_tokens is not None:
                        token_tracker.add_usage(response.usage.total_tokens)
                    else:
                        # Manual fallback
                        token_tracker.add_usage(input_token_count)
                    st.session_state['token_tracker_status'] = 'ok'
                    return response.choices[0].message.content
                except Exception as e:
                    st.session_state['token_tracker_status'] = 'fail'
                    return f"OpenAI API Error: {str(e)}"
            else:
                # Manual fallback for unknown provider
                token_tracker.add_usage(input_token_count)
                st.session_state['token_tracker_status'] = 'fail'
                return f"Provider {provider} is not available."
        except Exception as e:
            st.session_state['token_tracker_status'] = 'fail'
            return f"General API Error ({provider}): {str(e)}"

    def extract_project_requirements(self, project_brief: str, provider: str, api_key: str, model: str) -> str:
        """
        Extract and structure key requirements from project brief.
        Args:
            project_brief: Project brief text.
            provider: AI provider name.
            api_key: API key for provider.
            model: Model name.
        Returns:
            Structured requirements as a string.
        """
        system_prompt = """Extract key requirements from project brief. Organize into:
🎯 Core Objectives (goals, metrics, problems)
👥 Target Audience (personas, needs, behaviors)  
⚙️ Functional Requirements (features, workflows)
🎨 Design Requirements (style, brand, accessibility)
📱 Technical Requirements (platform, performance)
🔍 Content Requirements (types, hierarchy, SEO)

Output structured format for design decisions."""

        messages = [{"role": "user", "content": f"Extract requirements from:\n\n{smart_truncate(project_brief, 600)}"}]
        return self.call_ai_api(provider, api_key, model, messages, system_prompt, TOKEN_LIMITS["requirements_extraction"])

    def generate_design_ia(self, project_brief: str, business_type: str, target_audience: str, extracted_requirements: str, provider: str, api_key: str, model: str) -> str:
        """
        Generate enhanced design-oriented Information Architecture.
        Args:
            project_brief: Project brief text.
            business_type: Business type/industry.
            target_audience: Target audience string.
            extracted_requirements: Structured requirements string.
            provider: AI provider name.
            api_key: API key for provider.
            model: Model name.
        Returns:
            Information Architecture as a string.
        """
        system_prompt = """Create design-focused Information Architecture. Include:
🏗️ Site Structure (navigation, hierarchy)
📱 Responsive Framework (mobile-first, touch patterns)
🎯 User Experience (journeys, conversion funnels)
🧩 Component Architecture (reusable elements)
♿ Accessibility (WCAG compliance, keyboard nav)
🚀 Performance (loading, optimization)

Focus on actionable decisions supporting project requirements."""

        context = f"""
Business: {business_type}
Audience: {target_audience}
Requirements: {smart_truncate(extracted_requirements, 600)}
"""

        messages = [{"role": "user", "content": f"Generate design-focused Information Architecture for:\n\n{context}"}]
        return self.call_ai_api(provider, api_key, model, messages, system_prompt, TOKEN_LIMITS["design_ia"])

    def enhanced_reference_analysis(self, reference_links: str, uploaded_files: list, designer_input: str, provider: str, api_key: str, model: str) -> str:
        """
        Enhanced analysis of designer references with AI insight.
        Args:
            reference_links: Reference URLs as a string.
            uploaded_files: List of file-like objects.
            designer_input: Designer's creative input.
            provider: AI provider name.
            api_key: API key for provider.
            model: Model name.
        Returns:
            Enhanced reference analysis as a string.
        """
        # First, do basic analysis
        basic_analysis = self.analyze_designer_references(reference_links, uploaded_files, designer_input)
        
        # Then enhance with AI analysis
        system_prompt = """Analyze design references for actionable insights:
🎨 Visual Patterns (colors, typography, layout)
🔍 UX/UI Insights (navigation, interactions, flows)
💡 Creative Opportunities (innovations, trends)
🎯 Implementation Guidance (feasibility, adaptations)

Provide specific insights for design prompt generation."""

        messages = [{"role": "user", "content": f"Analyze references for design insights:\n\n{smart_truncate(basic_analysis, 400)}"}]
        
        ai_analysis = self.call_ai_api(provider, api_key, model, messages, system_prompt, TOKEN_LIMITS["reference_analysis"])
        
        return f"{basic_analysis}\n\n## AI Design Analysis\n{ai_analysis}"

    def analyze_designer_references(self, reference_links: str, uploaded_files: list, designer_input: str) -> str:
        """
        Basic analysis of designer references and creative input.
        Args:
            reference_links: Reference URLs as a string.
            uploaded_files: List of file-like objects.
            designer_input: Designer's creative input.
        Returns:
            Analysis string.
        """
        analysis = "## Designer Reference Analysis\n\n"
        
        # Analyze reference links
        if reference_links.strip():
            analysis += "### Reference Links Insights:\n"
            urls = [url.strip() for url in reference_links.split('\n') if url.strip() and url.startswith('http')]
            for i, url in enumerate(urls[:3], 1):
                analysis += f"- **Reference {i}:** {url}\n"
            analysis += "\n"
        
        # Enhanced file analysis
        if uploaded_files:
            analysis += "### Uploaded References Analysis:\n"
            color_palettes = []
            
            for file in uploaded_files:
                # Check if file has type attribute and is an image
                try:
                    file_type = getattr(file, 'type', '')
                    file_name = getattr(file, 'name', 'Unknown file')
                    
                    # Check if it's an image file by type or file extension
                    is_image = False
                    if file_type and file_type.startswith('image/'):
                        is_image = True
                    elif hasattr(file, 'name') and file.name:
                        # Check by file extension
                        image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp')
                        is_image = file.name.lower().endswith(image_extensions)
                    
                    if is_image:
                        try:
                            if Image and np and KMeans:
                                img = Image.open(file)
                                if img.mode != 'RGB':
                                    img = img.convert('RGB')
                                img.thumbnail((300, 300), Image.Resampling.LANCZOS)
                                
                                # Enhanced color analysis
                                img_array = np.array(img)
                                pixels = img_array.reshape(-1, 3)
                                
                                # Extract more colors for better analysis
                                kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
                                kmeans.fit(pixels)
                                colors = kmeans.cluster_centers_.astype(int)
                                
                                color_palette = []
                                for color in colors:
                                    hex_color = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
                                    color_palette.append(hex_color)
                                
                                color_palettes.extend(color_palette)
                                
                                # Analyze image characteristics
                                brightness = np.mean(img_array)
                                contrast = np.std(img_array)
                                
                                analysis += f"- **{file_name}:**\n"
                                analysis += f"  - Dominant colors: {', '.join(color_palette)}\n"
                                analysis += f"  - Brightness level: {'High' if brightness > 150 else 'Medium' if brightness > 100 else 'Low'}\n"
                                analysis += f"  - Contrast level: {'High' if contrast > 50 else 'Medium' if contrast > 30 else 'Low'}\n"
                                
                            else:
                                analysis += f"- **{file_name}:** Image reference uploaded (color analysis unavailable)\n"
                        except Exception as e:
                            analysis += f"- **{file_name}:** Image reference uploaded (analysis failed: {str(e)})\n"
                    else:
                        analysis += f"- **{file_name}:** File reference uploaded\n"
                except Exception as e:
                    # Handle any errors in file processing
                    file_name = getattr(file, 'name', 'Unknown file')
                    analysis += f"- **{file_name}:** File processing error: {str(e)}\n"
            
            # Store color analysis in session state
            if color_palettes:
                st.session_state.color_analysis = color_palettes
            
            analysis += "\n"
        
        # Enhanced creative input analysis
        if designer_input.strip():
            analysis += f"### Creative Input Analysis:\n"
            analysis += f"**Designer Vision:** {designer_input}\n"
            
            # Extract keywords for mood and style
            input_lower = designer_input.lower()
            mood_keywords = []
            
            mood_mapping = {
                'modern': ['modern', 'contemporary', 'current', 'latest'],
                'minimalist': ['minimal', 'clean', 'simple', 'sparse'],
                'bold': ['bold', 'strong', 'powerful', 'dramatic'],
                'elegant': ['elegant', 'sophisticated', 'refined', 'graceful'],
                'playful': ['playful', 'fun', 'cheerful', 'lively'],
                'professional': ['professional', 'corporate', 'business', 'formal']
            }
            
            for mood, keywords in mood_mapping.items():
                if any(keyword in input_lower for keyword in keywords):
                    mood_keywords.append(mood)
            
            if mood_keywords:
                analysis += f"**Detected Mood/Style:** {', '.join(mood_keywords)}\n"
            
            analysis += "\n"
        
        return analysis

    def generate_enhanced_design_prompts(self, design_ia: str, reference_analysis: str, extracted_requirements: str, business_type: str, target_audience: str, provider: str, api_key: str, model: str) -> list:
        """
        Generate 5 context-rich, visually inspirational prompts for designers and AI image generation.
        Args:
            design_ia: Information Architecture string.
            reference_analysis: Enhanced reference analysis string.
            extracted_requirements: Structured requirements string.
            business_type: Business type/industry.
            target_audience: Target audience string.
            provider: AI provider name.
            api_key: API key for provider.
            model: Model name.
        Returns:
            List of 5 prompt strings.
        """
        system_prompt = f"""You are a master creative strategist and prompt engineer. Generate 5 distinct, highly contextual and visually inspirational prompts for designers and AI image generation platforms. Each prompt must:
- Deeply integrate the provided project requirements, business type, target audience, and creative analysis
- Reference specific elements from the requirements and creative references
- Be visually rich, evocative, and actionable for both design ideation and AI art
- Include style, color, composition, and mood details from the analysis
- Be immediately usable for DALL-E, ChatGPT, LM Arena, Ideogram, Stable Diffusion, or as creative direction for designers
- Use language that inspires creativity, but is always grounded in the actual project context

**PROMPT GENERATION RULES:**
1. Each prompt must reference specific elements from the requirements and analysis
2. Incorporate actual visual needs, creative objectives, and design challenges
3. Include style, color, and composition details from the analysis
4. Target the exact project type, business industry, and audience provided
5. Use evocative, inspirational language to spark designer creativity
6. Be immediately usable for design inspiration, moodboards, or creative briefs, as well as AI image generation

**CREATE THESE 5 DISTINCT STYLES:**

**PROMPT 1: CONTEXTUAL MINIMALIST**
- Clean, sophisticated visual composition that serves the identified project needs
- Incorporates actual visual hierarchy from the requirements
- Uses specific color insights from reference analysis
- Addresses the target audience preferences
- Focuses on core creative objectives

**PROMPT 2: HERITAGE-INSPIRED AESTHETIC**
- Vintage/retro visual style tailored to the project type and business industry
- Incorporates brand personality from requirements
- References specific visual elements from uploaded references
- Balances nostalgia with modern visual appeal

**PROMPT 3: ADVANCED TECHNOLOGY VISUAL**
- Cutting-edge visual design that serves specific creative requirements
- Incorporates actual visual workflow needs from the analysis
- Uses sophisticated visual patterns for the target audience
- Addresses technical visual requirements and constraints

**PROMPT 4: CONVERSION-OPTIMIZED VISUAL**
- Visual design specifically optimized for the project goals
- Incorporates actual visual journey from the requirements
- Uses persuasive visual principles for the target audience
- Focuses on specific creative objectives from requirements

**PROMPT 5: INDUSTRY-COMPLIANT PROFESSIONAL VISUAL**
- Enterprise-grade visual design that meets specific industry standards
- Incorporates actual visual accessibility requirements from the analysis
- Addresses specific professional visual needs of the target audience
- Uses corporate visual patterns appropriate for the project context
- Features professional visual hierarchy based on actual content requirements
- Integrates trust-building visual elements specific to the industry
- Uses sophisticated, industry-appropriate color psychology

Each prompt should be 80-150 words, visually rich, actionable for designers, and clearly separated by '=== PROMPT X ===' markers."""

        context = f"""
Business: {business_type}
Audience: {target_audience}
Requirements: {smart_truncate(extracted_requirements, 600)}
"""

        messages = [{"role": "user", "content": f"Generate 5 enhanced design prompts:\n\n{context}"}]
        
        response = self.call_ai_api(provider, api_key, model, messages, system_prompt, TOKEN_LIMITS["prompt_generation"])
        
        # Enhanced prompt parsing
        prompts = response.split("=== PROMPT")
        processed_prompts = []
        
        for prompt in prompts:
            if prompt.strip():
                clean_prompt = prompt.strip()
                # Remove prompt number and clean formatting
                lines = clean_prompt.split('\n')
                if len(lines) > 1:
                    first_line = lines[0].strip()
                    if any(char in first_line for char in ['1', '2', '3', '4', '5', '===', 'X']) and len(first_line) < 30:
                        clean_prompt = '\n'.join(lines[1:]).strip()
                
                # Additional cleaning
                clean_prompt = re.sub(r'^[^\w]*', '', clean_prompt)
                clean_prompt = re.sub(r'\s+', ' ', clean_prompt)
                
                if clean_prompt and len(clean_prompt) > 50:
                    processed_prompts.append(clean_prompt)
        
        # Enhanced fallback prompts with context
        fallback_prompts = [
            f"Contextual minimalist {business_type} visual composition for {target_audience}, clean sophisticated design addressing specific project needs, sophisticated color palette, modern visual elements, strategic composition, professional photography style, 4K quality, photorealistic rendering",
            f"Heritage-inspired {business_type} visual aesthetic combining vintage style with modern appeal, nostalgic visual elements, bold composition, warm color schemes, classic patterns, engaging visual storytelling, detailed illustration style, artistic rendering",
            f"Advanced technology {business_type} visual with cutting-edge design, sophisticated visual workflows, dark theme with accent colors, glowing visual elements, gradient overlays, futuristic visual patterns, ultra-modern aesthetic, digital art style",
            f"Conversion-optimized {business_type} visual design focused on visual engagement, strategic composition for {target_audience}, persuasive visual hierarchy, trust-building visual elements, clear visual focus, vibrant yet professional color scheme, compelling imagery",
            f"Industry-compliant professional {business_type} visual meeting enterprise standards, professional visual accessibility, corporate visual hierarchy for {target_audience}, high contrast ratios, professional composition, professional color psychology, trustworthy aesthetic, regulatory compliance focus, business photography style"
        ]
        
        while len(processed_prompts) < 5:
            processed_prompts.append(fallback_prompts[len(processed_prompts)])
        
        return processed_prompts[:5]

    def create_platform_urls(self, prompt: str) -> Dict[str, str]:
        """
        Generate URLs for AI image generation platforms.
        Args:
            prompt: The prompt string to encode in URLs.
        Returns:
            Dictionary mapping platform names to URLs.
        """
        encoded_prompt = urllib.parse.quote_plus(prompt[:800])
        
        return {
            "chatgpt": f"https://chat.openai.com/?q={encoded_prompt}",
            "dalle": f"https://chat.openai.com/?q={encoded_prompt}",
            "lmarena": f"https://lmarena.ai/?prompt={encoded_prompt}",
            "ideogram": f"https://ideogram.ai/?prompt={encoded_prompt}",
            "stable_diffusion": f"https://stability.ai/?prompt={encoded_prompt}",
            "leonardo": f"https://leonardo.ai/?prompt={encoded_prompt}"
        }

    @staticmethod
    def display_pdf_analysis(pdf_info: Dict[str, Any]) -> None:
        """
        Display PDF analysis results in the UI.
        Args:
            pdf_info: Dictionary with PDF analysis results.
        """
        st.markdown(f"**File:** {pdf_info.get('filename', 'N/A')}  ")
        st.markdown(f"**Size:** {pdf_info.get('size_mb', 0)} MB  ")
        st.markdown(f"**Pages:** {pdf_info.get('page_count', 0)}  ")
        st.markdown(f"**Extraction Method:** {pdf_info.get('extraction_method', 'N/A')}  ")
        st.markdown(f"**Quality Score:** {pdf_info.get('quality_score', 0)}  ")
        if pdf_info.get('content_analysis'):
            st.markdown(f"**Content Types:** {', '.join(pdf_info['content_analysis'].get('content_types', []))}")
        if pdf_info.get('extracted_text'):
            st.markdown("---")
            st.markdown(f"<div style='max-height:180px; overflow:auto; background:rgba(255,255,255,0.04); border-radius:8px; padding:10px; color:#ede9fe;'>"
                        f"<pre style='white-space:pre-wrap; word-break:break-word; font-size:0.98em;'>{pdf_info['extracted_text'][:1200]}{'...' if len(pdf_info['extracted_text']) > 1200 else ''}</pre></div>", unsafe_allow_html=True)

    @staticmethod
    def check_and_store_api_status(selected_provider: str, api_key: str) -> Any:
        """
        Check API status and store result in session state.
        Args:
            selected_provider: Name of the selected AI provider.
            api_key: API key for the provider.
        Returns:
            API status dictionary or None if error.
        """
        try:
            status = check_api_status(str(selected_provider), api_key)
            st.session_state[f"api_status_{selected_provider}"] = status
            return status
        except Exception as e:
            st.error(f"API status check failed: {e}")
            st.session_state[f"api_status_{selected_provider}"] = {"responsive": False, "error": str(e)}
            return None

    @staticmethod
    def display_api_status(selected_provider: str, api_key: str) -> None:
        """
        Display API status in the sidebar or main area.
        Args:
            selected_provider: Name of the selected AI provider.
            api_key: API key for the provider.
        """
        status_key = f"api_status_{selected_provider}"
        status = st.session_state.get(status_key)
        if not api_key or not selected_provider:
            st.markdown("<div class='api-status-box'><span>🔍 Enter your API key and select a provider to check status.</span></div>", unsafe_allow_html=True)
            return
        if not status:
            st.markdown("<div class='api-status-box'><span>🔍 Click 'Check API Status' to test connectivity</span></div>", unsafe_allow_html=True)
            return
        if status.get("responsive"):
            st.markdown(f"""
            <div class="api-status-box">
                <div class="status-success">
                    ✅ {selected_provider} API is responsive<br>
                    Response Time: {status['response_time']}ms
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="api-status-box">
                <div class="status-error">
                    ❌ {selected_provider} API issue<br>
                    Error: {status.get('error', 'Unknown error')}
                </div>
            </div>
            """, unsafe_allow_html=True)

    @staticmethod
    @st.cache_data(show_spinner="🔄 Processing PDF with enhanced analysis...")
    def cached_pdf_extraction(uploaded_file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Cached PDF extraction for performance.
        Args:
            uploaded_file_bytes: The bytes of the uploaded PDF file.
            filename: The name of the uploaded file.
        Returns:
            Dictionary with extracted PDF info.
        """
        # This function should be called with uploaded_file.read() and uploaded_file.name
        # Reconstruct a file-like object from bytes
        from io import BytesIO
        file_obj = BytesIO(uploaded_file_bytes)
        # Use the existing enhanced_pdf_extraction logic
        dashboard = EnhancedWebsiteDesignInspiration()
        # Simulate a file-like object with a name attribute
        file_obj.name = filename
        return dashboard.enhanced_pdf_extraction(file_obj)

    @staticmethod
    @st.cache_data(show_spinner="🎨 Performing enhanced image style analysis with AI insights...")
    def cached_reference_analysis(
        reference_links: str,
        uploaded_files_data: list,
        designer_input: str,
        provider: str,
        api_key: str,
        model: str
    ) -> str:
        """
        Cached reference analysis for performance.
        Args:
            reference_links: Reference URLs as a string.
            uploaded_files_data: List of (filename, bytes) tuples for uploaded files.
            designer_input: Designer's creative input.
            provider: AI provider name.
            api_key: API key for provider.
            model: Model name.
        Returns:
            Enhanced reference analysis as a string.
        """
        dashboard = EnhancedWebsiteDesignInspiration()
        # uploaded_files_data is a list of (filename, bytes) tuples
        # Reconstruct file-like objects
        from io import BytesIO
        files = []
        for fname, fbytes in uploaded_files_data:
            f = BytesIO(fbytes)
            f.name = fname
            files.append(f)
        return dashboard.enhanced_reference_analysis(reference_links, files, designer_input, provider, api_key, model)

def display_pdf_analysis(pdf_info: Dict[str, Any]) -> None:
    """Display comprehensive PDF analysis results (deprecated, use class method)."""
    if "error" in pdf_info:
        st.error(f"❌ {pdf_info['error']}")
        return
    
    # PDF Info Cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📄 Pages", pdf_info.get("page_count", 0))
    with col2:
        st.metric("📊 Size", f"{pdf_info.get('size_mb', 0)} MB")
    with col3:
        quality_score = pdf_info.get("quality_score", 0)
        st.metric("✅ Quality", f"{quality_score:.1%}")
    with col4:
        word_count = pdf_info.get("content_analysis", {}).get("word_count", 0)
        st.metric("📝 Words", word_count)
    
    # Content Analysis
    content_analysis = pdf_info.get("content_analysis", {})
    if content_analysis.get("content_types"):
        st.success(f"🔍 Detected: {', '.join(content_analysis['content_types'])}")
    
    # Quality warnings
    if quality_score < 0.5:
        st.warning("⚠️ Low text quality detected. Please review extracted content.")
    elif quality_score < 0.7:
        st.info("ℹ️ Moderate text quality. Some manual review may be needed.")

# Example error handling for file uploads
try:
    # File upload logic (e.g., PDF/image upload)
    pass  # Replace with actual logic
except Exception as e:
    st.error(f"File upload failed: {e}")

# Example error handling for API calls
try:
    # API call logic (e.g., call_ai_api)
    pass  # Replace with actual logic
except Exception as e:
    st.error(f"API call failed: {e}")

# Accessibility: Ensure all images have alt text and color contrast is sufficient in CSS
# (Already included in previous CSS and HTML updates)

# Add docstrings to main functions (example for main)
def main():
    display_token_tracker_widget()  # Must be first Streamlit call after set_page_config
    global token_tracker
    dashboard = EnhancedWebsiteDesignInspiration()

    # Production-Optimized CSS with Enhanced UX
    st.markdown("""
    <style>
    /* Production-Level Component Styles */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: clamp(20px, 4vw, 40px);
        border-radius: var(--border-radius-xl);
        color: white;
        text-align: center;
        margin-bottom: clamp(20px, 4vw, 40px);
        box-shadow: var(--shadow-xl);
        border: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(20px);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(45deg, transparent 30%, rgba(255,255,255,0.1) 50%, transparent 70%);
        animation: shimmer 3s infinite;
    }
    
    @keyframes shimmer {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }
    
    .main-header h1 {
        margin: 0;
        font-size: clamp(1.8rem, 4vw, 2.5rem);
        font-weight: 700;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        position: relative;
        z-index: 1;
    }
    
    .main-header h3 {
        margin: 10px 0;
        font-size: clamp(1rem, 2.5vw, 1.3rem);
        font-weight: 500;
        opacity: 0.95;
        position: relative;
        z-index: 1;
    }
    
    .phase-container {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.08), rgba(255, 255, 255, 0.02));
        padding: clamp(20px, 3vw, 30px);
        border-radius: var(--border-radius-xl);
        margin: clamp(15px, 3vw, 25px) 0;
        border-left: 6px solid var(--color-accent);
        box-shadow: var(--shadow-lg);
        color: var(--color-text-dark);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .phase-container:hover {
        transform: translateY(-2px);
        box-shadow: var(--shadow-xl);
    }
    
    .phase-number {
        background: linear-gradient(45deg, var(--color-accent), var(--color-accent-hover));
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        margin-right: 15px;
        display: inline-block;
        box-shadow: var(--shadow-md);
        position: relative;
        overflow: hidden;
    }
    
    .phase-number::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        transition: left 0.6s;
    }
    
    .phase-container:hover .phase-number::before {
        left: 100%;
    }
    
    .enhanced-prompt-card {
        background: linear-gradient(145deg, rgba(34, 197, 94, 0.12), rgba(34, 197, 94, 0.05));
        padding: clamp(20px, 3vw, 25px);
        border-radius: var(--border-radius-lg);
        margin: clamp(15px, 3vw, 20px) 0;
        border: 2px solid var(--color-success);
        position: relative;
        overflow: hidden;
        color: var(--color-text-dark);
        box-shadow: var(--shadow-lg);
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .enhanced-prompt-card:hover {
        transform: translateY(-3px);
        box-shadow: var(--shadow-xl);
    }
    
    .enhanced-prompt-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, var(--color-success), #22c55e, #4ade80);
    }
    
    .pdf-analysis-box {
        background: linear-gradient(145deg, rgba(59, 130, 246, 0.12), rgba(59, 130, 246, 0.05));
        padding: clamp(20px, 3vw, 25px);
        border-radius: var(--border-radius-lg);
        margin: clamp(15px, 3vw, 20px) 0;
        border-left: 5px solid var(--color-info);
        color: var(--color-text-dark);
        box-shadow: var(--shadow-lg);
        backdrop-filter: blur(10px);
    }
    
    .requirements-box {
        background: linear-gradient(145deg, rgba(236, 72, 153, 0.12), rgba(236, 72, 153, 0.05));
        padding: clamp(20px, 3vw, 25px);
        border-radius: var(--border-radius-lg);
        margin: clamp(15px, 3vw, 20px) 0;
        border-left: 5px solid #ec4899;
        color: var(--color-text-dark);
        box-shadow: var(--shadow-lg);
        backdrop-filter: blur(10px);
    }
    
    /* Enhanced Button System */
    .platform-button {
        display: inline-block;
        padding: clamp(10px, 2vw, 12px) clamp(16px, 3vw, 20px);
        background: linear-gradient(45deg, var(--color-accent), var(--color-accent-hover));
        color: white;
        text-decoration: none;
        border-radius: var(--border-radius);
        margin: 6px;
        font-weight: 600;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: var(--shadow-md);
        border: 1px solid rgba(255,255,255,0.1);
        position: relative;
        overflow: hidden;
        min-height: 44px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
    }
    
    .platform-button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }
    
    .platform-button:hover {
        background: linear-gradient(45deg, var(--color-accent-hover), var(--color-accent));
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
        color: white;
        text-decoration: none;
    }
    
    .platform-button:hover::before {
        left: 100%;
    }
    
    .platform-button:active {
        transform: translateY(0);
    }
    
    /* Special Platform Button Styling */
    .chatgpt-button {
        background: linear-gradient(45deg, #10a37f, #1a7f64) !important;
        border: 2px solid #10a37f !important;
        box-shadow: 0 4px 15px rgba(16, 163, 127, 0.4) !important;
    }
    
    .chatgpt-button:hover {
        background: linear-gradient(45deg, #0d8a6b, #156b52) !important;
        box-shadow: 0 8px 25px rgba(16, 163, 127, 0.6) !important;
    }
    
    .lmarena-button {
        background: linear-gradient(45deg, #7c3aed, #6d28d9) !important;
        border: 2px solid #7c3aed !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4) !important;
    }
    
    .lmarena-button:hover {
        background: linear-gradient(45deg, #6d28d9, #5b21b6) !important;
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.6) !important;
    }
    
    .dalle-button {
        background: linear-gradient(45deg, #fbbf24, #f59e42) !important;
        border: 2px solid #fbbf24 !important;
        color: #232336 !important;
    }
    
    .dalle-button:hover {
        background: linear-gradient(45deg, #f59e42, #fbbf24) !important;
        color: #232336 !important;
    }
    
    .ideogram-button {
        background: linear-gradient(45deg, #818cf8, #f472b6) !important;
        border: 2px solid #818cf8 !important;
        color: #fff !important;
    }
    
    .ideogram-button:hover {
        background: linear-gradient(45deg, #f472b6, #818cf8) !important;
        color: #fff !important;
    }
    
    .stable-button {
        background: linear-gradient(45deg, #64748b, #334155) !important;
        border: 2px solid #64748b !important;
        color: #fff !important;
    }
    
    .stable-button:hover {
        background: linear-gradient(45deg, #334155, #64748b) !important;
        color: #fff !important;
    }
    
    /* Enhanced Status Components */
    .sidebar-header {
        background: linear-gradient(135deg, var(--color-accent), var(--color-accent-hover));
        padding: clamp(15px, 2.5vw, 20px);
        border-radius: var(--border-radius-lg);
        color: white;
        text-align: center;
        margin-bottom: clamp(15px, 2.5vw, 20px);
        box-shadow: var(--shadow-lg);
        position: relative;
        overflow: hidden;
    }
    
    .sidebar-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(45deg, transparent 30%, rgba(255,255,255,0.1) 50%, transparent 70%);
        animation: shimmer 4s infinite;
    }
    
    .status-success {
        background: linear-gradient(145deg, rgba(34, 197, 94, 0.15), rgba(34, 197, 94, 0.05));
        padding: clamp(12px, 2vw, 15px);
        border-radius: var(--border-radius);
        border-left: 4px solid var(--color-success);
        color: var(--color-text-dark);
        margin: clamp(8px, 1.5vw, 10px) 0;
        box-shadow: var(--shadow-sm);
    }
    
    .status-error {
        background: linear-gradient(145deg, rgba(239, 68, 68, 0.15), rgba(239, 68, 68, 0.05));
        padding: clamp(12px, 2vw, 15px);
        border-radius: var(--border-radius);
        border-left: 4px solid var(--color-error);
        color: var(--color-text-dark);
        margin: clamp(8px, 1.5vw, 10px) 0;
        box-shadow: var(--shadow-sm);
    }
    
    .status-info {
        background: linear-gradient(145deg, rgba(59, 130, 246, 0.15), rgba(59, 130, 246, 0.05));
        padding: clamp(12px, 2vw, 15px);
        border-radius: var(--border-radius);
        border-left: 4px solid var(--color-info);
        color: var(--color-text-dark);
        margin: clamp(8px, 1.5vw, 10px) 0;
        box-shadow: var(--shadow-sm);
    }
    
    .download-section {
        background: linear-gradient(145deg, rgba(168, 85, 247, 0.12), rgba(168, 85, 247, 0.05));
        padding: clamp(20px, 3vw, 25px);
        border-radius: var(--border-radius-lg);
        margin: clamp(20px, 3vw, 25px) 0;
        border: 2px solid #a855f7;
        box-shadow: var(--shadow-lg);
        backdrop-filter: blur(10px);
    }
    
    .footer {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
        padding: clamp(20px, 3vw, 30px);
        border-radius: var(--border-radius-xl);
        text-align: center;
        color: var(--color-text-dark);
        margin-top: clamp(30px, 4vw, 40px);
        border: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
    }
    
    .copyright {
        font-size: clamp(10px, 1.5vw, 12px);
        opacity: 0.7;
        margin-top: clamp(10px, 2vw, 15px);
        padding-top: clamp(10px, 2vw, 15px);
        border-top: 1px solid rgba(255,255,255,0.1);
    }
    
    .api-status-box {
        background: var(--color-card-light);
        color: var(--color-text-light);
        border-radius: var(--border-radius);
        padding: clamp(15px, 2.5vw, 18px);
        margin: clamp(10px, 2vw, 12px) 0 clamp(15px, 2.5vw, 18px) 0;
        font-size: clamp(0.9rem, 2vw, 1.04rem);
        box-shadow: var(--shadow-sm);
        border: 1.5px solid #d1d5db;
        transition: all 0.3s ease;
    }
    
    @media (prefers-color-scheme: dark) {
      .api-status-box {
            background: var(--color-card-dark) !important;
            color: var(--color-text-dark) !important;
            border: 1.5px solid var(--color-border-dark);
      }
    }
    
    /* Enhanced Form Elements */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > select {
        border-radius: var(--border-radius) !important;
        border: 2px solid var(--color-border-dark) !important;
        transition: all 0.3s ease !important;
        font-size: clamp(14px, 2vw, 16px) !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus,
    .stSelectbox > div > div > select:focus {
        border-color: var(--color-accent) !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
    }
    
    /* Enhanced Loading States */
    .stSpinner > div {
        border-color: var(--color-accent) !important;
        border-top-color: transparent !important;
    }
    
    /* Enhanced Progress Indicators */
    .stProgress > div > div > div {
        background-color: var(--color-accent) !important;
    }
    
    /* Enhanced Alerts */
    .stAlert {
        border-radius: var(--border-radius) !important;
        border: none !important;
        box-shadow: var(--shadow-sm) !important;
    }
    
    /* Enhanced Metrics */
    .stMetric {
        background: var(--color-card-light) !important;
        border-radius: var(--border-radius) !important;
        padding: clamp(10px, 2vw, 15px) !important;
        box-shadow: var(--shadow-sm) !important;
        border: 1px solid var(--color-border-dark) !important;
    }
    
    @media (prefers-color-scheme: dark) {
        .stMetric {
            background: var(--color-card-dark) !important;
            border: 1px solid var(--color-border-dark) !important;
    }
    }
    
    /* Enhanced File Upload */
    .stFileUploader > div {
        border-radius: var(--border-radius) !important;
        border: 2px dashed var(--color-border-dark) !important;
        transition: all 0.3s ease !important;
    }
    
    .stFileUploader > div:hover {
        border-color: var(--color-accent) !important;
        background-color: rgba(99, 102, 241, 0.05) !important;
    }
    
    /* Enhanced Buttons */
    .stButton > button {
        border-radius: var(--border-radius) !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: var(--shadow-sm) !important;
        min-height: 44px !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: var(--shadow-md) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }
    
    /* Enhanced Expanders */
    .streamlit-expanderHeader {
        border-radius: var(--border-radius) !important;
        background: var(--color-card-light) !important;
        border: 1px solid var(--color-border-dark) !important;
        transition: all 0.3s ease !important;
    }
    
    @media (prefers-color-scheme: dark) {
        .streamlit-expanderHeader {
            background: var(--color-card-dark) !important;
        }
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(99, 102, 241, 0.05) !important;
    }
    
    /* Enhanced Tabs */
    .stTabs > div > div > div > div {
        border-radius: var(--border-radius) !important;
        background: var(--color-card-light) !important;
    }
    
    @media (prefers-color-scheme: dark) {
        .stTabs > div > div > div > div {
            background: var(--color-card-dark) !important;
        }
    }
    
    /* Enhanced Radio Buttons */
    .stRadio > div > div > div > label {
        border-radius: var(--border-radius) !important;
        padding: clamp(8px, 1.5vw, 12px) !important;
        transition: all 0.3s ease !important;
    }
    
    .stRadio > div > div > div > label:hover {
        background: rgba(99, 102, 241, 0.05) !important;
    }
    
    /* Enhanced Checkboxes */
    .stCheckbox > div > div > label {
        border-radius: var(--border-radius) !important;
        padding: clamp(8px, 1.5vw, 12px) !important;
        transition: all 0.3s ease !important;
    }
    
    .stCheckbox > div > div > label:hover {
        background: rgba(99, 102, 241, 0.05) !important;
    }
    
    /* Enhanced Download Buttons */
    .stDownloadButton > button {
        background: linear-gradient(45deg, var(--color-success), #22c55e) !important;
        border: none !important;
        color: white !important;
        border-radius: var(--border-radius) !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: var(--shadow-sm) !important;
    }
    
    .stDownloadButton > button:hover {
        background: linear-gradient(45deg, #22c55e, var(--color-success)) !important;
        transform: translateY(-1px) !important;
        box-shadow: var(--shadow-md) !important;
    }
    
    /* Enhanced Columns */
    .row-widget.stHorizontal {
        gap: clamp(10px, 2vw, 20px) !important;
    }
    
    /* Enhanced Spacing */
    .block-container {
        padding-top: clamp(20px, 3vw, 40px) !important;
        padding-bottom: clamp(20px, 3vw, 40px) !important;
        padding-left: clamp(10px, 2vw, 20px) !important;
        padding-right: clamp(10px, 2vw, 20px) !important;
    }
    
    /* Enhanced Sidebar */
    .css-1d391kg {
        padding: clamp(15px, 2.5vw, 25px) !important;
    }
    
    /* Enhanced Main Content */
    .main .block-container {
        max-width: 1200px !important;
        margin: 0 auto !important;
    }
    
    /* Enhanced Mobile Navigation */
    @media (max-width: 768px) {
        .stSidebar {
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            width: 100% !important;
            height: 100% !important;
            z-index: 1000 !important;
            transform: translateX(-100%) !important;
            transition: transform 0.3s ease !important;
    }
        
        .stSidebar[data-testid="stSidebar"] {
            transform: translateX(0) !important;
        }
    }
    
    /* Enhanced Focus States */
    *:focus {
        outline: 2px solid var(--color-accent) !important;
        outline-offset: 2px !important;
    }
    
    /* Enhanced Selection */
    ::selection {
        background: rgba(99, 102, 241, 0.3) !important;
        color: inherit !important;
    }
    
    /* Enhanced Scrollbars */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--color-card-light);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--color-accent);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--color-accent-hover);
    }
    
    @media (prefers-color-scheme: dark) {
        ::-webkit-scrollbar-track {
            background: var(--color-card-dark);
        }
    }
    </style>
    """, unsafe_allow_html=True)

    # Header Branding
    st.markdown(
        f"""
<div class='main-header' style='display: flex; align-items: center; justify-content: center; margin-bottom: 18px;'>
  <img src=\"data:image/png;base64,{base64.b64encode(open('logo2.png', 'rb').read()).decode()}\" style=\"height: 100px; margin-right: 28px;\" alt=\"Moshi Moshi Logo\">
  <div>
    <h2 style='margin:0; font-size:2.3rem;'>🎨 Inspira   by Moshi Moshi</h2>
    <div style='font-size:1.35rem; color:#ede9fe; font-weight:600; margin-top:6px;'>Context-aware AI image prompts for creative pros</div>
    <div style='font-size:1.12rem; color:#a5b4fc; margin-top:6px;'>Designed by Moshi Moshi</div>
    </div>
</div>
        """,
        unsafe_allow_html=True
    )

    # Sidebar configuration
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-header">
            <h3>⚙️ Configuration</h3>
            <p style="margin: 0; opacity: 0.9;">AI Provider & API Settings</p>
        </div>
        """, unsafe_allow_html=True)
        
        # API Provider Selection
        selected_provider = st.selectbox(
            "🤖 AI Provider",
            [provider for provider, info in dashboard.api_providers.items() if info["available"]],
            help="Select your preferred AI provider for prompt generation",
            key="selected_provider"  # <-- Added key
        )
        
        # Model Selection
        if selected_provider in dashboard.api_providers:
            models = dashboard.api_providers[selected_provider]["models"]
            selected_model = st.selectbox(
                "🧠 AI Model",
                models,
                help=f"Select the {selected_provider} model for generation",
                key="selected_model"  # <-- Added key
            )
        else:
            selected_model = ""

        # API Key Input with dynamic border color (only one input, Streamlit native)
        api_key_input = st.session_state.get("api_key_input_box", "")
        api_status_key = f"api_status_{selected_provider}"
        api_status = st.session_state.get(api_status_key)
        if not api_key_input:
            border_color = "#d1d5db"  # default gray
        elif api_status and api_status.get("responsive"):
            border_color = "#22c55e"  # green
        elif api_status and api_status.get("responsive") is False:
            border_color = "#ef4444"  # red
        else:
            border_color = "#d1d5db"  # default gray
        st.markdown(f"""
        <style>
        /* Target the Streamlit text input for API key by its data-testid and order */
        [data-testid="stTextInput"] input#api_key_input_box {{
            border: 2.5px solid {border_color} !important;
            border-radius: 10px !important;
            background: #fff !important;
            color: #232336 !important;
            font-size: 1.08rem !important;
            transition: border-color 0.2s;
        }}
        @media (prefers-color-scheme: dark) {{
            [data-testid="stTextInput"] input#api_key_input_box {{
                background: #181824 !important;
                color: #f3f4f6 !important;
            }}
        }}
        </style>
        """, unsafe_allow_html=True)
        api_key_input = st.text_input(
            "🔑 API Key",
            value=api_key_input,
            type="password",
            help=f"Enter your {selected_provider} API key",
            key="api_key_input_box",
            label_visibility="visible",
            placeholder="Enter your API key here..."
        )
        # Use centralized API key logic
        api_key = dashboard.get_api_key(str(selected_provider or ""), api_key_input)
        if api_key and api_key != api_key_input:
            st.info(f"Using {selected_provider} API key from environment variable.")

        # Get API Now link
        st.markdown(f"""
        <div style="text-align: center; margin-top: 5px;">
            <a href="https://console.groq.com/keys" target="_blank" style="font-size: 12px; color: #667eea; text-decoration: underline; opacity: 0.8;">
                Get API Now
            </a>
        </div>
        """, unsafe_allow_html=True)

        # Add helper functions for API status

        # API Status Check
        if st.button("🔍 Check API Status", disabled=not api_key):
            if selected_provider:
                with st.spinner("Testing API connectivity..."):
                    dashboard.check_and_store_api_status(selected_provider, api_key)
                    st.rerun()
            else:
                st.warning("Please select an AI provider.")
        else:
            st.warning(f"Please enter your {selected_provider} API key to test responsiveness.")

        st.markdown("---")
        st.markdown("""
        <div class="api-status-box">
            <div class="status-info">
                <h4 style='margin-top:0;'>📊 Token Usage</h4>
            </div>
        </div>
        """, unsafe_allow_html=True)
        # --- Minimal Groq API status dot in sidebar ---
        api_key = st.session_state.get("api_key_input_box", "")
        if api_key:
            groq_connected = groq_api_status(api_key)
        else:
            groq_connected = False
        status_dot = '<span style="font-size:1.2em;vertical-align:middle;">🟢</span>' if groq_connected else '<span style="font-size:1.2em;vertical-align:middle;">🔴</span>'
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:8px;margin-bottom:2px;'>
            {status_dot}
            <span>Groq API status</span>
        </div>
        """, unsafe_allow_html=True)

        # --- Groq token usage for test call ---
        def groq_token_usage(api_key: str) -> int:
            try:
                import groq
                from groq import Groq
                client = Groq(api_key=api_key)
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": "ping"}],
                    max_tokens=1
                )
                # Try to get token usage from response
                if hasattr(response, 'usage') and response.usage and hasattr(response.usage, 'total_tokens') and response.usage.total_tokens is not None:
                    return response.usage.total_tokens
                # Fallback: estimate using tiktoken
                try:
                    import tiktoken
                    encoding = tiktoken.encoding_for_model("llama-3.3-70b-versatile")
                    return len(encoding.encode("ping"))
                except Exception:
                    return len("ping") // 4
            except Exception as e:
                print("Groq token usage check failed:", e)
                return 0
        if api_key:
            tokens_used = groq_token_usage(api_key)
        else:
            tokens_used = 0
        st.markdown(f"""
        <div style='font-size:0.95em;margin-left:1.7em;'>
            <b>Tokens for test call:</b> {tokens_used}
        </div>
        """, unsafe_allow_html=True)

        # --- Token tracker stats (live session usage) ---
        st.markdown(f"""
        <div style='font-size:0.95em;margin-left:1.7em;'>
            <b>Tokens used (this session):</b> {token_tracker.total_tokens_used:,}<br>
            API calls: {token_tracker.api_calls}<br>
            Avg tokens/call: {token_tracker.get_usage_stats()['avg_tokens_per_call']:.0f}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div class="status-success">
            <h4>🚀 v4.0 Enhancements</h4>
            ✅ Context-Aware Image Prompts<br>
            ✅ Enhanced PDF Processing<br>
            ✅ Image Requirement Analysis<br>
            ✅ Professional Image Optimization<br>
            ✅ Token Usage Optimization
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("""
        <div class="status-info">
            <h4>📋 Process Flow</h4>
            1. Upload/Enter image project details<br>
            2. AI extracts image requirements<br>
            3. Generate contextual visual analysis<br>
            4. Enhanced image style analysis<br>
            5. Context-aware image prompts<br>
            6. Professional image optimization
        </div>
        """, unsafe_allow_html=True)

        if st.button("🗑️ Clear All"):
            for key in SESSION_STATE_DEFAULTS.keys():
                st.session_state[key] = SESSION_STATE_DEFAULTS[key]
            # Reset token tracker
            token_tracker = TokenTracker()
            st.rerun()
        
        # Add token reset button
        if st.button("🔄 Reset Token Usage"):
            token_tracker = TokenTracker()
            st.success("✅ Token usage reset!")
            st.rerun()

        # Add prompt enhancers to the UI
        st.markdown("<div style='margin-top:18px;'><b>Prompt Enhancers</b></div>", unsafe_allow_html=True)
        # Preset buttons
        preset_col1, preset_col2 = st.columns(2)
        with preset_col1:
            if st.button("✨ Inspire Me"):
                for k, v in ENHANCER_PRESETS["Inspire Me"].items():
                    st.session_state[f"enhancer_{k}"] = v
            if st.button("💼 Ultra-Professional"):
                for k, v in ENHANCER_PRESETS["Ultra-Professional"].items():
                    st.session_state[f"enhancer_{k}"] = v
        with preset_col2:
            if st.button("🧪 Experimental"):
                for k, v in ENHANCER_PRESETS["Experimental"].items():
                    st.session_state[f"enhancer_{k}"] = v
            if st.button("⚪ Minimalist"):
                for k, v in ENHANCER_PRESETS["Minimalist"].items():
                    st.session_state[f"enhancer_{k}"] = v

        # Individual enhancer checkboxes with tooltips
        enhancer_poetic = st.checkbox("Make it more poetic", value=st.session_state.get("enhancer_poetic", False), help=ENHANCER_TOOLTIPS["poetic"])
        enhancer_palette = st.checkbox("Add color palette suggestion", value=st.session_state.get("enhancer_palette", True), help=ENHANCER_TOOLTIPS["palette"])
        enhancer_tagline = st.checkbox("Suggest a tagline/headline", value=st.session_state.get("enhancer_tagline", True), help=ENHANCER_TOOLTIPS["tagline"])
        enhancer_hashtags = st.checkbox("Include moodboard hashtags", value=st.session_state.get("enhancer_hashtags", True), help=ENHANCER_TOOLTIPS["hashtags"])
        enhancer_metaphor = st.checkbox("Use visual metaphors", value=st.session_state.get("enhancer_metaphor", False), help=ENHANCER_TOOLTIPS["metaphor"])
        enhancers = {
            "poetic": enhancer_poetic,
            "palette": enhancer_palette,
            "tagline": enhancer_tagline,
            "hashtags": enhancer_hashtags,
            "metaphor": enhancer_metaphor
        }
        st.session_state["prompt_enhancers"] = enhancers

        st.markdown("---")
        st.markdown("""
        <div class="status-info">
            <h4>⚙️ Token Optimization</h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Token optimization settings
        token_mode = st.selectbox(
            "Token Usage Mode",
            ["Balanced", "Conservative", "Detailed"],
            help="Balanced: Good quality with moderate tokens. Conservative: Minimal tokens. Detailed: Full analysis."
        )
        
        if token_mode == "Conservative":
            st.info("🔒 Conservative mode: Minimal token usage, basic analysis")
        elif token_mode == "Detailed":
            st.warning("📊 Detailed mode: Full analysis, higher token usage")
        else:
            st.success("⚖️ Balanced mode: Optimal quality-to-token ratio")
        
        # Show current token limits
        st.caption("Current token limits:")
        st.caption(f"• Requirements: {TOKEN_LIMITS['requirements_extraction']}")
        st.caption(f"• Design IA: {TOKEN_LIMITS['design_ia']}")
        st.caption(f"• Reference Analysis: {TOKEN_LIMITS['reference_analysis']}")
        st.caption(f"• Prompt Generation: {TOKEN_LIMITS['prompt_generation']}")
        
        st.markdown("---")

    # API Status Indicator in Main Area
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        dashboard.display_api_status(str(selected_provider or ""), str(api_key or ""))

    # Phase 1: Enhanced Project Brief Input
    st.markdown("""
    <div class="phase-container">
        <h2><span class="phase-number">1</span>Image Project Brief & Visual Requirements Analysis</h2>
    </div>
    """, unsafe_allow_html=True)

    # Enhanced input method selection with mobile optimization
    input_method = st.radio(
        "Choose input method:",
        ["Text Input", "Enhanced PDF Upload"],
        horizontal=True,
        help="Select how you want to provide your image project brief - now with intelligent PDF processing"
    )

    # Mobile-responsive column layout
    col1, col2 = st.columns([2, 1])
    
    # Add mobile stack class for responsive behavior
    st.markdown("""
    <style>
    @media (max-width: 768px) {
        .mobile-responsive-layout {
            flex-direction: column !important;
        }
        .mobile-responsive-layout > * {
            width: 100% !important;
            margin-bottom: 15px !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    with col1:
        if input_method == "Text Input":
            project_brief = st.text_area(
                "Image Project Description",
                value=st.session_state.project_brief,
                height=150,
                placeholder="Describe the image you want to create, its purpose, style preferences, key visual elements, target audience, and any specific requirements..."
            )
            st.session_state.project_brief = project_brief
        elif input_method == "Enhanced PDF Upload":
            uploaded_pdf = st.file_uploader(
                "Upload Image Project Brief PDF",
                type=["pdf"],
                help="Upload a PDF with enhanced processing - automatic quality analysis and requirement extraction"
            )
            if uploaded_pdf is not None:
                with st.spinner("🔄 Processing PDF with enhanced analysis..."):
                    try:
                        # Use cached extraction for performance
                        pdf_info = dashboard.cached_pdf_extraction(uploaded_pdf.read(), uploaded_pdf.name)
                        if "error" not in pdf_info:
                            st.success("✅ PDF processed with enhanced analysis!")
                            st.markdown('<div class="pdf-analysis-box">', unsafe_allow_html=True)
                            st.subheader("📊 PDF Analysis Results")
                            dashboard.display_pdf_analysis(pdf_info)
                            st.markdown('</div>', unsafe_allow_html=True)
                            st.session_state.pdf_content = pdf_info["extracted_text"]
                            project_brief = st.text_area(
                                "Extracted & Cleaned Image Project Brief (editable):",
                                value=pdf_info["extracted_text"],
                                height=200,
                                help="AI-processed and cleaned text - review and edit if needed"
                            )
                            st.session_state.project_brief = project_brief
                        else:
                            st.error(f"❌ {pdf_info['error']}")
                            project_brief = ""
                    except Exception as e:
                        st.error(f"PDF processing failed: {e}")
                        project_brief = ""
            else:
                project_brief = st.session_state.project_brief

    with col2:
        # Mobile-optimized form fields
        business_type = st.selectbox(
            "Image Category",
            IMAGE_CATEGORIES,
            help="Select the primary image category for style-specific prompt optimization"
        )
        st.session_state.business_type = business_type

        business_industry = st.selectbox(
            "Business Type/Industry",
            BUSINESS_INDUSTRIES,
            help="Select the business type for better website design context and industry-specific image prompts"
        )
        st.session_state.business_industry = business_industry

        target_audience = st.text_input(
            "Target Audience/Use Case",
            value=st.session_state.target_audience,
            placeholder="e.g., Social media, marketing, personal use, etc."
        )
        st.session_state.target_audience = target_audience

    # Character count and quality indicators with mobile optimization
    if st.session_state.project_brief:
        # Mobile-responsive metrics layout
        col1, col2, col3 = st.columns(3)
        with col1:
            st.caption(f"📝 Length: {len(st.session_state.project_brief)} characters")
        with col2:
            word_count = len(st.session_state.project_brief.split())
            st.caption(f"📊 Words: {word_count}")
        with col3:
            completeness = "High" if word_count > 100 else "Medium" if word_count > 50 else "Low"
            st.caption(f"✅ Completeness: {completeness}")

    # Enhanced Requirements Extraction with mobile optimization
    if st.button("🔍 Extract Project Requirements", disabled=not api_key, use_container_width=True):
        if selected_model:
            with st.spinner("🔍 Extracting requirements from project brief..."):
                try:
                    requirements = dashboard.extract_project_requirements(
                        str(st.session_state.project_brief or ""), str(selected_provider or ""), str(api_key or ""), str(selected_model or "")
                    )
                    st.session_state.extracted_requirements = requirements
                    st.success("✅ Project requirements extracted!")
                except Exception as e:
                    st.error(f"Requirement extraction failed: {e}")
            st.rerun()
        else:
            st.warning("Please select an AI model.")

    # Display Extracted Requirements
    if st.session_state.extracted_requirements:
        st.markdown('<div class="requirements-box">', unsafe_allow_html=True)
        st.subheader("📋 Extracted Image Requirements Analysis")
        st.markdown(st.session_state.extracted_requirements)
        st.markdown('</div>', unsafe_allow_html=True)

        # Enhanced Visual Analysis Generation with mobile optimization
        if st.button("🎨 Generate Enhanced Visual Style Analysis", disabled=not api_key, use_container_width=True):
            with st.spinner("🎯 Generating context-aware visual style analysis..."):
                try:
                    ia_result = dashboard.generate_design_ia(
                        str(st.session_state.project_brief or ""),
                        str(business_type or ""),
                        str(target_audience or ""),
                        str(st.session_state.extracted_requirements or ""),
                        str(selected_provider or ""),
                        str(api_key or ""),
                        str(selected_model or "")
                    )
                    st.session_state.design_ia = ia_result
                    st.success("✅ Enhanced visual style analysis generated!")
                except Exception as e:
                    st.error(f"Visual style analysis failed: {e}")
            st.rerun()

        # Display Generated Visual Analysis
        if st.session_state.design_ia:
            st.subheader("🎨 Enhanced Visual Style Analysis")
            st.markdown(st.session_state.design_ia)

            # Phase 2: Enhanced Creative Input with mobile optimization
            st.markdown("""
            <div class="phase-container">
                <h2><span class="phase-number">2</span>Creative Visual Input & Style References</h2>
            </div>
            """, unsafe_allow_html=True)

            # Mobile-responsive layout for creative input
            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("💭 Creative Vision & Style Preferences")
                # Enhanced: Dynamic Prompt Target Section with real-time feedback
                current_section = st.session_state.get("prompt_section", "Full Page")
                
                # Dynamic section selector with visual feedback
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 12px; margin-bottom: 15px;">
                    <h4 style="color: white; margin: 0 0 10px 0;">🎯 Target Section Priority</h4>
                    <p style="color: #e5e7eb; margin: 0; font-size: 0.9rem;">Select the specific page section for focused prompt generation</p>
                    <div style="background: rgba(255,255,255,0.1); padding: 8px; border-radius: 8px; margin-top: 8px;">
                        <span style="color: #f0abfc; font-weight: 600;">Current: {current_section}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Create a more dynamic section selector
                section_options = [
                    "Full Page", "Header", "Home Page", "About Section", "Features Section", 
                    "Middle Page", "Testimonial", "Contact Section", "Footer", "Other"
                ]
                
                # Use radio buttons for better visual feedback
                prompt_section = st.radio(
                    "🎯 Select Target Section:",
                    section_options,
                    index=section_options.index(current_section) if current_section in section_options else 0,
                    key="prompt_section_radio",
                    help="Choose which part of the website or image you want the prompt to focus on. This selection will be given HIGHEST PRIORITY in prompt generation.",
                    horizontal=True
                )
                
                # Update session state and show dynamic feedback
                if prompt_section != current_section:
                    st.session_state["prompt_section"] = prompt_section
                    st.session_state["section_changed"] = True
                    st.success(f"✅ Section updated to: **{prompt_section}**")
                    st.rerun()
                
                # Show section change indicator if recently changed
                if st.session_state.get("section_changed", False):
                    # Track section changes
                    section_changes = st.session_state.get("section_changes_count", 0) + 1
                    st.session_state["section_changes_count"] = section_changes
                    
                    st.info(f"🔄 **Section changed!** (Change #{section_changes}) Regenerate prompts to apply the new section focus.")
                    st.session_state["section_changed"] = False
                
                # Dynamic visual feedback for selected section
                if prompt_section:
                    section_descriptions = {
                        "Header": "Navigation, logo, hero elements, top-page hierarchy",
                        "Footer": "Contact info, social links, legal text, bottom-page elements", 
                        "Home Page": "Hero sections, value props, main content, overall layout",
                        "About Section": "Company story, team photos, mission, brand personality",
                        "Features Section": "Product highlights, feature icons, benefits, interactive elements",
                        "Middle Page": "Content sections, testimonials, case studies, engagement",
                        "Testimonial": "Customer quotes, reviews, ratings, social proof",
                        "Contact Section": "Contact forms, maps, phone numbers, communication channels",
                        "Full Page": "Complete layout, visual hierarchy, comprehensive design",
                        "Other": "Custom elements, unique requirements, specialized content"
                    }
                    
                    # Dynamic section preview with enhanced styling
                    section_colors = {
                        "Header": "#10a37f",
                        "Footer": "#7c3aed", 
                        "Home Page": "#f59e0b",
                        "About Section": "#3b82f6",
                        "Features Section": "#ef4444",
                        "Middle Page": "#8b5cf6",
                        "Testimonial": "#06b6d4",
                        "Contact Section": "#84cc16",
                        "Full Page": "#6366f1",
                        "Other": "#64748b"
                    }
                    
                    section_color = section_colors.get(prompt_section, "#6366f1")
                    
                    # Track section usage
                    section_usage = st.session_state.get("section_usage", {})
                    if prompt_section not in section_usage:
                        section_usage[prompt_section] = 0
                    section_usage[prompt_section] += 1
                    st.session_state["section_usage"] = section_usage
                    
                    st.markdown(f"""
                    <div style="background: linear-gradient(145deg, {section_color}15, {section_color}05); padding: 15px; border-radius: 12px; margin: 10px 0; border-left: 4px solid {section_color};">
                        <div style="display: flex; align-items: center; margin-bottom: 8px;">
                            <span style="background: {section_color}; color: white; padding: 4px 8px; border-radius: 6px; font-size: 0.8rem; font-weight: 600;">🎯 {prompt_section}</span>
                            <span style="margin-left: 10px; color: #e5e7eb; font-size: 0.9rem;">Active Selection</span>
                            <span style="margin-left: auto; color: #a5b4fc; font-size: 0.75rem;">Used {section_usage[prompt_section]}x</span>
                        </div>
                        <p style="color: #e5e7eb; margin: 0; font-size: 0.9rem;"><strong>Focus Elements:</strong> {section_descriptions.get(prompt_section, 'Specific visual requirements')}</p>
                        <p style="color: #a5b4fc; margin: 5px 0 0 0; font-size: 0.8rem;">All generated prompts will prioritize {prompt_section} elements with highest priority.</p>
                    </div>
                    """, unsafe_allow_html=True)
                # --- New Designer Input Fields ---
                designer_vision = st.text_area(
                    "Designer Vision (main creative idea)",
                    value=st.session_state.get("designer_vision", ""),
                    height=80,
                    placeholder="Describe your main creative idea or vision for this image..."
                )
                st.session_state["designer_vision"] = designer_vision

                designer_mood = st.text_input(
                    "Mood/Emotion",
                    value=st.session_state.get("designer_mood", ""),
                    placeholder="e.g., Energetic, Calm, Playful, Dramatic, etc."
                )
                st.session_state["designer_mood"] = designer_mood

                designer_style = st.text_input(
                    "Preferred Style/Art Movement",
                    value=st.session_state.get("designer_style", ""),
                    placeholder="e.g., Minimalist, Bauhaus, Surrealism, Vaporwave, etc."
                )
                st.session_state["designer_style"] = designer_style

                designer_colors = st.text_input(
                    "Color Preferences",
                    value=st.session_state.get("designer_colors", ""),
                    placeholder="e.g., Pastel palette, Monochrome, Bold primaries, etc."
                )
                st.session_state["designer_colors"] = designer_colors

                designer_must_have = st.text_area(
                    "Must-Have Elements",
                    value=st.session_state.get("designer_must_have", ""),
                    height=70,
                    placeholder="List any elements that must be included (comma separated or bullet points)"
                )
                st.session_state["designer_must_have"] = designer_must_have

                designer_do_not = st.text_area(
                    "Do Not Include",
                    value=st.session_state.get("designer_do_not", ""),
                    height=70,
                    placeholder="List any elements to avoid (comma separated or bullet points)"
                )
                st.session_state["designer_do_not"] = designer_do_not

                designer_extra = st.text_area(
                    "Extra Creative Notes",
                    value=st.session_state.get("designer_extra", ""),
                    height=70,
                    placeholder="Any other creative notes, references, or constraints..."
                )
                st.session_state["designer_extra"] = designer_extra

                designer_input = st.text_area(
                    "Your Creative Direction:",
                    value=st.session_state.designer_input,
                    height=120,
                    placeholder="Describe your visual vision, mood, aesthetic preferences, creative constraints, or specific image style approaches..."
                )
                st.session_state.designer_input = designer_input
                reference_links = st.text_area(
                    "Image Inspiration URLs:",
                    value=st.session_state.reference_links,
                    height=80,
                    placeholder="https://example-image1.com\nhttps://inspiration-image2.com"
                )
                st.session_state.reference_links = reference_links

            with col2:
                st.subheader("🖼️ Image Style References")
                uploaded_files = st.file_uploader(
                    "Upload Image Style References:",
                    type=["jpg", "jpeg", "png", "gif", "webp"],
                    accept_multiple_files=True,
                    help="Upload image inspiration - enhanced color and style analysis included"
                )

                if uploaded_files:
                    st.session_state.uploaded_references = uploaded_files
                    st.success(f"✅ {len(uploaded_files)} reference(s) uploaded with enhanced analysis")
                    
                    # Enhanced thumbnail display with mobile optimization
                    cols = st.columns(min(len(uploaded_files), 3))
                    for i, file in enumerate(uploaded_files[:3]):
                        with cols[i]:
                            file_name = getattr(file, 'name', f'File {i+1}')
                            st.image(file, caption=file_name, width=120)

            # Enhanced Reference Analysis with mobile optimization
            if st.button("🔍 Enhanced Image Style Analysis", disabled=not api_key, use_container_width=True):
                with st.spinner("🎨 Performing enhanced image style analysis with AI insights..."):
                    try:
                        # Prepare uploaded files for caching (filename, bytes)
                        uploaded_files_data = []
                        if st.session_state.uploaded_references:
                            for f in st.session_state.uploaded_references:
                                file_name = getattr(f, 'name', 'Unknown file')
                                uploaded_files_data.append((file_name, f.read()))
                        reference_analysis = dashboard.cached_reference_analysis(
                            str(st.session_state.reference_links or ""),
                            uploaded_files_data,
                            str(st.session_state.designer_input or ""),
                            str(selected_provider or ""),
                            str(api_key or ""),
                            str(selected_model or "")
                        )
                        st.session_state.reference_analysis = reference_analysis
                        st.success("✅ Enhanced image style analysis completed!")
                    except Exception as e:
                        st.error(f"Image style analysis failed: {e}")
                st.rerun()

            # Display Reference Analysis
            if st.session_state.reference_analysis:
                st.subheader("🔍 Enhanced Image Style Analysis")
                st.markdown(st.session_state.reference_analysis)

                # Phase 3: Enhanced Image Prompt Generation with mobile optimization
                selected_section = st.session_state.get("prompt_section", "Full Page")
                
                # Dynamic section colors for the generation preview
                section_colors = {
                    "Header": "#10a37f",
                    "Footer": "#7c3aed", 
                    "Home Page": "#f59e0b",
                    "About Section": "#3b82f6",
                    "Features Section": "#ef4444",
                    "Middle Page": "#8b5cf6",
                    "Testimonial": "#06b6d4",
                    "Contact Section": "#84cc16",
                    "Full Page": "#6366f1",
                    "Other": "#64748b"
                }
                
                section_color = section_colors.get(selected_section, "#16a34a")
                
                st.markdown(f"""
                <div style="background: linear-gradient(145deg, {section_color}15, {section_color}05); padding: 20px; border-radius: 15px; margin: 20px 0; border-left: 5px solid {section_color};">
                    <div style="display: flex; align-items: center; margin-bottom: 10px;">
                        <h4 style="margin: 0; color: {section_color};">🎯 Ready to Generate Prompts</h4>
                        <span style="background: {section_color}; color: white; padding: 4px 10px; border-radius: 8px; font-size: 0.8rem; font-weight: 600; margin-left: 10px;">{selected_section}</span>
                    </div>
                    <p style="margin: 0; color: #e5e7eb;"><strong>Target Section:</strong> {selected_section}</p>
                    <p style="margin: 5px 0 0 0; color: #e5e7eb; font-size: 0.9rem;">All prompts will be specifically optimized for {selected_section} with highest priority.</p>
                    <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 8px; margin-top: 10px;">
                        <p style="margin: 0; color: #a5b4fc; font-size: 0.85rem;">💡 <strong>Tip:</strong> You can change the section above and regenerate prompts anytime!</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if st.button("🚀 Generate Enhanced Context-Aware Image Prompts", disabled=not api_key, use_container_width=True):
                    with st.spinner(f"🎯 Generating 5 enhanced, context-aware image prompts specifically for {selected_section}..."):
                        try:
                            dashboard = EnhancedWebsiteDesignInspiration()
                            prompt_engine = PromptEngine(dashboard)
                            # Gather all context
                            project_brief = str(st.session_state.project_brief or "")
                            business_type = str(st.session_state.business_type or "")
                            business_industry = str(st.session_state.business_industry or "")
                            target_audience = str(st.session_state.target_audience or "")
                            requirements = str(st.session_state.extracted_requirements or "")
                            reference_analysis = str(st.session_state.reference_analysis or "")
                            designer_input = str(st.session_state.designer_input or "")
                            reference_summary = prompt_engine.summarize_references(str(st.session_state.reference_links or ""), st.session_state.uploaded_references)
                            enhancers = st.session_state.get("prompt_enhancers", {})
                            # Step 1: Get creative brief summary
                            prompt_section = st.session_state.get("prompt_section", "Full Page")
                            creative_brief_summary = prompt_engine.get_creative_brief_summary(
                                project_brief, business_type, business_industry, target_audience, requirements, reference_analysis, designer_input, reference_summary, str(selected_provider or ""), api_key, str(selected_model or ""), prompt_section
                            )
                            # Step 2: Generate prompts with all context and enhancers
                            design_prompts = prompt_engine.generate_enhanced_prompts(
                                creative_brief_summary, requirements, reference_analysis, business_type, business_industry, target_audience, enhancers, str(selected_provider or ""), api_key, str(selected_model or ""), prompt_section
                            )
                            st.session_state.design_prompts = design_prompts
                            st.success("✅ Enhanced context-aware image prompts generated!")
                        except Exception as e:
                            st.error(f"Prompt generation failed: {e}")
                    st.rerun()

                # Display Enhanced Image Prompts with mobile optimization
                if st.session_state.design_prompts:
                    # --- Prompt Selection UI and ChatGPT Optimization (moved here for visibility) ---
                    prompt_options = [f"Prompt {i+1}: {p[:60]}..." for i, p in enumerate(st.session_state.design_prompts)]
                    selected_prompt_idx = st.selectbox(
                        "Select which prompt to use for ChatGPT (other platforms use their own logic):",
                        list(range(len(prompt_options))),
                        format_func=lambda i: prompt_options[i],
                        key="selected_prompt_idx"
                    )
                    # Do NOT set st.session_state.selected_prompt_idx here; Streamlit manages it automatically.

                    prompt_styles = [
                        ("🎯 Contextual Minimalist", "Clean, sophisticated visual composition tailored to your project"),
                        ("🏛️ Heritage-Inspired Aesthetic", "Vintage/retro style with modern visual appeal"),
                        ("🚀 Advanced Technology Visual", "Cutting-edge visual design with sophisticated patterns"),
                        ("💰 Conversion-Optimized Visual", "Persuasive visual design focused on your goals"),
                        ("🏆 Industry-Compliant Professional Visual", "Enterprise-grade visual design meeting professional standards")
                    ]

                    for i, (style_name, style_desc) in enumerate(prompt_styles):
                        if i < len(st.session_state.design_prompts):
                            prompt = st.session_state.design_prompts[i]
                            business_name = st.session_state.business_industry or "(No Business Name)"
                            selected_section = st.session_state.get("prompt_section", "Full Page")
                            st.markdown(f'<div class="enhanced-prompt-card">', unsafe_allow_html=True)
                            st.markdown(f'<div style="display:inline-block; background:linear-gradient(90deg,#6366f1 0%,#a5b4fc 100%); color:#fff; font-size:0.93rem; font-weight:700; border-radius:7px; padding:2.5px 13px 2.5px 11px; margin-bottom:7px; letter-spacing:0.3px; box-shadow:0 1px 4px #a5b4fc22;">🏢 {business_name}</div>', unsafe_allow_html=True)
                            st.markdown(f'<div style="display:inline-block; background:linear-gradient(90deg,#16a34a 0%,#22c55e 100%); color:#fff; font-size:0.85rem; font-weight:600; border-radius:6px; padding:2px 10px 2px 8px; margin-left:8px; letter-spacing:0.2px; box-shadow:0 1px 3px #16a34a22;">🎯 {selected_section}</div>', unsafe_allow_html=True)
                            st.subheader(f"{style_name}")
                            st.caption(f"🎯 {style_desc}")
                            st.write(prompt)
                            
                            # --- Prompt Quality Scoring ---
                            score_key = f"prompt_quality_score_{i}"
                            tip_key = f"prompt_quality_tip_{i}"
                            # Always use the current session state for provider, api_key, and model
                            provider = st.session_state.get('selected_provider', '')
                            api_key = st.session_state.get('api_key_input_box', '')
                            model = st.session_state.get('selected_model', '')
                            st.write("DEBUG: Provider:", provider, "Model:", model, "API Key Present:", bool(api_key))
                            if st.button(f"🔍 Score Prompt Quality {i+1}") or score_key not in st.session_state:
                                if not api_key or not provider or not model:
                                    st.warning("Please set your API key, provider, and model in the sidebar before scoring prompts.")
                                elif provider == "Groq":
                                    dashboard = EnhancedWebsiteDesignInspiration()
                                    system_prompt = """You are a prompt quality expert. Score the following prompt for clarity, visual richness, and creative direction on a scale of 1-10 (10 = world-class). Give a short actionable tip for improvement. Respond in the format: SCORE: <number>\nTIP: <tip>."""
                                    messages = [{"role": "user", "content": prompt}]
                                    feedback = dashboard.call_ai_api(provider, api_key, model, messages, system_prompt, 120)
                                    st.write("Raw AI response:", feedback)
                                    score = None
                                    tip = ""
                                    if feedback:
                                        import re
                                        match = re.search(r"SCORE:\s*(\d+)", feedback)
                                        if match:
                                            score = int(match.group(1))
                                        tip_match = re.search(r"TIP:\s*(.*)", feedback)
                                        if tip_match:
                                            tip = tip_match.group(1).strip()
                                    if score is not None:
                                        st.session_state[score_key] = score
                                        st.session_state[tip_key] = tip
                                    else:
                                        st.warning("Could not parse a score from the AI response. Please check the raw output above.")
                                else:
                                    st.warning(f"Prompt scoring is only supported with Groq API in this version. Please select Groq as your provider.")
                            if score_key in st.session_state:
                                st.success(f"Prompt Quality Score: {st.session_state[score_key]} / 10")
                                if tip_key in st.session_state and st.session_state[tip_key]:
                                    st.info(f"Tip: {st.session_state[tip_key]}")

                            # --- Edit & Regenerate Option ---
                            edit_key = f"edit_prompt_{i}"
                            if st.button(f"✏️ Edit & Regenerate Prompt {i+1}"):
                                edited_prompt = st.text_area(f"Edit Prompt {i+1}", value=prompt, key=f"edit_area_{i}")
                                if st.button(f"Regenerate from Edited Prompt {i+1}", key=f"regen_{i}"):
                                    # Use the edited prompt as a new creative brief summary
                                    dashboard = EnhancedWebsiteDesignInspiration()
                                    prompt_engine = PromptEngine(dashboard)
                                    creative_brief_summary = edited_prompt
                                    requirements = str(st.session_state.extracted_requirements or "")
                                    reference_analysis = str(st.session_state.reference_analysis or "")
                                    business_type = str(st.session_state.business_type or "")
                                    business_industry = str(st.session_state.business_industry or "")
                                    target_audience = str(st.session_state.target_audience or "")
                                    enhancers = st.session_state.get("prompt_enhancers", {})
                                    provider = st.session_state.get('selected_provider', 'OpenAI')
                                    api_key = st.session_state.get('api_key_input_box', '')
                                    model = st.session_state.get('selected_model', 'gpt-3.5-turbo')
                                    prompt_section = st.session_state.get("prompt_section", "Full Page")
                                    new_prompts = prompt_engine.generate_enhanced_prompts(
                                        creative_brief_summary, requirements, reference_analysis, business_type, business_industry, target_audience, enhancers, provider, api_key, model, prompt_section
                                    )
                                    if len(new_prompts) > i:
                                        st.session_state.design_prompts[i] = new_prompts[i]
                                    st.rerun()

                            # Remix Prompt Button with mobile optimization
                            remix_key = f"remix_prompt_{i}_{selected_section}"
                            if st.button("🔀 Remix Prompt", key=remix_key, use_container_width=True):
                                # Generate a new prompt for this style only
                                dashboard = EnhancedWebsiteDesignInspiration()
                                prompt_engine = PromptEngine(dashboard)
                                # Gather all context
                                project_brief = str(st.session_state.project_brief or "")
                                business_type = str(st.session_state.business_type or "")
                                business_industry = str(st.session_state.business_industry or "")
                                target_audience = str(st.session_state.target_audience or "")
                                requirements = str(st.session_state.extracted_requirements or "")
                                reference_analysis = str(st.session_state.reference_analysis or "")
                                designer_input = str(st.session_state.designer_input or "")
                                reference_summary = prompt_engine.summarize_references(str(st.session_state.reference_links or ""), st.session_state.uploaded_references)
                                enhancers = st.session_state.get("prompt_enhancers", {})
                                prompt_section = st.session_state.get("prompt_section", "Full Page")
                                creative_brief_summary = prompt_engine.get_creative_brief_summary(
                                    project_brief, business_type, business_industry, target_audience, requirements, reference_analysis, designer_input, reference_summary, str(selected_provider or ""), api_key, str(selected_model or ""), prompt_section
                                )
                                # Add a random creative twist for remixing
                                import random
                                remix_moods = ["dreamy", "futuristic", "vintage", "playful", "elegant", "bold", "minimalist", "surreal", "cinematic", "organic"]
                                remix_palette = random.choice(remix_moods)
                                remix_enhancers = enhancers.copy()
                                remix_enhancers["poetic"] = random.choice([True, False])
                                remix_enhancers["palette"] = True
                                remix_enhancers["tagline"] = random.choice([True, False])
                                remix_enhancers["hashtags"] = random.choice([True, False])
                                remix_enhancers["metaphor"] = random.choice([True, False])
                                # Generate all prompts, but only update the one at index i
                                all_prompts = prompt_engine.generate_enhanced_prompts(
                                    creative_brief_summary + f"\nRemix mood: {remix_palette}",
                                    requirements, reference_analysis, business_type, business_industry, target_audience, remix_enhancers, str(selected_provider or ""), api_key, str(selected_model or ""), prompt_section
                                )
                                if len(all_prompts) > i:
                                    st.session_state.design_prompts[i] = all_prompts[i]
                                st.rerun()
                            
                            # Platform redirect buttons with mobile optimization
                            urls = dashboard.create_platform_urls(prompt)
                            st.markdown("**🚀 Generate Image:**")
                            
                            # Mobile-responsive button layout
                            col1, col2, col3, col4, col5, col6 = st.columns([1, 1, 1, 1, 1, 1])
                            with col1:
                                chatgpt_url = dashboard.create_platform_urls(prompt)["chatgpt"]
                                st.markdown(f'<a href="{chatgpt_url}" target="_blank" class="platform-button chatgpt-button">🤖 ChatGPT</a>', unsafe_allow_html=True)
                            with col2:
                                st.markdown(f'<a href="{urls["dalle"]}" target="_blank" class="platform-button dalle-button">🎨 DALL-E</a>', unsafe_allow_html=True)
                            with col3:
                                st.markdown(f'<a href="{urls["lmarena"]}" target="_blank" class="platform-button lmarena-button">⚡ LM Arena</a>', unsafe_allow_html=True)
                            with col4:
                                st.markdown(f'<a href="{urls["ideogram"]}" target="_blank" class="platform-button ideogram-button">✨ Ideogram</a>', unsafe_allow_html=True)
                            with col5:
                                st.markdown(f'<a href="{urls["stable_diffusion"]}" target="_blank" class="platform-button stable-button">🎭 Stable Diffusion</a>', unsafe_allow_html=True)
                            with col6:
                                st.download_button(
                                    f"📥 Download Image Prompt {i+1}",
                                    data=prompt,
                                    file_name=f"image_prompt_{i+1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                    mime="text/plain",
                                    key=f"download_image_prompt_{i}",
                                    use_container_width=True
                                )
                            
                            st.markdown('</div>', unsafe_allow_html=True)

                            # --- Generate Image Button ---
                            image_key = f"generated_image_{i}"
                            error_key = f"generated_image_error_{i}"
                            provider = st.session_state.get('selected_provider', '')
                            model = st.session_state.get('selected_model', '')
                            supported = (provider == "OpenAI" and "dall" in model.lower())
                            if not supported:
                                st.info("""
⚠️ Image generation is only supported for:\n- OpenAI DALL-E 2\n- OpenAI DALL-E 3\nPlease select a supported provider/model to generate images.
""")
                            if st.button("🖼️ Generate Image", key=f"generate_image_btn_{i}", use_container_width=True, disabled=not supported):
                                with st.spinner("Generating image with AI..."):
                                    api_key = st.session_state.get('api_key_input_box', '')
                                    if supported:
                                        try:
                                            import openai
                                            openai.api_key = api_key
                                            response = openai.Image.create(
                                                prompt=prompt,
                                                n=1,
                                                size="1024x1024",
                                                model=model
                                            )
                                            image_url = response['data'][0]['url']
                                            st.session_state[image_key] = image_url
                                            st.session_state[error_key] = ""
                                        except Exception as e:
                                            st.session_state[image_key] = ""
                                            st.session_state[error_key] = str(e)
                                    else:
                                        st.session_state[image_key] = ""
                                        st.session_state[error_key] = "Image generation for this provider/model is not yet supported."
                            # Display generated image or error
                            if st.session_state.get(image_key):
                                st.image(st.session_state[image_key], caption="Generated Image", use_column_width=True)
                            elif st.session_state.get(error_key):
                                st.error(st.session_state[error_key])

                    # Enhanced Export Options with mobile optimization
                    st.markdown("---")
                    st.markdown('<div class="download-section">', unsafe_allow_html=True)
                    st.subheader("📤 Export Enhanced Image Project Package")
                    
                    export_data = {
                        "project_metadata": {
                            "version": "4.0",
                            "image_category": business_type,
                            "business_type": st.session_state.business_industry,
                            "target_audience": target_audience,
                            "target_section": st.session_state.get("prompt_section", "Full Page"),
                            "generated_at": datetime.now().isoformat(),
                            "ai_provider": selected_provider,
                            "ai_model": selected_model
                        },
                        "project_content": {
                            "original_brief": st.session_state.project_brief,
                            "pdf_processed": bool(st.session_state.pdf_content),
                            "extracted_requirements": st.session_state.extracted_requirements,
                            "enhanced_visual_analysis": st.session_state.design_ia
                        },
                        "creative_inputs": {
                            "creative_vision": st.session_state.designer_input,
                            "reference_links": st.session_state.reference_links,
                            "uploaded_files_count": len(st.session_state.uploaded_references) if st.session_state.uploaded_references else 0,
                            "enhanced_analysis": st.session_state.reference_analysis
                        },
                        "enhanced_image_prompts": {
                            "contextual_minimalist": st.session_state.design_prompts[0] if len(st.session_state.design_prompts) > 0 else "",
                            "heritage_inspired": st.session_state.design_prompts[1] if len(st.session_state.design_prompts) > 1 else "",
                            "advanced_technology": st.session_state.design_prompts[2] if len(st.session_state.design_prompts) > 2 else "",
                            "conversion_optimized": st.session_state.design_prompts[3] if len(st.session_state.design_prompts) > 3 else "",
                            "industry_compliant_professional": st.session_state.design_prompts[4] if len(st.session_state.design_prompts) > 4 else ""
                        }
                    }

                    # Mobile-responsive export layout
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.download_button(
                            "📦 Complete Enhanced Package (JSON)",
                            data=json.dumps(export_data, indent=2),
                            file_name=f"enhanced_image_prompts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json",
                            use_container_width=True
                        )
                    
                    with col2:
                        enhanced_report = f"""# Enhanced AI Image Prompt Generation Report v4.0

## Project Overview
- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Image Category:** {business_type}
- **Business Type:** {st.session_state.business_industry}
- **Target Audience:** {target_audience}
- **Target Section:** {st.session_state.get("prompt_section", "Full Page")}
- **AI Provider:** {selected_provider} ({selected_model})

## Extracted Image Requirements
{st.session_state.extracted_requirements}

## Enhanced Visual Style Analysis
{st.session_state.design_ia}

## Creative Input Analysis
{st.session_state.reference_analysis}

## Enhanced Context-Aware Image Prompts

### 1. Contextual Minimalist Image
{st.session_state.design_prompts[0] if len(st.session_state.design_prompts) > 0 else ""}

### 2. Heritage-Inspired Image
{st.session_state.design_prompts[1] if len(st.session_state.design_prompts) > 1 else ""}

### 3. Advanced Technology Image
{st.session_state.design_prompts[2] if len(st.session_state.design_prompts) > 2 else ""}

### 4. Conversion-Optimized Image
{st.session_state.design_prompts[3] if len(st.session_state.design_prompts) > 3 else ""}

### 5. Industry-Compliant Professional Image
{st.session_state.design_prompts[4] if len(st.session_state.design_prompts) > 4 else ""}

---
*Generated by Enhanced AI Image Prompt Generator v4.0*
"""
                        
                        st.download_button(
                            "📄 Enhanced Report (Markdown)",
                            data=enhanced_report,
                            file_name=f"enhanced_image_prompt_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                            mime="text/markdown",
                            use_container_width=True
                        )

                    with col3:
                        if st.session_state.design_prompts:
                            all_enhanced_prompts = "\n\n" + "="*80 + "\n\n".join([
                                f"ENHANCED CONTEXT-AWARE IMAGE PROMPT {i+1}: {name}\n\n{prompt}" 
                                for i, (name, prompt) in enumerate(zip([style[0] for style in prompt_styles], st.session_state.design_prompts))
                            ])
                            
                            st.download_button(
                                "🎨 All Enhanced Image Prompts",
                                data=all_enhanced_prompts,
                                file_name=f"all_enhanced_image_prompts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                mime="text/plain",
                                use_container_width=True
                            )

    # Footer
    st.markdown("""
    <div class="footer">
        <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 20px;">
            <img src="data:image/png;base64,{}" style="height: 60px; margin-right: 20px;" alt="Moshi Moshi Logo">
            <div>
                <p><strong>🎨 Inspira   by Moshi Moshi</strong></p>
        <p>Context-Aware Professional Image Prompts • Intelligent PDF Processing • Enhanced Visual Analysis</p>
    </div>
        </div>
        <p style='font-size: 12px; opacity: 0.7;'>Optimized for AI Image Generation • ChatGPT • DALL-E • LM Arena • Ideogram • Stable Diffusion</p>
        <div class="copyright">
            <p>© 2025 <strong>Moshi Moshi</strong> • Inspira   Product Suite • All rights reserved.</p>
            <p>Designed and Developed by Moshi Moshi Team • Optimized for ChatGPT</p>
            <p style='font-size:11px;opacity:0.6;'>Inspira   is developed by Moshi Moshi. Unauthorized reproduction or distribution is strictly prohibited.</p>
        </div>
    </div>
    """.format(base64.b64encode(open("logo2.png", "rb").read()).decode()), unsafe_allow_html=True)

    # Strongest possible CSS specificity for all text in light mode
    st.markdown(f"""
    <style>
    .theme-light [data-testid='stAppViewContainer'] * {{
      color: #232336 !important;
    }}
    </style>
    """, unsafe_allow_html=True)

    # In dark mode, make the area behind the logo white
    st.markdown(f"""
    <style>
    .theme-dark .logo {{
      background: #fff !important;
      border-radius: 16px;
      padding: 12px 20px;
      box-shadow: 0 2px 8px 0 rgba(44,62,80,0.06);
      display: inline-block;
    }}
    </style>
    """, unsafe_allow_html=True)

    # --- Prompt Selection UI and ChatGPT Optimization ---
    # (Removed from here; now shown above prompt cards)
    # if st.session_state.get('design_prompts'):
    #     prompt_options = [f"Prompt {i+1}: {p[:60]}..." for i, p in enumerate(st.session_state.design_prompts)]
    #     selected_prompt_idx = st.selectbox(
    #         "Select which prompt to use for ChatGPT (other platforms use their own logic):",
    #         list(range(len(prompt_options))),
    #         format_func=lambda i: prompt_options[i],
    #         key="selected_prompt_idx"
    #     )
    #     st.session_state.selected_prompt_idx = selected_prompt_idx
    # else:
    #     st.session_state.selected_prompt_idx = 0

class PromptEngine:
    """
    Encapsulates all logic for context-rich, creative AI prompt generation, including enhancers, context assembly, creative brief summarization, reference analysis, and post-processing.
    """
    def __init__(self, dashboard: 'EnhancedWebsiteDesignInspiration') -> None:
        self.dashboard = dashboard

    def summarize_references(self, reference_links: str, uploaded_files: list) -> str:
        """Summarize reference URLs and uploaded image filenames for context injection."""
        summary = ""
        if reference_links and reference_links.strip():
            urls = [url.strip() for url in reference_links.split('\n') if url.strip()]
            if urls:
                summary += "Reference URLs: " + ", ".join(urls[:3]) + ". "
        if uploaded_files:
            file_names = [getattr(f, 'name', 'image') for f in uploaded_files]
            summary += "Uploaded images: " + ", ".join(file_names[:3]) + ". "
        return summary.strip()

    def get_section_specific_guidance(self, prompt_section: str) -> str:
        """Get section-specific guidance for prompt generation."""
        section_guidance = {
            "Header": "Focus on navigation elements, logo placement, call-to-action buttons, hero imagery, and top-of-page visual hierarchy. Emphasize brand presence and user engagement elements.",
            "Footer": "Focus on contact information, social media links, legal text, newsletter signup, and bottom-of-page visual elements. Emphasize trust-building and information architecture.",
            "Home Page": "Focus on hero sections, main value propositions, featured content, and overall page layout. Emphasize conversion optimization and user journey entry points.",
            "About Section": "Focus on company story, team photos, mission statements, and brand personality elements. Emphasize authenticity and human connection.",
            "Features Section": "Focus on product/service highlights, feature icons, benefit descriptions, and interactive elements. Emphasize value demonstration and user benefits.",
            "Middle Page": "Focus on content sections, testimonials, case studies, and middle-page engagement elements. Emphasize information flow and user retention.",
            "Testimonial": "Focus on customer quotes, review displays, star ratings, and social proof elements. Emphasize credibility and trust indicators.",
            "Contact Section": "Focus on contact forms, location maps, phone numbers, and communication channels. Emphasize accessibility and user convenience.",
            "Full Page": "Focus on complete page layout, overall visual hierarchy, and comprehensive design elements. Emphasize holistic user experience and brand consistency.",
            "Other": "Focus on custom design elements, unique visual requirements, and specialized content areas. Emphasize creativity and specific project needs."
        }
        return section_guidance.get(prompt_section, "Focus on the specific visual requirements and design elements for this section.")

    def get_creative_brief_summary(self, project_brief: str, business_type: str, business_industry: str, target_audience: str, requirements: str, reference_analysis: str, designer_input: str, reference_summary: str, provider: str, api_key: str, model: str, prompt_section: str) -> str:
        """Generate a creative brief summary using the AI API."""
        system_prompt = f"""Summarize project context into concise creative brief with HIGH PRIORITY on the selected section: {prompt_section}. 

CRITICAL: The selected section ({prompt_section}) should be the PRIMARY FOCUS of all generated content. This section selection overrides all other considerations.

Include business name, goals, audience, and visual cues specific to {prompt_section}. Make it actionable and evocative for {prompt_section} design."""
        context = f"""
TARGET SECTION (HIGHEST PRIORITY): {prompt_section}
Business: {business_industry}
Project: {smart_truncate(project_brief, 200)}
Type: {business_type}
Audience: {target_audience}
Requirements: {smart_truncate(requirements, 200)}
Analysis: {smart_truncate(reference_analysis, 200)}
Input: {smart_truncate(designer_input, 100)}
References: {reference_summary}

REMEMBER: Focus ALL content on {prompt_section} specifically.
"""
        messages = [{"role": "user", "content": context}]
        return self.dashboard.call_ai_api(provider, api_key, model, messages, system_prompt, TOKEN_LIMITS["creative_brief"])

    def generate_enhanced_prompts(self, creative_brief_summary: str, requirements: str, reference_analysis: str, business_type: str, business_industry: str, target_audience: str, enhancers: dict, provider: str, api_key: str, model: str, prompt_section: str) -> list:
        """Generate 5 context-rich, creative prompts with all enhancers and post-processing. Now includes all designer input fields as high-priority."""
        enhancer_instructions = []
        if enhancers.get("poetic"): enhancer_instructions.append("Make prompts poetic and evocative.")
        if enhancers.get("palette"): enhancer_instructions.append("Suggest color palette for each prompt.")
        if enhancers.get("tagline"): enhancer_instructions.append("Suggest tagline for each prompt.")
        if enhancers.get("hashtags"): enhancer_instructions.append("Include moodboard hashtags.")
        if enhancers.get("metaphor"): enhancer_instructions.append("Use visual metaphors.")
        enhancer_text = "\n".join(enhancer_instructions)
        
        # Section-specific guidance based on selection
        section_guidance = self.get_section_specific_guidance(prompt_section)

        # --- Gather all designer input fields from session_state ---
        import streamlit as st
        designer_vision = st.session_state.get("designer_vision", "")
        designer_mood = st.session_state.get("designer_mood", "")
        designer_style = st.session_state.get("designer_style", "")
        designer_colors = st.session_state.get("designer_colors", "")
        designer_must_have = st.session_state.get("designer_must_have", "")
        designer_do_not = st.session_state.get("designer_do_not", "")
        designer_extra = st.session_state.get("designer_extra", "")

        # --- Build a high-priority Designer Input section ---
        designer_input_section = f"""
DESIGNER INPUT (HIGHEST PRIORITY):
- Designer Vision: {designer_vision}
- Mood/Emotion: {designer_mood}
- Preferred Style/Art Movement: {designer_style}
- Color Preferences: {designer_colors}
- Must-Have Elements: {designer_must_have}
- Do Not Include: {designer_do_not}
- Extra Creative Notes: {designer_extra}
"""
        
        system_prompt = f"""Generate 5 distinct image prompts (80-150 words each) for {prompt_section} specifically:

CRITICAL REQUIREMENT: Every prompt MUST focus on {prompt_section} as the primary subject. This is the HIGHEST PRIORITY.

ALWAYS prioritize and reference the DESIGNER INPUT section below. If any field is filled, it must be reflected in the prompt. If a field is empty, ignore it.

{section_guidance}

1. CONTEXTUAL MINIMALIST - Clean, sophisticated {prompt_section} composition
2. HERITAGE-INSPIRED - Vintage/retro {prompt_section} with modern appeal  
3. ADVANCED TECHNOLOGY - Cutting-edge {prompt_section} visual design
4. CONVERSION-OPTIMIZED - Persuasive {prompt_section} visual design
5. INDUSTRY-COMPLIANT - Professional enterprise-grade {prompt_section}

MANDATORY: Each prompt must explicitly mention {prompt_section} and focus on its specific visual requirements.
Integrate: creative brief, requirements, business type, audience, analysis, and DESIGNER INPUT.
{enhancer_text}

Use evocative language for AI image generation. Separate with '=== PROMPT X ===' markers."""
        
        context = f"""
TARGET SECTION (HIGHEST PRIORITY): {prompt_section}
{designer_input_section}
Creative Brief: {smart_truncate(creative_brief_summary, 200)}
Business: {business_industry}
Type: {business_type}
Audience: {target_audience}
Requirements: {smart_truncate(requirements, 200)}
Analysis: {smart_truncate(reference_analysis, 200)}

CRITICAL: Focus EVERY prompt on {prompt_section} specifically. This selection overrides all other considerations.
"""
        messages = [{"role": "user", "content": context}]
        response = self.dashboard.call_ai_api(provider, api_key, model, messages, system_prompt, TOKEN_LIMITS["prompt_generation"])
        
        # Post-process: split, clean, and highlight key terms
        prompts = response.split("=== PROMPT")
        processed_prompts = []
        for prompt in prompts:
            if prompt.strip():
                clean_prompt = prompt.strip()
                # Remove prompt number and clean formatting
                lines = clean_prompt.split('\n')
                if len(lines) > 1:
                    first_line = lines[0].strip()
                    if any(char in first_line for char in ['1', '2', '3', '4', '5', '===', 'X']) and len(first_line) < 30:
                        clean_prompt = '\n'.join(lines[1:]).strip()
                # Highlight key visual terms (simple bolding for demo)
                for term in ["color palette", "tagline", "hashtag", "visual", "style", "composition", "mood", "metaphor", "Designer Vision", "Mood/Emotion", "Preferred Style", "Color Preferences", "Must-Have Elements", "Do Not Include", "Extra Creative Notes"]:
                    clean_prompt = clean_prompt.replace(term, f"**{term}**")
                if clean_prompt and len(clean_prompt) > 50:
                    processed_prompts.append(clean_prompt)
        return processed_prompts[:5]

# --- Floating Token Tracker Widget ---
def display_token_tracker_widget():
    pass  # No-op, widget now in sidebar

# --- Minimal Groq API status checker for sidebar ---
def groq_api_status(api_key: str) -> bool:
    try:
        import groq
        from groq import Groq
        client = Groq(api_key=api_key)
        # Use the model the user has access to
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1
        )
        print("Groq API status check response:", response)
        if hasattr(response, 'choices') and response.choices:
            return True
        else:
            print("Groq API status check: No choices in response")
            return False
    except Exception as e:
        print("Groq API status check failed (outer):", e)
        return False

if __name__ == "__main__":
    main()
