
import streamlit as st
import torch
from transformers import MT5ForConditionalGeneration, AutoTokenizer
import os
import pandas as pd
import difflib

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Hinglish ASR Normalization",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------------------------------------
# CUSTOM CSS FOR PREMIUM UI
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    .result-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        font-family: 'Courier New', monospace;
        color: #31333F;
        font-weight: bold;
        border-left: 5px solid #ff4b4b;
    }
    .main-header {
        text-align: center;
        margin-bottom: 30px;
    }
    .description {
        text-align: center;
        color: #666;
        margin-bottom: 40px;
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: white;
        color: #888;
        text-align: center;
        padding: 10px;
        font-size: 12px;
        border-top: 1px solid #eee;
    }
    /* Comparison Table Styling */
    .comparison-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 20px;
        font-family: 'Courier New', monospace;
    }
    .comparison-table th {
        background-color: #4b4bff;
        color: white;
        padding: 12px;
        text-align: left;
        border-radius: 5px 5px 0 0;
    }
    .comparison-table td {
        background-color: #f9f9f9;
        padding: 12px;
        border-bottom: 1px solid #ddd;
        vertical-align: top;
    }
    .highlight-diff {
        background-color: #d4edda;
        color: #155724;
        padding: 2px 5px;
        border-radius: 4px;
        font-weight: bold;
        border: 1px solid #c3e6cb;
    }
    /* Confidence Badges */
    .badge-high {
        background-color: #28a745;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8em;
    }
    .badge-medium {
        background-color: #ffc107;
        color: black;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8em;
    }
    .badge-low {
        background-color: #dc3545;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8em;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# MODEL LOADING (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_model_resources():
    """
    Loads the trained mT5 model and tokenizer from the local directory.
    Uses cached resource to prevent reloading on every interaction.
    """
    # Resolve model path from this file so launching from any cwd still works.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(base_dir, "Modeling", "Transformer", "mt5_hinglish_norm")
    
    if not os.path.exists(MODEL_DIR):
        st.error(f"Model directory not found at: {MODEL_DIR}")
        st.stop()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
        model = MT5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(device)
        model.eval() # Set to evaluation mode
        # Fix for tokenizer regex warning if needed
        # tokenizer.deprecation_warnings["Asking-to-pad-but-the-tokenizer-does-not-have-a-padding-token"] = True 
        return tokenizer, model, device
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        st.stop()

# Load resources immediately
with st.spinner("Loading AI Model resources..."):
    tokenizer, model, device = load_model_resources()

# -----------------------------------------------------------------------------
# INFERENCE FUNCTION
# -----------------------------------------------------------------------------
def normalize_text(text: str, tokenizer, model, device):
    """
    Normalizes a single line of Hinglish text.
    """
    if not text or not text.strip():
        return None

    # Mandatory prefix
    prefix = "normalize hinglish sentence to standard text: "
    input_text = prefix + text
    
    # Tokenize
    inputs = tokenizer(
        input_text, 
        return_tensors="pt", 
        max_length=128, 
        truncation=True, 
        padding="max_length"
    ).to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_length=128, 
            num_beams=4, 
            early_stopping=True
        )
    
    # Decode
    normalized_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return normalized_text

def highlight_changes(original, normalized):
    """
    Compares original and normalized strings word-by-word.
    Returns an HTML string where changed words in 'normalized' are highlighted.
    """
    a = original.split()
    b = normalized.split()
    matcher = difflib.SequenceMatcher(None, a, b)
    
    html_out = []
    
    for opcode, a0, a1, b0, b1 in matcher.get_opcodes():
        if opcode == 'equal':
            html_out.append(" ".join(b[b0:b1]))
        elif opcode == 'replace':
            segment = " ".join(b[b0:b1])
            html_out.append(f"<span class='highlight-diff'>{segment}</span>")
        elif opcode == 'insert':
            segment = " ".join(b[b0:b1])
            html_out.append(f"<span class='highlight-diff'>{segment}</span>")
    
    return " ".join(html_out)

def get_confidence_score(original, normalized):
    """
    Heuristic confidence based on text similarity ratio.
    """
    matcher = difflib.SequenceMatcher(None, original.lower(), normalized.lower())
    ratio = matcher.ratio()
    
    if ratio > 0.8:
        return "High", "badge-high"
    elif ratio > 0.4:
        return "Medium", "badge-medium"
    else:
        return "Low", "badge-low"

# -----------------------------------------------------------------------------
# MAIN UI
# -----------------------------------------------------------------------------

# Header
st.markdown("<h1 class='main-header'>Hinglish ASR Text Normalization</h1>", unsafe_allow_html=True)

# Description
st.markdown("""
<div class='description'>
    This application normalizes noisy Hinglish text (Romanized Hindi mixed with English and informal speech) 
    into standardized, grammatically correct text.<br><br>
    The system is powered by a fine-tuned <b>mT5 Transformer</b> model trained for disaster response.
</div>
""", unsafe_allow_html=True)

# ----------------------------
# INPUT CONTEXT SELECTOR
# ----------------------------
col1, col2 = st.columns([1, 2])
with col1:
    st.markdown("### Select Mode")
with col2:
    mode = st.radio(
        "Choose Input Context",
        ["General Hinglish", "Disaster / Emergency"],
        horizontal=True,
        label_visibility="collapsed"
    )

# Dynamic Placeholders based on Mode
if mode == "Disaster / Emergency":
    placeholder_text = "Example:\nkoi help kro flood aya h\nmedical dawa chahiye urgent\npolice bulao yaha accident hua"
    helper_text = "Enter emergency SOS messages or disaster-related queries."
else:
    placeholder_text = "Example:\nkya haal hai bhai\nmai kal aaunga\nkse ho"
    helper_text = "Enter general conversational Hinglish sentences."


# Input Section
st.subheader("Input Message(s)")
st.caption(f"{helper_text} (Enter one sentence per line)")

user_input = st.text_area(
    "Lines", 
    height=150, 
    placeholder=placeholder_text,
    label_visibility="collapsed"
)

# Action Button
if st.button("Normalize Text", type="primary", use_container_width=True):
    if user_input.strip():
        with st.spinner("Processing..."):
            
            # Split input into lines and process each
            lines = user_input.strip().split('\n')
            results = []
            
            progress_bar = st.progress(0)
            
            for i, line in enumerate(lines):
                if line.strip():
                    norm_text = normalize_text(line, tokenizer, model, device)
                    # Generate highlighted HTML
                    highlighted_html = highlight_changes(line, norm_text)
                    # Get Confidence
                    conf_label, conf_class = get_confidence_score(line, norm_text)
                    
                    results.append({
                        "original": line, 
                        "normalized": norm_text,
                        "highlighted": highlighted_html,
                        "conf_label": conf_label,
                        "conf_class": conf_class
                    })
                # Update progress
                progress_bar.progress((i + 1) / len(lines))
            
            progress_bar.empty() # Clear bar when done

            # Display Results using HTML Table for Rich Formatting
            if results:
                st.subheader("Results")
                
                # Build HTML Table (Constructing as single line string to avoid Markdown code block indentation issues)
                table_rows = ""
                csv_data = [] 
                
                for row in results:
                    # STRICTLY NO INDENTATION in the HTML string
                    table_rows += f"<tr><td>{row['original']}</td><td>{row['highlighted']}</td><td><span class='{row['conf_class']}'>{row['conf_label']}</span></td></tr>"
                    csv_data.append({"Original": row['original'], "Normalized": row['normalized'], "Confidence": row['conf_label']})
                
                table_html = f"""
                <table class="comparison-table">
                    <thead>
                        <tr>
                            <th style="width: 35%;">Original Hinglish</th>
                            <th style="width: 50%;">Normalized Output</th>
                            <th style="width: 15%;">Confidence</th>
                        </tr>
                    </thead>
                    <tbody>
                        {table_rows}
                    </tbody>
                </table>
                """
                
                st.markdown(table_html, unsafe_allow_html=True)
                
                # Download Option
                df_download = pd.DataFrame(csv_data)
                csv = df_download.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name='normalized_results.csv',
                    mime='text/csv',
                )
            else:
                st.warning("No valid text found to process.")
            
    else:
        st.warning("Please enter some text to normalize.")

# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------
st.markdown("""
<div class='footer'>
    mT5 Transformer | Hinglish ASR Normalization | NLP Project
</div>
""", unsafe_allow_html=True)
