from flask import Flask, request, jsonify
from flask_cors import CORS
import docx
import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes
import spacy
from spacy.matcher import Matcher
import requests
import json
import os

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20 MB

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Replace with your Grok API key (use environment variable in production)
GROK_API_KEY = os.getenv("GROK_API_KEY", "your_api_key_here")

# ------------------- Helper Functions -------------------

def extract_text_from_pdf(file):
    text = ""
    file.seek(0)
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"PDF processing error: {e}")
        # Fallback to OCR if PDF text extraction fails
        try:
            images = convert_from_bytes(file.read())
            for image in images:
                text += pytesseract.image_to_string(image) + "\n"
        except Exception as ocr_error:
            print(f"OCR fallback error: {ocr_error}")
    return text

def extract_text_from_docx(file):
    text = ""
    try:
        doc = docx.Document(file)
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
    except Exception as e:
        print(f"DOCX processing error: {e}")
    return text

def extract_resume_info(text):
    doc = nlp(text)
    
    # Initialize matcher
    matcher = Matcher(nlp.vocab)
    
    # Define patterns for email and phone
    email_pattern = [{"LIKE_EMAIL": True}]
    phone_pattern = [{"SHAPE": "ddd"}, {"SHAPE": "ddd"}, {"SHAPE": "dddd"}]
    
    matcher.add("EMAIL", [email_pattern])
    matcher.add("PHONE", [phone_pattern])
    
    matches = matcher(doc)
    
    email = ""
    phone = ""
    
    for match_id, start, end in matches:
        string_id = nlp.vocab.strings[match_id]
        span = doc[start:end]
        if string_id == "EMAIL":
            email = span.text
        elif string_id == "PHONE":
            phone = span.text
    
    # Extract name (assume first proper noun sequence is name)
    name = ""
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            name = ent.text
            break
    
    return {
        "name": name,
        "email": email,
        "phone": phone,
        "raw_text": text[:1000]  # First 1000 chars for analysis
    }

def analyze_resume_with_grok(resume_data):
    headers = {
        "Authorization": f"Bearer {GROK_API_KEY}",
        "Content-Type": "application/json"
    }
    
    prompt = f"""
    Analyze this resume and provide:
    1. Skills assessment
    2. Experience level
    3. Key strengths
    4. Areas for improvement
    5. Overall rating (1-10)
    
    Resume data:
    Name: {resume_data['name']}
    Email: {resume_data['email']}
    Phone: {resume_data['phone']}
    Text: {resume_data['raw_text']}
    """
    
    try:
        response = requests.post(
            "https://api.x.ai/v1/chat/completions",
            headers=headers,
            json={
                "model": "grok-beta",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1000
            }
        )
        
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return f"Error: {response.status_code} - {response.text}"
    
    except Exception as e:
        return f"Analysis failed: {str(e)}"

# ------------------- Routes -------------------

@app.route('/upload', methods=['POST'])
def upload_resume():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    # Extract text based on file type
    if file.filename.endswith('.pdf'):
        text = extract_text_from_pdf(file)
    elif file.filename.endswith('.docx'):
        text = extract_text_from_docx(file)
    else:
        return jsonify({"error": "Unsupported file type"}), 400
    
    # Extract basic information
    resume_data = extract_resume_info(text)
    
    # Analyze with Grok
    analysis = analyze_resume_with_grok(resume_data)
    
    return jsonify({
        "extracted_info": resume_data,
        "analysis": analysis
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
