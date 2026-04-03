# 🎥 YouTube Video Content Summarizer

This project summarizes YouTube videos using **Gemini (Google Generative AI)** and **Streamlit**.

## Features

* Extract YouTube transcript
* Generate AI summary
* Streamlit UI
* History of summaries
* Gemini LLM integration

## Tech Stack

* Python
* Streamlit
* LangChain
* Gemini API
* YouTube Transcript API

## Setup Instructions

### 1. Clone repository

git clone https://github.com/your-username/youtube-video-summarizer.git

### 2. Go to project folder

cd youtube-video-summarizer

### 3. Create virtual environment

python -m venv venv

### 4. Activate environment

Windows:
venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

### 5. Install dependencies

pip install -r requirements.txt

### 6. Create .env file

GOOGLE_API_KEY=your_api_key_here

### 7. Run app

streamlit run app.py
