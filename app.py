from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
import os
import difflib
import re
import random

model = joblib.load("disease_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
scaler = joblib.load("scaler.pkl")

dataset = pd.read_csv("dataset.csv")
symptom_description = pd.read_csv("symptom_Description.csv", encoding='latin1')
symptom_precaution = pd.read_csv("symptom_precaution.csv")
symptom_severity = pd.read_csv("Symptom-severity.csv")

merged = pd.merge(dataset, symptom_description, on='Disease', how='left')
merged_data = pd.merge(merged, symptom_precaution, on='Disease', how='left')

missing_descriptions_dict = {
    "Diabetes": "Diabetes is a chronic medical condition that occurs when the body is unable to regulate blood sugar (glucose) levels properly. It happens due to insufficient insulin production, the body's inability to use insulin effectively, or both. Insulin is a hormone produced by the pancreas that helps glucose enter cells for energy.",
    "Dimorphic hemmorhoids(piles)": "Dimorphic Hemorrhoids, commonly known as piles, are swollen and inflamed veins in the lower rectum and anus. They can cause discomfort, pain, and sometimes bleeding, particularly during bowel movements. Hemorrhoids are categorized into two types: internal (inside the rectum) and external (under the skin around the anus). Dimorphic hemorrhoids refer to the presence of both types simultaneously.",
    "Hypertension": "Hypertension (HTN or HT), also known as high blood pressure (HBP), is a long-term medical condition in which the blood pressure in the arteries is persistently elevated. High blood pressure typically does not cause symptoms.",
}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SymptomsInput(BaseModel):
    symptoms: str
    session_id: str = "default"

def symptom_to_vector(symptoms_list):
    input_text = " ".join([s.replace('_', ' ') for s in symptoms_list])
    transformed = vectorizer.transform([input_text])
    scaled = scaler.transform(transformed)
    return normalize(scaled)

def symptoms_are_valid(symptoms_list):
    known_symptoms = symptom_severity['Symptom'].str.lower().values
    return any(symptom.lower() in known_symptoms for symptom in symptoms_list)

SYMPTOM_SYNONYMS = {
    'fever': 'high_fever',
    'high fever': 'high_fever',
    'mild fever': 'mild_fever',
    'low fever': 'mild_fever',
    'temperature': 'high_fever',
    'hot': 'high_fever',
    'body pain': 'muscle_pain',
    'body aches': 'muscle_pain',
    'aches': 'muscle_pain',
    'pain behind eyes': 'pain_behind_the_eyes',
    'eye pain': 'pain_behind_the_eyes',
    'eyes pain': 'pain_behind_the_eyes',
    'stomach ache': 'stomach_pain', 
    'tummy pain': 'stomach_pain',
    'stomachache': 'stomach_pain',
    'belly ache': 'belly_pain',
    'abdominal': 'abdominal_pain',
    'rashes': 'skin_rash',
    'rash': 'skin_rash',
    'skin rash': 'skin_rash',
    'itchy': 'itching',
    'itch': 'itching',
    'vomit': 'vomiting',
    'throwing up': 'vomiting',
    'puke': 'vomiting',
    'nauseous': 'nausea',
    'tired': 'fatigue',
    'tiredness': 'fatigue',
    'exhausted': 'fatigue',
    'exhaustion': 'fatigue',
    'weak': 'weakness_in_limbs',
    'weakness': 'weakness_in_limbs',
    'coughing': 'cough',
    'sneezing': 'continuous_sneezing',
    'sneeze': 'continuous_sneezing',
    'shiver': 'shivering',
    'cold': 'chills',
    'feeling cold': 'chills',
    'diarrhea': 'diarrhoea',
    'loose motion': 'diarrhoea',
    'loose motions': 'diarrhoea',
    'runny nose': 'runny_nose',
    'running nose': 'runny_nose',
    'blocked nose': 'congestion',
    'stuffy nose': 'congestion',
    'breathless': 'breathlessness',
    'short of breath': 'breathlessness',
    'breathing problem': 'breathlessness',
    'chest ache': 'chest_pain',
    'dizzy': 'dizziness',
    'head spinning': 'dizziness',
    'no appetite': 'loss_of_appetite',
    'not hungry': 'loss_of_appetite',
    'lost appetite': 'loss_of_appetite',
    'not eating': 'loss_of_appetite',
    'anxious': 'anxiety',
    'stressed': 'anxiety',
    'weight gaining': 'weight_gain',
    'gaining weight': 'weight_gain',
    'weight losing': 'weight_loss',
    'losing weight': 'weight_loss',
    'constipated': 'constipation',
    'palpitation': 'palpitations',
    'heart racing': 'palpitations',
    'fast heartbeat': 'fast_heart_rate',
    'rapid heartbeat': 'fast_heart_rate',
    'sweat': 'sweating',
    'sweaty': 'sweating',
    'dehydrated': 'dehydration',
    'thirsty': 'dehydration',
    'joint ache': 'joint_pain',
    'joints pain': 'joint_pain',
    'joints ache': 'joint_pain',
    'back ache': 'back_pain',
    'backache': 'back_pain',
    'neck ache': 'neck_pain',
    'knee ache': 'knee_pain',
    'depression': 'depression',
    'depressed': 'depression',
    'sad': 'depression',
    'irritated': 'irritability',
    'restless': 'restlessness',
    'cant sleep': 'restlessness',
    'insomnia': 'restlessness',
    'lose motion': 'diarrhoea',
}

def extract_symptoms_from_text(raw_text):
    known_symptoms_spaces = symptom_severity['Symptom'].str.lower().str.replace('_', ' ').tolist()
    known_symptoms_underscore = symptom_severity['Symptom'].str.lower().tolist()
    
    symptom_map = {}
    for s in symptom_severity['Symptom'].values:
        symptom_map[s.lower().replace('_', ' ')] = s.lower()
        symptom_map[s.lower()] = s.lower()
    
    for synonym, actual in SYMPTOM_SYNONYMS.items():
        symptom_map[synonym] = actual
    
    text = raw_text.lower().strip()
    
    text = re.sub(r'\bi am having\b', '', text)
    text = re.sub(r'\bi have\b', '', text)
    text = re.sub(r'\bim having\b', '', text)
    text = re.sub(r'\bi got\b', '', text)
    text = re.sub(r'\bfeeling\b', '', text)
    text = re.sub(r'\bsuffering from\b', '', text)
    text = re.sub(r'\bexperiencing\b', '', text)
    
    text = re.sub(r'\s+and\s+', ', ', text)
    text = re.sub(r'\s+also\s+', ', ', text)
    text = re.sub(r'\s+plus\s+', ', ', text)
    text = re.sub(r'\s+with\s+', ', ', text)
    text = re.sub(r'\s+then\s+', ', ', text)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    matched_symptoms = []
    
    all_patterns = list(symptom_map.keys())
    all_patterns.sort(key=len, reverse=True)
    
    remaining_text = text
    for pattern in all_patterns:
        if pattern in remaining_text:
            matched_symptoms.append(symptom_map[pattern])
            remaining_text = remaining_text.replace(pattern, ' ')
    
    remaining_words = remaining_text.replace(',', ' ').split()
    for word in remaining_words:
        word = word.strip()
        if len(word) < 3:
            continue
        if word in symptom_map:
            matched_symptoms.append(symptom_map[word])
    
    seen = set()
    unique_symptoms = []
    
    def add_symptom(s):
        if s not in seen:
            seen.add(s)
            unique_symptoms.append(s)

    words_list = text.split()
    
    for s in matched_symptoms:
        is_negated = False
        symptom_in_text_variants = [k for k, v in symptom_map.items() if v == s]
        
        for variant in symptom_in_text_variants:
            if f"no {variant}" in text or f"not {variant}" in text or f"without {variant}" in text:
                is_negated = True
                print(f"[INFO] Negation detected: 'no/not {variant}' -> Excluding '{s}'")
                break
        
        if not is_negated:
            add_symptom(s)
        
    if len(remaining_text.strip()) > 3:
        potential_words = remaining_text.replace(',', ' ').split()
        all_keys = list(symptom_map.keys())
        
        for word in potential_words:
            if len(word) < 4: continue
            if word in ["and", "the", "with", "for", "also", "then", "have", "had", "got"]: continue
            
            if f"no {word}" in text or f"not {word}" in text:
                continue

            matches = difflib.get_close_matches(word, all_keys, n=1, cutoff=0.85)
            if matches:
                 match = matches[0]
                 print(f"[INFO] Fuzzy match: '{word}' -> '{match}' -> '{symptom_map[match]}'")
                 add_symptom(symptom_map[match])

    return unique_symptoms

DISEASE_SPECIALTY_MAP = {
    "fungal infection": "dermatologist",
    "acne": "dermatologist",
    "psoriasis": "dermatologist",
    "impetigo": "dermatologist",
    "allergy": "allergist",
    "drug reaction": "allergist",
    "gerd": "gastroenterologist",
    "peptic ulcer diseae": "gastroenterologist",
    "gastroenteritis": "gastroenterologist",
    "chronic cholestasis": "gastroenterologist",
    "hepatitis a": "gastroenterologist",
    "hepatitis b": "gastroenterologist",
    "hepatitis c": "gastroenterologist",
    "hepatitis d": "gastroenterologist",
    "hepatitis e": "gastroenterologist",
    "alcoholic hepatitis": "gastroenterologist",
    "jaundice": "gastroenterologist",
    "heart attack": "cardiologist",
    "hypertension": "cardiologist",
    "diabetes": "endocrinologist",
    "hyperthyroidism": "endocrinologist",
    "hypothyroidism": "endocrinologist",
    "hypoglycemia": "endocrinologist",
    "bronchial asthma": "pulmonologist",
    "pneumonia": "pulmonologist",
    "tuberculosis": "pulmonologist",
    "migraine": "neurologist",
    "paralysis (brain hemorrhage)": "neurologist",
    "cervical spondylosis": "neurologist",
    "osteoarthristis": "orthopedic",
    "arthritis": "orthopedic",
    "dengue": "general physician",
    "malaria": "general physician",
    "typhoid": "general physician",
    "chicken pox": "general physician",
    "common cold": "general physician",
    "urinary tract infection": "urologist",
    "dimorphic hemmorhoids(piles)": "gastroenterologist",
    "varicose veins": "vascular surgeon",
    "aids": "infectious disease specialist",
}

def get_recommended_specialty(disease):
    disease_lower = disease.lower().strip()
    return DISEASE_SPECIALTY_MAP.get(disease_lower, "general physician")

INTENT_PATTERNS = {
    "greeting": {
        "keywords": {"hi", "hello", "hey", "greetings", "howdy", "hola", "salaam", 
                    "assalamualaikum", "salam", "sup", "yo", "hii", "hiii", "helloo", 
                    "hellooo", "heya", "hiya", "namaste", "hy", "helo", "hellow",
                    "morning", "evening", "afternoon"},
        "phrases": ["good morning", "good afternoon", "good evening", "good night",
                   "what's up", "whats up", "how are you", "how r u", "how do you do",
                   "hey there", "hi there", "hello there", "hows it going", "how's it going",
                   "nice to meet you", "pleased to meet you"],
        "responses": [
            "Hello! 👋 I'm BotDoc, your AI health assistant. How can I help you today?\n\nTo check your symptoms, please describe at least 5 symptoms separated by commas.",
            "Hi there! 😊 Welcome to BotDoc! I'm here to help with your health concerns.\n\nTell me your symptoms (minimum 5) and I'll try to identify possible conditions.",
            "Greetings! 🏥 I'm BotDoc, ready to assist you with health questions.\n\nDescribe your symptoms (at least 5, comma-separated) for a health assessment.",
            "Hey! 👋 Nice to see you! I'm your AI health buddy.\n\nHow are you feeling today? If you have any symptoms, list at least 5 and I'll help analyze them.",
        ]
    },
    "how_are_you": {
        "keywords": set(),
        "phrases": ["how are you", "how r u", "how are u", "hows you", "how's you",
                   "how you doing", "how are you doing", "how have you been",
                   "are you okay", "are you fine", "you okay", "you good"],
        "responses": [
            "I'm doing great, thank you for asking! 😊 I'm always ready to help.\n\nHow about you? If you're not feeling well, tell me your symptoms!",
            "I'm wonderful, thanks! 💙 As an AI, I'm always at 100%!\n\nMore importantly, how are YOU feeling? Any health concerns I can help with?",
            "Doing fantastic! 🌟 Ready to assist you with any health questions.\n\nHow are you feeling today?",
        ]
    },
    "acknowledgment": {
        "keywords": {"ok", "okay", "fine", "alright", "sure", "right", "understood",
                    "gotcha", "cool", "nice", "good", "great", "perfect", "amazing",
                    "k", "kk", "okie", "okk", "okayy", "okey", "noted", "agreed"},
        "phrases": ["got it", "i see", "i understand", "makes sense", "that's fine", 
                   "sounds good", "no problem", "no worries", "all good", "that's great",
                   "fair enough", "i get it", "understood", "roger that", "copy that"],
        "responses": [
            "Great! 👍 Is there anything specific you'd like to know about your health?\n\nFeel free to describe your symptoms whenever you're ready.",
            "Understood! 😊 I'm here whenever you need help.\n\nJust list your symptoms (at least 5) when you're ready.",
            "Perfect! ✨ Let me know if you have any symptoms you'd like me to analyze.",
            "Alright! 👌 I'm standing by to help with any health concerns.",
        ]
    },
    "thanks": {
        "keywords": {"thanks", "thank", "thankyou", "thx", "thnx", "ty", "tysm", 
                    "appreciated", "grateful", "thankful", "cheers"},
        "phrases": ["thank you", "thanks a lot", "many thanks", "thanks so much",
                   "thank you so much", "i appreciate it", "much appreciated",
                   "thanks for your help", "thanks for helping", "thank you very much",
                   "thanks a bunch", "thanks tons"],
        "responses": [
            "You're welcome! 😊 Take care of your health. Feel free to come back anytime!",
            "My pleasure! 🌟 Remember to consult a doctor for proper diagnosis. Stay healthy!",
            "Happy to help! 💙 If you have more symptoms to discuss, I'm always here.",
            "Anytime! 😄 Your health is important. Don't hesitate to reach out again!",
            "No problem at all! 🙌 Wishing you the best of health!",
        ]
    },
    "farewell": {
        "keywords": {"bye", "goodbye", "cya", "later", "ciao", "adios", "cheerio",
                    "byebye", "tata", "farewell", "peace", "gtg", "bbye"},
        "phrases": ["see you", "see ya", "take care", "have a nice day", "gotta go",
                   "talk later", "catch you later", "good bye", "bye bye", "bye for now",
                   "until next time", "have a good one", "i gotta go", "i have to go",
                   "leaving now", "see you later", "peace out"],
        "responses": [
            "Goodbye! 👋 Take care of your health and feel free to return anytime!",
            "See you later! 🌟 Remember, your health matters. Stay safe!",
            "Take care! 💙 Wishing you good health. Come back whenever you need help!",
            "Bye! 😊 Have a wonderful day and stay healthy!",
            "Farewell! 🏥 Don't hesitate to come back if you have any health concerns.",
        ]
    },
    "help": {
        "keywords": {"help", "assist", "support", "guide", "explain", "instructions"},
        "phrases": ["what can you do", "how does this work", "what do you do",
                   "how to use", "help me", "i need help", "can you help",
                   "what are you", "who are you", "your purpose", "how do i use",
                   "what is this", "explain yourself", "what's your job",
                   "tell me about yourself", "what are your capabilities"],
        "responses": [
            "I'm BotDoc, your AI Health Assistant! 🏥\n\n**How to use me:**\n1. Enter at least 5 symptoms separated by commas\n2. Example: headache, fever, fatigue, body aches, chills\n3. I'll analyze your symptoms and suggest possible conditions\n\n⚠️ Note: This is for informational purposes only. Always consult a doctor for proper diagnosis.",
            "Welcome to BotDoc! 🤖 I can help analyze your symptoms.\n\n**Instructions:**\n• List at least 5 symptoms (comma-separated)\n• Be as specific as possible\n• Example: nausea, vomiting, stomach pain, loss of appetite, acidity\n\nI'll provide possible conditions and precautions. Remember to see a healthcare professional for accurate diagnosis!",
        ]
    },
    "affirmative": {
        "keywords": {"yes", "yea", "yep", "yup", "yeah", "ya", "absolutely", 
                    "definitely", "certainly", "indeed", "correct", "sure", "surely",
                    "positive", "affirmative", "aye", "true", "yess", "yesss"},
        "phrases": ["of course", "for sure", "you bet", "that's right", "i agree",
                   "sounds right", "that's correct", "absolutely right", "yes please",
                   "yes i do", "yes i am", "i do", "i will", "i would"],
        "responses": [
            "Great! 👍 Go ahead and describe your symptoms (at least 5, separated by commas).",
            "Perfect! I'm ready to help. Please enter your symptoms now.",
            "Awesome! 😊 Tell me what symptoms you're experiencing.",
            "Excellent! Let's get started. What symptoms are you having?",
        ]
    },
    "negative": {
        "keywords": {"no", "nope", "nah", "never", "nay", "negative", "nada"},
        "phrases": ["no thanks", "not now", "maybe later", "not really", "i don't think so",
                   "no thank you", "not yet", "not at the moment", "i'm good",
                   "no need", "that's not it", "i don't want", "no i don't"],
        "responses": [
            "No problem! 😊 I'm here whenever you need me. Just type your symptoms when you're ready.",
            "That's okay! Take your time. I'll be here when you want to discuss your health concerns.",
            "Alright! 👌 Feel free to come back anytime you need health assistance.",
            "No worries! 💙 I'm available 24/7 whenever you need help.",
        ]
    },
    "feeling_unwell": {
        "keywords": {"sick", "unwell", "ill", "terrible", "awful", "horrible",
                    "suffering", "hurting", "aching", "pain", "painful"},
        "phrases": ["feeling sick", "not feeling well", "feeling bad", "feel terrible",
                   "i'm sick", "i am sick", "feeling ill", "not feeling good",
                   "don't feel well", "feeling unwell", "i feel bad", "i feel awful",
                   "i'm not okay", "i'm not well", "something is wrong", "i feel weird",
                   "i'm in pain", "it hurts", "i'm suffering"],
        "responses": [
            "I'm sorry to hear you're not feeling well! 💙 Let me help you.\n\nPlease describe your symptoms in detail - enter at least 5 symptoms separated by commas\n(e.g., headache, fever, fatigue, nausea, body aches).",
            "Oh no! 😟 I want to help you feel better.\n\nPlease list at least 5 symptoms you're experiencing, separated by commas, and I'll try to identify what might be wrong.",
            "I'm here to help! 🏥 Tell me more about how you're feeling.\n\nDescribe at least 5 symptoms and I'll analyze them for possible conditions.",
        ]
    },
    "confused": {
        "keywords": {"huh", "confused", "unclear", "idk", "dunno", "lost"},
        "phrases": ["i don't know", "i dont know", "not sure", "i'm confused", 
                   "what do you mean", "don't understand", "what should i do",
                   "i'm lost", "can you explain", "i don't get it", "what now",
                   "im not sure", "what to do", "how do i"],
        "responses": [
            "No worries! 😊 Here's how I work:\n\n1. Think about what symptoms you're experiencing\n2. List at least 5 symptoms separated by commas\n3. Example: cough, fever, tiredness, headache, sore throat\n\nI'll then analyze them and suggest possible conditions!",
            "Let me clarify! 🤔 I'm a symptom analyzer.\n\nJust tell me what you're feeling (at least 5 symptoms, comma-separated) and I'll help identify possible health conditions.",
            "Happy to explain! 📋\n\nSimply type your symptoms like this:\n*headache, dizziness, nausea, fatigue, weakness*\n\nI need at least 5 symptoms to make an accurate prediction.",
        ]
    },
    "small_talk": {
        "keywords": {"bored", "lonely", "chat", "talk", "friend", "company"},
        "phrases": ["just chatting", "just talking", "want to chat", "want to talk",
                   "let's chat", "lets talk", "keep me company", "i'm bored",
                   "talk to me", "chat with me", "just wanted to say hi"],
        "responses": [
            "I'd love to chat! 😊 While I'm mainly a health assistant, I'm happy to keep you company.\n\nIs there anything about your health you'd like to discuss?",
            "Hey, I'm always here to talk! 💬 Though I specialize in health topics, feel free to share what's on your mind.",
            "Nice to have you here! 🌟 I'm your friendly health bot. Let me know if you have any health questions!",
        ]
    },
    "about_bot": {
        "keywords": {"bot", "robot", "ai", "artificial", "machine", "computer"},
        "phrases": ["are you a bot", "are you real", "are you human", "are you a robot",
                   "what are you", "who made you", "who created you", "are you ai",
                   "are you artificial intelligence", "you're a bot", "bot right"],
        "responses": [
            "Yes, I'm BotDoc! 🤖 I'm an AI-powered health assistant.\n\nI can analyze your symptoms and suggest possible conditions. While I'm not a real doctor, I can help point you in the right direction!",
            "That's right! 🏥 I'm an AI chatbot designed to help with health concerns.\n\nTell me your symptoms and I'll do my best to help identify what might be going on.",
            "You got me! 😄 I'm an AI health assistant called BotDoc.\n\nMy purpose is to analyze symptoms and provide health information. How can I help you today?",
        ]
    },
    "health_query": {
        "keywords": {"doctor", "hospital", "medicine", "treatment", "cure", "disease",
                    "condition", "diagnosis", "prescription", "appointment"},
        "phrases": ["should i see a doctor", "do i need a doctor", "find a doctor",
                   "book appointment", "need medicine", "what medicine", "need treatment",
                   "how to cure", "is it serious", "should i be worried", "is this dangerous"],
        "responses": [
            "For medical advice, I recommend consulting a healthcare professional. 👨‍⚕️\n\nI can help analyze your symptoms first! Just list at least 5 symptoms and I'll suggest possible conditions and whether you should seek immediate care.",
            "Great question! 🏥 While I can provide information, a real doctor should make the final call.\n\nTell me your symptoms (at least 5) and I'll help you understand what might be going on.",
            "I understand your concern! 💙 Let me help by analyzing your symptoms first.\n\nDescribe at least 5 symptoms and I'll recommend whether you should see a specialist.",
        ]
    },
    "emergency": {
        "keywords": {"emergency", "dying", "severe", "critical", "urgent", "ambulance"},
        "phrases": ["call ambulance", "need ambulance", "i'm dying", "chest pain severe",
                   "can't breathe", "heart attack", "stroke", "bleeding heavily",
                   "severe pain", "please help emergency", "this is urgent"],
        "responses": [
            "🚨 **THIS SOUNDS LIKE AN EMERGENCY!**\n\nPlease call emergency services immediately:\n• **Pakistan:** 1122 (Rescue)\n• **General Emergency:** 115\n\nDo not wait for an AI response in a medical emergency. Get professional help NOW!",
            "⚠️ **URGENT: Please seek immediate medical attention!**\n\nCall your local emergency number:\n• **Rescue:** 1122\n• **Ambulance:** 115\n\nYour safety is the priority. Please get help immediately!",
        ]
    },
    "positive_feeling": {
        "keywords": {"happy", "great", "wonderful", "fantastic", "amazing", "excellent",
                    "healthy", "better", "good", "well", "fine", "awesome"},
        "phrases": ["i feel great", "i'm fine", "feeling good", "i'm healthy", "feeling better",
                   "i'm doing well", "feeling wonderful", "i'm okay", "nothing wrong",
                   "i feel good", "all is well", "i'm alright"],
        "responses": [
            "That's wonderful to hear! 🎉 I'm glad you're feeling good!\n\nRemember, I'm here if you ever have any health concerns in the future.",
            "Great news! 😊 Stay healthy and take care of yourself!\n\nFeel free to come back anytime you need health assistance.",
            "Awesome! 🌟 Keep up the good health!\n\nIf you ever experience any symptoms, don't hesitate to reach out.",
        ]
    },
}

def classify_intent(text):
    """Enhanced intent classification with NLP-like scoring"""
    text = text.strip().lower()
    text_clean = re.sub(r'[^\w\s]', '', text)
    words = set(text_clean.split())
    
    intent_scores = {}
    
    for intent_name, patterns in INTENT_PATTERNS.items():
        score = 0
        
        # Keyword matching (2 points per keyword)
        keyword_matches = words & patterns["keywords"]
        score += len(keyword_matches) * 2
        
        # Phrase matching (4 points per phrase - higher weight for exact phrases)
        for phrase in patterns["phrases"]:
            if phrase in text:
                score += 4
        
        # Boost score for short messages (likely conversational)
        if len(words) <= 3 and score > 0:
            score += 3
        elif len(words) <= 5 and score > 0:
            score += 2
        
        # Exact match bonus
        if text_clean in patterns["keywords"]:
            score += 5
        
        intent_scores[intent_name] = score
    
    if intent_scores:
        best_intent = max(intent_scores, key=intent_scores.get)
        if intent_scores[best_intent] > 0:
            # Calculate confidence based on score
            confidence = min(intent_scores[best_intent] / 12, 1.0)
            response = random.choice(INTENT_PATTERNS[best_intent]["responses"])
            return {
                "intent": best_intent,
                "confidence": confidence,
                "response": response
            }
    
    return None

async def translate_to_english(text):
    if not text or not text.strip():
        return text, 'en', False
    
    if not TRANSLATION_ENABLED or not GOOGLE_TRANSLATE_API_KEY:
        return text, 'unknown', False
    
    try:
        async with aiohttp.ClientSession() as session:
            detect_url = f"https://translation.googleapis.com/language/translate/v2/detect?key={GOOGLE_TRANSLATE_API_KEY}"
            translate_url = f"https://translation.googleapis.com/language/translate/v2?key={GOOGLE_TRANSLATE_API_KEY}"
            
            async with session.post(detect_url, data={'q': text}) as detect_response:
                detect_data = await detect_response.json()
            
            if 'error' in detect_data:
                print(f"[TRANSLATION ERROR] Detection failed: {detect_data['error']}")
                return text, 'unknown', False
            
            detected_lang = detect_data['data']['detections'][0][0]['language']
            confidence = detect_data['data']['detections'][0][0].get('confidence', 0)
            
            print(f"[TRANSLATION] Detected language: {detected_lang} (confidence: {confidence})")
            
            if detected_lang == 'en':
                return text, 'en', False
            
            async with session.post(translate_url, data={
                'q': text,
                'target': 'en',
                'source': detected_lang
            }) as translate_response:
                translate_data = await translate_response.json()
            
            if 'error' in translate_data:
                print(f"[TRANSLATION ERROR] Translation failed: {translate_data['error']}")
                return text, detected_lang, False
            
            translated_text = translate_data['data']['translations'][0]['translatedText']
            translated_text = html.unescape(translated_text)
            
            print(f"[TRANSLATION] {detected_lang} -> en: '{text}' -> '{translated_text}'")
            return translated_text, detected_lang, True
            
    except Exception as e:
        print(f"[TRANSLATION ERROR] {e}")
        return text, 'unknown', False

@app.post("/transcribe/")
async def transcribe_audio(data: dict):
    audio_content = data.get('audio_content')
    
    if not audio_content:
        raise HTTPException(status_code=400, detail="Missing audio_content")
    
    if "," in audio_content:
        audio_content = audio_content.split(",")[1]
        
    url = f"https://speech.googleapis.com/v1/speech:recognize?key={GOOGLE_TRANSLATE_API_KEY}"
    
    payload = {
        "config": {
            "encoding": "WEBM_OPUS",
            "sampleRateHertz": 48000,
            "languageCode": "en-US",
            "alternativeLanguageCodes": ["ur-PK", "hi-IN", "ar-SA"],
            "enableAutomaticPunctuation": True
        },
        "audio": {
            "content": audio_content
        }
    }
    
    print("[INFO] Sending audio for transcription...")
    try:
        headers = {
            "Content-Type": "application/json",
            "Referer": "http://localhost:8000" 
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as response:
                result = await response.json()
        
        if "error" in result:
            print(f"[SPEECH ERROR] {result['error']}")
            raise HTTPException(status_code=500, detail=f"Speech API Error: {result['error'].get('message', 'Unknown error')}")
            
        if "results" not in result:
            return {"transcript": ""}
            
        transcript = ""
        for res in result["results"]:
            if "alternatives" in res:
                transcript += res["alternatives"][0]["transcript"] + " "
                
        transcript = transcript.strip()
        print(f"[INFO] Transcribed: {transcript}")
        
        translated_text, lang, translated = await translate_to_english(transcript)
        
        return {
            "transcript": transcript,
            "translated_transcript": translated_text if translated else transcript,
            "detected_language": lang
        }
        
    except Exception as e:
        print(f"[ERROR] Transcribe failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

SESSIONS = {}

@app.post("/predict/")
async def predict_disease(input_data: SymptomsInput):
    raw_input = input_data.symptoms.strip()
    
    print(f"[INFO] Input: {raw_input}")
    
    raw_input_lower = raw_input.lower()
    
    intent_result = classify_intent(raw_input_lower)
    
    extracted_symptoms = extract_symptoms_from_text(raw_input_lower)
    
    # Handle conversational intents (greetings, help, etc.)
    if intent_result and intent_result["confidence"] >= 0.5 and len(extracted_symptoms) == 0:
        return {
            "intent": intent_result["intent"],
            "confidence": intent_result["confidence"],
            "message": intent_result["response"],
            "is_conversation": True
        }

    # No symptoms found
    if not extracted_symptoms:
        return {
            "error": "I couldn't identify any symptoms in that message. Could you try describing them differently?",
            "message": "I couldn't identify any symptoms in that message. Could you try describing them differently?"
        }
    
    unique_symptoms = list(set(extracted_symptoms))
    unique_symptoms_count = len(unique_symptoms)
    
    # Need at least 5 symptoms for prediction
    if unique_symptoms_count < 5:
        missing_count = 5 - unique_symptoms_count
        symptom_list_str = ", ".join([s.replace('_', ' ') for s in unique_symptoms])
        
        response_msg = f"I've noted: **{symptom_list_str}**.\n\nI need **{missing_count} more** symptoms to make an accurate prediction. Please enter all your symptoms in one message, separated by commas."
        
        return {
            "message": response_msg,
            "is_conversation": True,
            "current_symptoms": unique_symptoms,
            "count": unique_symptoms_count
        }

    # We have 5+ symptoms - make prediction
    print(f"[INFO] Predicting with {unique_symptoms_count} symptoms: {unique_symptoms}")
    
    try:
        final_vector = symptom_to_vector(unique_symptoms)
        
        prediction = model.predict(final_vector)[0]
        confidences = model.predict_proba(final_vector)[0]
        confidence_score = max(confidences)
        
        desc = missing_descriptions_dict.get(prediction, "")
        if not desc:
            desc_row = merged_data[merged_data['Disease'] == prediction]
            if not desc_row.empty:
                desc = desc_row.iloc[0]['Description']
        
        precautions = []
        prec_row = symptom_precaution[symptom_precaution['Disease'] == prediction]
        if not prec_row.empty:
            precautions = [
                prec_row.iloc[0]['Precaution_1'],
                prec_row.iloc[0]['Precaution_2'],
                prec_row.iloc[0]['Precaution_3'],
                prec_row.iloc[0]['Precaution_4']
            ]
            precautions = [p for p in precautions if isinstance(p, str)]
        
        specialty = get_recommended_specialty(prediction)
        
        return {
            "predicted_disease": prediction,
            "confidence": float(confidence_score),
            "description": desc,
            "precautions": precautions,
            "recommended_specialty": specialty,
            "symptoms_used": unique_symptoms,
            "show_booking_option": True
        }
        
    except Exception as e:
        print(f"[ERROR] Prediction logic error: {e}")
        raise HTTPException(status_code=500, detail="Error during disease prediction")

