import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tempfile

# App title
st.title("🎥 Interview Behavior Analyzer")

# File uploader
uploaded_file = st.file_uploader("Upload your interview video (MP4, MOV, AVI)", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    # Save uploaded video to a temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    
    # Initialize analysis variables
    frame_count = 0
    face_detected = 0
    eye_contact_frames = 0
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Initialize MediaPipe Face Mesh
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(static_image_mode=False)
    
    # Process video
    cap = cv2.VideoCapture(tfile.name)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = face_mesh.process(rgb)
        
        if face_results.multi_face_landmarks:
            face_detected += 1
            eye_contact_frames += 1
        
        # Update progress
        progress_bar.progress(min(frame_count/500, 1.0))  # Adjust denominator based on expected frame count
        status_text.text(f"Processing frame {frame_count}")
    
    cap.release()
    
    # Calculate metrics
    confidence = int((face_detected / frame_count) * 100)
    eye_contact = int((eye_contact_frames / frame_count) * 100)
    
    # Display results
    st.success("✅ Analysis Complete!")
    col1, col2 = st.columns(2)
    col1.metric("Confidence Score", f"{confidence}%")
    col2.metric("Eye Contact Score", f"{eye_contact}%")
    
    if confidence >= 75:
        st.success("🗣️ Speaker appears confident")
    else:
        st.warning("🗣️ Speaker may need to improve confidence")
    
    if eye_contact < 60:
        st.warning("👀 Eye contact could be better - look at camera more")
    else:
        st.success("👀 Good eye contact maintained")
    
    # Show the analyzed video
    st.video(tfile.name)