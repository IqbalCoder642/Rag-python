import streamlit as st
import cv2
import numpy as np
import face_recognition
from PIL import Image
import os

# ============ LAYER 1: Face Loading & Encoding ============
def load_known_faces(path="images"):
    """Load known faces and their encodings from directory."""
    known_encodings = []
    known_names = []
    known_metadata = []

    if not os.path.exists(path):
        return known_encodings, known_names, known_metadata

    for filename in os.listdir(path):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(path, filename)
            img = face_recognition.load_image_file(img_path)
            encoding = face_recognition.face_encodings(img)
            if encoding:
                known_encodings.append(encoding[0])
                known_names.append(os.path.splitext(filename)[0])
                known_metadata.append({"file": filename, "path": img_path})

    return known_encodings, known_names, known_metadata


# ============ LAYER 2: Facial Landmarks Detection ============
def detect_facial_landmarks(image, face_locations):
    """Detect 68 facial landmarks for each detected face."""
    landmarks_list = []
    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    for face_location in face_locations:
        landmarks = face_recognition.face_landmarks(rgb_img, [face_location])
        landmarks_list.append(landmarks)
    
    return landmarks_list


def draw_facial_landmarks(image, landmarks_list):
    """Draw facial landmarks on image."""
    for landmarks_dict_list in landmarks_list:
        if landmarks_dict_list:  # Check if landmarks exist
            for landmarks_dict in landmarks_dict_list:
                for facial_feature in landmarks_dict:
                    for point in landmarks_dict[facial_feature]:
                        cv2.circle(image, point, 2, (255, 0, 0), 1)
    return image


# ============ LAYER 3: Multi-Layer Confidence Scoring ============
def compute_confidence_layers(face_encoding, known_encodings, known_names):
    """
    Compute multi-layer confidence scores:
    - Layer 1: Distance-based matching
    - Layer 2: Threshold-based confidence
    - Layer 3: Best match validation
    """
    if len(known_encodings) == 0:
        return {"name": "Unknown", "confidence": 0.0, "distance": 1.0, "valid": False}

    # Layer 1: Face distance calculation
    face_distances = face_recognition.face_distance(known_encodings, face_encoding)
    
    # Layer 2: Find best matches
    matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
    
    # Layer 3: Confidence calculation
    best_match_idx = np.argmin(face_distances) if len(face_distances) > 0 else -1
    best_distance = face_distances[best_match_idx] if best_match_idx >= 0 else 1.0
    
    # Confidence score: inverted distance (0.6 distance = 40% confidence, 0.0 = 100%)
    confidence = max(0.0, 1.0 - best_distance) if best_distance <= 0.6 else 0.0
    
    result = {
        "name": known_names[best_match_idx] if best_match_idx >= 0 else "Unknown",
        "confidence": confidence,
        "distance": best_distance,
        "valid": confidence > 0.3,
        "all_distances": face_distances.tolist()
    }
    
    return result


# ============ LAYER 4: Advanced Face Recognition ============
def recognize_faces_advanced(image, known_encodings, known_names, detect_landmarks=True, show_confidence=True):
    """
    Advanced face recognition with multiple detection layers.
    """
    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    face_locations = face_recognition.face_locations(rgb_img, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_img, face_locations)
    
    # Detect landmarks
    landmarks_list = detect_facial_landmarks(image, face_locations) if detect_landmarks else []
    
    results = []
    
    for idx, ((top, right, bottom, left), face_encoding) in enumerate(zip(face_locations, face_encodings)):
        # Multi-layer confidence scoring
        confidence_result = compute_confidence_layers(face_encoding, known_encodings, known_names)
        results.append(confidence_result)
        
        # Draw bounding box
        color = (0, 255, 0) if confidence_result["valid"] else (0, 0, 255)
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        
        # Draw name and confidence
        label = f"{confidence_result['name']}"
        if show_confidence:
            label += f" ({confidence_result['confidence']:.2%})"
        
        cv2.putText(image, label, (left, top - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(image, f"D: {confidence_result['distance']:.3f}", (left, top - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
    
    # Draw landmarks
    if detect_landmarks:
        image = draw_facial_landmarks(image, landmarks_list)
    
    return image, results


# ============ STREAMLIT UI ============
st.title("👤 Advanced OpenCV Face Recognition System")
st.write("Multi-layer face detection with landmarks and confidence scoring.")

col1, col2 = st.columns(2)
with col1:
    detect_landmarks = st.checkbox("Detect Facial Landmarks", value=True)
with col2:
    show_confidence = st.checkbox("Show Confidence Score", value=True)

option = st.radio("Choose Input Method", ["Upload Image", "Webcam"])

known_encodings, known_names, known_metadata = load_known_faces()

if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        img = np.array(Image.open(uploaded_file))
        result_img, results = recognize_faces_advanced(img, known_encodings, known_names, 
                                                       detect_landmarks=detect_landmarks,
                                                       show_confidence=show_confidence)
        
        st.image(result_img, caption="Recognition Result", use_container_width=True)
        
        # Display detailed results
        if results:
            st.subheader("Detection Results")
            for idx, result in enumerate(results):
                with st.expander(f"Face {idx + 1}: {result['name']}"):
                    st.write(f"**Name:** {result['name']}")
                    st.write(f"**Confidence:** {result['confidence']:.2%}")
                    st.write(f"**Distance:** {result['distance']:.4f}")
                    st.write(f"**Valid Match:** {'✓ Yes' if result['valid'] else '✗ No'}")

else:  # Webcam
    cam = st.camera_input("Take a picture")
    if cam:
        img = Image.open(cam)
        img_np = np.array(img)
        result_img, results = recognize_faces_advanced(img_np, known_encodings, known_names,
                                                       detect_landmarks=detect_landmarks,
                                                       show_confidence=show_confidence)
        
        st.image(result_img, caption="Recognition Result", use_container_width=True)
        
        # Display detailed results
        if results:
            st.subheader("Detection Results")
            for idx, result in enumerate(results):
                with st.expander(f"Face {idx + 1}: {result['name']}"):
                    st.write(f"**Name:** {result['name']}")
                    st.write(f"**Confidence:** {result['confidence']:.2%}")
                    st.write(f"**Distance:** {result['distance']:.4f}")
                    st.write(f"**Valid Match:** {'✓ Yes' if result['valid'] else '✗ No'}")

