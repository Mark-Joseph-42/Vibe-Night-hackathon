# app_launcher.py

# ==============================================================================
# ===== UNIFIED IMPORTS - All necessary libraries for all three apps =========
# ==============================================================================
import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time
import random
import threading
import pyttsx3
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from PIL import Image, ImageSequence
from enum import Enum
from screeninfo import get_monitors

# ==============================================================================
# ===== GLOBAL HELPER FUNCTION =================================================
# ==============================================================================

def letterbox_frame(frame, target_w, target_h):
    """Resizes a frame to fit within target dimensions while maintaining aspect ratio."""
    h, w, _ = frame.shape
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h))
    
    background = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    background[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return background

# ==============================================================================
# ===== APP 1: GESTURE RECOGNIZER (THE REWARD) =================================
# ==============================================================================

def run_gesture_recognizer():
    """
    Launches the Gesture Recognition application (The Meme Summoner).
    This app recognizes hand, face, and body poses from a webcam and can be trained
    to associate them with specific media files (images, GIFs, videos).
    """

    # --- Constants and Configuration ---
    ACTIONS_FILE = "trained_actions.pkl"
    RECOGNITION_THRESHOLD = 0.94
    VERIFICATION_DURATION = 1.0
    RELATIONAL_TOLERANCE = 0.15
    RECOGNITION_COOLDOWN = 2.0

    # --- MediaPipe Initialization ---
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    # --- Helper Functions for Pose Analysis ---
    def normalize_pose(landmarks):
        if not landmarks: return None
        left_shoulder = landmarks[mp_holistic.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value]
        if left_shoulder.visibility < 0.5 or right_shoulder.visibility < 0.5: return None
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_dist = np.sqrt((left_shoulder.x - right_shoulder.x)**2 + (left_shoulder.y - right_shoulder.y)**2)
        if shoulder_dist < 0.05: return None
        normalized_landmarks = []
        for lm in landmarks:
            normalized_landmarks.append((lm.x - center_x) / shoulder_dist)
            normalized_landmarks.append((lm.y - center_y) / shoulder_dist)
        return np.array(normalized_landmarks)

    def normalize_hand(landmarks):
        if not landmarks: return None
        wrist = landmarks[mp_holistic.HandLandmark.WRIST.value]
        middle_mcp = landmarks[mp_holistic.HandLandmark.MIDDLE_FINGER_MCP.value]
        center_x, center_y = wrist.x, wrist.y
        scale = np.sqrt((wrist.x - middle_mcp.x)**2 + (wrist.y - middle_mcp.y)**2)
        if scale < 0.01: return None
        normalized_landmarks = []
        for lm in landmarks:
            normalized_landmarks.append((lm.x - center_x) / scale)
            normalized_landmarks.append((lm.y - center_y) / scale)
        return np.array(normalized_landmarks)

    def normalize_face(landmarks):
        if not landmarks: return None
        nose_tip = landmarks[1]
        left_eye, right_eye = landmarks[130], landmarks[359]
        center_x, center_y = nose_tip.x, nose_tip.y
        scale = np.sqrt((left_eye.x - right_eye.x)**2 + (left_eye.y - right_eye.y)**2)
        if scale < 0.01: return None
        normalized_landmarks = []
        for lm in landmarks:
            normalized_landmarks.append((lm.x - center_x) / scale)
            normalized_landmarks.append((lm.y - center_y) / scale)
        return np.array(normalized_landmarks)

    def calculate_relational_metrics(pose_landmarks):
        if not pose_landmarks: return None
        left_shoulder = pose_landmarks[mp_holistic.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = pose_landmarks[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value]
        if left_shoulder.visibility < 0.5 or right_shoulder.visibility < 0.5: return None
        shoulder_dist = np.sqrt((left_shoulder.x - right_shoulder.x)**2 + (left_shoulder.y - right_shoulder.y)**2)
        if shoulder_dist < 0.05: return None
        nose = pose_landmarks[mp_holistic.PoseLandmark.NOSE.value]
        left_wrist = pose_landmarks[mp_holistic.PoseLandmark.LEFT_WRIST.value]
        right_wrist = pose_landmarks[mp_holistic.PoseLandmark.RIGHT_WRIST.value]
        if nose.visibility < 0.5 or left_wrist.visibility < 0.5 or right_wrist.visibility < 0.5: return None
        dist_rw_nose = np.sqrt((right_wrist.x - nose.x)**2 + (right_wrist.y - nose.y)**2) / shoulder_dist
        dist_lw_nose = np.sqrt((left_wrist.x - nose.x)**2 + (left_wrist.y - nose.y)**2) / shoulder_dist
        dist_rw_lw = np.sqrt((right_wrist.x - left_wrist.x)**2 + (right_wrist.y - left_wrist.y)**2) / shoulder_dist
        return {'rw_nose': dist_rw_nose, 'lw_nose': dist_lw_nose, 'rw_lw': dist_rw_lw}

    def cosine_similarity(vec_a, vec_b):
        if vec_a is None or vec_b is None or vec_a.shape != vec_b.shape: return 0.0
        dot_product = np.dot(vec_a, vec_b)
        norm_a, norm_b = np.linalg.norm(vec_a), np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0: return 0.0
        return dot_product / (norm_a * norm_b)

    def save_actions(data):
        with open(ACTIONS_FILE, 'wb') as f: pickle.dump(data, f)
        print(f"Successfully saved {len(data)} actions to {ACTIONS_FILE}")

    def load_actions():
        if os.path.exists(ACTIONS_FILE):
            with open(ACTIONS_FILE, 'rb') as f:
                try:
                    data = pickle.load(f)
                    if data and 'type' not in data[0]:
                        print("Old data format detected. Converting...")
                        migrated_data = [{'landmarks': a['pose'], 'media_path': a['media_path'], 'type': 'POSE'} for a in data if 'pose' in a]
                        save_actions(migrated_data)
                        return migrated_data
                    print(f"Successfully loaded {len(data)} actions from {ACTIONS_FILE}")
                    return data
                except (pickle.UnpicklingError, EOFError, KeyError):
                     print(f"Warning: Could not read or convert {ACTIONS_FILE}. Starting fresh.")
                     return []
        return []

    def display_media(media_path):
        window_name, target_duration_ms = "Action Media", 1000
        try:
            _, ext = os.path.splitext(media_path.lower())
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            if ext in ['.mp4', '.avi', '.mov', '.mkv']:
                cap_media = cv2.VideoCapture(media_path)
                if not cap_media.isOpened(): print(f"Error opening video file: {media_path}"); return
                frame_count = int(cap_media.get(cv2.CAP_PROP_FRAME_COUNT))
                delay = int(target_duration_ms / frame_count) if frame_count > 0 and int(target_duration_ms / frame_count) > 0 else 1
                while True:
                    ret, frame = cap_media.read();
                    if not ret: break
                    cv2.imshow(window_name, frame)
                    if cv2.waitKey(delay) & 0xFF == ord('q'): break
                cap_media.release()
            elif ext in ['.png', '.jpg', '.jpeg', '.gif']:
                img = Image.open(media_path)
                if hasattr(img, 'is_animated') and img.is_animated:
                    frames = [frame.copy() for frame in ImageSequence.Iterator(img)]
                    frame_count = len(frames)
                    delay = int(target_duration_ms / frame_count) if frame_count > 0 and int(target_duration_ms / frame_count) > 0 else 1
                    for frame in frames:
                        frame_bgr = cv2.cvtColor(np.array(frame.convert('RGB')), cv2.COLOR_RGB2BGR)
                        cv2.imshow(window_name, frame_bgr)
                        if cv2.waitKey(delay) & 0xFF == ord('q'): break
                else:
                    image_bgr = cv2.imread(media_path)
                    cv2.imshow(window_name, image_bgr)
                    cv2.waitKey(target_duration_ms)
            else: print(f"Unsupported media type: {media_path}")
        except Exception as e: print(f"Error displaying media {media_path}: {e}")
        finally:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1: cv2.destroyWindow(window_name)

    # --- Main Application Logic ---
    print("\n--- Starting Meme Summoner ---")
    monitor = get_monitors()[0]
    screen_w, screen_h = monitor.width, monitor.height
    
    trained_actions = load_actions()
    current_mode = 'RECOGNIZE'
    last_recognition_time, last_triggered_action_path = 0, None
    potential_action_path, verification_start_time = None, 0
    
    root = Tk(); root.withdraw()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Error: Could not open webcam."); return

    WINDOW_NAME = 'Meme Summoner'
    cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5, refine_face_landmarks=True) as holistic:
        while cap.isOpened():
            success, image = cap.read()
            if not success: continue
            
            image = cv2.flip(image, 1)
            image = letterbox_frame(image, screen_w, screen_h)
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = holistic.process(image_rgb)
            
            if current_mode == 'RECOGNIZE':
                current_time = time.time()
                best_match_score, action_to_trigger = 0, None
                norm_pose = normalize_pose(results.pose_landmarks.landmark if results.pose_landmarks else None)
                norm_face = normalize_face(results.face_landmarks.landmark if results.face_landmarks else None)
                norm_left_hand = normalize_hand(results.left_hand_landmarks.landmark if results.left_hand_landmarks else None)
                norm_right_hand = normalize_hand(results.right_hand_landmarks.landmark if results.right_hand_landmarks else None)

                for action in trained_actions:
                    similarity = 0
                    action_type = action.get('type', 'POSE')
                    if action_type == 'RELATIONAL':
                        pose_similarity = cosine_similarity(norm_pose, action['landmarks'])
                        if pose_similarity > RECOGNITION_THRESHOLD:
                            current_metrics = calculate_relational_metrics(results.pose_landmarks.landmark)
                            if current_metrics and 'relational_metrics' in action:
                                saved_metrics = action['relational_metrics']
                                rw_nose_diff = abs(current_metrics['rw_nose'] - saved_metrics['rw_nose'])
                                lw_nose_diff = abs(current_metrics['lw_nose'] - saved_metrics['lw_nose'])
                                if rw_nose_diff < RELATIONAL_TOLERANCE and lw_nose_diff < RELATIONAL_TOLERANCE: similarity = pose_similarity
                    elif action_type == 'POSE': similarity = cosine_similarity(norm_pose, action['landmarks'])
                    elif action_type == 'FACE': similarity = cosine_similarity(norm_face, action['landmarks'])
                    elif action_type == 'HAND': similarity = max(cosine_similarity(norm_left_hand, action['landmarks']), cosine_similarity(norm_right_hand, action['landmarks']))
                    if similarity > best_match_score: best_match_score, action_to_trigger = similarity, action
                
                if best_match_score > RECOGNITION_THRESHOLD and (results.left_hand_landmarks or results.right_hand_landmarks):
                    current_potential_path = action_to_trigger['media_path']
                    if current_potential_path != potential_action_path:
                        potential_action_path, verification_start_time = current_potential_path, current_time
                    elif current_time - verification_start_time > VERIFICATION_DURATION:
                        if potential_action_path != last_triggered_action_path:
                            print(f"Verified Match! Type: {action_to_trigger.get('type', 'N/A')}, Score: {best_match_score:.2f}, Media: {potential_action_path}")
                            display_media(potential_action_path)
                            last_recognition_time, last_triggered_action_path = current_time, potential_action_path
                        potential_action_path, verification_start_time = None, 0
                else: potential_action_path, verification_start_time = None, 0
                if current_time - last_recognition_time > RECOGNITION_COOLDOWN: last_triggered_action_path = None

            # --- Drawing and UI ---
            mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, landmark_drawing_spec=None, connection_drawing_spec=mp_drawing.DrawingSpec(color=(80,110,10), thickness=1))
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, mp_drawing.DrawingSpec(color=(80,22,10), thickness=2), mp_drawing.DrawingSpec(color=(80,44,121), thickness=2))
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            
            font_scale = screen_w / 1200
            cv2.putText(image, f"MODE: {current_mode}", (int(screen_w*0.02), int(screen_h*0.05)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(image, f"ACTIONS SAVED: {len(trained_actions)}", (int(screen_w*0.02), int(screen_h*0.09)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 2, cv2.LINE_AA)
            
            if potential_action_path and verification_start_time > 0:
                progress = min((time.time() - verification_start_time) / VERIFICATION_DURATION, 1.0)
                bar_x, bar_y, bar_width, bar_height = int(screen_w*0.02), int(screen_h*0.13), 300, 30
                cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
                cv2.rectangle(image, (bar_x, bar_y+2), (bar_x + int(bar_width * progress), bar_y + bar_height-2), (0, 255, 0), -1)
                cv2.putText(image, "Verifying...", (bar_x + 5, bar_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
            
            y_pos = screen_h - 120
            cv2.putText(image, "CONTROLS:", (int(screen_w*0.02), y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(image, "'r': Recognize | 'p': Train Pose | 'g': Train Relational | 'h': Train Hand | 'f': Train Face", (int(screen_w*0.02), y_pos+25), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(image, "'s': Save (Train Mode) | 'c': Clear Actions | 'q': Quit", (int(screen_w*0.02), y_pos+50), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, image)

            # --- Handle Keyboard Input ---
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'): break
            if key == ord('r'): current_mode = 'RECOGNIZE'; print("Switched to RECOGNIZE mode.")
            elif key in [ord('p'), ord('h'), ord('f'), ord('g')]:
                potential_action_path, verification_start_time = None, 0
                if key == ord('p'): current_mode = 'TRAIN_POSE'; print("Switched to TRAIN POSE mode.")
                elif key == ord('h'): current_mode = 'TRAIN_HAND'; print("Switched to TRAIN HAND mode.")
                elif key == ord('f'): current_mode = 'TRAIN_FACE'; print("Switched to TRAIN FACE mode.")
                elif key == ord('g'): current_mode = 'TRAIN_RELATIONAL'; print("Switched to TRAIN RELational mode.")
            elif key == ord('c'):
                if input("Are you sure you want to clear all actions? (y/n): ").lower() == 'y':
                    trained_actions = []; save_actions(trained_actions); print("All actions cleared.")
            elif key == ord('s') and current_mode != 'RECOGNIZE':
                landmarks_to_save, gesture_type, relational_metrics = None, None, None
                if current_mode == 'TRAIN_RELATIONAL' and results.pose_landmarks:
                    landmarks_to_save, relational_metrics = normalize_pose(results.pose_landmarks.landmark), calculate_relational_metrics(results.pose_landmarks.landmark)
                    gesture_type = 'RELATIONAL' if landmarks_to_save is not None and relational_metrics is not None else None
                elif current_mode == 'TRAIN_POSE' and results.pose_landmarks: gesture_type, landmarks_to_save = 'POSE', normalize_pose(results.pose_landmarks.landmark)
                elif current_mode == 'TRAIN_HAND' and (results.right_hand_landmarks or results.left_hand_landmarks):
                    gesture_type, landmarks_to_save = 'HAND', normalize_hand((results.right_hand_landmarks or results.left_hand_landmarks).landmark)
                elif current_mode == 'TRAIN_FACE' and results.face_landmarks: gesture_type, landmarks_to_save = 'FACE', normalize_face(results.face_landmarks.landmark)
                if landmarks_to_save is not None and gesture_type is not None:
                    media_path = askopenfilename(title=f"Select media for {gesture_type} gesture")
                    if media_path:
                        action = {'landmarks': landmarks_to_save, 'media_path': media_path, 'type': gesture_type}
                        if relational_metrics: action['relational_metrics'] = relational_metrics
                        trained_actions.append(action); save_actions(trained_actions)
                    else: print("File selection cancelled.")
                else: print(f"Could not save: No landmarks detected for {current_mode}.")
                
    cap.release()
    cv2.destroyAllWindows()
    print("--- Meme Summoner Closed ---")


# ==============================================================================
# ===== APP 2: FOCUS TRACKER (STAGE 1) =========================================
# ==============================================================================

def run_focus_tracker(duration=15):
    """
    Launches the Focus Tracker test.
    Returns the final 'locked_in_level' if completed, or 0 if quit early.
    """

    class AppState(Enum):
        START_CALIBRATION, CALIBRATING_CENTER, CALIBRATING_AWAY, RUNNING = 0, 1, 2, 3

    def get_head_pose(img, face_landmarks, img_w, img_h):
        face_3d = np.array([[0.0, 0.0, 0.0], [0.0, -330.0, -65.0], [-225.0, 170.0, -135.0], [225.0, 170.0, -135.0], [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]], dtype=np.float64)
        face_2d = np.array([[face_landmarks[p].x * img_w, face_landmarks[p].y * img_h] for p in [1, 152, 263, 33, 287, 57]], dtype=np.float64)
        cam_matrix = np.array([[img_w, 0, img_h / 2], [0, img_w, img_w / 2], [0, 0, 1]])
        success, rot_vec, _ = cv2.solvePnP(face_3d, face_2d, cam_matrix, np.zeros((4, 1), dtype=np.float64))
        if not success: return 0, 0, 0
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        return angles[1], angles[0], angles[2]

    def get_gaze_ratios(eye_points, facial_landmarks, img_w, img_h):
        eye_region = np.array([(facial_landmarks[p].x * img_w, facial_landmarks[p].y * img_h) for p in eye_points], np.int32)
        min_x, max_x = np.min(eye_region[:, 0]), np.max(eye_region[:, 0])
        min_y, max_y = np.min(eye_region[:, 1]), np.max(eye_region[:, 1])
        iris_landmark = facial_landmarks[473] if eye_points[0] != 362 else facial_landmarks[468]
        iris_x, iris_y = iris_landmark.x * img_w, iris_landmark.y * img_h
        horizontal_ratio = (iris_x - min_x) / (max_x - min_x + 1e-6)
        vertical_ratio = (iris_y - min_y) / (max_y - min_y + 1e-6)
        return horizontal_ratio, vertical_ratio

    def auto_calibrate_gaze(center_data, away_data):
        center_points = np.array(center_data)
        mean_center, std_center = np.mean(center_points, axis=0), np.std(center_points, axis=0)
        safety_margin_factor = 3.0
        left, right = mean_center[0] - safety_margin_factor * std_center[0], mean_center[0] + safety_margin_factor * std_center[0]
        top, bottom = mean_center[1] - safety_margin_factor * std_center[1], mean_center[1] + safety_margin_factor * std_center[1]
        print("--- Auto-Calibration Complete ---")
        print(f"New Thresholds -> Left: {left:.2f}, Right: {right:.2f}, Top: {top:.2f}, Bottom: {bottom:.2f}")
        return {'left': left, 'right': right, 'top': top, 'bottom': bottom}

    def draw_calibration_ui(image, instruction, progress):
        img_h, img_w, _ = image.shape
        cv2.putText(image, instruction, (int(img_w*0.1), img_h // 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale*1.2, (255, 255, 255), 2)
        bar_y = img_h // 2 + 50
        cv2.rectangle(image, (int(img_w*0.1), bar_y), (int(img_w*0.9), bar_y + 30), (100, 100, 100), 3)
        progress_width = int((img_w*0.8) * progress)
        cv2.rectangle(image, (int(img_w*0.1), bar_y), (int(img_w*0.1) + progress_width, bar_y + 30), (0, 255, 0), -1)

    print("\n--- Starting Focus Tracker ---")
    monitor = get_monitors()[0]
    screen_w, screen_h = monitor.width, monitor.height
    font_scale = screen_w / 1200
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Error: Could not open webcam."); return 0
    
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    WINDOW_NAME = 'Stage 1: Focus Gauntlet'
    cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    current_state, calibration_data = AppState.START_CALIBRATION, {'center': [], 'away': []}
    CALIBRATION_DURATION, calibration_start_time = 4.0, 0
    gaze_thresholds = {'left': 0.3, 'right': 0.7, 'top': 0.3, 'bottom': 0.7}
    
    adhd_counter, is_distracted = 0, False
    last_increment_time, locked_in_level = time.time(), 100.0
    last_frame_time, running_start_time = time.time(), 0
    
    HEAD_YAW_THRESHOLD, HEAD_PITCH_THRESHOLD = 20, 20
    INCREMENT_COOLDOWN = 2.0
    LOCKED_IN_DECREASE_RATE, LOCKED_IN_INCREASE_RATE = 100.0 / 3.0, 100.0 / 6.0
    
    final_score = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success: continue
        
        frame = cv2.flip(frame, 1)
        # Use a non-letterboxed frame for calibration to get accurate gaze ratios
        if current_state != AppState.RUNNING:
            image = frame
        else:
            image = letterbox_frame(frame, screen_w, screen_h)
        
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_image)
        
        # Use raw frame dimensions for gaze calculations, not screen dimensions
        raw_h, raw_w, _ = frame.shape 
        avg_hor_gaze, avg_ver_gaze = 0.5, 0.5
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark
            hor_gaze_left, ver_gaze_left = get_gaze_ratios([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], face_landmarks, raw_w, raw_h)
            hor_gaze_right, ver_gaze_right = get_gaze_ratios([362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398], face_landmarks, raw_w, raw_h)
            avg_hor_gaze, avg_ver_gaze = (hor_gaze_left + hor_gaze_right) / 2, (ver_gaze_left + ver_gaze_right) / 2

        if current_state == AppState.START_CALIBRATION:
            draw_calibration_ui(image, "Press 'S' to start calibration. ('q' to quit)", 0)
            if cv2.waitKey(5) & 0xFF == ord('s'): current_state, calibration_start_time = AppState.CALIBRATING_CENTER, time.time()
        
        elif current_state == AppState.CALIBRATING_CENTER:
            elapsed, progress = time.time() - calibration_start_time, (time.time() - calibration_start_time) / CALIBRATION_DURATION
            draw_calibration_ui(image, "Look at the CENTER of your screen.", progress)
            if results.multi_face_landmarks: calibration_data['center'].append((avg_hor_gaze, avg_ver_gaze))
            if elapsed >= CALIBRATION_DURATION:
                current_state, calibration_start_time = AppState.CALIBRATING_AWAY, time.time()
        
        elif current_state == AppState.CALIBRATING_AWAY:
            elapsed, progress = time.time() - calibration_start_time, (time.time() - calibration_start_time) / CALIBRATION_DURATION
            draw_calibration_ui(image, "Now, look AWAY from the screen.", progress)
            if results.multi_face_landmarks: calibration_data['away'].append((avg_hor_gaze, avg_ver_gaze))
            if elapsed >= CALIBRATION_DURATION:
                gaze_thresholds = auto_calibrate_gaze(calibration_data['center'], calibration_data['away'])
                current_state, running_start_time = AppState.RUNNING, time.time()

        elif current_state == AppState.RUNNING:
            delta_time = time.time() - last_frame_time; last_frame_time = time.time()
            time_left = duration - (time.time() - running_start_time)
            if time_left <= 0: final_score = locked_in_level; break

            current_status, distraction_found = "LOCKED IN", False
            if results.multi_face_landmarks:
                yaw, pitch, _ = get_head_pose(frame, results.multi_face_landmarks[0].landmark, raw_w, raw_h)
                if abs(yaw) > HEAD_YAW_THRESHOLD or abs(pitch) > HEAD_PITCH_THRESHOLD: current_status, distraction_found = "DISTRACTED: Head Turned", True
                if not (gaze_thresholds['left'] < avg_hor_gaze < gaze_thresholds['right'] and gaze_thresholds['top'] < avg_ver_gaze < gaze_thresholds['bottom']):
                    if not distraction_found: current_status = "DISTRACTED: Eyes Averted"
                    distraction_found = True
            else: current_status, distraction_found = "DISTRACTED: No Face", True

            if distraction_found:
                if not is_distracted and (time.time() - last_increment_time) > INCREMENT_COOLDOWN:
                    adhd_counter += 1; last_increment_time = time.time()
                is_distracted = True
                locked_in_level = max(0, locked_in_level - LOCKED_IN_DECREASE_RATE * delta_time)
            else: is_distracted, locked_in_level = False, min(100, locked_in_level + LOCKED_IN_INCREASE_RATE * delta_time)

            cv2.rectangle(image, (0, 0), (screen_w, int(screen_h*0.2)), (50, 50, 50), -1)
            cv2.putText(image, f"ADHD Counter: {adhd_counter}", (int(screen_w*0.02), int(screen_h*0.05)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
            cv2.putText(image, f"STATUS: {current_status}", (int(screen_w*0.02), int(screen_h*0.1)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255) if distraction_found else (0, 255, 0), 2)
            BAR_X, BAR_Y, BAR_WIDTH, BAR_HEIGHT = int(screen_w*0.02), int(screen_h*0.14), int(screen_w*0.96), 30
            cv2.rectangle(image, (BAR_X, BAR_Y), (BAR_X + BAR_WIDTH, BAR_Y + BAR_HEIGHT), (100, 100, 100), -1)
            bar_color = (0, 255, 0) if locked_in_level > 50 else (0, 255, 255) if locked_in_level > 25 else (0, 0, 255)
            cv2.rectangle(image, (BAR_X, BAR_Y), (BAR_X + int((locked_in_level / 100.0) * BAR_WIDTH), BAR_Y + BAR_HEIGHT), bar_color, -1)
            cv2.putText(image, f"Locked In: {int(locked_in_level)}%", (BAR_X + 10, BAR_Y + 23), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.7, (0, 0, 0), 2)
            cv2.putText(image, f"TIME LEFT: {int(time_left)}s", (int(screen_w*0.85), int(screen_h*0.05)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 0), 2)

        cv2.imshow(WINDOW_NAME, image)
        if cv2.waitKey(5) & 0xFF == ord('q'): final_score = 0; break

    cap.release()
    cv2.destroyAllWindows()
    print("--- Focus Tracker Closed ---")
    return final_score


# ==============================================================================
# ===== APP 3: BLINK JUDGER (STAGE 2) ==========================================
# ==============================================================================

def run_blink_judger():
    """
    Launches the Blink Judger test.
    Returns the final grade ('A', 'B', 'C', or 'F') if completed, or None if quit.
    """

    MIN_CONSECUTIVE_FRAMES, MAX_CONSECUTIVE_FRAMES = 2, 10
    # --- Thread-safe speech initialization ---
    engine = pyttsx3.init()
    engine_lock = threading.Lock()
    def speak(text):
        def _speak():
            with engine_lock:
                engine.say(text)
                engine.runAndWait()
        threading.Thread(target=_speak, daemon=True).start()
    def get_distance(p1, p2): return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    def calculate_ear(eye_landmarks):
        p1, p2, p3, p4, p5, p6 = eye_landmarks
        v1, v2, h = get_distance(p2, p6), get_distance(p3, p5), get_distance(p1, p4)
        return (v1 + v2) / (2.0 * h) if h != 0 else 0.0
    def overlay_transparent(bg, overlay, x, y):
        try:
            if overlay.shape[2] < 4: overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2BGRA)
            h, w, _ = overlay.shape; y1, y2 = max(0, y), min(bg.shape[0], y + h)
            x1, x2 = max(0, x), min(bg.shape[1], x + w)
            alpha_s = overlay[:y2-y1, :x2-x1, 3] / 255.0; alpha_l = 1.0 - alpha_s
            for c in range(0, 3): bg[y1:y2, x1:x2, c] = (alpha_s * overlay[:y2-y1, :x2-x1, c] + alpha_l * bg[y1:y2, x1:x2, c])
        except Exception: pass
        return bg
    def process_landmarks(results, screen_w, screen_h):
        landmarks = np.array([(lm.x * screen_w, lm.y * screen_h) for lm in results.multi_face_landmarks[0].landmark])
        left_eye, right_eye = [landmarks[i] for i in [33, 160, 158, 133, 153, 144]], [landmarks[i] for i in [362, 385, 387, 263, 373, 380]]
        return (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2.0
    
    print("\n--- Starting Blink Judger ---")
    monitor = get_monitors()[0]; screen_w, screen_h = monitor.width, monitor.height
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Error: Could not open webcam."); return None
    
    WINDOW_NAME = "Stage 2: Staring Contest"
    cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    try: stare_challenge_img = cv2.imread('chicken.png', -1)
    except Exception as e: stare_challenge_img = None; print(f"WARNING: Could not load 'chicken.png'. Staring contest disabled. Error: {e}")
    
    blink_count, time_since_last_blink, closed_eye_frames, blink_indicator_frames = 0, 0, 0, 0
    sarcastic_comment = "Assessment has begun."; speak(sarcastic_comment)
    challenge_state = [False, 0, 10, True, time.time(), 11] # active, start, duration, success, last_time, last_spoken
    program_start_time, prev_time = time.time(), time.time()
    challenges_attempted, challenges_won = 0, 0
    BLINK_THRESHOLD = 0.25
    final_grade = None

    while cap.isOpened():
        success, frame = cap.read()
        if not success: continue

        delta_time = time.time() - prev_time; prev_time = time.time()
        frame = cv2.flip(frame, 1)
        frame = letterbox_frame(frame, screen_w, screen_h)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if stare_challenge_img is not None:
            active, start_time, duration, success_flag, last_time, last_spoken = challenge_state
            if not active and (time.time() - last_time > 20):
                active, start_time, success_flag, last_spoken = True, time.time(), True, int(duration) + 1
                sarcastic_comment = "CHALLENGE: Stare into his eyes. DO NOT BLINK."; speak(sarcastic_comment)
                challenges_attempted += 1
                challenge_state = [active, start_time, duration, success_flag, last_time, last_spoken]
            if active:
                time_left = duration - (time.time() - start_time)
                if int(time_left) < last_spoken and int(time_left) >= 0: last_spoken = int(time_left); speak(str(last_spoken + 1))
                if time_left < 0 or not success_flag:
                    if success_flag: challenges_won += 1
                    active, last_time = False, time.time()
                    sarcastic_comment = "You stared him down. A monumental achievement." if success_flag else "You blinked. Pathetic."
                    speak(sarcastic_comment)
                    challenge_state = [active, start_time, duration, success_flag, last_time, last_spoken]
                else:
                    h, w, _ = frame.shape; img_h, img_w, _ = stare_challenge_img.shape
                    scale = min((w * 0.7) / img_w, (h * 0.7) / img_h)
                    resized = cv2.resize(stare_challenge_img, (int(img_w * scale), int(img_h * scale)))
                    x, y = int((w - resized.shape[1]) / 2), int((h - resized.shape[0]) / 2)
                    frame = overlay_transparent(frame, resized, x, y)
                    cv2.putText(frame, f"{time_left:.1f}", (x + 20, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        
        results = face_mesh.process(frame_rgb)
        if results.multi_face_landmarks:
            current_ear = process_landmarks(results, screen_w, screen_h)
            time_since_last_blink += delta_time
            if current_ear < BLINK_THRESHOLD: closed_eye_frames += 1
            else:
                if MIN_CONSECUTIVE_FRAMES <= closed_eye_frames <= MAX_CONSECUTIVE_FRAMES:
                    blink_count, time_since_last_blink, blink_indicator_frames = blink_count + 1, 0, 5
                    if challenge_state[0]: challenge_state[3] = False
                closed_eye_frames = 0
        
        show_blink = blink_indicator_frames > 0;
        if show_blink: blink_indicator_frames -= 1
        font_scale = frame.shape[1] / 1200
        cv2.putText(frame, f"Blinks: {blink_count}", (int(screen_w*0.02), int(screen_h*0.05)), cv2.FONT_HERSHEY_SIMPLEX, font_scale*1.5, (255, 255, 255), 2)
        cv2.putText(frame, sarcastic_comment, (int(screen_w*0.02), int(screen_h*0.1)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), 2)
        if show_blink: cv2.putText(frame, "BLINK!", (int(screen_w*0.85), int(screen_h*0.05)), cv2.FONT_HERSHEY_SIMPLEX, font_scale*1.5, (0, 255, 0), 3)
        cv2.imshow(WINDOW_NAME, frame)
        
        if blink_count >= 30:
            bpm = (blink_count / (time.time() - program_start_time)) * 60
            success_rate = (challenges_won / challenges_attempted) * 100 if challenges_attempted > 0 else 100
            final_grade, title = ("A", "Ocular Overlord") if bpm < 15 and success_rate >= 75 else ("B", "Vigilant Watcher") if bpm < 20 and success_rate >= 50 else ("C", "Average Observer") if bpm < 25 else ("F", "Professional Blinker")
            
            report = np.zeros_like(frame)
            cv2.putText(report, "FINAL REPORT", (int(screen_w*0.25), int(screen_h*0.2)), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 4)
            cv2.putText(report, f"Blinks Per Minute: {bpm:.1f}", (int(screen_w*0.1), int(screen_h*0.4)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            cv2.putText(report, f"Challenge Success: {success_rate:.0f}%", (int(screen_w*0.1), int(screen_h*0.5)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            cv2.putText(report, f"Final Grade: {final_grade}", (int(screen_w*0.1), int(screen_h*0.65)), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            cv2.putText(report, f"Title: {title}", (int(screen_w*0.1), int(screen_h*0.75)), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            cv2.imshow(WINDOW_NAME, report)
            
            speak(f"Analysis complete. Your blink rate was {bpm:.1f} per minute. Final grade: {final_grade}. You have been classified as: {title}.")
            cv2.waitKey(8000)
            break

        if cv2.waitKey(1) & 0xFF in [ord('q'), 27]: break

    cap.release()
    cv2.destroyAllWindows()
    print("--- Blink Judger Closed ---")
    return final_grade


# ==============================================================================
# ===== MAIN LAUNCHER SCRIPT ===================================================
# ==============================================================================

if __name__ == '__main__':
    PASS_FOCUS_SCORE = 70
    PASSING_BLINK_GRADES = ['A', 'B']

    # --- STAGE 1 ---
    print("\n" + "="*50)
    print(" " * 15 + "THE BRAINROT TEST")
    print("="*50)
    print("\nWelcome. You will now face a series of challenges.")
    print("Your attention will be tested. Your resolve will be measured.")
    input("Press Enter to begin Stage 1: The Focus Gauntlet...")

    focus_score = run_focus_tracker(duration=15)

    if focus_score >= PASS_FOCUS_SCORE:
        print(f"\n[SUCCESS] Stage 1 Cleared! Your focus level was {int(focus_score)}%.")
        print("Your focus is adequate. For now.")
        
        print("\n" + "-"*50)
        print("Stage 2 requirements: Achieve a grade of 'A' or 'B'.")
        print("  - Grade A: Less than 15 Blinks/Min AND >=75% Challenge Success")
        print("  - Grade B: Less than 20 Blinks/Min AND >=50% Challenge Success")
        print("-"*50)
        input("Press Enter to proceed to Stage 2: The Staring Contest...")

        # --- STAGE 2 ---
        blink_grade = run_blink_judger()

        if blink_grade and blink_grade in PASSING_BLINK_GRADES:
            print(f"\n[SUCCESS] Stage 2 Cleared! Your grade was '{blink_grade}'.")
            print("You have proven your worth. You are not terminally online.")
        else:
            print(f"\n[FAILURE] Stage 2 Failed. Your grade was '{blink_grade}'.")
            print("You blinked too much... but your effort is commendable.")

        print("\nEither way, you have earned the right to wield the MEME SUMMONER.")
        input("Press Enter to claim your prize...")

        # --- REWARD ---
        run_gesture_recognizer()
        print("\nYour journey is complete.")
        
    else:
        print(f"\n[FAILURE] Stage 1 Failed. Your focus level was only {int(focus_score)}%.")
        print("Your attention span is fried. Go touch grass.")

    print("\n" + "="*50)
    print(" " * 16 + "TEST COMPLETE")
    print("="*50)