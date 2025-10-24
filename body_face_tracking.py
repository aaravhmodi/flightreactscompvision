"""
Body and Face Tracking with OpenCV
This script tracks your face, eyes, upper body, and performs face detection in real-time.
Uses OpenCV's built-in Haar Cascades and DNN modules.
"""

import cv2
import numpy as np
import os
from PIL import Image

class BodyFaceTracker:
    def __init__(self):
        # Initialize face and eye detectors (Haar Cascades)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        self.upper_body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')
        
        # Tongue detection variables
        self.tongue_positions = []  # Track tongue positions for shake detection
        self.tongue_detected = False
        self.shake_detected = False
        self.shake_timer = 0
        self.manual_trigger = False  # Manual trigger for testing
        
        # Load Flight image/GIF for spam effect
        self.flight_frames = []
        self.current_frame = 0
        
        # Try to load GIF first
        if os.path.exists("flight_tongue.gif"):
            print("Loading Flight GIF...")
            try:
                gif = Image.open("flight_tongue.gif")
                frame_count = 0
                while True:
                    try:
                        # Convert PIL image to OpenCV format
                        gif.seek(frame_count)
                        frame = gif.convert('RGB')
                        frame_np = np.array(frame)
                        # Convert RGB to BGR for OpenCV
                        frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
                        # Resize for spamming
                        frame_resized = cv2.resize(frame_bgr, (120, 120))
                        self.flight_frames.append(frame_resized)
                        frame_count += 1
                    except EOFError:
                        break
                print(f"Flight GIF loaded with {len(self.flight_frames)} frames! Tongue spam mode ready!")
            except Exception as e:
                print(f"Error loading GIF: {e}")
                self.flight_frames = []
        
        # Try static images if GIF not found
        if len(self.flight_frames) == 0:
            flight_img = None
            if os.path.exists("flight_tongue.jpg"):
                flight_img = cv2.imread("flight_tongue.jpg")
            elif os.path.exists("flight_tongue.png"):
                flight_img = cv2.imread("flight_tongue.png")
            
            if flight_img is not None:
                # Resize image to a reasonable size for spamming
                flight_img = cv2.resize(flight_img, (120, 120))
                self.flight_frames.append(flight_img)
                print("Flight image loaded! Tongue spam mode ready!")
            else:
                print("No flight_tongue image found. Save the Flight GIF/image as 'flight_tongue.gif', 'flight_tongue.jpg' or 'flight_tongue.png' in the project folder.")
        
        # Load DNN face detector (more accurate than Haar Cascades)
        self.use_dnn_face = True
        try:
            modelFile = "res10_300x300_ssd_iter_140000.caffemodel"
            configFile = "deploy.prototxt"
            
            # We'll download these if they don't exist
            if not os.path.exists(modelFile) or not os.path.exists(configFile):
                print("DNN models not found. Using Haar Cascades only.")
                self.use_dnn_face = False
            else:
                self.face_net = cv2.dnn.readNetFromCaffe(configFile, modelFile)
        except:
            print("Could not load DNN model. Using Haar Cascades.")
            self.use_dnn_face = False
        
        # Toggle flags
        self.show_face = True
        self.show_eyes = True
        self.show_smile = True
        self.show_body = True
        self.show_landmarks = True
        
        # Face landmark detector (requires opencv-contrib-python)
        try:
            self.facemark = cv2.face.createFacemarkLBF()
            landmarks_model = "lbfmodel.yaml"
            if os.path.exists(landmarks_model):
                self.facemark.loadModel(landmarks_model)
            else:
                self.show_landmarks = False
        except AttributeError:
            # opencv-contrib not installed, skip landmarks
            self.show_landmarks = False
    
    def detect_faces_haar(self, frame, gray):
        """Detect faces using Haar Cascade"""
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        return faces
    
    def detect_faces_dnn(self, frame):
        """Detect faces using DNN (more accurate)"""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.face_net.setInput(blob)
        detections = self.face_net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x, y, x2, y2) = box.astype("int")
                faces.append((x, y, x2-x, y2-y, confidence))
        return faces
    
    def draw_face_features(self, frame, gray, x, y, w, h):
        """Draw facial features within the detected face region"""
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Detect eyes
        if self.show_eyes:
            eyes = self.eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10)
            for (ex, ey, ew, eh) in eyes:
                # Draw eye rectangle
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                
                # Draw circle in the center of eyes
                eye_center = (ex + ew//2, ey + eh//2)
                cv2.circle(roi_color, eye_center, 5, (255, 0, 255), -1)
        
        # Detect smile
        if self.show_smile:
            smiles = self.smile_cascade.detectMultiScale(roi_gray, scaleFactor=2, minNeighbors=20)
            for (sx, sy, sw, sh) in smiles:
                cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (0, 255, 255), 2)
                cv2.putText(frame, "Smiling!", (x + sx, y + sy - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    def draw_face_mesh(self, frame, x, y, w, h):
        """Draw a simple face mesh grid"""
        # Draw vertical lines
        for i in range(5):
            x_pos = x + (w * i // 4)
            cv2.line(frame, (x_pos, y), (x_pos, y + h), (0, 255, 0), 1)
        
        # Draw horizontal lines
        for i in range(5):
            y_pos = y + (h * i // 4)
            cv2.line(frame, (x, y_pos), (x + w, y_pos), (0, 255, 0), 1)
    
    def detect_tongue(self, frame, x, y, w, h):
        """Detect tongue in the lower mouth region using color detection"""
        # Define mouth region (only the lower mouth area where tongue would be)
        mouth_y_start = y + int(h * 0.55)
        mouth_y_end = y + int(h * 0.95)
        mouth_x_start = x + int(w * 0.3)
        mouth_x_end = x + int(w * 0.7)
        
        mouth_region = frame[mouth_y_start:mouth_y_end, mouth_x_start:mouth_x_end]
        
        if mouth_region.size == 0:
            return False, None
        
        # Draw mouth detection area for debugging
        cv2.rectangle(frame, (mouth_x_start, mouth_y_start), 
                     (mouth_x_end, mouth_y_end), (255, 0, 255), 1)
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(mouth_region, cv2.COLOR_BGR2HSV)
        
        # Moderately strict color ranges - clear tongue detection
        lower_red1 = np.array([0, 80, 100])  # Good saturation and brightness
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 80, 100])
        upper_red2 = np.array([180, 255, 255])
        
        # Create masks
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)
        
        # Apply moderate morphological operations to reduce false positives
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        tongue_detected = False
        tongue_center = None
        
        # Check if we found significant red/pink regions
        if contours:
            # Get the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            # EXTREMELY high threshold - needs MASSIVE tongue area
            if area > 400:  # Super strict - needs huge clear tongue
                tongue_detected = True
                
                # Get center of tongue
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"]) + mouth_x_start
                    cy = int(M["m01"] / M["m00"]) + mouth_y_start
                    tongue_center = (cx, cy)
                    
                    # Draw tongue detection
                    cv2.circle(frame, tongue_center, 10, (0, 255, 255), -1)
                    cv2.rectangle(frame, (mouth_x_start, mouth_y_start), 
                                (mouth_x_end, mouth_y_end), (0, 255, 255), 3)
                    cv2.putText(frame, f"TONGUE DETECTED! Area: {int(area)}", 
                               (mouth_x_start, mouth_y_start - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                # Show the area but not triggering
                if area > 100:
                    cv2.putText(frame, f"Area: {int(area)} (need 400+)", 
                               (mouth_x_start, mouth_y_start - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        
        return tongue_detected, tongue_center
    
    def check_tongue_shake(self, tongue_center):
        """Check if tongue is shaking (moving side to side rapidly)"""
        if tongue_center is None:
            self.tongue_positions = []
            return False
        
        # Add current position to history
        self.tongue_positions.append(tongue_center)
        
        # Keep only last 15 positions (about 0.5 seconds at 30 fps)
        if len(self.tongue_positions) > 15:
            self.tongue_positions.pop(0)
        
        # Need at least 10 positions to detect shake
        if len(self.tongue_positions) < 10:
            return False
        
        # Calculate horizontal movement variance
        x_positions = [pos[0] for pos in self.tongue_positions]
        x_variance = np.var(x_positions)
        
        # If variance is high, tongue is shaking
        # Also check that movement is primarily horizontal
        if x_variance > 200:  # Adjust threshold as needed
            return True
        
        return False
    
    def process_frame(self, frame):
        """Process a single frame and detect faces/body parts"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        if self.show_face:
            if self.use_dnn_face:
                faces = self.detect_faces_dnn(frame)
                for (x, y, w, h, conf) in faces:
                    # Draw face rectangle
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    
                    # Draw confidence
                    cv2.putText(frame, f"Face: {conf:.2f}", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
                    # Draw face mesh
                    self.draw_face_mesh(frame, x, y, w, h)
                    
                    # Draw facial features
                    self.draw_face_features(frame, gray, x, y, w, h)
                    
                    # Detect tongue
                    tongue_detected, tongue_center = self.detect_tongue(frame, x, y, w, h)
                    self.tongue_detected = tongue_detected
            else:
                faces = self.detect_faces_haar(frame, gray)
                for (x, y, w, h) in faces:
                    # Draw face rectangle
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    cv2.putText(frame, "Face", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
                    
                    # Draw face mesh
                    self.draw_face_mesh(frame, x, y, w, h)
                    
                    # Draw facial features
                    self.draw_face_features(frame, gray, x, y, w, h)
                    
                    # Add face ID points
                    cv2.circle(frame, (x + w//2, y + h//2), 5, (0, 0, 255), -1)  # Center
                    cv2.circle(frame, (x + w//4, y + h//3), 3, (255, 255, 0), -1)  # Left eye area
                    cv2.circle(frame, (x + 3*w//4, y + h//3), 3, (255, 255, 0), -1)  # Right eye area
                    cv2.circle(frame, (x + w//2, y + 2*h//3), 3, (0, 255, 255), -1)  # Nose area
                    
                    # Detect tongue
                    tongue_detected, tongue_center = self.detect_tongue(frame, x, y, w, h)
                    self.tongue_detected = tongue_detected
        
        # Detect upper body
        if self.show_body:
            bodies = self.upper_body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
            for (bx, by, bw, bh) in bodies:
                cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 165, 255), 2)
                cv2.putText(frame, "Upper Body", (bx, by-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        # SPAM FLIGHT GIF when tongue is detected OR manual trigger is active!
        if (self.tongue_detected or self.manual_trigger) and len(self.flight_frames) > 0:
            h, w = frame.shape[:2]
            
            # Get current frame from GIF
            current_flight_frame = self.flight_frames[self.current_frame]
            img_h, img_w = current_flight_frame.shape[:2]
            
            # Update frame counter for animation
            self.current_frame = (self.current_frame + 1) % len(self.flight_frames)
            
            # Calculate how many images can fit
            cols = w // img_w
            rows = h // img_h
            
            # Spam the Flight GIF frame in a grid pattern across the entire screen
            for row in range(rows + 1):
                for col in range(cols + 1):
                    x_pos = col * img_w
                    y_pos = row * img_h
                    
                    # Make sure we don't go out of bounds
                    if x_pos + img_w <= w and y_pos + img_h <= h:
                        # Overlay the image with some transparency
                        alpha = 0.8  # Adjust transparency
                        roi = frame[y_pos:y_pos+img_h, x_pos:x_pos+img_w]
                        blended = cv2.addWeighted(roi, 1-alpha, current_flight_frame, alpha, 0)
                        frame[y_pos:y_pos+img_h, x_pos:x_pos+img_w] = blended
                    elif x_pos < w and y_pos < h:
                        # Handle edge cases where image might be partially cut off
                        available_w = min(img_w, w - x_pos)
                        available_h = min(img_h, h - y_pos)
                        roi = frame[y_pos:y_pos+available_h, x_pos:x_pos+available_w]
                        img_crop = current_flight_frame[0:available_h, 0:available_w]
                        blended = cv2.addWeighted(roi, 0.2, img_crop, 0.8, 0)
                        frame[y_pos:y_pos+available_h, x_pos:x_pos+available_w] = blended
        else:
            # Reset frame counter when tongue is not detected
            self.current_frame = 0
        
        return frame
    
    def run(self):
        """Main loop to capture and process video"""
        # Try different camera indices
        cap = None
        for i in range(3):
            test_cap = cv2.VideoCapture(i)
            if test_cap.isOpened():
                cap = test_cap
                print(f"Using camera index {i}")
                break
            test_cap.release()
        
        if cap is None or not cap.isOpened():
            print("ERROR: Could not open camera. Make sure no other app is using it.")
            return
        
        # Set camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Give camera time to initialize
        import time
        time.sleep(1)
        
        # Test if camera is working
        ret, test_frame = cap.read()
        if not ret:
            print("ERROR: Camera is open but can't read frames.")
            print("Make sure:")
            print("1. No other app is using the camera")
            print("2. Camera permissions are granted")
            print("3. Try closing other video apps and run again")
            cap.release()
            return
        
        print("Camera working! Body & Face Tracker Started!")
        print("Press 'q' to quit")
        print("Press 'f' to toggle face detection")
        print("Press 'e' to toggle eye detection")
        print("Press 's' to toggle smile detection")
        print("Press 'b' to toggle body detection")
        print("Press 't' to manually trigger Flight GIF spam (for testing)")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read from camera")
                break
            
            # Flip frame for mirror view
            frame = cv2.flip(frame, 1)
            
            # Process the frame
            frame = self.process_frame(frame)
            
            # Display status
            y_offset = 30
            cv2.putText(frame, f"Face: {'ON' if self.show_face else 'OFF'} (F)", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (0, 255, 0) if self.show_face else (0, 0, 255), 2)
            y_offset += 30
            cv2.putText(frame, f"Eyes: {'ON' if self.show_eyes else 'OFF'} (E)", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (0, 255, 0) if self.show_eyes else (0, 0, 255), 2)
            y_offset += 30
            cv2.putText(frame, f"Smile: {'ON' if self.show_smile else 'OFF'} (S)", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (0, 255, 0) if self.show_smile else (0, 0, 255), 2)
            y_offset += 30
            cv2.putText(frame, f"Body: {'ON' if self.show_body else 'OFF'} (B)", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (0, 255, 0) if self.show_body else (0, 0, 255), 2)
            
            # Show the frame
            cv2.imshow('Body & Face Tracker', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('f'):
                self.show_face = not self.show_face
                print(f"Face detection: {'ON' if self.show_face else 'OFF'}")
            elif key == ord('e'):
                self.show_eyes = not self.show_eyes
                print(f"Eye detection: {'ON' if self.show_eyes else 'OFF'}")
            elif key == ord('s'):
                self.show_smile = not self.show_smile
                print(f"Smile detection: {'ON' if self.show_smile else 'OFF'}")
            elif key == ord('b'):
                self.show_body = not self.show_body
                print(f"Body detection: {'ON' if self.show_body else 'OFF'}")
            elif key == ord('t'):
                self.manual_trigger = not self.manual_trigger
                print(f"Manual Flight spam: {'ON' if self.manual_trigger else 'OFF'}")
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()


def main():
    tracker = BodyFaceTracker()
    tracker.run()


if __name__ == "__main__":
    main()
