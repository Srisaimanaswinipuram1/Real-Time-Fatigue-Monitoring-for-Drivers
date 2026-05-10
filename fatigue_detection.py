import cv2
import mediapipe as mp
from math import hypot
import threading
import time
import datetime
import geocoder
import pyautogui
import platform
import webbrowser
import urllib.parse

# ----------------- ALERT CONTACTS -----------------
PERSONS = [
    {"name": "Driver", "primary_contact": "+91 9959927562"},
    {"name": "Passenger1", "primary_contact": "+919959927562"},
    {"name": "Passenger2", "primary_contact": "+919959927562"},
]

# ----------------- BEEP ALARM -----------------
def play_alarm():
    
    
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1000, 700)
        else:
            print("ALERT!")
    except Exception as e:
        print("Beep error:", e)

# ----------------- GPS FUNCTION -----------------
def get_location():
    try:
        g = geocoder.ip('me')
        if g.ok:
            return g.latlng
        return None, None
    except:
        return None, None

# ----------------- WHATSAPP ALERT (FIXED) -----------------
def send_alert_whatsapp(contact_phone, person_name):
    lat, lng = get_location()
    time_now = datetime.datetime.now().strftime("%H:%M:%S")

    if lat and lng:
        location_link = f"https://www.google.com/maps?q={lat},{lng}"
        message = f"""🚨 DROWSINESS ALERT 🚨
Person: {person_name}
Time: {time_now}
Location: {location_link}"""
    else:
        message = f"Drowsiness detected for {person_name}"

    try:
        # Encode message
        encoded_message = urllib.parse.quote(message)

        # Open WhatsApp Web directly
        url = f"https://web.whatsapp.com/send?phone={contact_phone}&text={encoded_message}"
        webbrowser.open(url)

        print("Opening WhatsApp...")

        # Wait for WhatsApp to load
        time.sleep(15)

        # Click center of screen (focus)
        pyautogui.click(800, 600)

        time.sleep(2)

        # Press ENTER to send
        pyautogui.press("enter")

        print(f"✅ WhatsApp sent to {contact_phone}")

    except Exception as e:
        print(f"WhatsApp Error: {e}")

# ----------------- ALERT WORKER -----------------
def drowsiness_alert_worker(num_faces):
    for i in range(min(num_faces, len(PERSONS))):
        send_alert_whatsapp(PERSONS[i]['primary_contact'], PERSONS[i]['name'])

# ----------------- MEDIAPIPE -----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=3, refine_landmarks=True)


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(eye, landmarks):
    p1, p2 = landmarks[eye[1]], landmarks[eye[5]]
    p3, p4 = landmarks[eye[2]], landmarks[eye[4]]
    p5, p6 = landmarks[eye[0]], landmarks[eye[3]]

    A = hypot(p1[0]-p2[0], p1[1]-p2[1])
    B = hypot(p3[0]-p4[0], p3[1]-p4[1])
    C = hypot(p5[0]-p6[0], p5[1]-p6[1])

    return (A+B)/(2*C) if C != 0 else 0

# ----------------- PARAMETERS -----------------
THRESH = 0.25
FRAME_CHECK = 20
ALERT_COOLDOWN = 30

cap = cv2.VideoCapture(0)
flag = 0
last_alert_time = 0

# ----------------- MAIN LOOP -----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (450, 350))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    num_faces = 0

    if results.multi_face_landmarks:
        num_faces = len(results.multi_face_landmarks)
        drowsy_detected = False

        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            landmarks = [(int(lm.x*w), int(lm.y*h)) for lm in face_landmarks.landmark]

            left_ear = eye_aspect_ratio(LEFT_EYE, landmarks)
            right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks)
            ear = (left_ear + right_ear) / 2

            for i in LEFT_EYE + RIGHT_EYE:
                cv2.circle(frame, landmarks[i], 2, (0,255,0), -1)

            if ear < THRESH:
                flag += 1
                if flag >= FRAME_CHECK:
                    drowsy_detected = True

                    cv2.putText(frame, "DROWSINESS ALERT!", (20,40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

                    # 🔊 Alarm
                    play_alarm()

                    # 📩 WhatsApp Alert
                    if time.time() - last_alert_time > ALERT_COOLDOWN:
                        threading.Thread(
                            target=drowsiness_alert_worker,
                            args=(num_faces,),
                            daemon=True
                        ).start()

                        last_alert_time = time.time()
                        print("📩 Alert Sent")

            else:
                flag = 0

    else:
        flag = 0

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
