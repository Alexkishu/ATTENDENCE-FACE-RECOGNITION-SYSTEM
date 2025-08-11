import os
import cv2
import pickle
import face_recognition
import threading
import queue
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from openpyxl import Workbook
from openpyxl.styles import PatternFill
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import pairwise_distances_argmin_min

# --------- CONFIGURATION ----------
DATASET_DIR = "dataset"
ENCODINGS_FILE = "encodings.pkl"
CLASSIFIER_FILE = "classifier.pkl"
DATASET_CSV = "Dataset.csv"
EXCEL_OUT = "Attendance_Report.xlsx"

MIN_PRESENCE_MINUTES = 60        # Minimum time in minutes for valid attendance
LAST_SEEN_TIMEOUT = 120           # Seconds without detection to consider exit
PROCESS_EVERY_N_FRAMES = 2
FRAME_RESIZE_SCALE = 0.5          # Resize frame to speed up processing
CONFIDENCE_THRESHOLD = 0.5        # Minimum classifier confidence to accept prediction

# Queues for communication between threads
tap_queue = queue.Queue()
control_queue = queue.Queue()

# ----------------------------------

def encode_faces_from_dataset():
    known_encodings = []
    known_names = []
    print("[INFO] Encoding faces from dataset directory...")
    for person_name in os.listdir(DATASET_DIR):
        person_folder = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_folder):
            continue
        for img_name in os.listdir(person_folder):
            img_path = os.path.join(person_folder, img_name)
            print(f"[INFO] Encoding {img_path}...")
            image = face_recognition.load_image_file(img_path)
            face_locations = face_recognition.face_locations(image, model="cnn")  # CNN model
            encodings = face_recognition.face_encodings(image, face_locations)
            for encoding in encodings:
                known_encodings.append(encoding)
                known_names.append(person_name)
    if len(known_names) == 0:
        raise RuntimeError("No faces encoded from dataset.")
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)
    print(f"[INFO] Saved encodings to {ENCODINGS_FILE}")

def build_encodings_from_csv(csv_path=DATASET_CSV):
    if not os.path.exists(csv_path):
        print("[WARN] Dataset CSV not found, cannot build encodings.")
        return False
    df = pd.read_csv(csv_path)
    known_encodings = []
    known_names = []
    for _, row in df.iterrows():
        name = str(row["Name"]).strip()
        img_path = str(row["ImagePath"]).strip()
        if not os.path.exists(img_path):
            print(f"[WARN] Image path missing: {img_path}")
            continue
        image = face_recognition.load_image_file(img_path)
        encs = face_recognition.face_encodings(image)
        if len(encs) == 0:
            print(f"[WARN] No face found in {img_path}")
            continue
        known_encodings.append(encs[0])
        known_names.append(name)
        print(f"[INFO] Encoded {name} from CSV.")
    if len(known_names) == 0:
        print("[ERROR] No encodings created from CSV.")
        return False
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)
    print(f"[INFO] Saved encodings to {ENCODINGS_FILE}")
    return True

def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        if not build_encodings_from_csv():
            encode_faces_from_dataset()
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["names"]

def train_classifier(known_encodings, known_names):
    """Train SVM classifier on face encodings."""
    le = LabelEncoder()
    y = le.fit_transform(known_names)
    clf = SVC(C=1.0, kernel="linear", probability=True)
    clf.fit(known_encodings, y)
    with open(CLASSIFIER_FILE, "wb") as f:
        pickle.dump({"classifier": clf, "label_encoder": le}, f)
    print("[INFO] Classifier trained and saved.")
    return clf, le

def load_classifier():
    if not os.path.exists(CLASSIFIER_FILE):
        return None, None
    with open(CLASSIFIER_FILE, "rb") as f:
        data = pickle.load(f)
    return data["classifier"], data["label_encoder"]

def tap_listener():
    print("[INFO] Tap listener started.")
    print("Commands:")
    print("  tap <Name> - Simulate RFID tap")
    print("  save       - Save attendance to Excel")
    print("  quit       - Save and exit program")
    while True:
        try:
            cmd = input().strip()
        except EOFError:
            break
        if not cmd:
            continue
        if cmd.lower() == "save":
            control_queue.put("save")
        elif cmd.lower() == "quit":
            control_queue.put("quit")
            break
        elif cmd.lower().startswith("tap "):
            name = cmd[4:].strip()
            if name:
                tap_queue.put(name)
                print(f"[SIM] RFID tap enqueued: {name}")
        else:
            print("[WARN] Unknown command. Use: tap <Name> | save | quit")

def save_attendance_to_excel(attendance, invalid_taps, path=EXCEL_OUT):
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    ws.append(["Name", "Entry Time", "Exit Time", "Duration (minutes)", "Status"])
    for name, info in sorted(attendance.items()):
        entry = info["entry"].strftime("%Y-%m-%d %H:%M:%S") if info["entry"] else ""
        exit_time = info["exit"].strftime("%Y-%m-%d %H:%M:%S") if info["exit"] else ""
        duration = int(info["duration"].total_seconds() / 60) if info["duration"] else ""
        status = info.get("status", "")
        ws.append([name, entry, exit_time, duration, status])
    yellow_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
    for row in ws.iter_rows(min_row=2, max_col=5, min_col=5):
        for cell in row:
            if cell.value and "Left Early" in str(cell.value):
                for c in ws[cell.row]:
                    c.fill = yellow_fill
    ws2 = wb.create_sheet("Invalid_Taps")
    ws2.append(["TappedName", "Time", "Note"])
    for tap in invalid_taps:
        ws2.append([tap.get("tapped_name"), tap.get("time"), tap.get("note")])
    wb.save(path)
    print(f"[INFO] Attendance saved to {path}")

import os
import pandas as pd
import smtplib
from email.message import EmailMessage

# Sample function to save your attendance DataFrame to Excel
def save_attendance_excel(df, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    file_path = os.path.join(save_dir, "Attendance.xlsx")
    df.to_excel(file_path, index=False)
    print(f"[INFO] File saved at: {file_path}")
    return file_path

# Email sending function with attachment
import smtplib
from email.message import EmailMessage
import os

def send_email_with_attachment(sender, app_password, receiver, subject, body, attachment_path):
    # Check if attachment file exists
    if not os.path.exists(attachment_path):
        print(f"[ERROR] Attachment file not found: {attachment_path}")
        return
    
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = receiver
    msg["Subject"] = subject
    msg.set_content(body)

    with open(attachment_path, "rb") as f:
        file_data = f.read()
        file_name = os.path.basename(attachment_path)

    msg.add_attachment(file_data, maintype="application", subtype="octet-stream", filename=file_name)

    try:
        # Gmail SMTP server with SSL
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(sender, app_password)
            smtp.send_message(msg)
        print("[INFO] Email sent successfully!")
    except smtplib.SMTPAuthenticationError as e:
        print(f"[ERROR] Authentication failed: {e}")
    except Exception as e:
        print(f"[ERROR] Something went wrong: {e}")


if __name__ == "__main__":
    sender_email = "ENTER YOUR EMAIL"
    app_password = " ENTER YOUR APP PASSWORD/ EMAIL PASSWORD"  # Use Gmail App Password, NOT your normal password
    receiver_email = "ENTER RECEIVER'S EMAIL "
    subject = "Attendance File"
    body = "Please find the attached attendance Excel file."
    attachment_path = "Attendance_Report.xlsx"  # Make sure this file exists in the script directory

    send_email_with_attachment(sender_email, app_password, receiver_email, subject, body, attachment_path)



def main():
    known_encodings, known_names = load_encodings()
    print(f"[INFO] Loaded {len(known_names)} known faces.")
    
    clf, le = load_classifier()
    if clf is None or le is None:
        clf, le = train_classifier(known_encodings, known_names)

    attendance = {name: {"entry": None, "last_seen": None, "exit": None,
                         "duration": None, "status": "Absent"} for name in set(known_names)}
    invalid_taps = []
    threading.Thread(target=tap_listener, daemon=True).start()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return
    frame_count = 0
    print("[INFO] Starting video stream. Press 'q' to quit window, or type 'quit' in terminal.")
    try:
        while True:
            while not control_queue.empty():
                cmd = control_queue.get()
                if cmd == "save":
                    save_attendance_to_excel(attendance, invalid_taps)
                elif cmd == "quit":
                    save_attendance_to_excel(attendance, invalid_taps)
                    print("[INFO] Exiting program as per command.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
            while not tap_queue.empty():
                tapped_name = tap_queue.get()
                now = datetime.now()
                if tapped_name in attendance:
                    info = attendance[tapped_name]
                    last_seen = info["last_seen"]
                    if last_seen and (now - last_seen).total_seconds() <= LAST_SEEN_TIMEOUT:
                        print(f"[RFID] {tapped_name} tapped and currently present.")
                    else:
                        print(f"[RFID] Warning: {tapped_name} tapped but not detected by camera recently.")
                        invalid_taps.append({"tapped_name": tapped_name,
                                             "time": now.strftime("%Y-%m-%d %H:%M:%S"),
                                             "note": "Tapped but not detected by camera"})
                else:
                    print(f"[RFID] Unknown tap detected: {tapped_name}")
                    invalid_taps.append({"tapped_name": tapped_name,
                                         "time": now.strftime("%Y-%m-%d %H:%M:%S"),
                                         "note": "Unknown ID tapped"})
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to grab frame.")
                break
            frame_count += 1
            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                cv2.imshow("Attendance", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small, model="cnn")
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            current_time = datetime.now()
            detected_names = []
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # Use classifier to predict
                probs = clf.predict_proba([face_encoding])[0]
                best_idx = np.argmax(probs)
                confidence = probs[best_idx]
                predicted_name = le.inverse_transform([best_idx])[0]

                if confidence < CONFIDENCE_THRESHOLD:
                    name_display = "Unknown"
                else:
                    name_display = predicted_name
                    detected_names.append(predicted_name)
                    info = attendance.get(predicted_name)
                    if info:
                        # Update attendance info
                        if info["entry"] is None:
                            info["entry"] = current_time
                            info["status"] = "Present"
                            print(f"[INFO] {predicted_name} entered at {current_time.strftime('%H:%M:%S')}")
                        info["last_seen"] = current_time
                        info["exit"] = None

                # Scale back up face locations
                top = int(top / FRAME_RESIZE_SCALE)
                right = int(right / FRAME_RESIZE_SCALE)
                bottom = int(bottom / FRAME_RESIZE_SCALE)
                left = int(left / FRAME_RESIZE_SCALE)
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, f"{name_display} ({confidence:.2f})", (left, top-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            # Mark those not detected recently as exited
            for name, info in attendance.items():
                if info["last_seen"] is not None:
                    delta = (current_time - info["last_seen"]).total_seconds()
                    if delta > LAST_SEEN_TIMEOUT and info["exit"] is None:
                        info["exit"] = info["last_seen"]
                        info["duration"] = info["exit"] - info["entry"] if info["entry"] else None
                        # Check if early exit
                        if info["duration"] and info["duration"] < timedelta(minutes=MIN_PRESENCE_MINUTES):
                            info["status"] = f"Left Early ({info['duration'].seconds//60} min)"
                            print(f"[WARN] {name} left early: {info['duration']}")
                        else:
                            info["status"] = "Present"
                        print(f"[INFO] {name} exited at {info['exit'].strftime('%H:%M:%S')}")

            # Display attendance summary on frame
            y0, dy = 20, 20
            for i, (name, info) in enumerate(sorted(attendance.items())):
                status = info.get("status", "Absent")
                display_str = f"{name}: {status}"
                color = (0, 255, 0) if "Present" in status else (0, 0, 255)
                y = y0 + i*dy
                cv2.putText(frame, display_str, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.imshow("Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("[INFO] Keyboard interrupt received, saving and exiting...")
    finally:
        save_attendance_to_excel(attendance, invalid_taps)
        send_email_with_attachment("ENTER YOUR EMAIL", "ENTER APP PASSWORD ", "ENTER RECEIVER'S EMAIL",
                               "Attendance Report", "Please find attached the latest attendance report.", "Attendance.xlsx")
    cap.release()
    cv2.destroyAllWindows()


    


if __name__ == "__main__":
    main()
