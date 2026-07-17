import os
import time
import cv2
from ultralytics import YOLO
import pyttsx3

# ------------------ CONFIG ------------------
MODEL_PATH = "C:\\Users\\ASUS\\Desktop\\AssistantMalvoyant\\best.torchscript"
IMAGE_FOLDER = "C:/Users/ASUS/Desktop/AssistantMalvoyant/test_images"

MIN_CONF = 0.5                
DELAY_BETWEEN_MESSAGES = 1.9  # delay between 2 spoken messages
DELAY_BETWEEN_IMAGES = 3.0    # delay between images 


model = YOLO(MODEL_PATH)


engine = pyttsx3.init()

engine.setProperty('rate', 145)    # smoother slower voice
engine.setProperty('volume', 1.0)  # max volume


voices = engine.getProperty('voices')
for v in voices:
    if "Zira" in v.name or "Female" in v.name or "English" in v.name:
        engine.setProperty('voice', v.id)
        break

last_spoken_time = 0

# ------------------ LABEL PHRASES ------------------
label_to_phrase = {
    "trafficlight": "Traffic light ahead.",
    "speedlimit": "Speed limit sign detected.",
    "crosswalk": "Crosswalk detected.",
    "stop": "Stop sign ahead."
}

# ------------------ ALBUM LOOP ------------------
image_files = sorted(os.listdir(IMAGE_FOLDER))

for img_file in image_files:
    img_path = os.path.join(IMAGE_FOLDER, img_file)
    frame = cv2.imread(img_path)
    if frame is None:
        continue

    print("\n-------------------------------")
    print("Showing image:", img_file)
    print("-------------------------------")

    # Run YOLO
    results = model(frame)[0]

    # Display the image with detections
    cv2.imshow("Visual Assistant - Album Mode", results.plot())
    cv2.waitKey(1)  # required for display to update

    # Process detections
    detected_labels = []

    for box in results.boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)

        if conf < MIN_CONF:
            continue

        label = results.names[cls_id]
        detected_labels.append((label, conf))

    # Speak only once per image unless multiple objects
    if detected_labels and time.time() - last_spoken_time > DELAY_BETWEEN_MESSAGES:
        for label, conf in detected_labels:
            phrase = label_to_phrase.get(label, f"{label} detected.")
            print("[TTS]:", phrase)
            engine.say(phrase)

        engine.runAndWait()
        last_spoken_time = time.time()

    # Album delay → wait before next image
    time.sleep(DELAY_BETWEEN_IMAGES)

cv2.destroyAllWindows()
