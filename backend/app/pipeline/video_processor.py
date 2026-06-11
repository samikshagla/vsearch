import cv2
from PIL import Image

def parse_video_keyframes(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open or read the video asset source.")
        
    fps = int(cap.get(cv2.CAP_PROP_FPS))  # Count how many frames occur inside 1 second
    frame_count = 0
    extracted_records = []

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break  # Break out if processing hits end-of-file video terminal limits
            
        # Extract frame data cleanly on exact whole-second time frequencies
        if frame_count % fps == 0:
            second_timestamp = frame_count // fps
            # Convert raw pixel array matrices from default BGR matrix grids into standard RGB layout
            rgb_matrix = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image_object = Image.fromarray(rgb_matrix)
            extracted_records.append({"timestamp": second_timestamp, "image": pil_image_object})
            
        frame_count += 1
        
    cap.release()
    return extracted_records